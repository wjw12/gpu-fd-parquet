"""Joint vertex, Dyson and number equations in compact Newton coordinates."""

from __future__ import annotations

import numpy as np

from gpu_fd_parquet.compact import CompactTU, _permute
from gpu_fd_parquet.fd_parquet import compute_sde_0d


class CoupledTU(CompactTU):
    """Scale the bubble difference and SDE correction together from the impurity.

    Work with the positive-frequency self-energy in the irreducible wedge.
    Multipliers used to balance the residuals drop out of all three fixed-point
    equations. The local impurity SDE supplies the missing finite-box tail.
    """

    def __init__(self, s, imp, u, density):
        super().__init__(s)
        b, bk, sym = s.box, s.bk, s.sym
        self.u, self.density, self.imp = u, density, imp
        self.mu0 = s.mu
        self.width = b.niw + b.niv
        vn = (2 * np.arange(-self.width, self.width) + 1) * np.pi / b.beta
        self.imp_sigma = bk.asarray(imp.siw(vn))
        self.z0 = bk.asarray(
            1j * vn[:, None, None] + s.mu - s.ek - self.imp.siw(vn)[:, None, None]
        )
        self.slice = slice(b.niw, b.niw + b.n_v)
        self.ref_corr = bk.asarray(
            compute_sde_0d(u, density, imp.giw, s._ref_np["f_D"], s._ref_np["f_M"], b)
            - u * density / 2
        )
        self.ny = int(np.prod(self.shape))
        self.ns = s.n_q_state * b.niv
        self.balance = 100.0
        self.fk = bk.asarray(s.fk_np)
        self.ff = (self.fk[:, None].conj() * self.fk[None, :]).reshape(
            s.n_ff**2, s.nk, s.nk
        )
        self.map_full = sym.q_to_ibz_t
        g = sym.q_to_g_np
        self.sign = bk.asarray(sym.sign_np[g][:, None, None, :], complex_type=False)
        iq, iw, iv = np.ix_(np.arange(s.nk2), np.arange(b.n_w_pos), np.arange(b.n_v))
        idx = ((sym.q_to_ibz_np[iq] * b.n_w_pos + iw) * b.n_v + iv)[
            ..., None
        ] * s.n_ff + sym.perm_np[g][:, None, None, :]
        self.sde_idx = self.index(idx)
        self.shift = []
        w, v = b.w_idx[:, None], b.v_idx[None, :]
        for grid in (v - w, w - v - 1):
            self.shift.append(self.index(grid + self.width))
        self.ek = bk.asarray(s.ek, complex_type=False)
        self.iz = bk.asarray(1j * b.vn[:, None, None])

    def joint_converged(self, residual):
        # The vertex norm can grow rapidly near a ladder pole. Bound the
        # dimensional SDE and number residuals independently of this scale.
        ds = self.bk.max_abs(residual[self.ny : -1]) / self.balance
        dn = abs(float(residual[-1].real)) / (self.balance * self.s.nk)
        return ds < 1e-5 and dn < 1e-6

    def solve(self, *args, **kwargs):
        result, vertices = super().solve(*args, **kwargs)
        self.certify(vertices)
        return result, vertices

    def certify(self, vertices):
        """Check the reconstructed lattice through independent full-zone sums."""
        from gpu_fd_parquet.sc_dyson import compute_filling_from_sigma

        s = self.s
        h = self.u * self.density / 2
        raw = s.compute_sde_2d(self.u, self.density, vertices)
        raw += (self.imp.siw(s.box.vn) - h - self.bk.to_numpy(self.ref_corr))[
            None, None, :
        ]
        n = compute_filling_from_sigma(s.ek, raw, h, s.mu, s.box.beta, s.box)
        self.density_error = abs(n - self.density)
        self.sde_error = float(abs(raw - self.sigma_box).max())
        if not (self.density_error < 1e-6 and self.sde_error < 1e-5):
            raise ArithmeticError("Reconstructed SDE or density residual failed")
        self.raw_sigma, self.filling = raw, n

    def index(self, x):
        return self.bk.xp.as_tensor(x, device=self.bk.device) if self.bk.is_torch else x

    def initial(self, x0):
        if x0 is not None:
            if tuple(x0.shape) != (self.ny + self.ns + 1,):
                raise ValueError("Expected the joint compact coordinates")
            return self.bk.clone(x0)
        return self.bk.zeros((self.ny + self.ns + 1,))

    def unpack(self, z):
        s, bk = self.s, self.bk
        y = z[: self.ny].reshape(self.shape)
        positive = (
            z[self.ny : -1].reshape(s.n_q_state, -1)[self.map_full] / self.balance
        )
        both = bk.concat([bk.flip(positive, (1,)).conj(), positive], axis=1)
        return (
            y,
            both.T.reshape(s.box.n_v, s.nk, s.nk),
            z[-1].real / (self.balance * s.nk),
        )

    def pack(self, r, ds, dn):
        s, bk = self.s, self.bk
        pos = ds[s.box.niv :].reshape(s.box.niv, -1).T[s.sym.ibz_flat_t]
        return bk.concat(
            [
                r.reshape(-1),
                pos.reshape(-1) * self.balance,
                (dn * self.balance * s.nk + 0j).reshape(1),
            ]
        )

    def bubbles(self, G, dG=None):
        """Exact bilinear bubble or its product-rule differential."""
        s, bk = self.s, self.bk

        def left(g):
            return bk.ifft2(g[self.slice, None] * self.ff[None], (-2, -1))

        a = left(G)
        if dG is not None:
            da = left(dG)
        out = []
        for k, scale in enumerate((1.0, -0.5)):
            # G is even in momentum so FFT(G)/N and IFFT(G) agree.
            shifts = self.shift[k][s.box.niw :]

            def right(g):
                return bk.ifft2(g, (-2, -1))[shifts][:, :, None]

            B = a[None] * right(G)
            if dG is not None:
                B = da[None] * right(G) + a[None] * right(dG)
            P = bk.fft2(B, (-2, -1)).reshape(s.n_w_state, s.box.n_v, -1, s.nk2)
            P = _permute(P, (3, 0, 1, 2), bk)[s.sym.ibz_flat_t]
            out.append(P.reshape(*s.Pi_ph_s.shape) * (scale / s.box.beta))
        return out

    def conv(self, gamma, G, channel):
        """Expand a single open form-factor leg before the momentum convolution."""
        s, bk = self.s, self.bk
        pos = gamma.reshape(-1)[self.sde_idx] * self.sign
        full = bk.concat([bk.flip(pos[:, 1:], (1, 2)).conj(), pos], axis=1)
        full = full.reshape(s.nk, s.nk, s.box.n_w, s.box.n_v, s.n_ff)
        g = _permute(G[self.shift[channel]], (2, 3, 0, 1), bk)
        conv = bk.ifft2(bk.fft2(full) * bk.fft2(g)[..., None])
        total = (conv.sum(axis=2) * _permute(self.fk, (1, 2, 0), bk)[:, :, None]).sum(
            axis=-1
        )
        return _permute(total, (2, 0, 1), bk) * (-self.u / (s.box.beta * s.nk2))

    def vertex_state(self, z, lam):
        """Rebuild independent lattice objects from the final Dyson iterate."""
        y, ds, dm = self.unpack(z)
        s, bk = self.s, self.bk
        s.mu = self.mu0 + float(dm)
        sigma = np.broadcast_to(
            bk.to_numpy(self.imp_sigma)[:, None, None], self.z0.shape
        ).copy()
        sigma[self.slice] += bk.to_numpy(ds)
        self.sigma_box = sigma[self.slice].transpose(1, 2, 0)
        self.last_z = z
        if lam != 1.0:
            G = 1 / (self.z0 + dm)
            G[self.slice] = 1 / (self.z0[self.slice] + dm - ds)
            s.dPi_ph_s = self.bubbles(G)[0] - s.pi_ph_s[None]
        else:
            check = type(s)(
                s.ek,
                self.imp.siw,
                s.mu,
                s.box,
                s._ref_np,
                n_ff=s.n_ff,
                backend=bk,
                sigma_k_all=sigma,
            )
            for key in (
                "Pi_ph",
                "Pi_pp",
                "dPi_ph",
                "dPi_pp",
                "Pi_ph_s",
                "Pi_pp_s",
                "dPi_ph_s",
                "dPi_pp_s",
                "gk_all_np",
            ):
                setattr(s, key, getattr(check, key))
        return y

    def evaluate(self, z, lam, linearize=False):
        s, bk = self.s, self.bk
        y, ds, dm = self.unpack(z)
        ginv = self.z0 + dm
        ginv[self.slice] -= ds
        G = 1 / ginv
        P = self.bubbles(G)
        phi, factors = [], []
        gamma = [0.0, 0.0]
        for i, c in enumerate("DMST"):
            k = int(i >= 2)
            f = getattr(s, "f_" + c + "_s")
            pi = (s.pi_ph_s, s.pi_pp_s)[k]
            dp = lam * (P[k] - pi[None])
            if c == "T":
                pi, dp = -pi, -dp
            B = pi[None] + dp
            I = self.expand(y[i])
            p = s._implicit_fd_bse_tu(f, pi, B, dp, I)
            phi.append(p)
            row = (0.5, -1.5, -1.0, 0.0)[i] * p + (0.5, -0.5, 0.0, 0.0)[i] * f[None]
            if i != 3:
                gamma[k] = (
                    gamma[k] + (row @ P[k][..., 0].reshape(*row.shape[:-1], 1))[..., 0]
                )
            if linearize:
                F = f[None] + I + p
                tr = lambda a: (
                    a.transpose(-1, -2) if bk.is_torch else a.swapaxes(-1, -2)
                )
                L = s.eye_M + s._mul_right_bubble(F, B)
                R = s.eye_M + tr(s._mul_right_bubble(tr(F), tr(B)))
                factors.append((L, R, F, row))
        sigma = self.conv(gamma[0], G, 0) + self.conv(gamma[1], G, 1)
        sigerr = lam * (sigma - self.ref_corr[:, None, None]) - ds
        e = self.ek + self.u * self.density / 2 - self.mu0 - dm
        static = 0.5 - 0.5 * bk.xp.tanh(0.5 * s.box.beta * e)
        G0 = 1 / (self.iz - e)
        n = 2 * (static.mean() + (G[self.slice] - G0).real.sum() / (s.nk2 * s.box.beta))
        r = self.pack(self.project(phi) - y, sigerr, self.density - n)
        return r, phi, (lam, G, P, factors, gamma, G0, static)

    def tangent(self, dz, saved):
        s = self.s
        lam, G, P, factors, gamma, G0, static = saved
        dy, ds, dm = self.unpack(dz)
        dG = -dm * G**2
        dG[self.slice] += ds * G[self.slice] ** 2
        dP = self.bubbles(G, dG)
        dg = [0.0, 0.0]

        def derivative(i):
            k = int(i >= 2)
            L, R, F, row = factors[i]
            dI = self.expand(dy[i])
            dB = -dP[k] if i == 3 else dP[k]
            dp = L @ dI @ R - dI + lam * (s._mul_right_bubble(F, dB) @ F)
            if i != 3:

                def leg(A, B):
                    return (A @ B[..., 0].reshape(*A.shape[:-1], 1))[..., 0]

                dg[k] = dg[k] + (0.5, -1.5, -1.0)[i] * leg(dp, P[k]) + leg(row, dP[k])
            return dp

        dr = self.project(derivative(i) for i in range(4)) - dy
        dc = sum(self.conv(gamma[k], dG, k) + self.conv(dg[k], G, k) for k in range(2))
        dn = 2 * (
            dm * s.box.beta * (static * (1 - static)).mean()
            + (dG[self.slice] + dm * G0**2).real.sum() / (s.nk2 * s.box.beta)
        )
        return self.pack(dr, lam * dc - ds, -dn)
