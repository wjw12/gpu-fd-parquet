"""Self-consistent CT-INT Wu point on common or separate k/q grids, with S29 legs.

Solve vertex, Dyson and density equations together. The lattice update uses
the raw SDE. Eq. (8) is applied only as a postprocessing correction. See docs/reference.md for limits and tests.
"""

from __future__ import annotations

import argparse
import json
import time
from copy import copy
from pathlib import Path

import numpy as np

from gpu_fd_parquet.backend import get_backend
from gpu_fd_parquet.coupled import CoupledTU
from gpu_fd_parquet.fd_parquet import FDParquet2DTU, FreqBox, compute_sde_0d
from gpu_fd_parquet.jfnk import _w_norm
from gpu_fd_parquet.lihm_ctint import _at, _tail_sum, load_ctint
from gpu_fd_parquet.lihm_fig4 import compare_fig4
from gpu_fd_parquet.sc_dyson import adjust_mu_bisection


def log(message):
    print(message, flush=True)


def _leg(imp, ch, b):
    """f012/u_r and χ_loc for the density, magnetic and singlet legs."""
    if ch == "S":
        k1, k2 = imp.channels["p"]
        sign = 1.0
    else:
        k1, k2 = (-x for x in imp.channels["a"])
        sign = -1.0
        if ch == "D":
            k1 += 2 * imp.channels["t"][0]
            k2 += 2 * imp.channels["t"][1]
            sign = 1.0
    # The pp factor 2 in k_j,S cancels the 2 in u_S.
    w, v = np.ix_(b.w_idx[b.niw :], b.v_idx)
    if ch != "S":
        w = -w
    return 1 + sign * (_at(k1, w) + _at(k2, w, v)) / imp.u, -k1 / imp.u**2


def asymptotic_sde(s, imp, verts, finite=False, parts=None):
    """Contract native-channel Φ Π e from S29, e the constant leg.

    F Π e = F012/u_r − e, Φ Π e = (F012−f012)/u_r − f ΔΠ e − I Π e.
    Replacing the measured f012 by (1+f π)e u_r and the local Σ by its
    finite-box SDE exactly recovers the direct contraction (finite=True).
    """
    b, bk, nk = s.box, s.bk, s.nk
    if s.n_ff != 1 or not s.use_symmetry:
        raise ValueError("This contraction uses the s-wave IBZ representation")
    ph, impurity = {}, 0.0
    sums = {}
    for ch in "DMS":
        kind = "pp" if ch == "S" else "ph"
        pi = getattr(s, "pi_" + kind + "_s")[..., 0, 0]
        P = getattr(s, "Pi_" + kind + "_s")[..., 0, 0]
        f = getattr(s, "f_" + ch + "_s")
        I = bk.asarray(verts["I_" + ch][s.sym.ibz_flat_np, b.niw :])
        local, chi = _leg(imp, ch, b)
        fpi = f * pi[:, None, :]
        if finite:
            local = bk.to_numpy(1 + fpi.sum(-1))
        ell = bk.asarray(local)
        ip = I * P[..., None, :]
        dp = P - pi
        a = s.eye_M - f * dp[..., None, :] - ip - fpi @ ip
        rhs = bk.asarray(
            np.broadcast_to(local[None, :, :, None], (*a.shape[:-1], 1)).copy()
        )
        leg = bk.solve(a, rhs)[..., 0]
        fdp = (f @ dp[..., None])[..., 0]
        phi = leg - ell - fdp - ip.sum(-1)
        if ch == "S":
            pp = -phi
        else:
            sign = 0.5 if ch == "D" else -0.5
            impurity += sign * (ell - 1)
            ph["f"] = ph.get("f", 0.0) + sign * (ell - 1 + fdp)
            ph[ch] = (0.5 if ch == "D" else -1.5) * phi
            hat = dp * leg + pi * (ip @ leg[..., None])[..., 0]
            dchi = -bk.to_numpy((ell * hat).sum(-1))
            m = len(chi) // 2
            static = chi[m].real + dchi[:, 0].real
            delta = dchi[:, 0].real + 2 * dchi[:, 1:].real.sum(axis=1)
            sums["sum_chi_" + ch] = _tail_sum(chi, b.beta) + float(
                (delta * s.sym.mult_q_np).sum() / (s.nk2 * b.beta)
            )
            sums["chi_" + ch + "_pi_pi"] = float(static[-1])
            sums["chi_" + ch + "_min"] = float(static.min())
    sums["sum_chi_ss"] = (sums["sum_chi_D"] + sums["sum_chi_M"]) / 2
    sums["docc_chi"] = imp.n**2 + (sums["sum_chi_D"] - sums["sum_chi_M"]) / 2

    def convolve(gamma, indices):
        gam = s.sym.expand_channel(gamma[..., None])[..., 0].reshape(
            nk, nk, b.n_w, b.n_v
        )
        g = bk.asarray(s.gk_all_np[indices + b.niw + b.niv].transpose(2, 3, 0, 1))
        value = bk.ifft2(bk.fft2(gam, (0, 1)) * bk.fft2(g, (0, 1)), (0, 1))
        return bk.to_numpy(value.sum(2)) / s.nk2

    v, w = b.v_idx[None, :], b.w_idx[:, None]
    lattice = convolve(sum(ph.values()), v - w) + convolve(pp, w - v - 1)
    local = bk.to_numpy(impurity)
    local = np.concatenate((local[:0:-1, ::-1].conj(), local))
    g = imp.giw(b.vn[None, :] - b.wn[:, None])
    local = np.sum(local * g, axis=0)
    base = imp.siw(b.vn)
    if finite:
        base = compute_sde_0d(
            imp.u, 2 * imp.n, imp.giw, s._ref_np["f_D"], s._ref_np["f_M"], b
        )
    result = base - (imp.u / b.beta) * (lattice - local)
    if parts is not None:
        for ch, term in ph.items():
            parts[ch] = -(imp.u / b.beta) * convolve(term, v - w)
        parts["f"] += base + (imp.u / b.beta) * local
        parts["S"] = -(imp.u / b.beta) * convolve(pp, w - v - 1)
    return result, sums


def fixed_density(ek, imp, sigma, b, mu):
    # Match the tail used by compute_sum_rules rather than appending a constant.
    ext = FreqBox(b.beta, b.niw, 128)
    tail = imp.siw(ext.vn)
    full = np.broadcast_to(tail, (*ek.shape, ext.n_v)).copy()
    full[..., ext.niv - b.niv : ext.niv + b.niv] = sigma
    return adjust_mu_bisection(ek, full, imp.u * imp.n, 2 * imp.n, b.beta, ext, mu)[0]


class S29Coupled(CoupledTU):
    """Include the missing high-frequency legs in the joint Newton residual.

    Define d = f012/u_r - (1 + fπ)e with e the onsite constant leg. The
    lattice correction x = A⁻¹d adds x-d to ΦΠe. This only changes the SDE
    contraction. The interior parquet equations remain the finite-box system.
    """

    def __init__(self, s, imp, dispersion_k=None):
        if s.n_ff != 1:
            raise ValueError("The S29 SDE requires one form factor")
        super().__init__(s, imp, imp.u, 2 * imp.n)
        b, bk = s.box, s.bk
        self.dispersion = s.ek if dispersion_k is None else dispersion_k
        nq, nk = s.nk, len(self.dispersion)
        self.split = nk != nq
        if self.split:
            if nq % 2 == 0 or nq > nk:
                raise ValueError("Separate grids require odd nq < nk")
            # Σ(R) and G(R) enter the convolution only within |R_i| ≤ nq//2.
            # R interpolates this finite Fourier series onto the k grid.
            # The normalized transpose first truncates G to the same support.
            modes = np.arange(-(nq // 2), nq // 2 + 1)
            xy = np.arange(nk)[:, None] / nk - np.arange(nq) / nq
            R = np.cos(2 * np.pi * xy[..., None] * modes).mean(axis=-1)
            self.R, self.P = bk.asarray(R), bk.asarray(R.T * (nq / nk))
            self.ek = bk.asarray(self.dispersion, complex_type=False)
            vn = (2 * np.arange(-self.width, self.width) + 1) * np.pi / b.beta
            self.z0 = bk.asarray(
                (1j * vn + self.mu0 - imp.siw(vn))[:, None, None] - self.dispersion
            )
        self.legs = []
        for ch in "DMS":
            f = getattr(s, "f_" + ch + "_s")
            pi = s.pi_pp_s if ch == "S" else s.pi_ph_s
            d = bk.asarray(_leg(imp, ch, b)[0]) - 1 - s._mul_right_bubble(f, pi).sum(-1)
            self.legs.append(d)

        # Subtract the same correction in the reference SDE.
        dph = bk.to_numpy((self.legs[0] - self.legs[1]) / 2)
        dph = np.concatenate((dph[:0:-1, ::-1].conj(), dph))
        g = imp.giw(b.vn[None, :] - b.wn[:, None])
        self.ref_corr = self.ref_corr - bk.asarray(
            imp.u / b.beta * np.sum(dph * g, axis=0)
        )

        # Include positive frequencies above the box and their conjugates in
        # the density equation, through the last measured impurity frequency.
        v = np.pi / b.beta * (2 * np.arange(b.niv, 128) + 1)
        z = 1j * v[:, None, None] + self.mu0 - self.dispersion
        self.g_tail = bk.asarray(z - imp.siw(v)[:, None, None])
        self.g_static = bk.asarray(z - imp.u * imp.n)
        self.n_weight = 4.0 / (nk**2 * b.beta)
        # CoupledTU normalizes the dynamic number sum by nq². On a split
        # grid the k-sum instead has nk² samples.
        self.n_shift = 2 / b.beta * (1 / nk**2 - 1 / nq**2)

    def restrict(self, x):
        return self.P @ x @ self.P.T if self.split else x

    def lift(self, x):
        return self.R @ x @ self.R.T if self.split else x

    def lift_numpy(self, x):
        """Independent Fourier interpolation of Σ(qx,qy,ν) for diagnostics."""
        if not self.split:
            return x
        n, m = self.s.nk, len(self.dispersion)
        modes = np.rint(np.fft.fftfreq(n) * n).astype(int)
        padded = np.zeros((m, m, x.shape[-1]), dtype=np.complex128)
        padded[np.ix_(modes, modes)] = np.fft.ifft2(x, axes=(0, 1))
        return np.fft.fft2(padded, axes=(0, 1))

    def unpack(self, z):
        y, ds, dm = super().unpack(z)
        return y, self.lift(ds), dm

    def pack(self, r, ds, dn):
        return super().pack(r, self.restrict(ds), dn)

    def bubbles(self, G, dG=None):
        return super().bubbles(
            self.restrict(G), None if dG is None else self.restrict(dG)
        )

    def conv(self, gamma, G, channel):
        return self.lift(super().conv(gamma, self.restrict(G), channel))

    def vertex_state(self, z, lam):
        if not self.split:
            return super().vertex_state(z, lam)
        s, bk, b = self.s, self.bk, self.s.box
        y, ds, dm = self.unpack(z)
        s.mu = self.mu0 + float(dm)
        G = self.z0 + dm
        G[self.slice] -= ds
        if lam != 1.0:
            s.dPi_ph_s = self.bubbles(1 / G)[0] - s.pi_ph_s[None]
            return y
        self.sigma_box = bk.to_numpy(ds).transpose(1, 2, 0) + self.imp.siw(b.vn)
        # Rebuild the full-zone bubble on the independent NumPy FFT path.
        # Project G rather than projecting its inverse.
        modes = np.rint(np.fft.fftfreq(s.nk) * s.nk).astype(int)
        real = np.fft.ifft2(bk.to_numpy(1 / G), axes=(-2, -1))
        projected = np.fft.fft2(real[:, modes][:, :, modes], axes=(-2, -1))
        v = np.pi / b.beta * (2 * np.arange(-self.width, self.width) + 1)
        equiv = (1j * v + s.mu)[:, None, None] - s.ek - 1 / projected
        check = type(s)(
            s.ek,
            self.imp.siw,
            s.mu,
            b,
            s._ref_np,
            n_ff=1,
            backend=bk,
            sigma_k_all=equiv,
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

    def certify(self, vertices):
        """Use the S29 legs and measured density tail in place of finite sums."""
        s = self.s
        parts = {}
        raw, sums = asymptotic_sde(s, self.imp, vertices, parts=parts)
        self.raw_sigma = self.lift_numpy(raw)
        self.sde_parts = {ch: self.lift_numpy(v) for ch, v in parts.items()}
        self.s29 = sums
        self.sde_error = float(abs(self.raw_sigma - self.sigma_box).max())
        if not self.sde_error < 2.0e-5:
            raise ArithmeticError("S29 reconstruction failed")

    def _add(self, r, ds, dn):
        b, ibz = self.s.box, self.s.sym.ibz_flat_t
        r[self.ny : -1] += (
            self.restrict(ds[b.niv :]).reshape(b.niv, -1).T[ibz].reshape(-1)
            * self.balance
        )
        r[-1] -= dn * self.balance * self.s.nk

    def evaluate(self, z, lam, linearize=False):
        r, phi, base = super().evaluate(z, lam, linearize)
        _, G, P, _, gamma, G0, _ = base
        s, bk = self.s, self.bk
        y, _, dm = self.unpack(z)
        legs, extra = [], [0.0, 0.0]
        for i, ch in enumerate("DMS"):
            k = int(i == 2)
            f = getattr(s, "f_" + ch + "_s")
            pi = (s.pi_ph_s, s.pi_pp_s)[k]
            dp = lam * (P[k] - pi)
            B = pi + dp
            I = self.expand(y[i])
            mul = s._mul_right_bubble
            A = s.eye_M - mul(f, dp) - mul(I + mul(f, pi) @ I, B)
            d = self.legs[i]
            x = bk.solve(A, d[None, ..., None] + bk.zeros((len(A), 1, 1, 1)))[..., 0]
            extra[k] = (
                extra[k] + (0.5, -1.5, -1.0)[i] * (x - d) + (0.5, -0.5, 0.0)[i] * d
            )
            legs.append((x, B[..., 0, 0]))
        ds = sum(self.conv(extra[k], G, k) for k in range(2))
        # Base tangent then includes the correction from differentiating G.
        for k in range(2):
            gamma[k] = gamma[k] + extra[k]
        gt, gs = 1 / (self.g_tail + dm), 1 / (self.g_static + dm)
        dn = self.n_weight * (gt - gs).real.sum()
        if self.split:
            dn += self.n_shift * (G[self.slice] - G0).real.sum()
        self._add(r, lam * ds, dn)
        dndmu = self.n_weight * (gs**2 - gt**2).real.sum()
        return r, phi, (base, legs, dndmu)

    def tangent(self, dz, saved):
        base, legs, dndmu = saved
        lam, G, _, factors, _, G0, _ = base
        r = super().tangent(dz, base)
        dy, ds, dm = self.unpack(dz)
        dG = -dm * G**2
        dG[self.slice] += ds * G[self.slice] ** 2
        dP = self.bubbles(G, dG)
        extra = [0.0, 0.0]
        for i, (x, B) in enumerate(legs):
            k = int(i == 2)
            L, _, F, _ = factors[i]
            dI = self.expand(dy[i])
            # d(A⁻¹d) = (1+FB) dI B x + F dB x follows from the fd-BSE.
            dx = L @ (dI @ (B * x)[..., None]) + lam * (
                F @ (dP[k][..., 0, 0] * x)[..., None]
            )
            extra[k] = extra[k] + (0.5, -1.5, -1.0)[i] * dx[..., 0]
        ds = sum(self.conv(extra[k], G, k) for k in range(2))
        dn = dm * dndmu
        if self.split:
            dn += self.n_shift * (dG[self.slice] + dm * G0**2).real.sum()
        self._add(r, lam * ds, dn)
        return r


def causality(sigma, niv):
    values = sigma[..., niv:].imag
    idx = np.unravel_index(values.argmax(), values.shape)
    return dict(
        max_im=float(values[idx]),
        index=list(map(int, idx)),
        n_positive=int((values > 0).sum()),
        passed=bool(values[idx] < 0),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nk", type=int, default=16)
    parser.add_argument("--nq", type=int, help="Odd bosonic grid size, defaults to nk")
    parser.add_argument("--niw", type=int, default=20)
    parser.add_argument("--niv", type=int, default=32)
    parser.add_argument("--gmres", type=int, default=200)
    parser.add_argument(
        "--lambdas",
        type=lambda s: tuple(map(float, s.split(","))),
        default=(0.25, 0.5, 0.75, 0.9, 0.95, 0.98, 1.0),
    )
    parser.add_argument("--arc", action="store_true")
    parser.add_argument("--device", default="numpy")
    parser.add_argument("--output", type=Path, required=True)
    a = parser.parse_args()
    if a.nq is None:
        a.nq = a.nk
    if a.nk % 4 or a.nk < 4 or a.niv < 2 or a.niw < 1 or a.niw + a.niv > 128:
        parser.error("Require nk divisible by four, niv>=2, niw>=1 and niv+niw<=128")
    start = time.perf_counter()
    bk = get_backend(a.device)
    b = FreqBox(5.0, a.niw, a.niv)
    dmft, ref = load_ctint(b)
    imp = dmft.pop("imp")
    log(f"CT-INT Wu point {a} mu={imp.mu:.7f} n={2 * imp.n:.7f}")

    def dispersion(n):
        c = np.cos(2 * np.pi * np.arange(n) / n)
        return -2 * (c[:, None] + c[None, :]) + 1.2 * np.outer(c, c)

    ek = dispersion(a.nk)
    s = FDParquet2DTU(dispersion(a.nq), imp.siw, imp.mu, b, ref, 1, bk)
    engine = S29Coupled(s, imp, ek)
    engine.arc = a.arc
    res, verts = engine.solve(
        a.lambdas, gmres=a.gmres, rel_tol=1e-8, log=log, watchdog=bk.is_cuda
    )
    raw, sums, parts = engine.raw_sigma, engine.s29, engine.sde_parts
    if np.max(abs(sum(parts.values()) - raw)) > 1e-10:
        raise ArithmeticError("SDE channel decomposition failed")
    if a.nq % 2:
        for ch in "DM":
            sums[f"chi_{ch}_nearest_pi_pi"] = sums.pop(f"chi_{ch}_pi_pi")
    err = float(abs(raw - engine.sigma_box).max())
    rel = float(res.residual_norm / max(1.0, _w_norm(res.x, bk, s.inner_weights)))
    eq8 = raw - raw.mean(axis=(0, 1)) + imp.siw(b.vn)
    susc = s.physical_susceptibilities(verts)
    info = dict(
        dmft=dmft,
        nk=a.nk,
        nq=a.nq,
        niw=a.niw,
        niv=a.niv,
        n_ff=1,
        u=imp.u,
        tp=-0.3,
        beta=b.beta,
        device=bk.device,
        numpy=np.__version__,
        precision="complex128",
        mu=s.mu,
        steps=engine.steps,
        rel_phi=rel,
        delta_sigma=err,
        s29=sums,
        gmres=a.gmres,
        arc=a.arc,
        triplet_bubble="+GG/(2β)",
        fig4=compare_fig4(eq8),
        raw_causality=causality(raw, b.niv),
        eq8_causality=causality(eq8, b.niv),
    )
    info["gamma_point"] = {}
    for name, part in {**parts, "raw": raw, "eq8": eq8}.items():
        pos = part[..., b.niv : b.niv + 2].imag
        info["gamma_point"][name] = dict(
            im=pos[0, 0].tolist(), mean_im=pos.mean((0, 1)).tolist()
        )
    np.savez(a.output.with_suffix(".npz"), raw=raw, eq8=eq8, **parts)
    k_grid = copy(s)
    k_grid.nk, k_grid.nk2, k_grid.ek = a.nk, a.nk**2, ek
    # compute_sum_rules divides all sums by nk². Convert only the two-particle
    # inputs so the susceptibility sums use their own normalization by nq².
    susc = {key: value * (a.nk / a.nq) ** 2 for key, value in susc.items()}
    for key, sig in (("raw", raw), ("eq8", eq8)):
        info[key] = k_grid.compute_sum_rules(imp.u, 2 * imp.n, s.mu, verts, sig, susc)
    corr_mu = fixed_density(ek, imp, eq8, b, s.mu)
    corr = k_grid.compute_sum_rules(imp.u, 2 * imp.n, corr_mu, verts, eq8, susc)
    info["eq8_fixed_density"] = dict(**corr, mu=corr_mu)
    info["eq8_local_error"] = float(abs(eq8.mean(axis=(0, 1)) - imp.siw(b.vn)).max())
    info["im_sigma_eq8_an_nod"] = eq8[
        [a.nk // 2, a.nk // 4], [0, a.nk // 4], b.niv :
    ].imag.tolist()
    if bk.is_cuda:
        info.update(
            torch=bk.xp.__version__,
            gpu=bk.xp.cuda.get_device_name(),
            peak_GiB=bk.xp.cuda.max_memory_allocated() / 2**30,
        )
    dn = abs(info["raw"]["density_dyson"] - 2 * imp.n)
    info["converged"] = err < 2e-5 and rel < 1e-6 and dn < 1e-5
    info["numerical_gate"] = (
        info["converged"]
        and sums["chi_M_min"] > 0
        and info["raw_causality"]["passed"]
        and info["eq8_causality"]["passed"]
    )
    target = dict(
        sum_chi_M=0.406,
        sum_chi_D=0.128,
        sum_chi_ss=0.267,
        docc_chi=0.091,
        docc_gm=0.075,
        neg_e_kin=1.160,
    )
    actual = {**corr, **sums}
    errors = {k: actual[k] / v - 1 for k, v in target.items()}
    info["table_relative_errors"] = errors
    info["reproduction_gate"] = (
        info["numerical_gate"]
        and a.niv >= 10
        and max(map(abs, errors.values())) < 0.05
        and info["fig4"]["hierarchy"]
        and info["fig4"]["im_sigma_max_abs_error"] < 0.05
    )
    info["wall_s"] = time.perf_counter() - start
    log(
        f"[joint] mu={s.mu:.7f} dSigma={err:.3g} dn={dn:.3g} relPhi={rel:.2e} wall={info['wall_s']:.2f}s"
    )
    for key in (
        "raw_causality",
        "eq8_causality",
        "table_relative_errors",
        "numerical_gate",
        "reproduction_gate",
    ):
        log(f"{key}: {info[key]}")
    a.output.write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
    if not info["converged"]:
        raise ArithmeticError("Dyson, number or parquet residual failed")


if __name__ == "__main__":
    main()
