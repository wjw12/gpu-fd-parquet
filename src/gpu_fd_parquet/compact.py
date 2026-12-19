"""Newton solve in the spatial image of the TU crossing, with exact BSE tangents."""

from __future__ import annotations

import time

import numpy as np

from gpu_fd_parquet.fd_parquet import _apply_d4_op
from gpu_fd_parquet.jfnk import SolverResult, _gmres_matrix_free, _w_norm


def _spatial_maps(s):
    """Factor each crossing into a bond analysis A and a synthesis B.

    Each rule keeps one real-space coefficient (R,b,b'). B symmetrizes
    its contribution under D4 before restriction. For invariant sources
    this average is an identity because the complete crossings commute
    with simultaneous rotation of all external legs.
    """
    sym, nk, nf = s.sym, s.nk, s.n_ff
    U = s.bk.to_numpy(s.U)
    q = np.array(list(np.ndindex(nk, nk)))
    q_rot = np.array(
        [[_apply_d4_op(g, i, j, nk) for i, j in sym.ibz_coords] for g in range(8)]
    )
    r = sym.perm_np.argsort(axis=1)
    undo = np.stack([U[r[g]] * sym.sign_np[g, r[g], None] for g in range(8)])

    # Pull each form factor back from gq to q before averaging.
    def synth(row):
        a, b, x, y = row[:4]
        phase = np.exp(-2j * np.pi / nk * (q_rot @ [x, y]))
        return (
            np.einsum("gq,ga,gb->qab", phase, undo[:, :, a].conj(), undo[:, :, b]) / 8
        )

    def analyze(row):
        a, b, x, y = row[4:]
        phase = np.exp(2j * np.pi / nk * (q @ [x, y])) / s.nk2
        ug = undo[sym.q_to_g_np]
        coef = np.einsum("q,qa,qb->qab", phase, ug[:, :, a], ug[:, :, b].conj())
        out = np.zeros((sym.n_ibz, nf, nf), dtype=np.complex128)
        np.add.at(out, sym.q_to_ibz_np, coef)
        return out

    maps = {}
    for key in ("pb", "pp2ph", "ph2pp", "pb2pp"):
        rules = getattr(s.tu_maps, key + "_rules")
        A = np.stack([analyze(row).ravel() for row in rules])
        B = np.stack([synth(row).ravel() for row in rules], axis=1)
        maps[key] = B, A

    # Orthonormal basis under the full momentum norm. The cutoff removes
    # roundoff in exact symmetry dependencies, not small dynamical modes.
    w = np.repeat(np.sqrt(sym.mult_q_np), nf**2)[:, None]
    columns = w * np.concatenate([B for B, _ in maps.values()], axis=1)
    Q, d, _ = np.linalg.svd(columns, full_matrices=False)
    Q = Q[:, d > 1e-12 * d[0]]
    if np.linalg.norm(columns - Q @ (Q.conj().T @ columns)) > 1e-11 * np.linalg.norm(
        columns
    ):
        raise ArithmeticError("Incomplete TU image basis")
    return Q / w, {key: (Q.conj().T @ (w * B)) @ A for key, (B, A) in maps.items()}


def _permute(x, axes, bk):
    return x.permute(*axes) if bk.is_torch else x.transpose(axes)


class CompactTU:
    """Use crossed I as unknown. Recover Phi via the implicit BSE."""

    def __init__(self, s):
        if not s.use_symmetry or s.ladder_only:
            raise ValueError("CompactTU requires the D4 normal-state parquet solver")
        self.s, self.bk = s, s.bk
        self.ramp_power = 0
        self.arc = False
        self.weight = 1.0
        Q, maps = _spatial_maps(s)
        self.Q = s.bk.asarray(Q)
        self.rank = Q.shape[1]
        box, fm = s.box, s.f_maps
        self.shape = (4, self.rank, box.n_w_pos, box.n_v, box.n_v)
        ww = np.full(box.n_w_pos, np.sqrt(2.0))
        ww[0] = 1.0
        self.scale = s.bk.asarray(ww[None, :, None, None], complex_type=False)
        self.maps = {}
        for name, key in (
            ("pb", "pb"),
            ("pp2ph", "pp2ph"),
            ("ph2pp", "ph2pp_dir"),
            ("pb2pp", "ph2pp_cr"),
        ):
            wd, i, j = getattr(fm, key + "_dst")
            ws, a, b = getattr(fm, key + "_src")
            groups = []
            for neg in (False, True):
                take = (wd >= box.niw) & ((ws < box.niw) == neg)
                if not np.any(take):
                    continue

                def index(w, x, y):
                    idx = ((abs(w - box.niw) * box.n_v + x) * box.n_v + y)[take]
                    if s.bk.is_torch:
                        return s.bk.xp.as_tensor(idx, device=s.bk.device)
                    return idx

                src = index(
                    ws, box.n_v - 1 - a if neg else a, box.n_v - 1 - b if neg else b
                )
                groups.append((neg, index(wd, i, j), src))
            self.maps[name] = s.bk.asarray(maps[name]), groups

    def expand(self, y):
        """Decode a single channel to [ibz, w>=0, M, M]."""
        s = self.s
        x = self.Q @ (y / self.scale).reshape(self.rank, -1)
        x = x.reshape(s.n_q_state, s.n_ff, s.n_ff, *self.shape[2:])
        I = _permute(x, (0, 3, 4, 1, 5, 2), self.bk).reshape(s.state_shape[1:])
        if self.weight != 1.0:
            # Deform crossed nonlocal components during continuation.
            # Keep all channel bubbles and the complete crossing image.
            local = I[..., :: s.n_ff, :: s.n_ff]
            out = self.weight * I
            out[..., :: s.n_ff, :: s.n_ff] = local
            return out
        return I

    def project(self, phi):
        """Cross one channel at a time without expanding any full-zone vertex."""
        s, bk = self.s, self.bk
        out = bk.zeros(self.shape)
        flat = out.reshape(4, self.rank, -1)
        rules = (
            (("pb", 0, -0.5, -0.5), ("ph2pp", 2, 0.5, 0.5), ("pb2pp", 2, 0.5, -0.5)),
            (("pb", 0, -1.5, 0.5), ("ph2pp", 2, -1.5, 0.5), ("pb2pp", 2, -1.5, -0.5)),
            (("pp2ph", 0, 0.5, -0.5),),
            (("pp2ph", 0, 1.5, 0.5),),
        )
        for channel, block in enumerate(phi):
            x = block.reshape(
                s.n_q_state, s.n_w_state, s.box.n_v, s.n_ff, s.box.n_v, s.n_ff
            )
            x = _permute(x, (0, 3, 5, 1, 2, 4), bk).reshape(s.n_q_state * s.n_ff**2, -1)
            for key, k, c0, c1 in rules[channel]:
                transform, groups = self.maps[key]
                for neg, dst, src in groups:
                    z = (bk.conj(transform) if neg else transform) @ x
                    values = z[:, src]
                    if neg:
                        values = bk.conj(values)
                    # Each crossing's frequency map is injective.
                    flat[k][:, dst] += c0 * values
                    flat[k + 1][:, dst] += c1 * values
        return out * self.scale

    def blocks(self, lam):
        s = self.s
        for key in "DMST":
            kind = "ph" if key in "DM" else "pp"
            f = getattr(s, "f_" + key + "_s")
            pi = getattr(s, "pi_" + kind + "_s")
            dp = lam * getattr(s, "dPi_" + kind + "_s")
            if key == "T":
                pi, dp = -pi, -dp
            yield f, pi, pi[None] + dp, dp

    def evaluate(self, y, lam, linearize=False):
        s = self.s
        factors = []
        phi = []
        for c, (f, pi, P, dp) in enumerate(self.blocks(lam)):
            I = self.expand(y[c])
            p = s._implicit_fd_bse_tu(f, pi, P, dp, I)
            phi.append(p)
            if linearize:
                F = f[None] + I + p
                L = s.eye_M + s._mul_right_bubble(F, P)
                tr = lambda a: (
                    a.transpose(-1, -2) if self.bk.is_torch else a.swapaxes(-1, -2)
                )
                R = s.eye_M + tr(s._mul_right_bubble(tr(F), tr(P)))
                factors.append((L, R))
        return self.project(phi) - y, phi, factors

    def tangent(self, dy, factors):
        # dF=(1+F Pi) dI (1+Pi F) follows by differentiating Eq. (5).
        def derivative(c, L, R):
            dI = self.expand(dy[c])
            return L @ dI @ R - dI

        return self.project(derivative(c, *pair) for c, pair in enumerate(factors)) - dy

    def initial(self, x0):
        return self.bk.zeros(self.shape) if x0 is None else self.project(x0)

    def vertex_state(self, y, lam):
        return y

    def joint_converged(self, residual):
        return True

    def solve(
        self,
        lambdas=(0.25, 0.5, 0.75, 0.9, 1.0),
        x0=None,
        gmres=100,
        rel_tol=1e-8,
        max_iter=15,
        log=print,
        watchdog=False,
    ):
        """Continue in ΔΠ. Certify the reconstructed full Phi residual at λ=1."""
        if (
            not lambdas
            or lambdas[-1] != 1.0
            or not np.all(np.diff((0.0, *lambdas)) > 0)
        ):
            raise ValueError("Continuation must increase from above zero to one")
        bk, s = self.bk, self.s
        y = self.initial(x0)
        n_eval = count = 0
        history = []
        self.steps = []
        if log:
            log(
                f"[compact] N_ff={s.n_ff} rank={self.rank} vector={16 * np.prod(self.shape)} bytes"
            )
        previous = None
        for lam in lambdas:
            self.weight = lam**self.ramp_power if s.n_ff > 1 else 1.0
            # Extrapolate from the last two accepted solutions. Near a BSE
            # pole a zero-order hold can land on the wrong side of the pole.
            if self.arc and lam == 1.0:
                from gpu_fd_parquet.arc import follow

                if self.ramp_power or previous is None:
                    raise ValueError(
                        "Arclength requires a previous point and undeformed crossings"
                    )
                old_y, old_lam, last_lam = previous
                y, used = follow(
                    self, y, last_lam, old_y, old_lam, gmres, log, watchdog=watchdog
                )
                n_eval += used
            elif previous is not None:
                old_y, old_lam, last_lam = previous
                predicted = y + (y - old_y) * ((lam - last_lam) / (last_lam - old_lam))
                previous = y, last_lam, lam
                y = predicted
            else:
                previous = y, 0.0, lam
            start = time.perf_counter()
            deadline = start + 235.0 if watchdog else None
            n0 = n_eval
            tol = rel_tol if lam == 1.0 else max(rel_tol, 2e-4)
            for it in range(max_iter + 1):
                if deadline is not None and time.perf_counter() > deadline:
                    raise TimeoutError(f"Step deadline exceeded at lambda={lam:g}")
                r, phi, factors = self.evaluate(y, lam, True)
                n_eval += 1
                norm = bk.norm(r)
                rel = norm / max(bk.norm(y), 1.0)
                history.append(norm)
                if log:
                    log(
                        f"  [N_ff={s.n_ff} lam={lam:g}] Newton={it} rel_I={rel:.3e} "
                        f"evals={n_eval - n0} elapsed={time.perf_counter() - start:.1f}s"
                    )
                if (
                    np.isfinite(rel)
                    and rel <= tol
                    and (lam != 1.0 or self.joint_converged(r))
                ):
                    break
                if it == max_iter or not np.isfinite(rel):
                    raise RuntimeError(f"Failed at lambda={lam}, rel_I={rel}")
                phi = None
                count += 1
                step, mv = _gmres_matrix_free(
                    lambda dy: self.tangent(dy, factors),
                    -r,
                    bk,
                    tol=min(0.05, max(1e-5, 0.1 * rel)),
                    max_iter=gmres,
                    restarts=2,
                    real_linear=True,
                )
                n_eval += mv
                if mv >= 2 * gmres or it >= 3 or rel < 0.01:
                    # Test the true residual before dropping the analytic factors.
                    jstep = self.tangent(step, factors)
                    n_eval += 1
                    attained = bk.norm(jstep + r) / max(norm, 1e-300)
                    slope = bk.vdot(r, jstep).real / max(norm**2, 1e-300)
                    if log:
                        log(
                            f"    GMRES products={mv} relative_residual={attained:.3e} "
                            f"slope/norm²={slope:.3g} step_norm={bk.norm(step):.3g}"
                        )
                    del jstep
                factors = None
                if (
                    watchdog
                    and n_eval - n0 >= 20
                    and (time.perf_counter() - start) / (n_eval - n0) > 1.0
                ):
                    raise TimeoutError("Over 1 s/eval")
                for back in range(13):
                    if deadline is not None and time.perf_counter() > deadline:
                        raise TimeoutError(f"Step deadline exceeded at lambda={lam:g}")
                    trial = y + step * (0.5**back)
                    test = self.evaluate(trial, lam)[0]
                    n_eval += 1
                    if bk.norm(test) < norm * (1.0 - 1e-4 * 0.5**back):
                        y = trial
                        break
                else:
                    raise RuntimeError(
                        f"No decreasing Newton step at lambda={lam}, rel_I={rel}"
                    )
            state = self.vertex_state(y, lam)
            if log:
                # Static magnetic response at the AF wave vector on this branch.
                p = s.pi_ph_s[0] + lam * s.dPi_ph_s[-1, 0]
                fm = s.f_M_s[0] + self.expand(state[1])[-1, 0] + phi[1][-1, 0]
                v = p[:, :, 0].reshape(-1)
                chi = -(p[:, 0, 0].sum() + v @ fm @ v)
                point = "nearest pi,pi" if s.nk % 2 else "pi,pi"
                peak = (
                    f" peak={bk.xp.cuda.max_memory_allocated() / 2**30:.1f}GiB"
                    if bk.is_cuda
                    else ""
                )
                log(
                    f"  [accepted lam={lam:g}] chi_M({point})={float(chi.real):.5f} "
                    f"wall={time.perf_counter() - start:.0f}s{peak}"
                )
            self.steps.append(
                dict(
                    lam=lam,
                    rel_I=rel,
                    iters=it,
                    evals=n_eval - n0,
                    wall_s=time.perf_counter() - start,
                )
            )
            factors = None
        x = bk.stack(phi)
        del phi
        # The Krylov residual is in I. Independently check G(Phi)-Phi
        # using the original FFT crossing and a fresh implicit BSE.
        err = _w_norm(s.fixed_point_map(x) - x, bk, s.inner_weights)
        rel_phi = err / max(1.0, _w_norm(x, bk, s.inner_weights))
        if log:
            log(f"[check] rel_Phi={rel_phi:.3e}")
        if not np.isfinite(rel_phi) or rel_phi >= min(
            1.0e-4, max(1e-10, 100 * rel_tol)
        ):
            raise ArithmeticError(f"Full-state residual failed: {rel_phi}")
        res = SolverResult(x, True, count, n_eval + 1, err, history, "compact-newton")
        verts = {}
        for i, c in enumerate("DMST"):
            I = self.expand(state[i])
            F = x[i] + I + getattr(s, "f_" + c + "_s")[None]
            verts["F_" + c] = bk.to_numpy(s.sym.expand_channel(F))
            verts["I_" + c] = bk.to_numpy(s.sym.expand_channel(I))
        return res, verts
