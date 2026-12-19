"""Nonlinear fixed-point solvers for parquet / fd-pDGA equations.

Implements (zero SciPy dependency; runs identically on PyTorch CUDA and NumPy CPU):
1. Damped Picard iteration
2. Anderson acceleration (DIIS / Pulay mixing)
3. Jacobian-Free Newton-Krylov (JFNK) with restarted matrix-free FGMRES(m),
   optional right preconditioning, optional GCRO-DR Krylov subspace recycling,
   exact orbit-weighted & real-linear inner products (required when bosonic w>=0
   conjugation symmetry makes the map R-linear rather than C-linear),
   and Armijo backtracking line search (cf. Essl et al. arXiv:2606.04936).
"""

from __future__ import annotations

from collections.abc import Callable
import time
from dataclasses import dataclass

import numpy as np

from gpu_fd_parquet.backend import Backend


@dataclass
class SolverResult:
    x: object
    converged: bool
    iterations: int
    n_evals: int
    residual_norm: float
    history: list[float]
    method: str


def _w_vdot(
    a: object,
    b: object,
    bk: Backend,
    weights: object | None = None,
    real_linear: bool = False,
) -> complex | float:
    val = bk.vdot(a, b) if weights is None else bk.vdot(a, weights * b)
    return float(val.real) if real_linear else val


def _w_norm(a: object, bk: Backend, weights: object | None = None) -> float:
    if weights is None:
        return bk.norm(a)
    val = bk.vdot(a, weights * a).real
    return float(np.sqrt(max(val, 0.0)))


def solve_picard(
    G_fn: Callable[[object], object],
    x0: object,
    bk: Backend,
    tol: float = 1e-10,
    max_iter: int = 200,
    mixing: float = 0.5,
    weights: object | None = None,
) -> SolverResult:
    """Damped Picard fixed-point iteration for x = G(x)."""
    x = bk.clone(x0)
    history: list[float] = []
    n_evals = 0
    res_norm = float("inf")
    for it in range(1, max_iter + 1):
        gx = G_fn(x)
        n_evals += 1
        r = gx - x
        res_norm = _w_norm(r, bk, weights)
        history.append(res_norm)
        if res_norm <= tol:
            return SolverResult(
                x=x,
                converged=True,
                iterations=it,
                n_evals=n_evals,
                residual_norm=res_norm,
                history=history,
                method="picard",
            )
        x = x + mixing * r
    return SolverResult(
        x=x,
        converged=False,
        iterations=max_iter,
        n_evals=n_evals,
        residual_norm=res_norm,
        history=history,
        method="picard",
    )


def solve_anderson(
    G_fn: Callable[[object], object],
    x0: object,
    bk: Backend,
    tol: float = 1e-10,
    max_iter: int = 200,
    m: int = 8,
    beta_mix: float = 0.5,
    reg: float = 1e-12,
    weights: object | None = None,
    real_linear: bool = False,
) -> SolverResult:
    """Type-II Anderson acceleration (DIIS) for x = G(x), pure backend FP64."""
    x = bk.clone(x0)
    hist_x: list[object] = []
    hist_r: list[object] = []
    history: list[float] = []
    n_evals = 0
    res_norm = float("inf")
    scalar_dtype = np.float64 if real_linear else np.complex128

    for it in range(1, max_iter + 1):
        gx = G_fn(x)
        n_evals += 1
        r = gx - x
        res_norm = _w_norm(r, bk, weights)
        history.append(res_norm)
        if res_norm <= tol:
            return SolverResult(
                x=x,
                converged=True,
                iterations=it,
                n_evals=n_evals,
                residual_norm=res_norm,
                history=history,
                method="anderson",
            )

        hist_x.append(x)
        hist_r.append(r)
        if len(hist_x) > m + 1:
            hist_x.pop(0)
            hist_r.pop(0)

        k = len(hist_r) - 1
        if k == 0:
            x = x + beta_mix * r
            continue

        dr = [hist_r[j + 1] - hist_r[j] for j in range(k)]
        dx = [hist_x[j + 1] - hist_x[j] for j in range(k)]

        gram = np.zeros((k, k), dtype=scalar_dtype)
        rhs = np.zeros(k, dtype=scalar_dtype)
        for i in range(k):
            rhs[i] = _w_vdot(dr[i], r, bk, weights, real_linear=real_linear)
            for j in range(i, k):
                val = _w_vdot(dr[i], dr[j], bk, weights, real_linear=real_linear)
                gram[i, j] = val
                gram[j, i] = val if real_linear else np.conj(val)
        diag_scale = max(float(np.max(np.abs(np.diag(gram)))), 1e-30)
        gram += (reg * diag_scale) * np.eye(k, dtype=scalar_dtype)
        try:
            gamma = np.linalg.solve(gram, rhs)
        except np.linalg.LinAlgError:
            x = x + beta_mix * r
            continue

        x_bar = x
        r_bar = r
        for j in range(k):
            g_j = float(gamma[j]) if real_linear else complex(gamma[j])
            x_bar = x_bar - g_j * dx[j]
            r_bar = r_bar - g_j * dr[j]
        x = x_bar + beta_mix * r_bar

    return SolverResult(
        x=x,
        converged=False,
        iterations=max_iter,
        n_evals=n_evals,
        residual_norm=res_norm,
        history=history,
        method="anderson",
    )


def _orthonormalize_recycle_basis(
    U_list: list[object],
    matvec: Callable[[object], object],
    bk: Backend,
    weights: object | None = None,
    real_linear: bool = False,
) -> tuple[list[object], list[object], int]:
    """Re-evaluate W_i = A U_i and apply weighted modified Gram-Schmidt so C^H C = I and A U = C."""
    k = len(U_list)
    if k == 0:
        return [], [], 0
    W_list = [matvec(u) for u in U_list]
    n_mv = k

    C_new: list[object] = []
    U_new: list[object] = []
    for j in range(k):
        w = bk.clone(W_list[j])
        u = bk.clone(U_list[j])
        for _ in range(2):
            for i in range(len(C_new)):
                rij = _w_vdot(C_new[i], w, bk, weights, real_linear=real_linear)
                w = w - rij * C_new[i]
                u = u - rij * U_new[i]
        rjj = _w_norm(w, bk, weights)
        if rjj > 1e-12:
            inv_r = 1.0 / rjj
            C_new.append(w * inv_r)
            U_new.append(u * inv_r)
    return U_new, C_new, n_mv


def _extract_harmonic_ritz(
    U_rec: list[object],
    C_rec: list[object],
    Z_arn: list[object],
    V_arn: list[object],
    B_mat: np.ndarray,
    H_mat: np.ndarray,
    k_target: int,
    bk: Backend,
    weights: object | None = None,
    real_linear: bool = False,
) -> tuple[list[object], list[object]]:
    """Extract k_target smallest near-nullspace directions from a GCRO-DR / FGMRES cycle."""
    k_old = len(U_rec)
    m = len(Z_arn)
    total_cols = k_old + m
    if k_target <= 0 or total_cols == 0:
        return [], []
    k_keep = min(k_target, total_cols)
    scalar_dtype = np.float64 if real_linear else np.complex128

    G_full = np.zeros((k_old + m + 1, total_cols), dtype=scalar_dtype)
    if k_old > 0:
        G_full[:k_old, :k_old] = np.eye(k_old, dtype=scalar_dtype)
        G_full[:k_old, k_old:] = B_mat[:k_old, :m]
    G_full[k_old:, k_old:] = H_mat[: m + 1, :m]

    try:
        _, svals, vh = np.linalg.svd(G_full, full_matrices=False)
    except np.linalg.LinAlgError:
        return [], []
    order = np.argsort(svals)
    P = vh[order[:k_keep], :].conj().T if not real_linear else vh[order[:k_keep], :].T

    GP = G_full @ P
    Q, R = np.linalg.qr(GP, mode="reduced")
    diag_r = np.abs(np.diag(R))
    valid = diag_r > 1e-12 * max(float(np.max(diag_r)), 1e-30)
    n_valid = int(np.sum(valid))
    if n_valid == 0:
        return [], []
    if not bool(np.all(valid)):
        P = P[:, valid]
        Q, R = np.linalg.qr(G_full @ P, mode="reduced")
        n_valid = P.shape[1]
    try:
        PR_inv = np.linalg.solve(R.T, P.T).T
    except np.linalg.LinAlgError:
        return [], []

    U_all = list(U_rec) + list(Z_arn)
    C_all = list(C_rec) + list(V_arn)

    U_new: list[object] = []
    C_new: list[object] = []
    for col in range(n_valid):
        u_vec = bk.zeros(tuple(U_all[0].shape), complex_type=True)
        for row in range(total_cols):
            coeff = (
                float(PR_inv[row, col]) if real_linear else complex(PR_inv[row, col])
            )
            if abs(coeff) > 0.0:
                u_vec = u_vec + coeff * U_all[row]
        c_vec = bk.zeros(tuple(C_all[0].shape), complex_type=True)
        for row in range(len(C_all)):
            coeff = float(Q[row, col]) if real_linear else complex(Q[row, col])
            if abs(coeff) > 0.0:
                c_vec = c_vec + coeff * C_all[row]
        cn = _w_norm(c_vec, bk, weights)
        if cn > 1e-12:
            inv_cn = 1.0 / cn
            C_new.append(c_vec * inv_cn)
            U_new.append(u_vec * inv_cn)

    return U_new, C_new


def _gmres_matrix_free(
    matvec: Callable[[object], object],
    b: object,
    bk: Backend,
    tol: float = 1e-3,
    max_iter: int = 35,
    restarts: int = 2,
    offload_vram_fraction: float = 0.72,
    weights: object | None = None,
    precond: Callable[[object], object] | None = None,
    recycle_k: int = 0,
    recycle_state: dict | None = None,
    real_linear: bool = False,
) -> tuple[object, int]:
    """Restarted matrix-free (F)GMRES(m) with optional right preconditioning, GCRO-DR recycling,
    orbit-weighted inner products, and real-linear mode (for R-linear conjugation maps).
    """
    b_norm = _w_norm(b, bk, weights)
    if b_norm == 0.0:
        return bk.zeros(tuple(b.shape), complex_type=True), 0

    scalar_dtype = np.float64 if real_linear else np.complex128
    use_fgmres_or_recycle = (precond is not None) or (recycle_k > 0)

    if b.dtype != bk.complex_dtype:
        raise TypeError(f"GMRES requires complex128, received {b.dtype}")
    if bk.is_cuda:
        import torch

        vec_bytes = int(b.numel() * b.element_size())
        free_bytes, _ = torch.cuda.mem_get_info()
        cached_free = max(
            0, torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
        )
        budget_bytes = int(offload_vram_fraction * (free_bytes + cached_free))
        n_vecs = max_iter + 2
        if use_fgmres_or_recycle:
            n_vecs += 2 * recycle_k + 2 + (max_iter if precond is not None else 0)
        needed_fp64 = n_vecs * vec_bytes
        fits = needed_fp64 <= budget_bytes
        print(
            f"[GMRES] complex128 GPU resident={fits} vec_bytes={vec_bytes} "
            f"needed_fp64={needed_fp64} budget_bytes={budget_bytes}",
            flush=True,
        )
        if not fits:
            raise MemoryError(
                "Insufficient GPU budget for resident FP64 GMRES. "
                "CPU offload and reduced precision are disabled."
            )
        if not use_fgmres_or_recycle and real_linear and weights is None:
            return _cuda_real_gmres(matvec, b, tol, max_iter, restarts)
    work_bk, b_work, w_work = bk, b, weights
    _mv_work, _pc_work = matvec, precond

    s = work_bk.zeros(tuple(b_work.shape), complex_type=True)
    r = work_bk.clone(b_work)
    n_mv = 0

    U_rec: list[object] = []
    C_rec: list[object] = []
    if recycle_k > 0 and recycle_state is not None and recycle_state.get("U"):
        u_in = recycle_state["U"]
        if bk.is_cuda:
            u_in = [
                u.to(b.device, non_blocking=False)
                if (hasattr(u, "device") and u.device != b.device)
                else u
                for u in u_in
            ]
        U_rec, C_rec, n_init = _orthonormalize_recycle_basis(
            u_in, _mv_work, work_bk, w_work, real_linear=real_linear
        )
        n_mv += n_init
        for i in range(len(C_rec)):
            di = _w_vdot(C_rec[i], r, work_bk, w_work, real_linear=real_linear)
            s = s + di * U_rec[i]
            r = r - di * C_rec[i]

    r_norm = _w_norm(r, work_bk, w_work)

    for _ in range(restarts):
        if r_norm <= tol * b_norm:
            break
        k_rec = len(C_rec)
        V: list[object] = [r * (1.0 / r_norm)]
        Z: list[object] = []
        B_mat = np.zeros((k_rec, max_iter), dtype=scalar_dtype)
        H = np.zeros((max_iter + 1, max_iter), dtype=scalar_dtype)

        k_done = 0
        rel_res = 1.0
        for j in range(max_iter):
            z_j = _pc_work(V[j]) if _pc_work is not None else V[j]
            Z.append(z_j)
            w = _mv_work(z_j)
            n_mv += 1

            for _ in range(2):
                for i in range(k_rec):
                    bij = _w_vdot(C_rec[i], w, work_bk, w_work, real_linear=real_linear)
                    B_mat[i, j] += bij
                    if work_bk.is_torch:
                        w.add_(C_rec[i], alpha=-bij)
                    else:
                        w = w - bij * C_rec[i]

            for _ in range(2):
                for i in range(j + 1):
                    hij = _w_vdot(V[i], w, work_bk, w_work, real_linear=real_linear)
                    H[i, j] += hij
                    if work_bk.is_torch:
                        w.add_(V[i], alpha=-hij)
                    else:
                        w = w - hij * V[i]

            h_next = _w_norm(w, work_bk, w_work)
            H[j + 1, j] = h_next
            k_done = j + 1

            e1 = np.zeros(k_done + 1, dtype=scalar_dtype)
            e1[0] = r_norm
            y_v, *_ = np.linalg.lstsq(H[: k_done + 1, :k_done], e1, rcond=None)
            rel_res = float(
                np.linalg.norm(H[: k_done + 1, :k_done] @ y_v - e1) / b_norm
            )
            if rel_res <= tol or h_next <= 1e-14 * b_norm:
                V.append(
                    w * (1.0 / h_next)
                    if h_next > 1e-14 * b_norm
                    else work_bk.zeros(tuple(b_work.shape), complex_type=True)
                )
                break
            V.append(w * (1.0 / h_next))

        e1 = np.zeros(k_done + 1, dtype=scalar_dtype)
        e1[0] = r_norm
        y_v, *_ = np.linalg.lstsq(H[: k_done + 1, :k_done], e1, rcond=None)
        if k_rec > 0:
            y_u = -(B_mat[:k_rec, :k_done] @ y_v)
            for i in range(k_rec):
                coeff = float(y_u[i]) if real_linear else complex(y_u[i])
                s = s + coeff * U_rec[i]
        for j in range(k_done):
            coeff = float(y_v[j]) if real_linear else complex(y_v[j])
            s = s + coeff * Z[j]

        if recycle_k > 0 and k_done > 0:
            U_rec, C_rec = _extract_harmonic_ritz(
                U_rec,
                C_rec,
                Z[:k_done],
                V[: k_done + 1],
                B_mat[:, :k_done],
                H[: k_done + 1, :k_done],
                recycle_k,
                work_bk,
                w_work,
                real_linear=real_linear,
            )

        if rel_res <= tol:
            break
        r = b_work - _mv_work(s)
        n_mv += 1
        for i in range(len(C_rec)):
            di = _w_vdot(C_rec[i], r, work_bk, w_work, real_linear=real_linear)
            s = s + di * U_rec[i]
            r = r - di * C_rec[i]
        r_norm = _w_norm(r, work_bk, w_work)

    if recycle_k > 0 and recycle_state is not None and U_rec:
        recycle_state["U"] = U_rec

    return s, n_mv


def solve_jfnk(
    G_fn: Callable[[object], object],
    x0: object,
    bk: Backend,
    tol: float = 1e-10,
    max_iter: int = 30,
    gmres_max_iter: int = 35,
    gmres_restarts: int = 2,
    forcing_eta: float = 0.05,
    fd_eps: float = 1e-7,
    max_backtrack: int = 8,
    rel_tol: float = 0.0,
    weights: object | None = None,
    precond_factory: Callable[[object], Callable[[object], object]] | None = None,
    recycle_k: int = 0,
    recycle_state: dict | None = None,
    real_linear: bool = False,
    log_fn=None,
) -> SolverResult:
    """Jacobian-Free Newton-Krylov solver for R(x) = G(x) - x = 0."""
    x = bk.clone(x0)
    r = G_fn(x) - x
    n_evals = 1
    res_norm = _w_norm(r, bk, weights)
    history: list[float] = [res_norm]

    if recycle_k > 0 and recycle_state is None:
        recycle_state = {}

    x_norm = _w_norm(x, bk, weights)
    if res_norm <= max(tol, rel_tol * max(x_norm, 1.0)):
        return SolverResult(
            x=x,
            converged=True,
            iterations=0,
            n_evals=n_evals,
            residual_norm=res_norm,
            history=history,
            method="jfnk",
        )

    for it in range(1, max_iter + 1):
        x_norm = _w_norm(x, bk, weights)

        def jv(v: object) -> object:
            nonlocal n_evals
            v_norm = _w_norm(v, bk, weights)
            if v_norm == 0.0:
                return bk.zeros(tuple(v.shape), complex_type=True)
            h = fd_eps * (1.0 + x_norm) / v_norm
            r_pert = G_fn(x + h * v) - (x + h * v)
            n_evals += 1
            return (r_pert - r) * (1.0 / h)

        precond_fn = precond_factory(x) if precond_factory is not None else None
        eta = min(forcing_eta, max(1e-6, 0.1 * res_norm / max(x_norm, 1.0)))
        step, _ = _gmres_matrix_free(
            jv,
            -r,
            bk,
            tol=eta,
            max_iter=gmres_max_iter,
            restarts=gmres_restarts,
            weights=weights,
            precond=precond_fn,
            recycle_k=recycle_k,
            recycle_state=recycle_state,
            real_linear=real_linear,
        )

        alpha = 1.0
        accepted = False
        best_x, best_r, best_norm = x, r, res_norm
        for _ in range(max_backtrack):
            x_try = x + alpha * step
            r_try = G_fn(x_try) - x_try
            n_evals += 1
            norm_try = _w_norm(r_try, bk, weights)
            if norm_try < best_norm:
                best_x, best_r, best_norm = x_try, r_try, norm_try
            if norm_try <= (1.0 - 1e-4 * alpha) * res_norm:
                x, r, res_norm = x_try, r_try, norm_try
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            x, r, res_norm = best_x, best_r, best_norm

        history.append(res_norm)
        if log_fn is not None:
            log_fn(
                f"    Newton {it} evals={n_evals} residual={res_norm:.4e} alpha={alpha:g}"
            )
        if not accepted and res_norm >= history[-2]:
            break
        x_norm = _w_norm(x, bk, weights)
        if res_norm <= max(tol, rel_tol * max(x_norm, 1.0)):
            return SolverResult(
                x=x,
                converged=True,
                iterations=it,
                n_evals=n_evals,
                residual_norm=res_norm,
                history=history,
                method="jfnk",
            )

    return SolverResult(
        x=x,
        converged=False,
        iterations=len(history) - 1,
        n_evals=n_evals,
        residual_norm=res_norm,
        history=history,
        method="jfnk",
    )


def _cuda_real_gmres(matvec, b, tol, max_iter, restarts):
    """Unweighted, real-linear GMRES. Two batched Gram-Schmidt passes.

    A row of V contains both FP64 components. Thus V @ v computes
    Re(V^H v) with one GPU dispatch regardless of the Krylov dimension.
    """
    import torch

    n_mv = 0
    start = time.perf_counter()
    norm_b = torch.linalg.vector_norm(b).item()
    V = torch.empty((max_iter + 1, 2 * b.numel()), dtype=torch.float64, device=b.device)
    x = torch.zeros_like(b)
    r = b
    for cycle in range(restarts):
        if cycle:
            r = b - matvec(x)
            n_mv += 1
        beta = torch.linalg.vector_norm(r).item()
        if beta <= tol * norm_b:
            break
        V[0].copy_(torch.view_as_real(r).reshape(-1) / beta)
        H = np.zeros((max_iter + 1, max_iter))
        rhs = np.zeros(max_iter + 1)
        rhs[0] = beta
        for j in range(max_iter):
            v = torch.view_as_complex(V[j].reshape(*b.shape, 2))
            w = torch.view_as_real(matvec(v)).reshape(-1).clone()
            n_mv += 1
            rows = V[: j + 1]
            h = rows @ w
            w.addmv_(rows.T, h, alpha=-1.0)
            correction = rows @ w
            w.addmv_(rows.T, correction, alpha=-1.0)
            norm = torch.linalg.vector_norm(w)
            H[: j + 2, j] = torch.cat([h + correction, norm[None]]).cpu().numpy()
            block = H[: j + 2, : j + 1]
            y = np.linalg.lstsq(block, rhs[: j + 2], rcond=None)[0]
            attained = np.linalg.norm(block @ y - rhs[: j + 2]) / norm_b
            done = attained <= tol
            if n_mv % 20 == 0:
                print(
                    f"    [GMRES] products={n_mv} relative_residual={attained:.2e} "
                    f"target={tol:.1e} elapsed={time.perf_counter() - start:.0f}s",
                    flush=True,
                )
            if done or H[j + 1, j] <= 1e-14:
                break
            V[j + 1].copy_(w / norm)
        update = rows.T @ torch.as_tensor(y, device=b.device)
        x.add_(torch.view_as_complex(update.reshape(*b.shape, 2)))
        if done:
            break
    return x, n_mv
