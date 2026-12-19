"""Outer self-consistent Dyson loop (sc-fd-pDGA) with exact chemical potential adjustment.

Updates G(k, i nu) = [i nu + mu - e_k - Sigma(k, i nu)]^{-1} at fixed filling n_target
using bisection on mu (pure NumPy, zero SciPy dependency), and re-solves FDParquet2DTU
with warm-started JFNK.
"""

from __future__ import annotations

import numpy as np

from gpu_fd_parquet.backend import Backend, get_backend
from gpu_fd_parquet.fd_parquet import FDParquet2DTU, FreqBox


def compute_filling_from_sigma(
    ek: np.ndarray,
    sigma_k_box: np.ndarray,
    sigma_tail_re: float,
    mu: float,
    beta: float,
    box: FreqBox,
    niv_tail: int = 256,
) -> float:
    """Sum the constant-Hartree tail analytically and insert the finite core."""
    z = 1j * box.vn[None, None, :] + mu - ek[..., None]
    static = 0.5 - 0.5 * np.tanh(0.5 * beta * (ek + sigma_tail_re - mu))
    correction = 1.0 / (z - sigma_k_box) - 1.0 / (z - sigma_tail_re)
    return 2.0 * float(np.mean(static + correction.sum(axis=-1).real / beta))


def adjust_mu_bisection(
    ek: np.ndarray,
    sigma_k_box: np.ndarray,
    sigma_tail_re: float,
    target_n: float,
    beta: float,
    box: FreqBox,
    mu_init: float,
    tol: float = 1e-10,
) -> tuple[float, float]:
    """Find mu such that filling(mu) == target_n via robust bisection."""
    lo = mu_init - 6.0
    hi = mu_init + 6.0
    f_lo = (
        compute_filling_from_sigma(ek, sigma_k_box, sigma_tail_re, lo, beta, box)
        - target_n
    )
    f_hi = (
        compute_filling_from_sigma(ek, sigma_k_box, sigma_tail_re, hi, beta, box)
        - target_n
    )
    while f_lo > 0.0:
        lo -= 6.0
        f_lo = (
            compute_filling_from_sigma(ek, sigma_k_box, sigma_tail_re, lo, beta, box)
            - target_n
        )
    while f_hi < 0.0:
        hi += 6.0
        f_hi = (
            compute_filling_from_sigma(ek, sigma_k_box, sigma_tail_re, hi, beta, box)
            - target_n
        )

    mid = mu_init
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        f_mid = (
            compute_filling_from_sigma(ek, sigma_k_box, sigma_tail_re, mid, beta, box)
            - target_n
        )
        if abs(f_mid) < tol:
            break
        if f_mid < 0.0:
            lo = mid
        else:
            hi = mid
    n_final = compute_filling_from_sigma(ek, sigma_k_box, sigma_tail_re, mid, beta, box)
    return float(mid), float(n_final)


def run_sc_fd_pdga(
    ek: np.ndarray,
    u: float,
    target_n: float,
    mu_init: float,
    sigma_loc_fn,
    box: FreqBox,
    ref: dict[str, np.ndarray],
    n_ff: int = 5,
    n_outer: int = 3,
    outer_mixing: float = 0.5,
    inner_tol: float = 1e-9,
    backend: Backend | None = None,
) -> dict:
    """Run outer self-consistent Dyson loop for 2D multi-form-factor TU fd-pDGA."""
    bk = backend or get_backend("auto")
    nk = ek.shape[0]
    w_idx, v_idx = box.w_idx, box.v_idx
    v_min = int(min(v_idx.min() - w_idx.max(), w_idx.min() - v_idx.max() - 1))
    v_max = int(max(v_idx.max() - w_idx.min(), w_idx.max() - v_idx.min() - 1))
    all_v = np.arange(v_min, v_max + 1, dtype=np.int64)
    all_vn = (2.0 * all_v + 1.0) * np.pi / box.beta

    # Initialize Sigma(k, iv) = Sigma_loc(iv) across the full extended frequency grid
    sig_loc_all = np.asarray(sigma_loc_fn(all_vn), dtype=np.complex128)
    sigma_k_all = np.broadcast_to(
        sig_loc_all[:, None, None], (len(all_v), nk, nk)
    ).copy()
    mu = mu_init
    x_warm = None
    outer_hist = []

    for it in range(1, n_outer + 1):
        sol = FDParquet2DTU(
            ek=ek,
            sigma_loc_fn=sigma_loc_fn,
            mu=mu,
            box=box,
            ref=ref,
            n_ff=n_ff,
            backend=bk,
            sigma_k_all=sigma_k_all,
        )
        res, verts = sol.solve(method="jfnk", tol=inner_tol, max_iter=15, x0=x_warm)
        if not res.converged:
            raise ArithmeticError(
                f"Vertex iteration failed at outer step {it}, residual={res.residual_norm}"
            )
        x_warm = res.x

        sigma_box_new = sol.compute_sde_2d(
            u=u, n_occ=target_n, verts=verts
        )  # [nk, nk, n_v]
        # Blend inside the core box, keeping local asymptotic tail outside box
        core_sl = slice(int(v_idx.min() - v_min), int(v_idx.max() - v_min) + 1)
        old_core = sigma_k_all[core_sl].transpose(1, 2, 0)
        delta_sig = float(np.max(np.abs(sigma_box_new - old_core)))
        blended = (1.0 - outer_mixing) * old_core + outer_mixing * sigma_box_new
        sigma_k_all[core_sl] = blended.transpose(2, 0, 1)

        # Adjust mu to hold target_n fixed
        hartree = 0.5 * u * target_n
        mu, n_chk = adjust_mu_bisection(
            ek, blended, hartree, target_n, box.beta, box, mu
        )
        susc = sol.physical_susceptibilities(verts)
        pairing = sol.pairing_analysis(verts)
        outer_hist.append(
            {
                "outer_iter": it,
                "jfnk_converged": res.converged,
                "jfnk_iters": res.iterations,
                "delta_sigma_max": delta_sig,
                "mu": mu,
                "filling_n": n_chk,
                "chi_M_pi_pi": float(susc["chi_M"][nk // 2, nk // 2, box.niw].real),
                "lambda_d": pairing["lambda_d_x2_y2"],
            }
        )

    return {
        "mu": mu,
        "sigma_box": sigma_k_all[core_sl].transpose(1, 2, 0),
        "susc": susc,
        "pairing": pairing,
        "outer_history": outer_hist,
    }
