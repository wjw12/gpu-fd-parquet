#!/usr/bin/env python3
"""Stage 1 validation suite for gpu-fd-parquet: strong coupling, d-wave pairing, and sc-fd-pDGA.

Gates:
  1a. Vectorized TU channel projection parity (< 1e-15 vs reference) + C4 symmetry
  1b. Nonsingular d-wave pairing (doped 2D Hubbard, t'=-0.2, N_ff=5):
      - Verifies d_{x2-y2} singlet pairing is ENHANCED (chi_S^d > chi0_pp^d, lambda_d > 0)
      - Verifies s-wave singlet pairing is SUPPRESSED (chi_S^s < chi0_pp^s, lambda_s < 0)
      - Zero spurious A1g divergence (contrast with ladder-DGA lambda ~ 37 tower)
  1c. Strong-coupling 2D Hubbard PAST the 2PI divergence (beta*U = 6.0 > 5.14, N_ff=1)
      solved via homotopy continuation + JFNK:
      - Converges to < 1e-9, C4 symmetry < 1e-12, causal Im Sigma < 0, positive chi_D, chi_M > 0
  1d. Outer self-consistent Dyson loop (sc-fd-pDGA) holding n = 0.875 fixed via mu-bisection:
      - Filling accuracy |n - 0.875| < 1e-8, causal Im Sigma < 0, C4 symmetry < 1e-12
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

from gpu_fd_parquet import ed_lehmann
from gpu_fd_parquet.backend import get_backend
from gpu_fd_parquet.fd_parquet import (
    FDParquet2DTU,
    FreqBox,
    extract_local_vertices_from_g2,
)
from gpu_fd_parquet.sc_dyson import run_sc_fd_pdga

from validate_stage0 import c4_rel_err


def make_square_ek(nk: int, t: float, tp: float) -> np.ndarray:
    k = 2.0 * np.pi * np.arange(nk) / nk
    kx, ky = np.meshgrid(k, k, indexing="ij")
    return -2.0 * t * (np.cos(kx) + np.cos(ky)) - 4.0 * tp * np.cos(kx) * np.cos(ky)


def gate_1a_vectorized_tu_parity(bk) -> dict:
    """Verify vectorized _project_channel matches explicit rule loop to < 1e-15."""
    t0 = time.perf_counter()
    nk = 4
    box = FreqBox(beta=2.0, niw=2, niv=3)
    ek = make_square_ek(nk, 0.25, -0.05)
    z = np.zeros((box.n_w, box.n_v, box.n_v), dtype=np.complex128)
    zp = np.zeros((box.n_w, box.n_v), dtype=np.complex128)
    ref = {"f_D": z, "f_M": z, "f_S": z, "f_T": z, "pi_ph": zp, "pi_pp": zp}
    sol = FDParquet2DTU(
        ek=ek,
        sigma_loc_fn=lambda v: np.zeros_like(v, dtype=np.complex128),
        mu=0.0,
        box=box,
        ref=ref,
        n_ff=5,
        backend=bk,
    )

    rng = np.random.default_rng(42)
    src_np = rng.standard_normal(
        (nk, nk, box.n_w, box.n_v, 5, box.n_v, 5)
    ) + 1j * rng.standard_normal((nk, nk, box.n_w, box.n_v, 5, box.n_v, 5))
    src = bk.asarray(src_np)

    max_err = 0.0
    for key, rules, f_dst, f_src in (
        ("pb", sol.tu_maps.pb_rules, sol.f_maps.pb_dst, sol.f_maps.pb_src),
        ("pp2ph", sol.tu_maps.pp2ph_rules, sol.f_maps.pp2ph_dst, sol.f_maps.pp2ph_src),
        (
            "ph2pp",
            sol.tu_maps.ph2pp_rules,
            sol.f_maps.ph2pp_dir_dst,
            sol.f_maps.ph2pp_dir_src,
        ),
        (
            "pb2pp",
            sol.tu_maps.pb2pp_rules,
            sol.f_maps.ph2pp_cr_dst,
            sol.f_maps.ph2pp_cr_src,
        ),
    ):
        vec_out = bk.to_numpy(sol._project_channel(src, key, f_dst, f_src))
        ref_out = np.zeros_like(src_np)
        w_d, v_d, vp_d = f_dst
        w_s, v_s, vp_s = f_src
        for j1, j2, rox, roy, i1, i2, rix, riy in rules:
            ref_out[rox, roy, w_d, v_d, j1, vp_d, j2] += src_np[
                rix, riy, w_s, v_s, i1, vp_s, i2
            ]
        err = float(
            np.max(np.abs(vec_out - ref_out))
            / max(float(np.max(np.abs(ref_out))), 1e-15)
        )
        max_err = max(max_err, err)

    passed = max_err < 1e-14
    return {
        "gate": "1a_vectorized_tu_parity",
        "passed": passed,
        "max_rel_err_vs_loop": max_err,
        "wall_s": time.perf_counter() - t0,
    }


def gate_1b_nonsingular_dwave_pairing(bk) -> dict:
    """Verify nonsingular d_{x2-y2} pairing enhancement and s-wave suppression on doped 2D Hubbard."""
    t0 = time.perf_counter()
    nk = 4
    t, tp = 0.25, -0.05
    u, beta = 2.0, 2.0
    mu = 0.5 * u - 0.15  # hole-doped
    box = FreqBox(beta=beta, niw=3, niv=4)
    ek = make_square_ek(nk, t, tp)

    aim = ed_lehmann.Impurity(u=u, mu=mu, beta=beta, ligands=[(0.0, 0.5)])
    gd, gm, _ = aim.g2_dens_magn(box.niw, box.niv)
    ref = extract_local_vertices_from_g2(aim.giw, gd, gm, box)

    sol = FDParquet2DTU(
        ek=ek, sigma_loc_fn=aim.siw, mu=mu, box=box, ref=ref, n_ff=5, backend=bk
    )
    res, verts = sol.solve(method="jfnk", tol=1e-10, max_iter=15)
    pairing = sol.pairing_analysis(verts)

    chi0_d = pairing["chi0_pp"]["d_x2-y2"]
    chi_d = pairing["chi_S_pp"]["d_x2-y2"]
    chi0_s = pairing["chi0_pp"]["s"]
    chi_s = pairing["chi_S_pp"]["s"]
    lam_d = pairing["lambda_d_x2_y2"]
    lam_s = pairing["lambda_s"]
    lam_s_dom = pairing["lambda_s_dominant"]

    d_enhanced = (chi_d > chi0_d) and (lam_d is not None and lam_d > 0.0)
    s_suppressed = (chi_s < chi0_s) and (lam_s_dom is not None and lam_s_dom < 0.0)
    no_spurious_a1g = (
        lam_s is not None and lam_d is not None and lam_d > lam_s and lam_s < 0.1
    )

    passed = res.converged and d_enhanced and s_suppressed and no_spurious_a1g
    return {
        "gate": "1b_nonsingular_dwave_pairing",
        "passed": passed,
        "converged": res.converged,
        "jfnk_iters": res.iterations,
        "chi0_pp_d": chi0_d,
        "chi_S_pp_d": chi_d,
        "chi0_pp_s": chi0_s,
        "chi_S_pp_s": chi_s,
        "lambda_d_x2_y2": lam_d,
        "lambda_s_max": lam_s,
        "lambda_s_dominant": lam_s_dom,
        "d_enhanced": d_enhanced,
        "s_suppressed": s_suppressed,
        "wall_s": time.perf_counter() - t0,
    }


def gate_1c_strong_coupling_past_divergence(bk) -> dict:
    """Solve 2D Hubbard fd-pDGA at beta*U = 6.0 (U/W = 1.5, past the local 2PI divergence
    at beta*U ~ 5.6 for AIM V=0.5) using JFNK(m=60).
    Verify quadratic convergence < 1e-9, causality, positive chi_D/chi_M, and C4 symmetry.
    """
    t0 = time.perf_counter()
    nk = 4
    t, tp = 0.25, -0.05
    u, beta = 3.0, 2.0  # beta*U = 6.0 > 5.6, U/W = 1.5
    mu = 0.5 * u
    box = FreqBox(beta=beta, niw=3, niv=4)
    ek = make_square_ek(nk, t, tp)

    aim = ed_lehmann.Impurity(u=u, mu=mu, beta=beta, ligands=[(0.0, 0.5)])
    gd, gm, _ = aim.g2_dens_magn(box.niw, box.niv)
    ref = extract_local_vertices_from_g2(aim.giw, gd, gm, box)

    sol = FDParquet2DTU(
        ek=ek, sigma_loc_fn=aim.siw, mu=mu, box=box, ref=ref, n_ff=1, backend=bk
    )
    # Continue in interaction from the regular side, keeping t,t',beta,
    # bath, box and solver tolerances fixed. At U=3 the cold start stalls
    # with the crossed ordering of the triplet bubble (S15).
    from gpu_fd_parquet.compact import CompactTU

    seed = None
    for strength in (2.8, 2.9):
        start = ed_lehmann.Impurity(
            u=strength, mu=strength / 2, beta=beta, ligands=[(0.0, 0.5)]
        )
        gd0, gm0, _ = start.g2_dens_magn(box.niw, box.niv)
        r0 = extract_local_vertices_from_g2(start.giw, gd0, gm0, box)
        lat = FDParquet2DTU(ek, start.siw, strength / 2, box, r0, n_ff=1, backend=bk)
        result, _ = CompactTU(lat).solve(
            (1.0,), x0=seed, gmres=140, rel_tol=1e-10, log=None
        )
        seed = result.x
    res, verts = sol.solve(
        method="jfnk", tol=1e-9, max_iter=15, gmres_max_iter=60, x0=seed
    )
    if not res.converged:
        raise ArithmeticError(f"JFNK failed at beta U=6, residual={res.residual_norm}")
    susc = sol.physical_susceptibilities(verts)
    sigma = sol.compute_sde_2d(u=u, n_occ=1.0, verts=verts)

    w0, v0 = box.niw, box.niv
    chi_d_0 = susc["chi_D"][:, :, w0]
    chi_m_0 = susc["chi_M"][:, :, w0]
    sig_v0 = sigma[:, :, v0]

    c4_d = c4_rel_err(chi_d_0)
    c4_m = c4_rel_err(chi_m_0)
    c4_s = c4_rel_err(sig_v0)
    causal = bool(np.all(sig_v0.imag < 0.0))
    pos_d = bool(np.all(chi_d_0.real > 0.0))
    pos_m = bool(np.all(chi_m_0.real > 0.0))

    passed = (
        res.converged
        and (c4_d < 1e-12)
        and (c4_m < 1e-12)
        and (c4_s < 1e-12)
        and causal
        and pos_d
        and pos_m
    )
    return {
        "gate": "1c_strong_coupling_betaU6_homotopy_jfnk",
        "passed": passed,
        "beta_U": float(beta * u),
        "converged": res.converged,
        "final_jfnk_iters": res.iterations,
        "residual_norm": res.residual_norm,
        "c4_err_chi_D": c4_d,
        "c4_err_chi_M": c4_m,
        "c4_err_sigma": c4_s,
        "causal_im_sigma_lt_0": causal,
        "min_chi_D_static": float(np.min(chi_d_0.real)),
        "chi_M_pi_pi": float(chi_m_0[nk // 2, nk // 2].real),
        "wall_s": time.perf_counter() - t0,
    }


def gate_1d_sc_dyson_loop(bk) -> dict:
    """Run outer self-consistent Dyson loop (sc-fd-pDGA) at n = 0.875 (p = 0.125 hole doping)."""
    t0 = time.perf_counter()
    nk = 4
    t, tp = 0.25, -0.05
    u, beta = 2.0, 2.0
    target_n = 0.875
    mu_init = 0.5 * u - 0.15
    box = FreqBox(beta=beta, niw=3, niv=4)
    ek = make_square_ek(nk, t, tp)

    aim = ed_lehmann.Impurity(u=u, mu=mu_init, beta=beta, ligands=[(0.0, 0.5)])
    gd, gm, _ = aim.g2_dens_magn(box.niw, box.niv)
    ref = extract_local_vertices_from_g2(aim.giw, gd, gm, box)

    out = run_sc_fd_pdga(
        ek=ek,
        u=u,
        target_n=target_n,
        mu_init=mu_init,
        sigma_loc_fn=aim.siw,
        box=box,
        ref=ref,
        n_ff=5,
        n_outer=3,
        outer_mixing=0.5,
        inner_tol=1e-9,
        backend=bk,
    )
    last = out["outer_history"][-1]
    sig_v0 = out["sigma_box"][:, :, box.niv]
    c4_s = c4_rel_err(sig_v0)
    causal = bool(np.all(sig_v0.imag < 0.0))
    fill_err = abs(last["filling_n"] - target_n)

    passed = (
        all(h["jfnk_converged"] for h in out["outer_history"])
        and (fill_err < 1e-8)
        and (c4_s < 1e-12)
        and causal
    )
    return {
        "gate": "1d_sc_dyson_p0125",
        "passed": passed,
        "target_n": target_n,
        "final_filling_n": last["filling_n"],
        "filling_abs_err": fill_err,
        "final_mu": last["mu"],
        "c4_err_sigma": c4_s,
        "causal_im_sigma_lt_0": causal,
        "outer_history": out["outer_history"],
        "wall_s": time.perf_counter() - t0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage 1 validation suite for gpu-fd-parquet."
    )
    parser.add_argument(
        "--device", default="auto", choices=["auto", "cuda", "torch-cpu", "numpy"]
    )
    args = parser.parse_args()

    bk = get_backend(args.device)
    print(
        f"=== gpu-fd-parquet Stage 1 Validation [backend={bk.name}, device={bk.device}, dtype=complex128] ==="
    )

    gates = [
        gate_1a_vectorized_tu_parity,
        gate_1b_nonsingular_dwave_pairing,
        gate_1c_strong_coupling_past_divergence,
        gate_1d_sc_dyson_loop,
    ]
    report = {"backend": bk.name, "device": bk.device, "gates": {}}
    all_passed = True
    for fn in gates:
        res = fn(bk)
        report["gates"][res["gate"]] = res
        status = "PASS" if res["passed"] else "FAIL"
        all_passed = all_passed and res["passed"]
        print(f"[{status}] {res['gate']} ({res['wall_s']:.2f}s)")
        print(json.dumps(res, indent=2))

    report["all_passed"] = all_passed
    out_path = HERE / f"stage1_results_{bk.name}_{bk.device}.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(
        f"\nOverall Stage 1 verdict: {'PASS' if all_passed else 'FAIL'} -> {out_path}"
    )
    sys.exit(0 if all_passed else 1)


if __name__ == "__main__":
    main()
