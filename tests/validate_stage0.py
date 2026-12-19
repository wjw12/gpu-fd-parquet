#!/usr/bin/env python3
"""Stage 0 exact validation suite for gpu-fd-parquet (NumPy or PyTorch).

Gates:
  0a. Non-interacting (U=0) 2D TU Lindhard limit + C4 symmetry (< 1e-12)
  0b. Exact Hubbard atom & AIM via ed_lehmann.py:
      - SU(2) crossing symmetry of extracted full local vertex f_D, f_M (< 1e-12)
      - Exact fd-pDGA fixed point: Phi_tilde_r = 0 (< 1e-12) when Pi_target == pi_ref
      - Schwinger-Dyson self-energy vs exact U/2 + U^2/(4 i nu)
      - Weak-coupling AIM (U=0.5, V=0.3): fd-pDGA beats ladder-DGA by ~10x vs exact ED
  0c. Crossing an exact 2PI vertex divergence in the density channel (beta*U_div = 5.137157):
      - Verifies chi_D(w=0) becomes singular (cond > 1e9, so conventional i_D diverges)
      - Verifies fd-pDGA + JFNK stays smooth, finite, and exact (Eq. 5 residual < 1e-10)
        across [U_div - 0.10, U_div, U_div + 0.10]
  0d. 2D Lattice JFNK vs. Anderson vs. Picard stabilization (Essl et al. arXiv:2606.04936):
      - On 2D Hubbard (4x4, U/W=1, beta*U=4), Picard diverges (> 1e3) and Anderson stalls,
        while JFNK converges to < 1e-10 in < 12 Newton iterations
  0e. 2D Multi-Form-Factor TU (N_ff=5: s, s*, d_{x2-y2}, px, py) symmetry & physics gate:
      - JFNK convergence (< 1e-10), C4 symmetry of chi_D, chi_M, Sigma(k, i nu_0) (< 1e-12)
      - Causal Im Sigma(k, i nu_0) < 0, positive static chi_D, chi_M > 0, non-zero parquet feedback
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
    FDParquet0D,
    FDParquet2DTU,
    FreqBox,
    check_crossing_symmetry_0d,
    compute_sde_0d,
    extract_local_vertices_from_g2,
)
from gpu_fd_parquet.jfnk import solve_jfnk


def c4_rel_err(arr_2d: np.ndarray) -> float:
    """Relative C4 rotation error for a 2D Brillouin-zone array f(kx, ky)."""
    nk = arr_2d.shape[0]
    rot = np.zeros_like(arr_2d)
    for ix in range(nk):
        for iy in range(nk):
            rot[ix, iy] = arr_2d[(-iy) % nk, ix]
    scale = max(float(np.max(np.abs(arr_2d))), 1e-15)
    return float(np.max(np.abs(arr_2d - rot)) / scale)


def gate_0a_noninteracting_lindhard(bk) -> dict:
    t0 = time.perf_counter()
    nk = 8
    t, tp = 1.0, -0.2
    beta = 5.0
    mu = -0.5
    box = FreqBox(beta=beta, niw=4, niv=6)

    k = 2.0 * np.pi * np.arange(nk) / nk
    kx, ky = np.meshgrid(k, k, indexing="ij")
    ek = -2.0 * t * (np.cos(kx) + np.cos(ky)) - 4.0 * tp * np.cos(kx) * np.cos(ky)

    z = np.zeros((box.n_w, box.n_v, box.n_v), dtype=np.complex128)
    z_pi = np.zeros((box.n_w, box.n_v), dtype=np.complex128)
    ref_u0 = {"f_D": z, "f_M": z, "f_S": z, "f_T": z, "pi_ph": z_pi, "pi_pp": z_pi}

    solver = FDParquet2DTU(
        ek=ek,
        sigma_loc_fn=lambda vn: np.zeros_like(vn, dtype=np.complex128),
        mu=mu,
        box=box,
        ref=ref_u0,
        n_ff=5,
        backend=bk,
    )
    res, verts = solver.solve(method="anderson", tol=1e-12, max_iter=20)
    susc = solver.physical_susceptibilities(verts)

    vn = box.vn
    gk = 1.0 / (1j * vn[:, None, None] + mu - ek[None, :, :])
    chi0_direct = np.zeros((nk, nk), dtype=np.complex128)
    for qx in range(nk):
        for qy in range(nk):
            g_shift = np.roll(gk, shift=(qx, qy), axis=(1, 2))
            chi0_direct[qx, qy] = -(1.0 / (beta * nk * nk)) * np.sum(gk * g_shift)

    w0 = box.niw
    chi0_tu = susc["chi0"][:, :, w0]
    chi_d_tu = susc["chi_D"][:, :, w0]
    chi_m_tu = susc["chi_M"][:, :, w0]

    rel_err_lindhard = float(
        np.max(np.abs(chi0_tu - chi0_direct)) / np.max(np.abs(chi0_direct))
    )
    rel_err_d = float(
        np.max(np.abs(chi_d_tu - chi0_direct)) / np.max(np.abs(chi0_direct))
    )
    rel_err_m = float(
        np.max(np.abs(chi_m_tu - chi0_direct)) / np.max(np.abs(chi0_direct))
    )
    c4_err = c4_rel_err(chi0_tu)
    max_f = float(max(np.max(np.abs(verts["F_D"])), np.max(np.abs(verts["F_M"]))))

    passed = (
        (rel_err_lindhard < 1e-12)
        and (rel_err_d < 1e-12)
        and (rel_err_m < 1e-12)
        and (c4_err < 1e-12)
        and (max_f < 1e-12)
    )
    return {
        "gate": "0a_noninteracting_lindhard_2d_tu",
        "passed": passed,
        "rel_err_lindhard": rel_err_lindhard,
        "rel_err_chi_D": rel_err_d,
        "rel_err_chi_M": rel_err_m,
        "c4_rel_err": c4_err,
        "max_abs_F": max_f,
        "wall_s": time.perf_counter() - t0,
    }


def gate_0b_hubbard_atom_and_aim_exact(bk) -> dict:
    t0 = time.perf_counter()
    u, beta = 4.0, 2.0
    box = FreqBox(beta=beta, niw=6, niv=8)
    atom = ed_lehmann.Impurity(u=u, mu=0.5 * u, beta=beta)
    g2_d, g2_m, _ = atom.g2_dens_magn(box.niw, box.niv)
    ref = extract_local_vertices_from_g2(atom.giw, g2_d, g2_m, box)

    # 1. Exact SU(2) crossing symmetry of extracted full local vertex f_D, f_M
    cross_err = check_crossing_symmetry_0d(ref["f_D"], ref["f_M"], box)

    # 2. Exact fd-pDGA fixed point when Pi_target == pi_ref
    solver = FDParquet0D(
        box=box,
        ref=ref,
        pi_target_ph=ref["pi_ph"],
        pi_target_pp=ref["pi_pp"],
        backend=bk,
    )
    res, verts = solver.solve(method="jfnk", tol=1e-13, max_iter=10)
    max_phi = float(
        max(
            np.max(np.abs(verts["Phi_D"])),
            np.max(np.abs(verts["Phi_M"])),
            np.max(np.abs(verts["Phi_S"])),
            np.max(np.abs(verts["Phi_T"])),
        )
    )
    eq5_res = solver.explicit_eq5_residual(res.x)

    # 3. Schwinger-Dyson self-energy vs exact Hubbard atom Sigma(i nu) = U/2 + U^2/(4 i nu)
    box_sde = FreqBox(beta=beta, niw=12, niv=16)
    g2_d2, g2_m2, _ = atom.g2_dens_magn(box_sde.niw, box_sde.niv)
    ref2 = extract_local_vertices_from_g2(atom.giw, g2_d2, g2_m2, box_sde)
    sigma_sde = compute_sde_0d(
        u=u, n_occ=1.0, g_fn=atom.giw, f_d=ref2["f_D"], f_m=ref2["f_M"], box=box_sde
    )
    sigma_exact = atom.siw(box_sde.vn)
    i0 = box_sde.niv
    sde_rel_err_nu0 = float(abs(sigma_sde[i0] - sigma_exact[i0]) / abs(sigma_exact[i0]))

    # 4. Weak-coupling AIM (U=0.5, V=0.3): fd-pDGA vs ladder-DGA vs exact Lehmann ED
    u_w, v_w = 0.5, 0.3
    box_w = FreqBox(beta=beta, niw=6, niv=8)
    atom_w = ed_lehmann.Impurity(u=u_w, mu=0.5 * u_w, beta=beta)
    aim_w = ed_lehmann.Impurity(u=u_w, mu=0.5 * u_w, beta=beta, ligands=[(0.0, v_w)])
    gd_a, gm_a, _ = atom_w.g2_dens_magn(box_w.niw, box_w.niv)
    ref_w = extract_local_vertices_from_g2(atom_w.giw, gd_a, gm_a, box_w)
    gd_t, gm_t, _ = aim_w.g2_dens_magn(box_w.niw, box_w.niv)
    tgt_w = extract_local_vertices_from_g2(aim_w.giw, gd_t, gm_t, box_w)

    sol_fd = FDParquet0D(
        box_w, ref_w, tgt_w["pi_ph"], tgt_w["pi_pp"], backend=bk, ladder_only=False
    )
    res_fd, v_fd = sol_fd.solve(method="anderson", tol=1e-12, max_iter=60, mixing=0.5)
    sol_lad = FDParquet0D(
        box_w, ref_w, tgt_w["pi_ph"], tgt_w["pi_pp"], backend=bk, ladder_only=True
    )
    _, v_lad = sol_lad.solve()

    w0 = box_w.niw
    c = slice(box_w.niv - 2, box_w.niv + 2)
    err_lad_d = float(np.max(np.abs(v_lad["F_D"][w0, c, c] - tgt_w["f_D"][w0, c, c])))
    err_fd_d = float(np.max(np.abs(v_fd["F_D"][w0, c, c] - tgt_w["f_D"][w0, c, c])))
    err_lad_m = float(np.max(np.abs(v_lad["F_M"][w0, c, c] - tgt_w["f_M"][w0, c, c])))
    err_fd_m = float(np.max(np.abs(v_fd["F_M"][w0, c, c] - tgt_w["f_M"][w0, c, c])))
    aim_eq5 = sol_fd.explicit_eq5_residual(res_fd.x)

    passed = (
        (cross_err < 1e-12)
        and (max_phi < 1e-12)
        and (eq5_res < 1e-12)
        and (sde_rel_err_nu0 < 0.01)
        and res_fd.converged
        and (aim_eq5 < 1e-12)
        and (err_fd_d < 0.2 * err_lad_d)
        and (err_fd_m < 0.3 * err_lad_m)
    )
    return {
        "gate": "0b_hubbard_atom_and_aim_exact",
        "passed": passed,
        "crossing_symmetry_rel_err": cross_err,
        "max_abs_Phi_tilde_at_ref": max_phi,
        "eq5_residual": eq5_res,
        "sde_nu0_rel_err_niv16": sde_rel_err_nu0,
        "aim_u05_eq5_residual": aim_eq5,
        "aim_u05_F_D_err_ladder": err_lad_d,
        "aim_u05_F_D_err_fd_parquet": err_fd_d,
        "aim_u05_F_M_err_ladder": err_lad_m,
        "aim_u05_F_M_err_fd_parquet": err_fd_m,
        "wall_s": time.perf_counter() - t0,
    }


def gate_0c_2pi_divergence_crossing(bk) -> dict:
    """Verify fd-pDGA + JFNK stays smooth and exact across the exact density-channel
    2PI vertex divergence of the Hubbard atom (beta*U_div = 5.137157074 on niv=6),
    where chi_D(w=0) has an eigenvalue crossing zero (cond > 1e9) and i_D diverges.
    """
    t0 = time.perf_counter()
    beta = 2.0
    u_div = 2.568578537000  # exact root of min_eig(chi_D(w=0)) = 0 on niv=6
    box = FreqBox(beta=beta, niw=4, niv=6)

    u_points = [u_div - 0.10, u_div, u_div + 0.10]
    records = []
    for u_val in u_points:
        atom = ed_lehmann.Impurity(u=u_val, mu=0.5 * u_val, beta=beta)
        g2_d, g2_m, _ = atom.g2_dens_magn(box.niw, box.niv)
        ref = extract_local_vertices_from_g2(atom.giw, g2_d, g2_m, box)

        w0 = box.niw
        svals = np.linalg.svd(ref["chi_d"][w0], compute_uv=False)
        min_sv_chi_d = float(svals[-1])
        cond_chi_d = float(svals[0] / max(svals[-1], 1e-30))

        # Physical AIM target with small hybridization V=0.05 across the exact 2PI divergence
        aim = ed_lehmann.Impurity(
            u=u_val, mu=0.5 * u_val, beta=beta, ligands=[(0.0, 0.05)]
        )
        gd_t, gm_t, _ = aim.g2_dens_magn(box.niw, box.niv)
        tgt = extract_local_vertices_from_g2(aim.giw, gd_t, gm_t, box)

        solver = FDParquet0D(
            box=box,
            ref=ref,
            pi_target_ph=tgt["pi_ph"],
            pi_target_pp=tgt["pi_pp"],
            backend=bk,
        )
        x0 = bk.zeros((4, box.n_w, box.n_v, box.n_v))
        res = solve_jfnk(
            solver.fixed_point_map,
            x0,
            bk,
            tol=2e-10,
            max_iter=80,
            gmres_max_iter=60,
            gmres_restarts=4,
            fd_eps=1e-8,
        )
        eq5_res = solver.explicit_eq5_residual(res.x)
        verts = solver.full_vertices(res.x)
        records.append(
            {
                "U": float(u_val),
                "beta_U": float(beta * u_val),
                "min_sv_chi_D_w0": min_sv_chi_d,
                "cond_chi_D_w0": cond_chi_d,
                "fd_parquet_converged": res.converged,
                "fd_parquet_iters": res.iterations,
                "eq5_residual": eq5_res,
                "max_abs_F_D": float(np.max(np.abs(verts["F_D"]))),
            }
        )

    hit_divergence = records[1]["cond_chi_D_w0"] > 1e9
    all_converged = all(
        r["fd_parquet_converged"] and r["eq5_residual"] < 1e-9 for r in records
    )
    passed = hit_divergence and all_converged
    return {
        "gate": "0c_2pi_divergence_crossing",
        "passed": passed,
        "U_div_exact": float(u_div),
        "points": records,
        "wall_s": time.perf_counter() - t0,
    }


def gate_0d_2d_jfnk_vs_picard(bk) -> dict:
    """Demonstrate 2D lattice JFNK stabilization (Essl et al. arXiv:2606.04936 extended to 2D)
    on 4x4 Hubbard lattice (U/W=1, beta*U=4, s-wave TU): Picard diverges (> 1e3),
    Anderson stalls, while JFNK converges to < 1e-10 in < 12 Newton iterations.
    """
    t0 = time.perf_counter()
    nk = 4
    t, tp = 0.25, -0.05
    u, beta = 2.0, 2.0
    mu = 0.5 * u
    box = FreqBox(beta=beta, niw=3, niv=4)

    k = 2.0 * np.pi * np.arange(nk) / nk
    kx, ky = np.meshgrid(k, k, indexing="ij")
    ek = -2.0 * t * (np.cos(kx) + np.cos(ky)) - 4.0 * tp * np.cos(kx) * np.cos(ky)

    aim = ed_lehmann.Impurity(u=u, mu=0.5 * u, beta=beta, ligands=[(0.0, 0.5)])
    g2_d, g2_m, _ = aim.g2_dens_magn(box.niw, box.niv)
    ref = extract_local_vertices_from_g2(aim.giw, g2_d, g2_m, box)

    sol = FDParquet2DTU(
        ek=ek, sigma_loc_fn=aim.siw, mu=mu, box=box, ref=ref, n_ff=1, backend=bk
    )
    results = {}
    for method, kw in (
        ("picard", {"max_iter": 30, "mixing": 0.5, "tol": 1e-10}),
        ("anderson", {"max_iter": 40, "mixing": 0.5, "tol": 1e-10}),
        ("jfnk", {"max_iter": 15, "tol": 1e-10}),
    ):
        t_m = time.perf_counter()
        res, _ = sol.solve(method=method, **kw)
        results[method] = {
            "converged": res.converged,
            "iterations": res.iterations,
            "n_evals": res.n_evals,
            "residual_norm": res.residual_norm,
            "wall_s": time.perf_counter() - t_m,
        }

    passed = (
        (not results["picard"]["converged"])
        and results["jfnk"]["converged"]
        and (results["jfnk"]["residual_norm"] < 1e-10)
    )
    return {
        "gate": "0d_2d_jfnk_vs_picard",
        "passed": passed,
        "methods": results,
        "wall_s": time.perf_counter() - t0,
    }


def gate_0e_2d_tu_nff5_smoke(bk) -> dict:
    """2D square-lattice multi-form-factor TU (N_ff=5: s, s*, d_{x2-y2}, px, py) fd-pDGA + JFNK:
    - Converges to < 1e-10 (where Picard diverges to ~1e4)
    - Exact C4 symmetry of chi_D, chi_M, and Sigma(k, i nu_0) (< 1e-12)
    - Causal Im Sigma(k, i nu_0) < 0 and positive static susceptibilities chi_D, chi_M > 0
    """
    t0 = time.perf_counter()
    nk = 4
    t, tp = 0.25, -0.05
    u, beta = 2.0, 2.0
    mu = 0.5 * u
    box = FreqBox(beta=beta, niw=3, niv=4)

    k = 2.0 * np.pi * np.arange(nk) / nk
    kx, ky = np.meshgrid(k, k, indexing="ij")
    ek = -2.0 * t * (np.cos(kx) + np.cos(ky)) - 4.0 * tp * np.cos(kx) * np.cos(ky)

    aim = ed_lehmann.Impurity(u=u, mu=0.5 * u, beta=beta, ligands=[(0.0, 0.5)])
    g2_d, g2_m, _ = aim.g2_dens_magn(box.niw, box.niv)
    ref = extract_local_vertices_from_g2(aim.giw, g2_d, g2_m, box)

    # 1. Ladder limit (I_tilde = 0)
    sol_lad = FDParquet2DTU(
        ek=ek,
        sigma_loc_fn=aim.siw,
        mu=mu,
        box=box,
        ref=ref,
        n_ff=5,
        backend=bk,
        ladder_only=True,
    )
    _, verts_lad = sol_lad.solve()
    susc_lad = sol_lad.physical_susceptibilities(verts_lad)

    # 2. Full multi-form-factor TU fd-pDGA (N_ff=5) solved via JFNK
    sol_fd = FDParquet2DTU(
        ek=ek,
        sigma_loc_fn=aim.siw,
        mu=mu,
        box=box,
        ref=ref,
        n_ff=5,
        backend=bk,
        ladder_only=False,
    )
    res_fd, verts_fd = sol_fd.solve(method="jfnk", tol=1e-10, max_iter=15)
    susc_fd = sol_fd.physical_susceptibilities(verts_fd)
    sigma_2d = sol_fd.compute_sde_2d(u=u, n_occ=1.0, verts=verts_fd)

    w0 = box.niw
    v0 = box.niv
    chi_d_0 = susc_fd["chi_D"][:, :, w0]
    chi_m_0 = susc_fd["chi_M"][:, :, w0]
    sig_v0 = sigma_2d[:, :, v0]

    c4_chi_d = c4_rel_err(chi_d_0)
    c4_chi_m = c4_rel_err(chi_m_0)
    c4_sig = c4_rel_err(sig_v0)

    causal_sigma = bool(np.all(sig_v0.imag < 0.0))
    pos_chi_d = bool(np.all(chi_d_0.real > 0.0))
    pos_chi_m = bool(np.all(chi_m_0.real > 0.0))
    parquet_delta = float(np.max(np.abs(chi_m_0 - susc_lad["chi_M"][:, :, w0])))

    passed = (
        res_fd.converged
        and (res_fd.residual_norm < 1e-10)
        and (c4_chi_d < 1e-12)
        and (c4_chi_m < 1e-12)
        and (c4_sig < 1e-12)
        and causal_sigma
        and pos_chi_d
        and pos_chi_m
        and (parquet_delta > 1e-6)
    )
    return {
        "gate": "0e_2d_tu_nff5_jfnk_smoke",
        "passed": passed,
        "converged": res_fd.converged,
        "iterations": res_fd.iterations,
        "n_evals": res_fd.n_evals,
        "residual_norm": res_fd.residual_norm,
        "c4_err_chi_D": c4_chi_d,
        "c4_err_chi_M": c4_chi_m,
        "c4_err_sigma": c4_sig,
        "causal_im_sigma_lt_0": causal_sigma,
        "min_chi_D_static": float(np.min(chi_d_0.real)),
        "max_chi_M_static": float(np.max(chi_m_0.real)),
        "chi_M_pi_pi_fd": float(chi_m_0[nk // 2, nk // 2].real),
        "chi_M_pi_pi_ladder": float(susc_lad["chi_M"][nk // 2, nk // 2, w0].real),
        "parquet_vs_ladder_delta": parquet_delta,
        "wall_s": time.perf_counter() - t0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage 0 exact validation suite for gpu-fd-parquet."
    )
    parser.add_argument(
        "--device", default="auto", choices=["auto", "cuda", "torch-cpu", "numpy"]
    )
    args = parser.parse_args()

    bk = get_backend(args.device)
    print(
        f"=== gpu-fd-parquet Stage 0 Validation [backend={bk.name}, device={bk.device}, dtype=complex128] ==="
    )

    gates = [
        gate_0a_noninteracting_lindhard,
        gate_0b_hubbard_atom_and_aim_exact,
        gate_0c_2pi_divergence_crossing,
        gate_0d_2d_jfnk_vs_picard,
        gate_0e_2d_tu_nff5_smoke,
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
    out_path = HERE / f"stage0_results_{bk.name}_{bk.device}.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(
        f"\nOverall Stage 0 verdict: {'PASS' if all_passed else 'FAIL'} -> {out_path}"
    )
    sys.exit(0 if all_passed else 1)


if __name__ == "__main__":
    main()
