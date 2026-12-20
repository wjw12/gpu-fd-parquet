"""Square-lattice Hubbard benchmark and d-wave extension, in hopping units."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from gpu_fd_parquet.backend import get_backend
from gpu_fd_parquet.compact import CompactTU
from gpu_fd_parquet.coupled import CoupledTU
from gpu_fd_parquet.fd_parquet import FDParquet2DTU, FreqBox
from gpu_fd_parquet.impurity import c4_rel_err, complete_reference, solve_ed_dmft
from gpu_fd_parquet.lihm_fig4 import compare_fig4
from gpu_fd_parquet.sc_dyson import adjust_mu_bisection

# Published Table S2 reference values from Lihm et al., PNAS 123 (10) e2525308123 (2026)
# Note: Table S2 reports -sum_k e_k <n_{k,sigma}> (per spin) or total -E_kin; exact DiagMC
# has -E_kin = 1.112(6) (total, both spins; per-spin is 0.556) and DMFT = 1.17, fd-pDGA = 1.11, Eq.8 = 1.16.
LIHM2026_TABLE_S2 = {
    "exact_diagmc": {
        "sum_chi_ss": 0.2496,
        "docc_chi": 0.0755,
        "docc_gm": 0.0755,
        "neg_e_kin": 1.112,
        "sum_chi_M": 0.4044,
        "sum_chi_D": 0.0948,
    },
    "dmft_published": {
        "sum_chi_ss": 0.250,
        "docc_chi": 0.094,
        "docc_gm": 0.094,
        "neg_e_kin": 1.17,
        "sum_chi_M": 0.386,
        "sum_chi_D": 0.114,
    },
    "fd_pdga_raw_published": {
        "sum_chi_ss": 0.267,
        "docc_chi": 0.091,
        "docc_gm": 0.058,
        "neg_e_kin": 1.11,
        "sum_chi_M": 0.406,
        "sum_chi_D": 0.128,
    },
    "fd_pdga_eq8_published": {
        "sum_chi_ss": 0.267,
        "docc_chi": 0.091,
        "docc_gm": 0.075,
        "neg_e_kin": 1.16,
        "sum_chi_M": 0.406,
        "sum_chi_D": 0.128,
    },
}


def _log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def setup(a, box, ek, bk):
    if a.ctint:
        if (a.u, a.t, a.tp, a.beta, a.n_target) != (5.6, 1.0, -0.3, 5.0, 0.96):
            raise ValueError("The authors' CT-INT input applies only at the Wu point")
        from gpu_fd_parquet.lihm_ctint import load_ctint

        return load_ctint(box)
    dmft = solve_ed_dmft(
        ek, u=a.u, beta=a.beta, target_n=a.n_target, n_bath=a.n_bath, n_dmft=100
    )
    last = dmft["history"][-1]
    _log(f"[DMFT] {last}")
    if not last["delta_sigma"] < 1e-5:
        raise RuntimeError("ED-DMFT iteration did not converge")
    return dmft, complete_reference(dmft["imp"], box, bk)


def measure(sol, verts, raw, a, imp):
    box, nk, mu = sol.box, sol.nk, sol.mu
    eq8 = raw - raw.mean(axis=(0, 1)) + imp.siw(box.vn)[None, None, :]
    susc = sol.physical_susceptibilities(verts)
    chi = susc["chi_M"][:, :, box.niw].real
    idx = np.unravel_index(chi.argmax(), chi.shape)
    result = dict(
        chi_M_pi_pi=float(chi[nk // 2, nk // 2]),
        chi_M_max=float(chi[idx]),
        q_max_idx=list(map(int, idx)),
        c4_err_chi_M=c4_rel_err(chi),
        chi_M_static=chi.tolist(),
        min_static_chi_M=float(chi.min()),
        min_static_chi_D=float(susc["chi_D"][:, :, box.niw].real.min()),
        mu=mu,
        eq8_local_error=float(abs(eq8.mean(axis=(0, 1)) - imp.siw(box.vn)).max()),
    )
    for mode, sig in (("raw", raw), ("eq8", eq8)):
        series = sig[[nk // 2, nk // 4], [0, nk // 4], box.niv :].imag
        result[f"max_im_sigma_{mode}"] = float(sig[:, :, box.niv :].imag.max())
        result[f"delta_sigma_{mode}_an_nod"] = (series[:, 0] - series[:, 1]).tolist()
        result[f"im_sigma_{mode}_an_nod"] = series[:, 0].tolist()
        result[f"im_sigma_{mode}_an_nod_series"] = series.tolist()
        result[f"sum_rules_{mode}"] = sol.compute_sum_rules(
            a.u, a.n_target, mu, verts, sig, susc=susc
        )
    if (a.u, a.t, a.tp, a.beta, a.n_target) == (5.6, 1.0, -0.3, 5.0, 0.96):
        result["fig4"] = compare_fig4(eq8)
    if a.ctint:
        from gpu_fd_parquet.lihm_ctint import ctint_sums

        result["s29"] = ctint_sums(imp, sol, verts)
    if sol.n_ff > 1:
        p = sol.pairing_analysis(verts)
        result.update(
            chi0_d=p["chi0_pp"]["d_x2-y2"],
            chi_d=p["chi_S_pp"]["d_x2-y2"],
            lambda_d=p["lambda_d_x2_y2"],
            lambda_d_imag=p["lambda_d_imag"],
            lambda_d_from_F_err=p["lambda_d_from_F_err"],
            gap_cos2k_over_cosk=p["gap_cos2k_over_cosk"],
        )
        if not (
            abs(result["lambda_d_imag"]) < 1e-4
            and result["chi_d"] > 0
            and result["lambda_d_from_F_err"] < 1e-4
        ):
            raise ArithmeticError("Pairing consistency failed")
    if not (
        result["chi_M_pi_pi"] > 0
        and result["c4_err_chi_M"] < 1e-8
        and result["eq8_local_error"] < 1e-9
    ):
        raise ArithmeticError("Magnetic or local self-energy check failed")
    result["positive_static_response"] = bool(
        min(result["min_static_chi_M"], result["min_static_chi_D"]) >= 0
    )
    result["causal_matsubara"] = bool(
        max(result["max_im_sigma_raw"], result["max_im_sigma_eq8"]) < 0
    )
    _log(
        f"Static response positive={result['positive_static_response']} "
        f"Matsubara causality={result['causal_matsubara']}"
    )
    if getattr(a, "diagnostics", False):
        from .physics import analyze

        result["diagnostics"] = analyze(sol, verts, a.u, result)
    return result


def scan_parameter(a):
    if a.beta_scan:
        return "beta", a.beta
    if a.density_scan:
        return "n_target", a.n_target
    return "u", a.u


def run_point(a, box, ek, bk, dmft, ref, nf, warm=None):
    start = time.perf_counter()
    mu, imp = dmft["mu"], dmft["imp"]
    width = box.niv + box.niw
    grid = np.arange(-width, width)
    sig = np.broadcast_to(
        imp.siw((2 * grid + 1) * np.pi / box.beta)[:, None, None],
        (2 * width, a.nk, a.nk),
    ).copy()
    sl = slice(box.niw, box.niw + box.n_v)
    x = None
    if warm:
        param, value = scan_parameter(a)
        last = warm[-1][1]
        _log(f"[continuation] {param} from {last:g} to {value:g}")
    iterations = []
    for outer in range(1, a.outer + 1):
        _log(f"[N_ff={nf}] building bubbles, crossings and the compact basis")
        sol = FDParquet2DTU(
            ek,
            imp.siw,
            mu,
            box,
            ref,
            n_ff=nf,
            backend=bk,
            sigma_k_all=sig,
            use_symmetry=True,
        )
        engine = CoupledTU(sol, imp, a.u, a.n_target) if a.coupled else CompactTU(sol)
        engine.ramp_power = a.ramp_power
        engine.arc = a.arc
        if warm:
            # Degenerate singular vectors can rotate between factorizations.
            # Transport coordinates with the full-zone (multiplicity) metric.
            def transport(point):
                old, _, Q = point
                v = bk.clone(old)
                weights = np.repeat(sol.sym.mult_q_np, nf**2)[:, None]
                overlap = bk.asarray(bk.to_numpy(engine.Q).conj().T @ (weights * Q))
                y = v[: engine.ny].reshape(4, engine.rank, -1)
                y[:] = overlap @ y
                return v

            x = transport(warm[-1])
            if len(warm) == 2:
                x = x + (x - transport(warm[0])) * (
                    (value - last) / (last - warm[0][1])
                )
        steps = a.lambdas if x is None else (1.0,)
        res, verts = engine.solve(
            steps, x0=x, gmres=a.gmres, rel_tol=a.tol, log=_log, watchdog=a.watchdog
        )
        x = res.x
        rel = res.residual_norm / max(
            1.0, np.sqrt(bk.vdot(x, sol.inner_weights * x).real)
        )
        if a.coupled:
            mu = sol.mu
            raw, n, err = engine.raw_sigma, engine.filling, engine.sde_error
            _log(f"[Coupled] |SDE|={err:.3e} density={n:.9f}")
            if not (err < 1e-5 and abs(n - a.n_target) < 1e-6):
                raise ArithmeticError("Dyson or number residual failed")
        else:
            raw = sol.compute_sde_2d(a.u, a.n_target, verts)
            err = float(abs(raw - sig[sl].transpose(1, 2, 0)).max())
        iterations.append(
            dict(outer=outer, mu=mu, delta_sigma=err, rel_phi=rel, steps=engine.steps)
        )
        _log(f"[Dyson] iter={outer} mu={mu:.6g} delta_sigma={err:.3g}")
        if a.outer == 1 or err < a.dyson_tol:
            break
        verts = engine = sol = None
        sig[sl] += a.mix * (raw.transpose(2, 0, 1) - sig[sl])
        mu, _ = adjust_mu_bisection(
            ek,
            sig[sl].transpose(1, 2, 0),
            a.u * a.n_target / 2,
            a.n_target,
            a.beta,
            box,
            mu,
        )
    else:
        raise RuntimeError("Dyson iteration failed to converge")
    if warm is not None:
        warm[:] = warm[-1:] + [
            (engine.last_z, scan_parameter(a)[1], bk.to_numpy(engine.Q))
        ]
    result = measure(sol, verts, raw, a, imp)
    if a.coupled:
        result.update(density_solver=n, density_error=abs(n - a.n_target))
    spatial_full_dim = int(sol.n_q_state * nf**2)
    result.update(
        converged=True,
        iterations=res.iterations,
        n_evals=res.n_evals,
        residual_norm=res.residual_norm,
        rel_residual_norm=rel,
        spatial_rank=int(engine.rank),
        spatial_full_dim=spatial_full_dim,
        spatial_compression=float(spatial_full_dim / engine.rank),
        outer_history=iterations,
        wall_s=time.perf_counter() - start,
    )
    _log(
        f"[N_ff={nf}] rel={rel:.2e} chi_M={result['chi_M_pi_pi']:.6f} "
        f"chi_d={result.get('chi_d')} lambda_d={result.get('lambda_d')} "
        f"wall={result['wall_s']:.2f}s"
    )
    _log(f"Table S2, Eq.8: {result['sum_rules_eq8']}")
    if "fig4" in result:
        _log(f"Fig. 4: {result['fig4']['delta_sigma']}")
    return result


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog="Without --coupled this fixes the input propagator unless --outer > 1. "
        "Output separates vertex convergence from Matsubara causality and static positivity.",
    )
    parser.add_argument(
        "--device", default="auto", choices=["auto", "cuda", "torch-cpu", "numpy"]
    )
    parser.add_argument("--u", help="Onsite repulsion", type=float, default=5.6)
    parser.add_argument("--t", help="Nearest-neighbor hopping", type=float, default=1.0)
    parser.add_argument(
        "--tp", help="Next-nearest-neighbor hopping", type=float, default=-0.3
    )
    parser.add_argument("--beta", help="Inverse temperature", type=float, default=5.0)
    parser.add_argument("--n-target", type=float, default=0.96)
    parser.add_argument(
        "--nk",
        help="Linear size of the periodic mesh, divisible by four",
        type=int,
        default=16,
    )
    parser.add_argument(
        "--niw",
        help="Positive bosonic transfer cutoff, excluding zero",
        type=int,
        default=8,
    )
    parser.add_argument(
        "--niv", help="Number of positive fermionic frequencies", type=int, default=16
    )
    parser.add_argument("--n-bath", type=int, choices=[1, 2], default=2)
    parser.add_argument(
        "--diagnostics", action="store_true",
        help="Save the finite-box magnetic leg, SDE split and B1g pairing kernels",
    )
    parser.add_argument(
        "--coupled",
        help="Solve vertex, raw Dyson and number equations together",
        action="store_true",
    )
    parser.add_argument(
        "--ctint",
        help="Use the published Wu impurity in Wu_point_U5.6.h5",
        action="store_true",
    )
    parser.add_argument(
        "--gmres", help="Krylov dimension per restart", type=int, default=100
    )
    parser.add_argument(
        "--tol",
        help="Final relative tolerance in the compact state",
        type=float,
        default=1e-8,
    )
    parser.add_argument(
        "--arc",
        help="Experimental arclength after the penultimate step",
        action="store_true",
    )
    parser.add_argument("--ramp-power", type=int, default=0)
    parser.add_argument(
        "--lambdas",
        help="Increasing bubble continuation ending in one",
        type=lambda s: tuple(map(float, s.split(","))),
        default=".25,.5,.75,.9,1",
    )
    parser.add_argument(
        "--outer",
        help="Maximum mixed Dyson iterations, 1 fixes the propagator",
        type=int,
        default=1,
    )
    parser.add_argument("--mix", type=float, default=0.4)
    parser.add_argument("--dyson-tol", type=float, default=1e-4)
    parser.add_argument("--skip-nff5", action="store_true")
    parser.add_argument("--only-nff5", action="store_true")
    parser.add_argument(
        "--nff-list",
        type=lambda s: tuple(map(int, s.split(","))),
        help="Explicit form-factor counts to run in order, e.g. 1,5,9",
    )
    parser.add_argument(
        "--watchdog",
        help="Check monotonic wall-clock deadlines and average evaluation time",
        action="store_true",
    )
    parser.add_argument(
        "--output",
        help="Write completed stages as JSON, with a U suffix for scans",
        default="result.json",
    )
    parser.add_argument(
        "--warm",
        action="store_true",
        help="Continue a coupled five-form-factor scan from the last converged state.",
    )
    parser.add_argument(
        "--interaction-scan",
        type=lambda s: tuple(map(float, s.split(","))),
        help="Independent ED runs at comma-separated U/t values (t=1)",
    )
    parser.add_argument(
        "--frequency-scan",
        type=lambda s: tuple(tuple(map(int, pair.split("x"))) for pair in s.split(",")),
        help="Independent boxes as niw x niv, e.g. 8x16,12x20,20x32",
    )
    parser.add_argument(
        "--beta-scan",
        type=lambda s: tuple(map(float, s.split(","))),
        help="ED points at the selected inverse temperatures",
    )
    parser.add_argument(
        "--density-scan",
        type=lambda s: tuple(map(float, s.split(","))),
        help="ED points at the selected total densities",
    )
    a = parser.parse_args()
    if (
        sum(
            bool(x)
            for x in [a.beta_scan, a.density_scan, a.frequency_scan, a.interaction_scan]
        )
        > 1
    ):
        parser.error("Choose one scan variable")
    series = a.beta_scan or a.density_scan or a.interaction_scan
    if series and (
        not all(np.isfinite(u) and u > 0 for u in series)
        or (a.density_scan and max(series) >= 2)
    ):
        parser.error("Require positive parameters and densities below two")
    if (
        not a.lambdas
        or a.lambdas[-1] != 1
        or not np.all(np.diff((0.0,) + a.lambdas) > 0)
    ):
        parser.error(
            "Require a strictly increasing --lambdas sequence from above 0 to 1"
        )
    if a.arc and (a.ramp_power or len(a.lambdas) < 3 or a.warm or a.outer != 1):
        parser.error("--arc requires two intermediate points and no other continuation")
    if not (
        a.u > 0
        and a.beta > 0
        and 0 < a.n_target < 2
        and a.tol > 0
        and a.gmres > 0
        and a.ramp_power >= 0
        and a.outer >= 1
        and 0 < a.mix <= 1
        and a.dyson_tol > 0
    ):
        parser.error(
            "Check repulsion, inverse temperature, density, mixing and solver limits"
        )
    if a.warm and not (
        a.coupled
        and a.only_nff5
        and series
        and (np.all(np.diff(series) > 0) or np.all(np.diff(series) < 0))
    ):
        parser.error("--warm needs --coupled --only-nff5 and a monotone ED scan")
    if a.frequency_scan:
        if a.interaction_scan or any(
            len(pair) != 2 or pair[0] < 1 or pair[1] < 2 for pair in a.frequency_scan
        ):
            parser.error(
                "Use positive niw x niv pairs with niv >= 2, without an interaction scan"
            )
        out = Path(a.output)
        for pair in a.frequency_scan:
            a.niw, a.niv = pair
            a.output = str(out.with_name(f"{out.stem}_w{a.niw}_v{a.niv}.json"))
            run(a)
    elif series:
        if a.ctint or a.t != 1.0:
            parser.error("This scan requires ED and t=1")
        out = Path(a.output)
        warm = [] if a.warm else None
        param, _ = scan_parameter(a)
        label = {"u": "U", "n_target": "n", "beta": "beta"}[param]
        for value in series:
            setattr(a, param, value)
            a.output = str(out.with_name(f"{out.stem}_{label}{value:g}.json"))
            run(a, warm)
    else:
        run(a)


def run(a, warm=None):
    if a.nk % 4 or a.nk < 4 or a.niv < 2 or a.niw < 1 or a.skip_nff5 and a.only_nff5:
        raise ValueError(
            "Require nk divisible by four, niv >= 2, niw >= 1 and a selected solver"
        )
    if a.coupled and a.outer != 1:
        raise ValueError("Coupled Newton already solves Dyson. Omit --outer.")
    start = time.perf_counter()
    bk = get_backend(a.device)
    if bk.is_cuda:
        bk.xp.cuda.reset_peak_memory_stats()
    _log(f"Running {vars(a)} on {bk.device}")
    k = np.cos(2 * np.pi * np.arange(a.nk) / a.nk)
    ek = -2 * a.t * (k[:, None] + k[None, :]) - 4 * a.tp * k[:, None] * k[None, :]
    box = FreqBox(a.beta, a.niw, a.niv)
    dmft, ref = setup(a, box, ek, bk)
    ref_elapsed = time.perf_counter() - start
    _log(
        f"[reference] mu={dmft['mu']:.6g} n_imp={dmft['n_imp']:.6g} "
        f"docc={dmft['docc']:.6g} elapsed={ref_elapsed:.2f}s"
    )
    if a.watchdog and ref_elapsed > 175.0:
        raise TimeoutError(f"Reference preparation exceeded 175s ({ref_elapsed:.1f}s)")
    nff_stages = (
        list(a.nff_list)
        if getattr(a, "nff_list", None)
        else ([1] if a.skip_nff5 else [5] if a.only_nff5 else [1, 5])
    )
    if any(nf not in (1, 5, 9, 13) for nf in nff_stages):
        raise ValueError(f"Form-factor counts must be in {{1, 5, 9, 13}}, got {nff_stages}")
    report = dict(
        model={k: v for k, v in vars(a).items() if k != "output"},
        dmft={k: v for k, v in dmft.items() if k != "imp"},
        backend=bk.name,
        device=bk.device,
        dtype="complex128",
        numpy=np.__version__,
        triplet_bubble="+GG/2",
    )
    if bk.is_cuda:
        report.update(
            gpu=bk.xp.cuda.get_device_name(),
            torch=bk.xp.__version__,
            cuda=bk.xp.version.cuda,
        )
    if (a.u, a.t, a.tp, a.beta, a.n_target) == (5.6, 1.0, -0.3, 5.0, 0.96):
        report["published_table_s2"] = LIHM2026_TABLE_S2
    out = Path(a.output)
    out.parent.mkdir(exist_ok=True, parents=True)
    for nf in nff_stages:
        report[f"fd_pdga_nff{nf}"] = run_point(a, box, ek, bk, dmft, ref, nf, warm)
        if bk.is_cuda:
            report["peak_allocated_GiB"] = bk.xp.cuda.max_memory_allocated() / 2**30
            bk.xp.cuda.empty_cache()
        report["total_wall_s"] = time.perf_counter() - start
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        tmp.replace(out)
    _log(f"Saved {out} ({report['total_wall_s']:.2f}s)")


if __name__ == "__main__":
    main()
