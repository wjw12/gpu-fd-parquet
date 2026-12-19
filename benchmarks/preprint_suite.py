"""Preprint benchmark suite for gpu-fd-parquet.

Produces the two missing high-ROI tables for the immediate arXiv / SciPost Physics
Codebases preprint in a single GPU run with flushed stage-by-stage progress logs:

1. Form-factor convergence (N_ff = 1 -> 5 -> 9) at the coupled 16x16 benchmark point
   (U=4.5, t'=-0.3, beta=5.0, n=0.96, niw=8, niv=16, 2-bath ED).
2. Matched-grid GPU (cuda) vs. CPU (torch-cpu & numpy) wall-time speedup at
   nk=8, niw=4, niv=8, N_ff=5 (coupled), plus exact spatial crossing-image
   compression telemetry at nk=16 for N_ff in {1, 5, 9}.

Writes incremental checkpoints to `--output` after every completed stage.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from gpu_fd_parquet.backend import get_backend
from gpu_fd_parquet.benchmark import run_point, setup
from gpu_fd_parquet.fd_parquet import FDParquet2DTU, FreqBox


def log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def save_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def make_args(
    *,
    device: str,
    u: float,
    beta: float,
    n_target: float,
    nk: int,
    niw: int,
    niv: int,
    gmres: int,
    lambdas: tuple[float, ...],
    nff_list: tuple[int, ...],
    watchdog: bool = True,
) -> SimpleNamespace:
    return SimpleNamespace(
        device=device,
        u=u,
        t=1.0,
        tp=-0.3,
        beta=beta,
        n_target=n_target,
        nk=nk,
        niw=niw,
        niv=niv,
        n_bath=2,
        coupled=True,
        ctint=False,
        gmres=gmres,
        tol=1e-8,
        arc=False,
        ramp_power=0,
        lambdas=lambdas,
        outer=1,
        mix=0.4,
        dyson_tol=1e-4,
        skip_nff5=False,
        only_nff5=False,
        nff_list=nff_list,
        watchdog=watchdog,
        warm=False,
        interaction_scan=None,
        frequency_scan=None,
        beta_scan=None,
        density_scan=None,
    )


def dispersion(nk: int, t: float = 1.0, tp: float = -0.3) -> np.ndarray:
    k = np.cos(2.0 * np.pi * np.arange(nk) / nk)
    return -2.0 * t * (k[:, None] + k[None, :]) - 4.0 * tp * k[:, None] * k[None, :]


def vram_snapshot(bk) -> dict[str, float]:
    if not bk.is_cuda:
        return {}
    torch = bk.xp
    return {
        "allocated_GiB": float(torch.cuda.memory_allocated() / 2**30),
        "reserved_GiB": float(torch.cuda.memory_reserved() / 2**30),
        "peak_allocated_GiB": float(torch.cuda.max_memory_allocated() / 2**30),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda", choices=["cuda", "torch-cpu", "numpy"])
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("benchmarks/results/preprint_suite_h100.json"),
    )
    parser.add_argument(
        "--nff-list",
        type=lambda s: tuple(map(int, s.split(","))),
        default=(1, 5, 9),
    )
    parser.add_argument("--skip-cpu-speedup", action="store_true")
    parser.add_argument("--no-watchdog", action="store_true")
    opts = parser.parse_args()

    t_all = time.perf_counter()
    bk_gpu = get_backend(opts.device)
    log(
        f"=== gpu-fd-parquet Preprint Suite | device={bk_gpu.device} | "
        f"nff_list={opts.nff_list} | cpu_threads={os.cpu_count()} ==="
    )
    if bk_gpu.is_cuda:
        log(
            f"[GPU] {bk_gpu.xp.cuda.get_device_name()} | "
            f"torch={bk_gpu.xp.__version__} | cuda={bk_gpu.xp.version.cuda}"
        )

    report: dict = {
        "suite": "preprint_minimal_additions",
        "device": bk_gpu.device,
        "dtype": "complex128",
        "numpy": np.__version__,
        "cpu_count": os.cpu_count(),
        "triplet_bubble": "+GG/2",
        "form_factor_convergence": {},
        "gpu_vs_cpu_speedup": {},
    }
    if bk_gpu.is_cuda:
        report.update(
            gpu=bk_gpu.xp.cuda.get_device_name(),
            torch=bk_gpu.xp.__version__,
            cuda=bk_gpu.xp.version.cuda,
        )

    # ------------------------------------------------------------------
    # PART 1: Coupled N_ff = 1 -> 5 -> 9 form-factor convergence (16x16)
    # ------------------------------------------------------------------
    lambdas_16 = (0.15, 0.3, 0.45, 0.6, 0.7, 0.8, 0.875, 0.94, 1.0)
    a16 = make_args(
        device=opts.device,
        u=4.5,
        beta=5.0,
        n_target=0.96,
        nk=16,
        niw=8,
        niv=16,
        gmres=160,
        lambdas=lambdas_16,
        nff_list=opts.nff_list,
        watchdog=not opts.no_watchdog,
    )
    log(
        "[STAGE 1/2] Preparing 16x16 ED-DMFT reference "
        "(U=4.5, t'=-0.3, beta=5.0, n=0.96, niw=8, niv=16)..."
    )
    t_ref = time.perf_counter()
    ek16 = dispersion(16)
    box16 = FreqBox(a16.beta, a16.niw, a16.niv)
    dmft16, ref16 = setup(a16, box16, ek16, bk_gpu)
    ref_wall = time.perf_counter() - t_ref
    log(
        f"[STAGE 1/2] Reference ready in {ref_wall:.2f}s: "
        f"mu={dmft16['mu']:.6f}, n_imp={dmft16['n_imp']:.6f}, docc={dmft16['docc']:.6f}"
    )

    ff_report = {
        "model": {k: v for k, v in vars(a16).items()},
        "dmft": {k: v for k, v in dmft16.items() if k != "imp"},
        "reference_wall_s": ref_wall,
        "dtype": "complex128",
        "triplet_bubble": "+GG/2",
    }
    report["form_factor_convergence"] = ff_report
    save_json(opts.output, report)

    for idx, nf in enumerate(opts.nff_list, start=1):
        if bk_gpu.is_cuda:
            bk_gpu.xp.cuda.empty_cache()
            bk_gpu.xp.cuda.reset_peak_memory_stats()
        log(
            f"[STAGE 1.{idx}/{len(opts.nff_list)}] Starting coupled 16x16 N_ff={nf} "
            f"(elapsed={time.perf_counter() - t_all:.1f}s)..."
        )
        res_nf = run_point(a16, box16, ek16, bk_gpu, dmft16, ref16, nf)
        mem = vram_snapshot(bk_gpu)
        res_nf.update(mem)
        ff_report[f"fd_pdga_nff{nf}"] = res_nf
        log(
            f"[STAGE 1.{idx}/{len(opts.nff_list)} DONE] N_ff={nf} | "
            f"wall={res_nf['wall_s']:.2f}s | rank={res_nf['spatial_rank']}/{res_nf['spatial_full_dim']} "
            f"({res_nf['spatial_compression']:.1f}x) | "
            f"chi_M(pi,pi)={res_nf['chi_M_pi_pi']:.5f} | "
            f"lambda_d={res_nf.get('lambda_d')} | "
            f"peak_GiB={mem.get('peak_allocated_GiB', 0.0):.2f}"
        )
        save_json(opts.output, report)
        if bk_gpu.is_cuda:
            bk_gpu.xp.cuda.empty_cache()

    # ------------------------------------------------------------------
    # PART 2: Matched-grid GPU vs. CPU (torch-cpu & numpy) speedup
    # ------------------------------------------------------------------
    if not opts.skip_cpu_speedup:
        log(
            "[STAGE 2/2] Running matched-grid GPU vs CPU speedup benchmark "
            "(nk=8, niw=4, niv=8, N_ff=5, coupled, U=4.5, beta=5.0, n=0.96)..."
        )
        ek8 = dispersion(8)
        box8 = FreqBox(5.0, 4, 8)
        lambdas_8 = (0.25, 0.5, 0.75, 0.9, 1.0)
        a8_ref = make_args(
            device=opts.device,
            u=4.5,
            beta=5.0,
            n_target=0.96,
            nk=8,
            niw=4,
            niv=8,
            gmres=100,
            lambdas=lambdas_8,
            nff_list=(5,),
            watchdog=False,
        )
        dmft8, ref8 = setup(a8_ref, box8, ek8, bk_gpu)
        speedup: dict = {
            "params": dict(u=4.5, tp=-0.3, beta=5.0, n_target=0.96, nk=8, niw=4, niv=8, n_ff=5),
            "runs": {},
        }
        backends_to_test = [opts.device]
        for cpu_dev in ("torch-cpu", "numpy"):
            if cpu_dev not in backends_to_test:
                backends_to_test.append(cpu_dev)

        for b_idx, dev in enumerate(backends_to_test, start=1):
            bk = get_backend(dev)
            if bk.is_cuda:
                bk.xp.cuda.empty_cache()
                bk.xp.cuda.reset_peak_memory_stats()
            a8 = make_args(
                device=dev,
                u=4.5,
                beta=5.0,
                n_target=0.96,
                nk=8,
                niw=4,
                niv=8,
                gmres=100,
                lambdas=lambdas_8,
                nff_list=(5,),
                watchdog=False,
            )
            log(
                f"[STAGE 2.{b_idx}/{len(backends_to_test)}] Solving matched 8x8 N_ff=5 on {dev} "
                f"(elapsed={time.perf_counter() - t_all:.1f}s)..."
            )
            res8 = run_point(a8, box8, ek8, bk, dmft8, ref8, 5)
            mem8 = vram_snapshot(bk)
            speedup["runs"][dev] = {
                "wall_s": res8["wall_s"],
                "n_evals": res8["n_evals"],
                "iterations": res8["iterations"],
                "rel_residual_norm": res8["rel_residual_norm"],
                "chi_M_pi_pi": res8["chi_M_pi_pi"],
                "lambda_d": res8["lambda_d"],
                "chi_d": res8["chi_d"],
                "spatial_rank": res8["spatial_rank"],
                "spatial_compression": res8["spatial_compression"],
                **mem8,
            }
            log(
                f"[STAGE 2.{b_idx}/{len(backends_to_test)} DONE] {dev}: "
                f"wall={res8['wall_s']:.2f}s | evals={res8['n_evals']} | "
                f"lambda_d={res8['lambda_d']:.7f} | chi_M={res8['chi_M_pi_pi']:.6f}"
            )
            report["gpu_vs_cpu_speedup"] = speedup
            save_json(opts.output, report)

        if "cuda" in speedup["runs"]:
            t_gpu = speedup["runs"]["cuda"]["wall_s"]
            speedup["speedup_vs_cuda"] = {
                dev: float(info["wall_s"] / t_gpu)
                for dev, info in speedup["runs"].items()
                if dev != "cuda"
            }
            log(f"[SPEEDUP SUMMARY] {speedup['speedup_vs_cuda']}")
            report["gpu_vs_cpu_speedup"] = speedup

    report["total_wall_s"] = time.perf_counter() - t_all
    save_json(opts.output, report)
    log(f"=== COMPLETE in {report['total_wall_s']:.2f}s -> saved {opts.output} ===")


if __name__ == "__main__":
    main()
