"""Run independent gpu-fd-parquet CLI points on Modal GPUs and archive the JSON.

uv run --python 3.12 --with 'modal>=1.6,<2' modal run benchmarks/modal_runs.py [--only k16-f13]

--only keeps the points whose result file name contains any of its comma-separated parts.
Each log line starts with that name; stopping the local client stops the runs.
"""

from __future__ import annotations

import json
from pathlib import Path

import modal

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS = REPO_ROOT / "benchmarks" / "results"

app = modal.App("gpu-fd-parquet-runs")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("numpy>=2.0,<3", "torch>=2.4", "h5py>=3.10")
    .env(
        {
            "PYTHONUNBUFFERED": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "PYTHONPATH": "/workspace/src",
        }
    )
    .add_local_dir(str(REPO_ROOT / "src"), remote_path="/workspace/src")
)

LAMBDAS_B5 = ".15,.3,.45,.6,.7,.8,.875,.94,1"
LAMBDAS_B10 = ".1,.2,.3,.4,.45,.5,.55,.6,.65,.7,.75,.8,.85,.9,.95,1"

# (gpu, beta, n, U, nk, lambdas, form-factor counts, ED bath levels)
POINTS = [
    ("H100", 5, 0.96, 3.0, 16, LAMBDAS_B5, "5,9", 2),
    ("H100", 5, 0.96, 3.5, 16, LAMBDAS_B5, "5,9", 2),
    ("H100", 5, 0.96, 4.0, 16, LAMBDAS_B5, "5,9", 2),
    ("H100", 10, 0.96, 4.0, 16, LAMBDAS_B10, "5,9", 2),
    ("H100", 10, 0.96, 4.5, 16, LAMBDAS_B10, "5,9", 2),
    ("H100", 10, 0.84, 5.6, 16, LAMBDAS_B10, "5,9", 2),
    ("B200", 5, 0.96, 4.5, 24, LAMBDAS_B5, "5,9", 2),
    ("B200", 5, 0.96, 4.5, 16, LAMBDAS_B5, "13", 2),
    ("B200", 5, 0.96, 3.0, 16, LAMBDAS_B5, "13", 2),
    ("B200", 5, 0.96, 3.5, 16, LAMBDAS_B5, "13", 2),
    ("B200", 5, 0.96, 4.0, 16, LAMBDAS_B5, "13", 2),
    ("B200", 10, 0.96, 4.0, 16, LAMBDAS_B10, "13", 2),
    ("B200", 10, 0.96, 4.5, 16, LAMBDAS_B10, "13", 2),
    ("B200", 10, 0.84, 5.6, 16, LAMBDAS_B10, "13", 2),
    ("B200", 5, 0.96, 4.5, 16, LAMBDAS_B5, "5,9,13", 1),
]


def name(beta, n, u, nk, nff, bath):
    stem = f"ed-joint-b{beta:g}-n{n:g}-u{u:g}-k{nk}-f{nff.replace(',', '-')}-8-16"
    return stem + ("" if bath == 2 else f"-bath{bath}") + ".json"


def run(beta: float, n: float, u: float, nk: int, lambdas: str, nff: str, bath: int) -> str:
    import subprocess
    import sys

    out = Path("/tmp") / name(beta, n, u, nk, nff, bath)
    tag = out.stem.removeprefix("ed-joint-")
    cmd = [
        sys.executable, "-u", "-m", "gpu_fd_parquet.benchmark",
        "--device", "cuda", "--coupled", "--nff-list", nff,
        "--u", str(u), "--beta", str(beta), "--n-target", str(n),
        "--nk", str(nk), "--niw", "8", "--niv", "16",
        "--gmres", "160", "--lambdas", lambdas, "--n-bath", str(bath),
        "--output", str(out),
    ]
    print(f"[{tag}]", " ".join(cmd), flush=True)
    with subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    ) as proc:
        for line in proc.stdout:
            print(f"[{tag}] {line}", end="", flush=True)
    return out.read_text() if out.exists() else ""


@app.function(image=image, gpu="H100", cpu=8.0, memory=65536, timeout=3600)
def run_h100(
    beta: float, n: float, u: float, nk: int, lambdas: str, nff: str, bath: int
) -> str:
    return run(beta, n, u, nk, lambdas, nff, bath)


@app.function(image=image, gpu="B200", cpu=8.0, memory=131072, timeout=3600)
def run_b200(
    beta: float, n: float, u: float, nk: int, lambdas: str, nff: str, bath: int
) -> str:
    return run(beta, n, u, nk, lambdas, nff, bath)


@app.local_entrypoint()
def main(only: str = "") -> None:
    calls = []
    for gpu, beta, n, u, nk, lambdas, nff, bath in POINTS:
        target = RESULTS / name(beta, n, u, nk, nff, bath)
        if not any(part in target.name for part in only.split(",")):
            continue
        fn = run_h100 if gpu == "H100" else run_b200
        calls.append((target, fn.spawn(beta, n, u, nk, lambdas, nff, bath)))
    for target, call in calls:
        payload = call.get()
        if not payload:
            print(f"[local] no output for {target.name}", flush=True)
            continue
        target.write_text(payload)
        data = json.loads(payload)
        stages = [k for k in data if k.startswith("fd_pdga_nff")]
        print(f"[local] wrote {target.name} stages={stages}", flush=True)
