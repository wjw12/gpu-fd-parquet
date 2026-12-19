"""Standalone Modal H100 runner for the gpu-fd-parquet preprint benchmark suite.

Usage from /Users/jw/gpu-fd-parquet:
    uv run --python 3.12 --with 'modal>=1.6,<2' modal run benchmarks/modal_preprint.py
"""

from __future__ import annotations

import json
from pathlib import Path

import modal

REPO_ROOT = Path(__file__).resolve().parents[1]

app = modal.App("gpu-fd-parquet-preprint")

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
    .add_local_dir(str(REPO_ROOT / "benchmarks"), remote_path="/workspace/benchmarks")
)


@app.function(
    image=image,
    gpu="H100",
    cpu=8.0,
    memory=65536,
    timeout=1800,
)
def run_preprint_suite(
    nff_list: str = "1,5,9",
    skip_cpu_speedup: bool = False,
) -> str:
    import subprocess
    import sys

    out_path = Path("/tmp/preprint_suite_h100.json")
    cmd = [
        sys.executable,
        "-u",
        "/workspace/benchmarks/preprint_suite.py",
        "--device",
        "cuda",
        "--nff-list",
        nff_list,
        "--output",
        str(out_path),
    ]
    if skip_cpu_speedup:
        cmd.append("--skip-cpu-speedup")

    print(f"[modal] launching: {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, check=False)
    if proc.returncode != 0:
        partial = out_path.read_text() if out_path.exists() else ""
        if partial:
            print("[modal] command failed, returning partial checkpoint JSON", flush=True)
            return partial
        raise RuntimeError(f"preprint_suite.py exited with code {proc.returncode}")
    return out_path.read_text()


@app.local_entrypoint()
def main(
    nff_list: str = "1,5,9",
    skip_cpu_speedup: bool = False,
    output: str = "benchmarks/results/preprint_suite_h100.json",
) -> None:
    payload = run_preprint_suite.remote(
        nff_list=nff_list,
        skip_cpu_speedup=skip_cpu_speedup,
    )
    out_file = REPO_ROOT / output
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(payload)
    data = json.loads(payload)
    print(f"[local] wrote {out_file} (total_wall_s={data.get('total_wall_s')})", flush=True)
