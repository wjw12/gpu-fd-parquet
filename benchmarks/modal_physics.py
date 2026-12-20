"""Run from repo root: uv run --python 3.12 --with 'modal>=1.6,<2' modal run benchmarks/modal_physics.py

One B200, serial, no retries. Stream complete shells to disk as each finishes.
"""
from pathlib import Path
import json

import modal

ROOT = Path(__file__).resolve().parents[1]
app = modal.App("gpu-fd-parquet-physics")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("numpy>=2.0,<3", "torch>=2.4", "h5py>=3.10")
    .env({"PYTHONUNBUFFERED": "1", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
          "PYTHONPATH": "/workspace/src", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"})
    .add_local_dir(str(ROOT / "src"), remote_path="/workspace/src")
)


@app.function(image=image, gpu="B200", cpu=8, memory=163840, timeout=810,
              scaledown_window=2, max_containers=1)
def run():
    import subprocess
    import sys
    import time

    deadline = time.monotonic() + 775
    for u, niw, niv, basis in [(4.5, 8, 16, [1, 5, 9, 13]),
                              (4.5, 12, 20, [1, 5, 9]),
                              (4.0, 8, 16, [1, 5, 9])]:
        if deadline - time.monotonic() < 75:
            return
        name = f"physics-k16-u{u:g}-b5-n0.96-w{niw}-v{niv}.json"
        path = Path("/tmp") / name
        path.unlink(missing_ok=True)
        cmd = [sys.executable, "-u", "-m", "gpu_fd_parquet.benchmark", "--device", "cuda",
               "--coupled", "--diagnostics", "--u", str(u), "--beta", "5", "--n-target", "0.96",
               "--nk", "16", "--niw", str(niw), "--niv", str(niv), "--gmres", "160",
               "--nff-list", ",".join(map(str, basis)), "--n-bath", "2",
               "--lambdas", ".15,.3,.45,.6,.7,.8,.875,.94,1", "--output", str(path)]
        with subprocess.Popen(cmd) as child:
            sent = 0
            try:
                while True:
                    done = child.poll() is not None
                    if path.exists():
                        data = json.loads(path.read_text())
                        ready = [n for n in basis if f"fd_pdga_nff{n}" in data]
                        if len(ready) > sent:
                            data["model"]["nff_list"] = ready
                            yield name, json.dumps(data, indent=2, allow_nan=False)
                            sent = len(ready)
                    if done:
                        if child.returncode or sent != len(basis):
                            raise RuntimeError(f"{name} stopped after {sent} shells")
                        break
                    if time.monotonic() > deadline:
                        print("Time budget reached. Retaining completed shells.")
                        return
                    time.sleep(1)
            finally:
                if child.poll() is None:
                    child.kill()


@app.local_entrypoint()
def main():
    folder = ROOT / "benchmarks" / "results"
    folder.mkdir(exist_ok=True, parents=True)
    for name, payload in run.remote_gen():
        dest = folder / name
        data = json.loads(payload)
        ready = data["model"]["nff_list"]
        if dest.exists() and len(json.loads(dest.read_text())["model"]["nff_list"]) > len(ready):
            continue
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(payload + "\n")
        tmp.replace(dest)
        row = data[f"fd_pdga_nff{ready[-1]}"]["diagnostics"]
        print(f"Saved {name} for {ready}: N={row['re_hedin_N']:.5f}, AN={row['re_hedin_AN']:.5f}, "
              f"pairing={row.get('pairing', {}).get('lambda_parts')}", flush=True)
