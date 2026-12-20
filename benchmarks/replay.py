"""Print or run the command behind one archived endpoint."""

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path


def join(values):
    return ",".join(str(x) for x in values)


def command(row, device, out):
    reference = "model" not in row
    m = row if reference else row["model"]
    module = "sc_reference" if reference else "benchmark"
    cmd = [
        sys.executable,
        "-m",
        "gpu_fd_parquet." + module,
        "--device",
        device,
        "--output",
        str(out),
    ]
    for name in ("nk", "niw", "niv", "gmres"):
        cmd += ["--" + name, str(m[name])]
    if reference:
        return cmd + [
            "--nq",
            str(m["nq"]),
            "--lambdas",
            join(s["lam"] for s in m["steps"]),
        ]
    for name in ("u", "t", "tp", "beta", "n_target", "n_bath", "tol", "ramp_power"):
        cmd += ["--" + name.replace("_", "-"), str(m[name])]
    cmd += ["--lambdas", join(m["lambdas"])]
    for flag in ("ctint", "coupled", "arc", "warm", "diagnostics"):
        if m.get(flag):
            cmd.append("--" + flag)
    if m.get("warm"):
        for key, param in [
            ("interaction_scan", "u"),
            ("density_scan", "n_target"),
            ("beta_scan", "beta"),
        ]:
            if m.get(key):
                scan = m[key]
                cmd += [
                    "--" + key.replace("_", "-"),
                    join(scan[: scan.index(m[param]) + 1]),
                ]
                break
    if m.get("nff_list"):
        return cmd + ["--nff-list", join(m["nff_list"])]
    return cmd + ["--only-nff5" if "fd_pdga_nff5" in row else "--skip-nff5"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("endpoint", type=Path)
    parser.add_argument(
        "--device", choices=["numpy", "cuda", "torch-cpu"], default="cuda"
    )
    parser.add_argument("--output", type=Path, default=Path("replay.json"))
    parser.add_argument(
        "--run", action="store_true", help="Run locally. Without this flag, print only."
    )
    a = parser.parse_args()
    row = json.loads(a.endpoint.read_text())
    output = a.output
    cmd = command(row, a.device, output)
    print(shlex.join(cmd), flush=True)
    if a.run:
        if output.resolve().is_relative_to(
            (Path(__file__).parent / "results").resolve()
        ):
            parser.error("Choose an output outside the archived results")
        output.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
