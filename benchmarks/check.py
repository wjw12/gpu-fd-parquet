"""Check recorded endpoints and classify them separately from paper agreement."""

import argparse
import json
import math
from pathlib import Path

from gpu_fd_parquet.benchmark import LIHM2026_TABLE_S2

ROOT = Path(__file__).parent / "results"


def inspect(data):
    if "form_factor_convergence" in data:
        return inspect(data["form_factor_convergence"])
    if not data.get("triplet_bubble", "").startswith("+GG/"):
        raise ValueError("Unknown triplet convention")
    if "model" not in data:
        if data["precision"] != "complex128" or not (
            data["converged"]
            and data["steps"][-1]["lam"] == 1
            and data["rel_phi"] < 1e-6
            and data["delta_sigma"] < 2e-5
            and data["eq8_local_error"] < 1e-9
            and abs(data["raw"]["density_dyson"] - data["dmft"]["n_imp"]) < 1e-5
        ):
            raise ValueError("Unconverged reference calculation")
        measured = {**data["eq8_fixed_density"], **data["s29"]}
        errors = {
            k: measured[k] / v - 1
            for k, v in LIHM2026_TABLE_S2["fd_pdga_eq8_published"].items()
        }
        fig = data["fig4"]
        numerical = (
            data["s29"]["chi_M_min"] > 0
            and data["raw_causality"]["max_im"] < 0
            and data["eq8_causality"]["max_im"] < 0
        )
        score = (
            numerical
            and data["niv"] >= 10
            and max(map(abs, errors.values())) < 0.05
            and fig["hierarchy"]
            and fig["im_sigma_max_abs_error"] < 0.05
        )
        if numerical != data["numerical_gate"] or score != data["reproduction_gate"]:
            raise ValueError("Inconsistent application of reproduction thresholds")
        return [("S29", numerical, "paper pass" if score else "paper fail")]
    m = data["model"]
    expected_nffs = m.get("nff_list") or (
        [1] if m.get("skip_nff5") else [5] if m.get("only_nff5") else [1, 5]
    )
    rows = []
    for nf in [1, 5, 9, 13]:
        d = data.get(f"fd_pdga_nff{nf}")
        if d is None:
            if nf in expected_nffs:
                raise ValueError(f"Incomplete checkpoint: missing Nff={nf}")
            continue
        h = d["outer_history"][-1]
        if not (
            data["dtype"] == "complex128"
            and d["converged"]
            and h["steps"][-1]["lam"] == 1
            and d["rel_residual_norm"] < 1e-4
            and d["c4_err_chi_M"] < 1e-8
            and d["eq8_local_error"] < 1e-9
            and d["chi_M_pi_pi"] > 0
        ):
            raise ValueError("Failed vertex or symmetry check")
        if m["coupled"] and (
            not h["delta_sigma"] < 1e-5
            or not (0 <= d["density_error"] < 1e-6)
            or not abs(d["density_solver"] - m["n_target"]) < 1e-6
        ):
            raise ValueError("Failed joint residual")
        if nf > 1 and not (
            math.isfinite(d["lambda_d"])
            and abs(d["lambda_d_imag"]) < 1e-4
            and d["lambda_d_from_F_err"] < 1e-4
            and d["chi_d"] > 0
        ):
            raise ValueError("Failed pairing check")
        positive = min(d["min_static_chi_M"], d["min_static_chi_D"]) >= 0
        causal = max(d["max_im_sigma_raw"], d["max_im_sigma_eq8"]) < 0
        if positive != d["positive_static_response"] or causal != d["causal_matsubara"]:
            raise ValueError("Inconsistent classification")
        note = (
            f"lambda_d={d['lambda_d']:.7f}" if nf > 1 and causal and positive else ""
        )
        rows.append((f"ff={nf}", positive and causal, note))
    if not rows:
        raise ValueError("Missing parquet endpoint")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="*", type=Path)
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail on a flagged endpoint or a missed reproduction threshold",
    )
    opts = parser.parse_args()
    files = opts.files or sorted(ROOT.glob("*.json"))
    if not files:
        parser.error("No results found")
    failed = False
    for path in files:
        data = json.loads(path.read_text())
        for kind, ok, note in inspect(data):
            print(path.name, kind, "checks pass" if ok else "flagged", note)
            failed |= not ok or note == "paper fail"
    if opts.strict and failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
