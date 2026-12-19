"""Regenerate manuscript comparisons and paired finite-box controls."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from gpu_fd_parquet.lihm_fig4 import REFERENCE

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "benchmarks" / "results"
DOC = ROOT / "docs"
INK = "#142e47"
BLUE = "#1865af"
RUST = "#bf4e26"
TEAL = "#008574"
plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#b6c2ca",
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.labelcolor": INK,
        "text.color": INK,
        "axes.titlecolor": INK,
        "axes.titleweight": "bold",
        "font.size": 11,
        "legend.frameon": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": "#e5eaee",
        "grid.linewidth": 0.75,
    }
)


def save(fig, name, title, subtitle, labels):
    fig.subplots_adjust(top=0.73, bottom=0.25, left=0.075, right=0.98, wspace=0.27)
    fig.text(0.025, 0.905, title, fontsize=17, weight="bold")
    fig.text(0.025, 0.827, subtitle, fontsize=11)
    fig.legend(handles=labels, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.012))
    fig.savefig(DOC / name, dpi=160, facecolor="white")
    plt.close(fig)


def reference():
    paper = json.loads(REFERENCE.read_text())["pdga"]
    files = sorted(RESULTS.glob("s29-k48-q15-*.json"))
    predictions = [
        json.loads(path.read_text())
        for path in files
        if path.stem.split("-")[-2] in ("12", "32")
    ]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.7), sharey=True)
    for ax, name, label in zip(
        axes, ["N", "HS", "AN"], ["Node", "Hot spot", "Antinode"]
    ):
        handles = []
        for d, color in zip(predictions, [BLUE, RUST]):
            values = d["fig4"]["im_sigma"][name]
            (h,) = ax.plot(
                np.arange(len(values)),
                values,
                "o-",
                lw=1.6,
                color=color,
                ms=4,
                label=f"Solver  {d['niw']}/{d['niv']}",
            )
            handles.append(h)
        (h,) = ax.plot(
            np.arange(10),
            paper[name],
            "o",
            color=INK,
            markerfacecolor="none",
            mew=1.5,
            ms=8,
            label="Lihm et al. · Fig. 4(a)",
        )
        handles.append(h)
        ax.set_title(label, loc="left")
        ax.set_xlabel("Matsubara index  j")
        ax.set_xticks([0, 3, 6, 9])
    axes[0].set_ylabel(r"Im $\Sigma_8(i\nu_j)/t$")
    save(
        fig,
        "fig4.png",
        "Self-energy at the three published momenta",
        "U/t = 5.6    ·    T/t = 0.2    ·    CT-INT    ·    15 × 15 transfers, 48 × 48 fermion momenta    ·    One form factor",
        handles,
    )


def control():
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.7))
    points = []
    for f in RESULTS.glob("ed-joint-*-k16-f5-8-16.json"):
        r = json.loads(f.read_text())
        m, d = r["model"], r["fd_pdga_nff5"]
        if d["converged"] and d["causal_matsubara"] and d["positive_static_response"]:
            points.append((m, d))
    for ax, key, label in zip(
        axes,
        ["lambda_d", "chi_d", "chi_M_pi_pi"],
        [
            r"Pairing eigenvalue  $\lambda_d$",
            r"Pair response  $t\chi_d$",
            r"Magnetic response  $t\chi_M(\pi,\pi)$",
        ],
    ):
        handles = []
        for i, u in enumerate(
            sorted(
                set(
                    m["u"]
                    for m, d in points
                    if m["beta"] == 10 and m["u"] in [2.0, 3.0, 5.6]
                )
            )
        ):
            pts = sorted(
                (1 - m["n_target"], d[key])
                for m, d in points
                if m["u"] == u and m["beta"] == 10
            )
            (h,) = ax.plot(
                *zip(*pts),
                marker="os^"[i],
                color=[BLUE, TEAL, RUST][i],
                ms=7,
                linestyle="none",
                label=f"U/t = {u:g}",
            )
            handles.append(h)
        ax.set_title(label, loc="left", fontsize=12)
        ax.set_xticks([0.04, 0.08, 0.12, 0.16])
        ax.set_xlim(0.03, 0.17)
        ax.set_xlabel("Hole density  1 − n")
        ax.set_ylim(bottom=0)
    save(
        fig,
        "pairing.png",
        "Pairing and magnetism at low temperature",
        "T/t = 0.1    ·    t′/t = −0.3    ·    16 × 16 grid    ·    Five form factors    ·    Two bath levels    ·    Cutoffs 8/16    ·    Accepted endpoints only",
        handles,
    )


def temperature():
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.7))
    for ax, key, label in zip(
        axes,
        ["lambda_d", "chi_d", "chi_M_pi_pi"],
        [
            r"Pairing eigenvalue  $\lambda_d$",
            r"Pair response  $t\chi_d$",
            r"Magnetic response  $t\chi_M(\pi,\pi)$",
        ],
    ):
        handles = []
        for i, (w, v) in enumerate(((8, 16), (12, 20))):
            pts = []
            for beta in (5, 10):
                name = f"ed-joint-b{beta}-n0.96-u4.5-k16-f5-{w}-{v}.json"
                row = json.loads((RESULTS / name).read_text())["fd_pdga_nff5"]
                assert (
                    row["converged"]
                    and row["causal_matsubara"]
                    and row["positive_static_response"]
                )
                pts.append(row[key])
            bars = ax.bar(
                np.arange(2) + 0.36 * (i - 0.5),
                pts,
                0.32,
                color=[BLUE, TEAL][i],
                label=f"Cutoffs  {w}/{v}",
            )
            ax.bar_label(
                bars,
                padding=4,
                fmt="%.3f" if key != "chi_M_pi_pi" else "%.2f",
                fontsize=10,
            )
            handles.append(bars)
        ax.set_title(label, loc="left", fontsize=12)
        ax.set_xticks([0, 1], labels=["0.2", "0.1"])
        ax.set_xlabel("Temperature  T/t")
        ax.set_ylim(0, ax.get_ylim()[1] * 1.12)
        ax.xaxis.grid(False)
    save(
        fig,
        "temperature.png",
        "Pairing and magnetism on cooling",
        "U/t = 4.5    ·    n = 0.96    ·    t′/t = −0.3    ·    16 × 16 grid    ·    Five form factors    ·    Two bath levels",
        handles,
    )


if __name__ == "__main__":
    temperature()
    reference()
    control()
