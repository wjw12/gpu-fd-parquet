"""Regenerate the manuscript figures from the solver basis and archived results.

uv run --extra plots python paper/make_figures.py
uv run --extra plots python paper/diagnostics.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from gpu_fd_parquet import build_square_form_factors

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "benchmarks" / "results"
OUT = Path(__file__).resolve().parent / "figures"
BLUE, ORANGE = "#257de0", "#f47230"
INK, GRAY = "#191919", "#666666"
plt.rcParams.update(
    {
        "font.size": 8.5,
        "mathtext.fontset": "cm",
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": GRAY,
        "axes.linewidth": 0.7,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": "#e6e6e6",
        "grid.linewidth": 0.6,
        "legend.frameon": False,
        "lines.linewidth": 1.5,
        "lines.markersize": 4.5,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    }
)


def panel_label(ax, text):
    ax.text(-0.02, 1.03, text, transform=ax.transAxes, fontweight="bold", ha="right")


def form_factors():
    """Show the real-space displacements retained in each nested TU basis."""
    fig, axes = plt.subplots(1, 4, figsize=(6.4, 1.3), gridspec_kw={"wspace": 0.48})
    previous = set()
    shells = ("Onsite", "Nearest neighbors", "Diagonal neighbors", "Third neighbors")
    for ax, nf, shell in zip(axes, (1, 5, 9, 13), shells):
        bonds, _, _ = build_square_form_factors(nk=16, n_ff=nf)
        ax.set(aspect="equal", xlim=(-2.28, 2.28), ylim=(-2.28, 2.28))
        ax.set_axis_off()
        for i in range(-2, 3):
            ax.plot([-2, 2], [i, i], color="#ced4da", lw=0.55)
            ax.plot([i, i], [-2, 2], color="#ced4da", lw=0.55)
        for x, y in bonds:
            new = (x, y) not in previous
            color = "#ce5419" if new else "#235a99"
            ax.plot([0, x], [0, y], color=color, lw=1.2, zorder=3)
            ax.plot(x, y, "s" if new else "o", color=color, ms=6.5,
                    mec="white", mew=0.65, zorder=4)
        ax.set_title(rf"$N_{{\rm ff}}={nf}$", fontsize=10, pad=3)
        ax.text(0.5, -0.08, shell, ha="center", va="top", transform=ax.transAxes)
        previous = set(bonds)
    fig.savefig(OUT / "form_factors.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def scans():
    def load(pattern, nf):
        out = []
        for f in RESULTS.glob(pattern):
            r = json.loads(f.read_text())
            d = r[f"fd_pdga_nff{nf}"]
            assert d["converged"] and d["causal_matsubara"] and d["positive_static_response"]
            out.append((r["model"]["beta"], r["model"]["n_target"], r["model"]["u"], r["model"]["niw"], d))
        return out

    nff5 = load("ed-joint-*-k16-f5-8-16.json", 5) + load("ed-joint-*-k16-f5-12-20.json", 5)
    nff9 = load("ed-joint-*-k16-f5-9-8-16.json", 9)
    suite = json.loads((RESULTS / "preprint_suite_h100.json").read_text())["form_factor_convergence"]
    nff9.append((5.0, 0.96, 4.5, 8, suite["fd_pdga_nff9"]))
    nff13 = load("ed-joint-*-k16-f13-8-16.json", 13)

    def split(d):
        an, n = d["im_sigma_raw_an_nod"]
        return n - an

    values = {
        "lambda_d": lambda d: d["lambda_d"],
        "chi_M_pi_pi": lambda d: d["chi_M_pi_pi"],
        "split": split,
    }
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.3), gridspec_kw={"wspace": 0.45})
    for ax, key in zip(axes, values):
        for beta, color in ((5.0, BLUE), (10.0, ORANGE)):
            for rows, niw, style, fill, lw in (
                (nff5, 8, "-o", color, 1.5),
                (nff5, 12, "-o", "white", 0.9),
                (nff9, 8, "--s", color, 1.5),
                (nff13, 8, ":^", color, 1.5),
            ):
                pts = sorted(
                    (u, values[key](d)) for b, n, u, w, d in rows if b == beta and n == 0.96 and w == niw
                )
                u, y = np.array(pts).T
                ax.plot(u, y, style, color=color, mfc=fill, lw=lw)
        ax.set_xlabel("$U/t$")
        ax.set_xlim(1.8, 5.0)
    axes[0].set_ylabel(r"$\lambda_d$")
    axes[1].set_ylabel(r"$t\chi_M(\pi,\pi)$")
    axes[1].set_yscale("log")
    axes[1].set_yticks([1, 2, 5, 10], ["1", "2", "5", "10"])
    axes[2].set_ylabel(r"$t^{-1}$(Im$\,\Sigma_{\rm N}-$Im$\,\Sigma_{\rm AN}$)")
    axes[2].set_yticks([0, 0.05, 0.1, 0.15])
    handles = [
        plt.Line2D([], [], color=BLUE, lw=6, label=r"$T=0.2t$"),
        plt.Line2D([], [], color=ORANGE, lw=6, label=r"$T=0.1t$"),
        plt.Line2D([], [], color=GRAY, marker="o", label=r"$N_{\rm ff}=5$, 8/16"),
        plt.Line2D([], [], color=GRAY, marker="o", mfc="white", lw=0.9, label=r"$N_{\rm ff}=5$, 12/20"),
        plt.Line2D([], [], color=GRAY, marker="s", ls="--", label=r"$N_{\rm ff}=9$, 8/16"),
        plt.Line2D([], [], color=GRAY, marker="^", ls=":", label=r"$N_{\rm ff}=13$, 8/16"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=6, bbox_to_anchor=(0.5, -0.2),
               handlelength=2.0, columnspacing=1.2, fontsize=7.5)
    for ax, label in zip(axes, "abc"):
        panel_label(ax, f"({label})")
    fig.savefig(OUT / "scans.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def reference():
    source = json.loads((ROOT / "src" / "gpu_fd_parquet" / "lihm_fig4.json").read_text())
    runs = [json.loads((RESULTS / f"s29-k48-q15-{b}.json").read_text()) for b in ("12-20", "32-48")]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.3), sharey=True, gridspec_kw={"wspace": 0.12})
    titles = {"N": "Node", "HS": "Hot spot", "AN": "Antinode"}
    for ax, key in zip(axes, ["N", "HS", "AN"]):
        j = np.arange(10)
        for d, color, marker in zip(runs, (BLUE, ORANGE), ("o", "s")):
            ax.plot(j, d["fig4"]["im_sigma"][key], marker=marker, color=color, ms=3.5,
                    label=f"This work, {d['niw']}/{d['niv']}")
        ax.plot(j, source["pdga"][key], "o", mfc="none", mec=INK, ms=7, mew=1.0,
                label="Lihm et al., fd-pD$\\Gamma$A")
        ax.plot(j, source["diagmc"][key], "x", color=INK, ms=5, mew=1.0, label="DiagMC")
        ax.set_title(titles[key], fontsize=8.5, loc="left")
        ax.set_xlabel("Matsubara index $j$")
        ax.set_xticks([0, 3, 6, 9])
    axes[0].set_ylabel(r"Im $\Sigma_8(\mathbf{k}, i\nu_j)/t$")
    axes[2].legend(loc="lower right", fontsize=7, handlelength=1.4)
    fig.savefig(OUT / "reference.pdf", metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    form_factors()
    scans()
    reference()
