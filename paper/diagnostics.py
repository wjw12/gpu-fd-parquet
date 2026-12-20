"""Compare the converged B1g pairing kernels and plot the magnetic vertex.

Run 'uv run --extra plots python paper/diagnostics.py' after modal_physics.py.
All interaction swaps are within a single frequency box and the common
even-frequency cos(kx)-cos(ky) subspace of the five- and nine-term bases.
"""
from itertools import product
from pathlib import Path
import json
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "benchmarks" / "results"
OUT = ROOT / "paper" / "figures"


def decode(x):
    return np.array(x["re"]) + 1j * np.array(x["im"])


def read(file):
    data = json.loads(file.read_text())
    rows = {}
    for nf in data["model"]["nff_list"]:
        row = data[f"fd_pdga_nff{nf}"]
        assert row["converged"] and row["causal_matsubara"] and row["positive_static_response"]
        assert row["rel_residual_norm"] < 1e-8 and row["density_error"] < 1e-6
        diag = row["diagnostics"]
        assert diag["split_error"] < 1e-7
        pair = diag.get("pairing")
        if nf > 1:
            assert pair["relative_matrix_error"] < 1e-6 and pair["eigenvalue_error"] < 1e-6
            assert max(map(abs, pair["parts_imag"].values())) < 1e-6
        rows[nf] = row
    return data["model"], rows


def mixed(rows):
    """Largest eigenvalue after independently selecting V_M, V_D and Pi."""
    ks = {i: rows[i]["diagnostics"]["pairing"] for i in (5, 9)}
    values = {}
    for m, d, p in product(ks, repeat=3):
        V = decode(ks[m]["V"]["M"]) + decode(ks[d]["V"]["D"])
        eig = np.linalg.eigvals(V @ decode(ks[p]["Pi"]))
        leading = eig[eig.real.argmax()]
        assert abs(leading.imag) < 1e-6
        values[m, d, p] = float(leading.real)
    for i in ks:
        assert abs(values[i, i, i] - rows[i]["lambda_d"]) < 1e-6
    return values


def report(file):
    model, rows = read(file)
    print(file.name)
    for nf, r in rows.items():
        diag = r["diagnostics"]
        pair = diag.get("pairing", {})
        print(nf, "lambda", r.get("lambda_d"), "M,D", pair.get("lambda_parts"),
              "Hedin N,AN", diag["re_hedin_N"], diag["re_hedin_AN"],
              "split", diag["split_parts"])
        print("split magnetic Q, w0", diag["magnetic_split_q"][model["nk"]//2][model["nk"]//2],
              diag["magnetic_split_w"][model["niw"]])
    if 5 not in rows or 9 not in rows:
        return
    vals = mixed(rows)
    print("Mixed (M,D,Pi)", {key: round(z, 6) for key, z in vals.items()})
    dm = [r["diagnostics"]["pairing"]["lambda_parts"]["M"] for r in (rows[5], rows[9])]
    print("Magnetic share of net projected change",
          (dm[1] - dm[0]) / (rows[9]["lambda_d"] - rows[5]["lambda_d"]))
    for index, name in enumerate(("M", "D", "Pi")):
        changes = []
        for key in vals:
            if key[index] == 5:
                end = list(key)
                end[index] = 9
                changes.append(vals[tuple(end)] - vals[key])
        print(name, "change over all backgrounds", min(changes), max(changes))


def save(fig, name):
    from make_figures import plt

    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", dpi=300, metadata={"CreationDate": None})
    fig.savefig(OUT / f"{name}.png", dpi=260)
    plt.close(fig)


def vertex_field(row, nk, nf, resolution=256):
    """Evaluate exactly the retained Fourier series, checking the original mesh."""
    from gpu_fd_parquet import build_square_form_factors

    diag = row["diagnostics"]
    assert resolution % nk == 0
    coeff = decode(diag["hedin_coeff"])
    _, _, fk = build_square_form_factors(resolution, nf)
    field = np.einsum("l,lxy->xy", coeff, fk)
    step = resolution // nk
    np.testing.assert_allclose(field[::step, ::step], decode(diag["hedin_box"]), atol=1e-12, rtol=0)
    # At N and AN the nearest-neighbor sum vanishes. The diagonal and
    # third-neighbor harmonics have N minus AN values of 2 and -4.
    diagonal = 2 * coeff[5].real if nf >= 9 else 0.
    third = -4 * coeff[9].real if nf >= 13 else 0.
    diff = diag["re_hedin_N"] - diag["re_hedin_AN"]
    np.testing.assert_allclose(diagonal + third, diff, atol=1e-12)
    print(f"Nff={nf}: N-AN = {diagonal:.6f} (diagonal) + {third:.6f} (third) = {diff:.6f}")
    return np.pad(np.fft.fftshift(field.real).T, ((0, 1), (0, 1)), mode="wrap")


def vertex_figure(model, rows):
    """Compare the two nonconstant vertices along a path and over the zone."""
    from make_figures import plt
    from matplotlib import patheffects
    from matplotlib.colors import TwoSlopeNorm

    fields = {n: vertex_field(rows[n], model["nk"], n) for n in (1, 5, 9, 13)}
    # Field indexing is [ky,kx]. Follow Gamma -> AN -> N -> Gamma, with
    # abscissa proportional to arc length in k space. All corners are on-grid.
    mid = (fields[9].shape[0] - 1) // 2
    u = np.arange(mid + 1)
    v = np.arange(1, mid // 2 + 1)
    ix = np.r_[mid + u, 2*mid - v, mid + mid//2 - v]
    iy = np.r_[mid + 0*u, mid + v, mid + mid//2 - v]
    x = np.r_[0., np.cumsum(np.hypot(np.diff(ix), np.diff(iy))) / mid]
    corners = [0, mid, mid + mid//2, 2*mid]
    s = x[corners]
    fig = plt.figure(figsize=(7.3, 2.48))
    a = fig.add_axes([.08, .21, .45, .68])
    b = fig.add_axes([.636, .21, .68 * 2.48/7.3, .68])
    cb = fig.add_axes([.884, .21, .013, .68])
    for ax, title in [(a, "(a)  Magnetic vertex"), (b, "(b)  Difference (13 − 9)")]:
        ax.grid(False)
        ax.set_title(title, loc="left", pad=7, fontsize=9, fontweight="bold")
        ax.tick_params(length=2.7, pad=3)
    a.grid(axis="y", lw=.5)
    for val in s[1:3]:
        a.axvline(val, lw=.7, color="#92979b", ls=":")
    for n, color, ls in [(9, "#175e9e", "--"), (13, "#bc481e", "-")]:
        curve = fields[n][iy, ix]
        diag = rows[n]["diagnostics"]
        np.testing.assert_allclose(curve[corners[1:3]], [diag["re_hedin_AN"], diag["re_hedin_N"]],
                                   rtol=0, atol=1e-12)
        a.plot(x, curve, color=color, ls=ls, lw=1.65, label=rf"$N_{{\rm ff}}={n}$")
    a.set(xlim=(s[0], s[-1]), ylim=(.71, .81), yticks=[.72, .74, .76, .78, .80])
    a.set_xticks(s, [r"$\Gamma$", "Antinode", "Node", r"$\Gamma$"])
    a.set_ylabel(r"$\mathrm{Re}\,\lambda_M^{\rm box}(\mathbf{k})$", labelpad=3)
    a.legend(loc="lower right", fontsize=8.5, borderaxespad=.2, handlelength=2.6,
             handletextpad=.6, labelspacing=.36, frameon=True, edgecolor="none", framealpha=1)

    diff = fields[13] - fields[9]
    q = np.linspace(-1, 1, len(diff))
    norm = TwoSlopeNorm(vmin=-.03, vcenter=0, vmax=.03)
    assert np.abs(diff).max() <= norm.vmax
    im = b.pcolormesh(q, q, diff, cmap="RdBu_r", norm=norm, shading="nearest", rasterized=True)
    b.set(xlim=(-1, 1), ylim=(-1, 1), aspect="equal", xlabel=r"$k_x$", ylabel=r"$k_y$")
    b.xaxis.labelpad = 1
    b.yaxis.labelpad = 1
    ticks = [r"$-\pi$", "0", r"$\pi$"]
    b.set_xticks([-1, 0, 1], ticks)
    b.set_yticks([-1, 0, 1], ticks)
    for spine in b.spines.values():
        spine.set_visible(False)
    # Trace the same path as panel (a), with the names written on the map.
    b.plot(q[ix], q[iy], color="#1a1a1a", lw=1.0,
           path_effects=[patheffects.withStroke(linewidth=2.05, foreground="white")])
    for k, label, offset, ha in [(0, r"$\Gamma$", (-3,-4), "right"),
                                  (mid, "Antinode", (-1,-5), "right"),
                                  (mid+mid//2, "Node", (0,6), "center")]:
        b.annotate(label, (q[ix[k]], q[iy[k]]), xytext=offset, textcoords="offset points",
                   ha=ha, va="bottom" if offset[1]>0 else "top", color="#101010",
                   fontsize=7.8 if k else 9.0,
                   path_effects=[patheffects.withStroke(linewidth=1.8, foreground="white")])
    bar = fig.colorbar(im, cax=cb, ticks=[-.03, -.02, -.01, 0, .01, .02, .03])
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=2.5, pad=2)
    bar.set_label(r"$\Delta\,\mathrm{Re}\,\lambda_M^{\rm box}(\mathbf{k})$", labelpad=3)
    save(fig, "magnetic_vertex")


if __name__ == "__main__":
    for file in sorted(RESULTS.glob("physics-*.json")):
        report(file)
    vertex_figure(*read(RESULTS / "physics-k16-u4.5-b5-n0.96-w8-v16.json"))
