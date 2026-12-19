"""Replay and compare Lihm et al., arXiv:2505.20116v2, Fig. 4(a,b).

To regenerate the JSON, use python -m gpu_fd_parquet.lihm_fig4 /path/to/2505.20116v2.pdf.
Use the exact PDF from https://arxiv.org/pdf/2505.20116v2.
Only extraction requires PyMuPDF. Solver runs require NumPy and the JSON.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

REFERENCE = Path(__file__).with_suffix(".json")
PDF_HASH = "ec10f7a29c759f1a7883c0f2e78f6eb422954e0e730b2cf71502a001aa00031e"
K = {"N": (1.47, 1.47), "HS": (2.26, 0.88), "AN": (3.04, 0.49)}


def _bilinear(grid, k):
    """Periodic bilinear interpolation from [0,2π)^2, first axis kx."""
    n = grid.shape[0]
    xy = np.asarray(k) * (n / (2 * np.pi))
    ij = np.floor(xy).astype(np.int64)
    x, y = xy - ij
    i, j = ij % n
    a, b = (ij + 1) % n
    return (1 - x) * ((1 - y) * grid[i, j] + y * grid[i, b]) + x * (
        (1 - y) * grid[a, j] + y * grid[a, b]
    )


def _fourier(grid, k):
    """Periodic interpolation, sharing the Nyquist weight between ±n/2."""
    n = grid.shape[0]
    modes = np.fft.fftfreq(n) * n
    phase = np.exp(1j * np.outer(k, modes))
    if n % 2 == 0:
        phase[:, n // 2] = phase[:, n // 2].real
    coeff = np.fft.fft2(grid, axes=(0, 1)) / n**2
    return np.einsum("x,y,xy...->...", phase[0], phase[1], coeff).real


def compare_fig4(sigma_k_box):
    """Score Eq. 8 Σ[kx,ky,ν] in the paper's units, only for the Wu point."""
    ref = json.loads(REFERENCE.read_text())
    n, ny, nv = sigma_k_box.shape
    if n != ny or nv < 4 or nv % 2:
        raise ValueError("Fig. 4 comparison needs a square mesh and ±πT, ±3πT")
    grid = np.asarray(sigma_k_box.imag[:, :, nv // 2 : nv // 2 + 10], dtype=np.float64)
    curves = np.stack([_fourier(grid, k) for k in K.values()])
    linear = np.stack([_bilinear(grid, k) for k in K.values()])
    target = np.array([ref["pdga"][key] for key in K])[:, : curves.shape[1]]
    delta = curves[:, 0] - curves[:, 1]
    delta_ref = target[:, 0] - target[:, 1]
    out = {
        "momentum_rad": K,
        "interpolation": "periodic Fourier",
        "im_sigma": {key: vals.tolist() for key, vals in zip(K, curves)},
        "delta_sigma": dict(zip(K, delta.tolist())),
        "delta_sigma_bilinear": dict(zip(K, (linear[:, 0] - linear[:, 1]).tolist())),
        "delta_sigma_ref": dict(zip(K, delta_ref.tolist())),
        "hierarchy": bool(delta[2] < delta[1] < 0 < delta[0]),
        "im_sigma_mae": float(np.mean(np.abs(curves - target))),
        "im_sigma_max_abs_error": float(np.max(np.abs(curves - target))),
        "delta_sigma_max_abs_error": float(np.max(np.abs(delta - delta_ref))),
    }
    # Score panel (b) only at coincident grid points. Exclude saturated colors.
    common = int(np.gcd(n, 48))
    if common >= 4:
        i = np.arange(common)
        j = np.minimum(i, common - i) * (48 // common)
        target_map = np.array(ref["delta_sigma_quadrant"])[np.ix_(j, j)]
        pred = (grid[:, :, 0] - grid[:, :, 1])[:: n // common, :: n // common]
        use = target_map < 0.99
        out["map_n_used"] = int(np.sum(use))
        out["map_mae"] = float(np.mean(np.abs(pred - target_map)[use]))
    return out


def _extract(pdf):
    import fitz

    if hashlib.sha256(pdf.read_bytes()).hexdigest() != PDF_HASH:
        raise ValueError("Vector paths and raster IDs apply to arXiv:2505.20116v2 only")
    doc = fitz.open(pdf)
    page = doc[3]
    paths = page.get_drawings()
    # Panel (a) y ticks and shared x ticks underneath (c).
    y = [
        p["rect"].y0
        for p in paths
        if abs(p["rect"].x0 - 347.3555) < 0.01
        and abs(p["rect"].width - 2.974) < 0.01
        and p["rect"].y0 < 358
    ]
    y0, y1, y2 = sorted(y)
    x = [
        p["rect"].x0
        for p in paths
        if abs(p["rect"].y0 - 429.690) < 0.01
        and abs(p["rect"].height - 2.974) < 0.01
        and p["rect"].x0 < 445
    ]
    x0, x1, x2 = sorted(x)
    assert abs(y1 - (y2 + y0) / 2) < 0.001 and abs(x1 - (x2 + x0) / 2) < 0.001
    result = {
        "source": "https://arxiv.org/pdf/2505.20116v2",
        "sha256": PDF_HASH,
        "panel": "4(a,b)",
        "momentum_rad": K,
        "pdga": {},
        "diagmc": {},
    }
    colors = {
        (117, 112, 179): "N",
        (27, 158, 119): "HS",
        (217, 95, 2): "AN",
        (0, 0, 0): "dmft",
    }
    for i, p in enumerate(paths):
        if (
            p["type"] != "s"
            or len(p["items"]) not in (12, 22)
            or abs(p["rect"].x0 - 352.280) > 0.01
            or p["rect"].y1 > 358
        ):
            continue
        key = colors[tuple(round(c * 255) for c in p["color"])]
        values = []
        for j, (_, point, _) in enumerate(p["items"][:10]):
            # Verify each line vertex against the center of its independent marker.
            r = paths[i + 1 + j]["rect"]
            assert (
                np.max(
                    np.abs([(r.x0 + r.x1) / 2 - point.x, (r.y0 + r.y1) / 2 - point.y])
                )
                < 0.001
            )
            assert (
                abs((point.x - x0) * 10 / (x2 - x0) - (2 * j + 1) * np.pi / 5) < 0.0001
            )
            values.append(round(-1 - 0.8 * (point.y - y1) / (y2 - y0), 5))
        if key == "dmft":
            result[key] = values
        else:
            result["pdga" if p["dashes"].startswith("[]") else "diagmc"][key] = values

    # Embedded pixels precede vector overlays. Read centers of the 48x48 cells,
    # with the -π and π boundary cell split between the two edges of the image.
    def rgb(xref):
        img = fitz.Pixmap(doc, xref)
        return np.frombuffer(img.samples, np.uint8).reshape(img.height, img.width, 3)

    image, bar = rgb(1505), rgb(1507)[:, 0].astype(np.float64)
    assert image.shape == (285, 285, 3) and len(bar) == 600
    idx = np.rint(285 * ((np.arange(48) + 24) % 48) / 48).astype(int)
    colors = image[284 - idx[None, :], idx[:, None]]
    assert np.array_equal(colors, colors.transpose(1, 0, 2))
    assert np.array_equal(colors, colors[(-np.arange(48)) % 48])
    # Map RGB to the midpoint of all nearest positions on the published colorbar.
    colors = colors[:25, :25]
    dist = np.sum((colors[:, :, None, :] - bar) ** 2, axis=-1)
    assert np.max(np.min(dist, axis=-1)) <= 16
    nearest = dist == np.min(dist, axis=-1, keepdims=True)
    delta = np.average(
        np.broadcast_to(1 - 0.002 * (np.arange(600) + 0.5), nearest.shape),
        axis=-1,
        weights=nearest,
    )
    for key, k in K.items():
        first, second = result["pdga"][key][:2]
        j = np.minimum(np.arange(48), 48 - np.arange(48))
        panel = delta[np.ix_(j, j)]
        assert abs(first - second - _bilinear(panel, k)) < 0.01
        assert abs(first - second - _fourier(panel[::3, ::3], k)) < 0.005
    result["delta_sigma_quadrant"] = delta.round(3).tolist()
    return result


if __name__ == "__main__":
    import sys

    result = _extract(Path(sys.argv[1]))
    Path("lihm_fig4.json").write_text(json.dumps(result) + "\n")
