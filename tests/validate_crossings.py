"""Independent momentum sums for TU crossing and a full-grid check of the symmetry reduction.

The 4×4 grid tests bond shifts that wrap around the torus. The 6×6 grid
separately resolves the ±2 shifts. Random complex vertices exercise all
even and odd form factors, including components absent in local ladders.
"""

from __future__ import annotations

import argparse

import numpy as np
from gpu_fd_parquet.backend import get_backend
from gpu_fd_parquet.fd_parquet import (
    FDParquet2DTU,
    FreqBox,
    extract_local_vertices_from_g2,
)
from gpu_fd_parquet.impurity import complete_reference, ed_lehmann


def local_pp_errors(bk):
    """Compare sparse out-of-box sampling with a complete rectangular Lehmann grid."""
    imp = ed_lehmann.Impurity(u=5.6, mu=2.15, beta=5.0, ligands=[(0.5, 1.0)])
    box = FreqBox(imp.beta, 2, 5)
    pad = box.n_v - 1
    ext = FreqBox(imp.beta, box.niw + pad, box.niv)
    gd, gm, _ = imp.g2_dens_magn(ext.niw, ext.niv)
    expected = extract_local_vertices_from_g2(imp.giw, gd, gm, ext)
    result = complete_reference(imp, box, bk)
    errors = {}
    for key in ("f_D", "f_M", "f_S", "f_T"):
        target = expected[key][pad:-pad]
        errors[key] = float(
            np.max(np.abs(result[key] - target)) / np.max(np.abs(target))
        )
    return errors


def solver(nk, n_ff, bk, use_symmetry):
    box = FreqBox(beta=2.0, niw=1, niv=1)
    k = 2 * np.pi * np.arange(nk) / nk
    cx, cy = np.cos(k[:, None]), np.cos(k[None, :])
    ek = -2 * (cx + cy) + 1.2 * cx * cy
    unit = np.ones((box.n_w, box.n_v, box.n_v), dtype=np.complex128)
    ref = dict(
        f_D=unit,
        f_M=-unit,
        f_S=2 * unit,
        f_T=0 * unit,
        pi_ph=0 * unit[..., 0],
        pi_pp=0 * unit[..., 0],
    )
    return FDParquet2DTU(
        ek, lambda v: 0 * v, -0.5, box, ref, n_ff, bk, use_symmetry=use_symmetry
    )


def direct_crossings(sol):
    """Reconstruct the vertex and independently cross and reproject both external legs."""
    nk, nf, box, bk = sol.nk, sol.n_ff, sol.box, sol.bk
    f = sol.fk_np.reshape(nf, -1)
    grid = np.array(list(np.ndindex(nk, nk)))
    q, k, p = grid[:, None, None], grid[None, :, None], grid[None, None, :]

    def index(x):
        return (x[..., 0] % nk) * nk + x[..., 1] % nk

    shape = (nk**2, box.n_w, box.n_v, nf, box.n_v, nf)
    rng = np.random.default_rng(43)
    src = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    src_r = sol._to_bond_realspace(
        bk.asarray(src.reshape(nk**2, box.n_w, sol.M, sol.M))
    )
    # Boson m and fermions v, v' in integer Matsubara units.
    maps = {
        "pb": (k - p, k - q, lambda m, v, vp: (v - vp, v - m)),
        "pp2ph": (k + p - q, p, lambda m, v, vp: (v + vp + 1 - m, vp)),
        "ph2pp": (k + p - q, p, lambda m, v, vp: (v + vp + 1 - m, vp)),
        "pb2pp": (k - p, q - p, lambda m, v, vp: (v - vp, m - vp - 1)),
    }
    errors = {}
    for key, (q_src, p_src, frequencies) in maps.items():
        out = bk.to_numpy(
            sol._from_bond_realspace(sol._project_channel(src_r, key))
        ).reshape(shape)
        expected = np.zeros_like(src)
        indices = (index(q_src), index(k), index(p_src))
        for iw, iv, ip in np.ndindex(box.n_w, box.n_v, box.n_v):
            m, v, vp = iw - box.niw, iv - box.niv, ip - box.niv
            ms, ps = frequencies(m, v, vp)
            if abs(ms) > box.niw or not -box.niv <= ps < box.niv:
                continue
            block = src[:, ms + box.niw, iv, :, ps + box.niv, :]
            full = np.einsum("ak,qab,bp->qkp", f, block, f.conj(), optimize=True)
            expected[:, iw, iv, :, ip, :] = (
                np.einsum("ak,qkp,bp->qab", f.conj(), full[indices], f, optimize=True)
                / nk**4
            )
        errors[key] = float(np.max(np.abs(out - expected)) / np.max(np.abs(expected)))
    return errors


def symmetry_errors(sol):
    """Validate the reduced fixed-point map and metric against explicit full-grid iteration."""
    bk = sol.bk
    full = solver(sol.nk, sol.n_ff, bk, use_symmetry=False)
    x = bk.zeros(sol.state_shape)
    y = bk.zeros(full.state_shape)
    state_error = norm_error = 0.0
    for _ in range(3):
        x = sol.fixed_point_map(x)
        y = full.fixed_point_map(y)
        expanded = sol.sym.expand_state(x)
        state_error = max(state_error, bk.max_abs(expanded - y) / bk.max_abs(y))
        norm_error = max(
            norm_error,
            abs(bk.vdot(x, sol.inner_weights * x).real / bk.norm(y) ** 2 - 1),
        )
    return {"state": state_error, "metric": norm_error}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--device", default="numpy", choices=["numpy", "torch-cpu", "cuda"]
    )
    backend = get_backend(parser.parse_args().device)
    local = local_pp_errors(backend)
    print("Local ED", " ".join(f"{k}={v:.2e}" for k, v in local.items()))
    passed = all(v < 1e-12 for v in local.values())
    for n in (4, 6):
        for nf in (1, 5, 9) if n == 4 else (1, 5, 9, 13):
            reduced = solver(n, nf, backend, use_symmetry=True)
            metrics = {**direct_crossings(reduced), **symmetry_errors(reduced)}
            print(
                f"nk={n} n_ff={nf}",
                " ".join(f"{k}={v:.2e}" for k, v in metrics.items()),
            )
            passed &= all(v < 1e-12 for v in metrics.values())
    raise SystemExit(0 if passed else 1)
