"""Direct w2dynamics HDF5 loader (1p-data.hdf5 + g4iw_sym.hdf5) for gpu-fd-parquet."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from gpu_fd_parquet.fd_parquet import FreqBox, extract_local_vertices_from_g2

try:
    import h5py  # type: ignore

    HAS_H5PY = True
except ImportError:
    h5py = None  # type: ignore
    HAS_H5PY = False


def load_w2dyn_checkpoint(
    folder: str | Path,
    fname_1p: str = "1p-data.hdf5",
    fname_2p: str = "g4iw_sym.hdf5",
    ineq: int = 1,
    orb: int = 0,
    niw: int | None = None,
    niv: int | None = None,
) -> dict:
    """Load 1p Green's function, self-energy, and 2p symmetrized vertices from w2dynamics HDF5.

    Extracts orbital `orb` of inequivalent atom `ineq` (e.g., Cu d_{x2-y2} orb=0 of ineq=1)
    and constructs the full local vertex dictionary ready for FDParquet2DTU.
    """
    if not HAS_H5PY:
        raise RuntimeError("h5py is required to load w2dynamics HDF5 files.")

    folder = Path(folder)
    with h5py.File(folder / fname_1p, "r") as f1:
        beta = float(f1[".config"].attrs["general.beta"])
        mu = float(f1["dmft-last/mu/value"][()])
        grp = f1[f"dmft-last/ineq-{ineq:03d}"]
        giw_raw = np.asarray(
            grp["giw/value"][()], dtype=np.complex128
        )  # [nd, 2, 2*niv_1p]
        siw_raw = np.asarray(grp["siw/value"][()], dtype=np.complex128)
        # Spin-average
        giw_1p = 0.5 * (giw_raw[orb, 0, :] + giw_raw[orb, 1, :])
        siw_1p = 0.5 * (siw_raw[orb, 0, :] + siw_raw[orb, 1, :])
        niv_1p = len(giw_1p) // 2

    with h5py.File(folder / fname_2p, "r") as f2:
        ineq_grp = f2[f"ineq-{ineq:03d}"]
        # Determine available bosonic frequencies (stored as 00000 .. 000{2*niw_file})
        w_keys_d = sorted(ineq_grp["dens"].keys())
        niw_file = (len(w_keys_d) - 1) // 2
        # Check orbital component key (00001 for 1-orbital, or diagonal orb index)
        comp_key = sorted(ineq_grp["dens"][w_keys_d[0]].keys())[0]
        sample = np.asarray(ineq_grp["dens"][w_keys_d[0]][comp_key]["value"][()])
        niv_file = sample.shape[0] // 2

        niw_use = niw_file if niw is None else min(niw, niw_file)
        niv_use = niv_file if niv is None else min(niv, niv_file)

        g2_d = np.zeros(
            (2 * niw_use + 1, 2 * niv_use, 2 * niv_use), dtype=np.complex128
        )
        g2_m = np.zeros_like(g2_d)
        v_sl = slice(niv_file - niv_use, niv_file + niv_use)
        for m_idx, m in enumerate(range(-niw_use, niw_use + 1)):
            w_key = f"{m + niw_file:05d}"
            # DGAmore symmetrize stores transposed [v', v] -> .T gives [v, v']
            g2_d[m_idx] = np.asarray(
                ineq_grp["dens"][w_key][comp_key]["value"][()], dtype=np.complex128
            ).T[v_sl, v_sl]
            g2_m[m_idx] = np.asarray(
                ineq_grp["magn"][w_key][comp_key]["value"][()], dtype=np.complex128
            ).T[v_sl, v_sl]

    # Build Matsubara interpolation functions on the 1p grid with exact 1/(i nu) high-frequency tail
    def _eval_on_vn(arr_1p: np.ndarray, vn: np.ndarray, is_green: bool) -> np.ndarray:
        n_int = np.rint((vn * beta / np.pi - 1.0) * 0.5).astype(np.int64)
        idx = n_int + niv_1p
        out = np.empty_like(vn, dtype=np.complex128)
        in_rng = (idx >= 0) & (idx < 2 * niv_1p)
        out[in_rng] = arr_1p[idx[in_rng]]
        if not np.all(in_rng):
            if is_green:
                out[~in_rng] = 1.0 / (1j * vn[~in_rng])
            else:
                # Constant Hartree tail from outermost stored point
                out[~in_rng] = arr_1p[-1].real
        return out

    g_fn = lambda vn: _eval_on_vn(giw_1p, np.asarray(vn, dtype=np.float64), True)
    s_fn = lambda vn: _eval_on_vn(siw_1p, np.asarray(vn, dtype=np.float64), False)

    box = FreqBox(beta=beta, niw=niw_use, niv=niv_use)
    ref = extract_local_vertices_from_g2(g_fn, g2_d, g2_m, box)
    return {
        "beta": beta,
        "mu": mu,
        "box": box,
        "ref": ref,
        "g_fn": g_fn,
        "s_fn": s_fn,
    }
