"""Compare the compact solver and independent full-zone fixed point."""

import os

import numpy as np
import pytest
from gpu_fd_parquet import (
    CompactTU,
    FDParquet2DTU,
    FreqBox,
    Impurity,
    complete_reference,
    get_backend,
)
from gpu_fd_parquet.coupled import CoupledTU
from gpu_fd_parquet.sc_dyson import compute_filling_from_sigma


@pytest.mark.parametrize("nf", [1, 5, 9, 13])
def test_full_zone(nf):
    bk = get_backend(os.environ.get("FD_DEVICE", "numpy"))
    b = FreqBox(2.0, 2, 2)
    imp = Impurity(2.0, 0.85, b.beta, ligands=[(0.0, 0.5)])
    ref = complete_reference(imp, b, bk)
    # The (±2, 0) bonds of N_ff=13 alias on a 4x4 grid.
    nk = 8 if nf == 13 else 4
    k = np.cos(2 * np.pi * np.arange(nk) / nk)
    ek = -0.5 * (k[:, None] + k) + 0.2 * np.outer(k, k)
    inputs = (ek, imp.siw, imp.mu, b, ref, nf, bk)
    full = FDParquet2DTU(*inputs, use_symmetry=False)
    reduced = FDParquet2DTU(*inputs)
    direct, expected = full.solve(method="jfnk", tol=1e-10)
    result, actual = CompactTU(reduced).solve(rel_tol=1e-11)
    assert direct.converged and result.converged
    for key in expected:
        np.testing.assert_allclose(actual[key], expected[key], atol=1e-9, rtol=1e-9)
    coupled = CoupledTU(reduced, imp, 2.0, 0.91)
    res, _ = coupled.solve(rel_tol=1e-10)
    assert res.converged
    n = compute_filling_from_sigma(ek, coupled.sigma_box, 0.91, reduced.mu, b.beta, b)
    assert abs(n - 0.91) < 1e-9


def test_pp_spin_contraction():
    """Recombine singlet and triplet ladders and check the unsplit pp equation.

    The outgoing free frequency labels the second spin. In the direct
    up/down equation the next internal leg is at omega-v, or -v here.
    """
    from gpu_fd_parquet import FDParquet0D

    bk = get_backend(os.environ.get("FD_DEVICE", "numpy"))
    b = FreqBox(2.0, 1, 4)
    a = np.random.default_rng(42).normal(size=(b.n_v, b.n_v))
    f = (a + a[::-1, ::-1]) / 2
    bubble = 1 / (1 + b.vn**2) / b.beta
    pivot = np.linalg.solve(np.eye(b.n_v) + f[:, ::-1] * bubble, f)
    z = np.zeros((b.n_w, b.n_v, b.n_v))
    s, t = z.copy(), z.copy()
    s[b.niw], t[b.niw] = f + f[::-1], f - f[::-1]
    ref = dict(f_D=z, f_M=z, f_S=s, f_T=t, pi_ph=z[..., 0], pi_pp=z[..., 0])
    pp = np.broadcast_to(-bubble / 2, z.shape[:2]).copy()
    solver = FDParquet0D(b, ref, z[..., 0], pp, bk, ladder_only=True)
    phi = bk.to_numpy(solver.fixed_point_map(bk.zeros((4, *z.shape))))
    result = f + (phi[2, b.niw] + phi[3, b.niw]) / 2
    np.testing.assert_allclose(result, pivot, rtol=1e-13, atol=1e-13)
