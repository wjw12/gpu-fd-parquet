"""Joint chemical potential, self-energy and vertex on a tiny periodic grid.

A prescribed reference makes this example independent of a bath-fit optimizer.
Supply a converged impurity instead for a dynamical vertex approximation.
"""

import numpy as np
from gpu_fd_parquet import (
    CoupledTU,
    FDParquet2DTU,
    FreqBox,
    Impurity,
    complete_reference,
    get_backend,
)
from gpu_fd_parquet.sc_dyson import compute_filling_from_sigma


def solve(device="numpy"):
    u, n, nk = 2.0, 0.91, 4
    b = FreqBox(beta=2.0, niw=2, niv=3)
    bk = get_backend(device)
    imp = Impurity(u, 0.85, b.beta, ligands=[(0.0, 0.5)])
    ref = complete_reference(imp, b, bk)
    k = np.cos(2 * np.pi * np.arange(nk) / nk)
    ek = -0.5 * (k[:, None] + k[None, :]) + 0.2 * np.outer(k, k)
    lattice = FDParquet2DTU(ek, imp.siw, imp.mu, b, ref, n_ff=5, backend=bk)
    solver = CoupledTU(lattice, imp, u, n)
    result, vertices = solver.solve(rel_tol=1e-10, log=None)

    # The raw self-energy enters the Dyson equation. Replace its local part
    # separately to inspect Eq. (8) without changing the converged state.
    raw = solver.sigma_box
    eq8 = raw - raw.mean(axis=(0, 1)) + imp.siw(b.vn)
    density = compute_filling_from_sigma(ek, raw, u * n / 2, lattice.mu, b.beta, b)
    assert abs(density - n) < 1e-8
    np.testing.assert_allclose(eq8.mean(axis=(0, 1)), imp.siw(b.vn), atol=1e-12, rtol=0)
    return dict(
        mu=lattice.mu,
        density=density,
        residual_norm=result.residual_norm,
        lambda_d=lattice.pairing_analysis(vertices)["lambda_d_x2_y2"],
        im_sigma_an=float(eq8[nk // 2, 0, b.niv].imag),
        im_sigma_n=float(eq8[nk // 4, nk // 4, b.niv].imag),
    )


if __name__ == "__main__":
    print(solve())
