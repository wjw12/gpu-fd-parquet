"""Five-form-factor Hubbard example with one fixed bath level."""

import numpy as np
from gpu_fd_parquet import (
    CompactTU,
    FDParquet2DTU,
    FreqBox,
    Impurity,
    complete_reference,
    get_backend,
)


def solve(device="numpy"):
    bk = get_backend(device)
    box = FreqBox(beta=2.0, niw=3, niv=4)
    imp = Impurity(u=2.0, mu=0.85, beta=box.beta, ligands=[(0.0, 0.5)])
    ref = complete_reference(imp, box, bk)
    k = np.cos(2 * np.pi * np.arange(4) / 4)
    ek = -0.5 * (k[:, None] + k) + 0.2 * np.outer(k, k)
    lattice = FDParquet2DTU(ek, imp.siw, imp.mu, box, ref, n_ff=5, backend=bk)
    result, vertices = CompactTU(lattice).solve(rel_tol=1e-10, log=None)
    chi = lattice.physical_susceptibilities(vertices)["chi_M"]
    pairing = lattice.pairing_analysis(vertices)
    return {
        "residual_norm": result.residual_norm,
        "chi_M_pi_pi": float(chi[2, 2, box.niw].real),
        "chi_d": pairing["chi_S_pp"]["d_x2-y2"],
        "lambda_d": pairing["lambda_d_x2_y2"],
    }


if __name__ == "__main__":
    print(solve())
