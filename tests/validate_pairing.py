#!/usr/bin/env python3
"""Pair normalization, singlet projection and an independent full-vertex check."""

from __future__ import annotations

import argparse

import numpy as np

from validate_stage1 import (
    FDParquet2DTU,
    FreqBox,
    ed_lehmann,
    extract_local_vertices_from_g2,
    get_backend,
    make_square_ek,
)


def separable_pair(bk, n_ff):
    """For I_S=-2g d(k)d(k'), lambda=g chi0 and chi=chi0/(1-lambda)."""
    nk, mu = 6, -0.3
    box = FreqBox(beta=3.0, niw=1, niv=4)
    ek = make_square_ek(nk, 1.0, -0.3)
    z = np.zeros((box.n_w, box.n_v, box.n_v), dtype=np.complex128)
    ref = {key: z for key in ("f_D", "f_M", "f_S", "f_T")}
    ref.update(pi_ph=z[..., 0], pi_pp=z[..., 0])
    sol = FDParquet2DTU(ek, np.zeros_like, mu, box, ref, n_ff, bk)

    k = 2 * np.pi * np.arange(nk) / nk
    d = np.cos(k)[:, None] - np.cos(k)[None, :]
    gg = 1.0 / (box.vn[:, None, None] ** 2 + (ek - mu) ** 2)
    chi0 = np.sum(gg * d**2) / (box.beta * nk**2)
    shape = (1, box.n_w, sol.M, sol.M)
    for g in (0.0, 0.7, -0.4, 0.7 + 0.2j):
        # Inject a stronger odd-frequency mode in the same spatial sector.
        # It must be rejected by exchange parity even when g is complex.
        verts = {key: np.zeros(shape, dtype=np.complex128) for key in ("I_S", "F_S")}
        for coupling, parity in (
            (g, np.ones_like(box.vn)),
            (0.8 / chi0, np.sign(box.vn)),
        ):
            kernel = -2.0 * coupling * np.outer(parity, parity)
            verts["I_S"][0, box.niw, 2::n_ff, 2::n_ff] += kernel
            verts["F_S"][0, box.niw, 2::n_ff, 2::n_ff] += kernel / (
                1.0 - coupling * chi0
            )
        pair = sol.pairing_analysis(verts)
        lam = complex(pair["lambda_d_x2_y2"], pair["lambda_d_imag"])
        # A repulsive rank-one kernel has a zero leading eigenvalue.
        expected = g * chi0 if np.real(g) > 0 else 0.0
        np.testing.assert_allclose(
            [
                pair["chi0_pp"]["d_x2-y2"],
                pair["chi_S_pp"]["d_x2-y2"],
                lam,
                pair["lambda_d_from_F_err"],
            ],
            [chi0, (chi0 / (1 - g * chi0)).real, expected, 0.0],
            rtol=0,
            atol=1e-12,
        )
        if n_ff == 13 and np.real(g) > 0:
            # The kernel acts only on cos kx - cos ky, so the gap has no cos 2k part.
            assert np.abs(pair["gap_cos2k_over_cosk"]).max() < 1e-12
    print(f"PASS separable pair, n_ff={n_ff}")


def interacting_pair(bk):
    """At the stage 1b point, compare the fd kernel with the full vertex."""
    box = FreqBox(beta=2.0, niw=3, niv=4)
    aim = ed_lehmann.Impurity(u=2.0, mu=0.85, beta=box.beta, ligands=[(0.0, 0.5)])
    gd, gm, _ = aim.g2_dens_magn(box.niw, box.niv)
    ref = extract_local_vertices_from_g2(aim.giw, gd, gm, box)
    sol = FDParquet2DTU(make_square_ek(4, 0.25, -0.05), aim.siw, 0.85, box, ref, 5, bk)
    result, verts = sol.solve(method="jfnk", tol=1e-10, max_iter=15)
    assert result.converged
    pair = sol.pairing_analysis(verts)
    assert pair["lambda_d_x2_y2"] > 0 and abs(pair["lambda_d_imag"]) < 1e-10
    assert pair["lambda_d_from_F_err"] < 1e-10
    print(
        f"PASS interacting pair, lambda_d={pair['lambda_d_x2_y2']:.9g}, "
        f"full-vertex error={pair['lambda_d_from_F_err']:.2e}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="numpy")
    backend = get_backend(parser.parse_args().device)
    for n_ff in (5, 9, 13):
        separable_pair(backend, n_ff)
    interacting_pair(backend)
