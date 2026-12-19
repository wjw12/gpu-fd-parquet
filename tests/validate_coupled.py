"""Full-zone SDE and directional derivative checks for joint Dyson–parquet Newton."""

from __future__ import annotations

import argparse

import numpy as np
from gpu_fd_parquet.backend import get_backend
from gpu_fd_parquet.coupled import CoupledTU
from gpu_fd_parquet.fd_parquet import FDParquet2DTU, FreqBox, compute_sde_0d
from gpu_fd_parquet.impurity import complete_reference, ed_lehmann
from gpu_fd_parquet.sc_dyson import compute_filling_from_sigma

from validate_compact import invariant_source


def reference_errors(c, z, lam, residual, phi, saved):
    """Build an independent full-momentum solver from the trial self-energy."""
    s, bk, b = c.s, c.bk, c.s.box
    y, ds, dm = c.unpack(z)
    mu = c.mu0 + float(dm)
    width = b.niv + b.niw
    sigma = c.imp.siw((2 * np.arange(-width, width) + 1) * np.pi / b.beta)
    sigma = np.broadcast_to(sigma[:, None, None], (2 * width, s.nk, s.nk)).copy()
    sigma[b.niw : b.niw + b.n_v] += bk.to_numpy(ds)
    trial = FDParquet2DTU(
        s.ek,
        c.imp.siw,
        mu,
        b,
        s._ref_np,
        s.n_ff,
        bk,
        sigma_k_all=sigma,
        use_symmetry=False,
    )
    bubbles = saved[2]
    errors = {}
    for i, name in enumerate(("Pi_ph", "Pi_pp")):
        target = bk.to_numpy(getattr(trial, name))[s.sym.ibz_flat_np, b.niw :]
        errors[name] = np.max(abs(bk.to_numpy(bubbles[i]) - target)) / np.max(
            abs(target)
        )

    verts = {}
    for i, key in enumerate("DMST"):
        I = s.sym.expand_channel(c.expand(y[i]))
        F = getattr(trial, "f_" + key)[None] + I + s.sym.expand_channel(phi[i])
        verts["I_" + key], verts["F_" + key] = bk.to_numpy(I), bk.to_numpy(F)
    raw = trial.compute_sde_2d(c.u, c.density, verts)
    # The coupled iteration subtracts the impurity SDE in the same finite
    # box. Eq. (8), which replaces the lattice momentum mean, is postprocessing.
    local = compute_sde_0d(
        c.u, c.density, c.imp.giw, s._ref_np["f_D"], s._ref_np["f_M"], b
    )
    difference = lam * (raw - local)
    _, rs, rn = c.unpack(residual)
    errors["SDE"] = np.max(abs(bk.to_numpy(rs + ds).transpose(1, 2, 0) - difference))
    sigma_box = sigma[b.niw : b.niw + b.n_v].transpose(1, 2, 0)
    n = compute_filling_from_sigma(s.ek, sigma_box, c.u * c.density / 2, mu, b.beta, b)
    errors["density"] = abs(c.density - n - float(rn))
    return errors


def tangent_errors(c, z, lam, saved):
    """Check each column block separately to prevent a large vertex norm hiding errors."""
    bk, rng = c.bk, np.random.default_rng(72)
    blocks = {"I": slice(c.ny), "Sigma": slice(c.ny, -1), "mu": slice(-1, None)}
    errors = {}
    for name, idx in blocks.items():
        dz = np.zeros(z.shape, dtype=np.complex128)
        dz[idx] = rng.standard_normal(dz[idx].shape) + 1j * rng.standard_normal(
            dz[idx].shape
        )
        if name == "Sigma":
            dz[idx] *= c.balance
        elif name == "mu":
            dz[idx] = c.balance * c.s.nk
        dz = bk.asarray(dz)
        h = 1e-5
        diff = (c.evaluate(z + h * dz, lam)[0] - c.evaluate(z - h * dz, lam)[0]) / (
            2 * h
        )
        tangent = c.tangent(dz, saved)
        # Compare the nontrivial part, excluding -dI and -dSigma.
        if name != "mu":
            tangent, diff = tangent + dz, diff + dz
        errors["J_" + name] = max(
            bk.norm(tangent[sl] - diff[sl]) / max(bk.norm(diff[sl]), 1e-3)
            for sl in blocks.values()
        )
    return errors


def check(s, imp, density, lam):
    c = CoupledTU(s, imp, imp.u, density)
    rng = np.random.default_rng(46)
    z = c.initial(None)
    z[: c.ny] = 0.05 * c.project(s.bk.asarray(invariant_source(s))).reshape(-1)
    ds = rng.standard_normal(c.ns) + 1j * rng.standard_normal(c.ns)
    z[c.ny : -1] = s.bk.asarray(0.03 * c.balance * ds)
    z[-1] = 0.07 * c.balance * s.nk
    r, phi, saved = c.evaluate(z, lam, linearize=True)
    metrics = reference_errors(c, z, lam, r, phi, saved)
    metrics.update(tangent_errors(c, z, lam, saved))
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--device", default="numpy", choices=["numpy", "torch-cpu", "cuda"]
    )
    bk = get_backend(parser.parse_args().device)
    box = FreqBox(beta=2.0, niw=2, niv=3)
    aim = ed_lehmann.Impurity(u=2.0, mu=0.85, beta=box.beta, ligands=[(0.0, 0.5)])
    ref = complete_reference(aim, box, bk)
    passed = True
    for nk, nf, lam in ((4, 1, 0.73), (4, 5, 1.0), (6, 5, 0.73), (6, 9, 1.0)):
        cos = np.cos(2 * np.pi * np.arange(nk) / nk)
        ek = -0.5 * (cos[:, None] + cos) + 0.2 * np.outer(cos, cos)
        s = FDParquet2DTU(ek, aim.siw, aim.mu, box, ref, nf, bk)
        metrics = check(s, aim, 0.91, lam)
        print(
            f"nk={nk} n_ff={nf} lam={lam}",
            " ".join(f"{k}={v:.2e}" for k, v in metrics.items()),
        )
        passed &= all(
            v < (1e-7 if k.startswith("J_") else 1e-11) for k, v in metrics.items()
        )
    raise SystemExit(0 if passed else 1)
