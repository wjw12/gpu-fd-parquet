"""Check the compact TU solve against full-zone crossing and dense BSE matrices.

The tangent is compared with a centered difference of the uncompressed map.
All checks use the same finite box and require no external data.
"""

from __future__ import annotations

import argparse

import numpy as np
from gpu_fd_parquet.backend import get_backend
from gpu_fd_parquet.compact import CompactTU
from gpu_fd_parquet.fd_parquet import FDParquet2DTU, FreqBox, _apply_d4_op
from gpu_fd_parquet.impurity import complete_reference, ed_lehmann


def invariant_source(s):
    """Project a random full-zone vertex onto D4 and frequency conjugation."""
    rng = np.random.default_rng(41)
    box = s.box
    shape = (4, s.nk2, box.n_w_pos, s.M, s.M)
    raw = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    x = np.zeros((4, *s.state_shape[1:]), dtype=np.complex128)
    f = s.fk_np.reshape(s.n_ff, s.nk2)
    points = list(np.ndindex(s.nk, s.nk))
    for g in range(8):
        rot = np.array([_apply_d4_op(g, a, b, s.nk) for a, b in points])
        idx = s.nk * rot[:, 0] + rot[:, 1]
        R = f[:, idx] @ f.conj().T / s.nk2
        T = np.kron(np.eye(box.n_v), R)
        x += (T.conj().T @ raw[:, idx[s.sym.ibz_flat_np]] @ T) / 8
    w0 = x[:, :, 0].reshape(4, s.n_q_state, box.n_v, s.n_ff, box.n_v, s.n_ff)
    x[:, :, 0] = (w0 + w0[:, :, ::-1, :, ::-1, :].conj()).reshape(x[:, :, 0].shape) / 2
    return x


def cross(s, phi):
    full = s.sym.expand_state(s.bk.asarray(phi))
    return np.stack(
        [s.bk.to_numpy(s.sym.restrict_channel(c)) for c in s._compute_I_tilde(*full)]
    )


def dense_bse(s, irreducible, lam):
    """Evaluate Eq. (5) using explicit frequency-diagonal bubble matrices."""

    def dense(block):
        return np.einsum(
            "...vij,vw->...viwj", s.bk.to_numpy(block), np.eye(s.box.n_v)
        ).reshape(*block.shape[:-3], s.M, s.M)

    parts = []
    for c, channel in enumerate("DMST"):
        kind = "ph" if c < 2 else "pp"
        pi = dense(getattr(s, "pi_" + kind + "_s"))
        bubble = dense(getattr(s, "Pi_" + kind + "_s"))
        if channel == "T":
            pi, bubble = -pi, -bubble
        delta = lam * (bubble - pi)
        f = s.bk.to_numpy(getattr(s, "f_" + channel + "_s"))
        I = irreducible[c]
        rhs = f + (np.eye(s.M) + f @ pi) @ I
        lhs = np.eye(s.M) - f @ delta - (rhs - f) @ (pi + delta)
        parts.append(np.linalg.solve(lhs, rhs) - f - I)
    return np.stack(parts)


def check(s):
    def relative(x, target):
        return np.linalg.norm(x - target) / np.linalg.norm(target)

    comp = CompactTU(s)
    decode = lambda y: np.stack([s.bk.to_numpy(comp.expand(c)) for c in y])
    phi = invariant_source(s)
    I = cross(s, phi)
    y = comp.project(s.bk.asarray(phi))
    full = s.bk.to_numpy(s.sym.expand_state(s.bk.asarray(I)))
    errors = {
        "projection": relative(decode(y), I),
        "metric": abs(s.bk.norm(y) / np.linalg.norm(full) - 1),
    }

    lam = 0.73
    y = 0.05 * y
    I *= 0.05
    r, parts, factors = comp.evaluate(y, lam, linearize=True)
    expected = dense_bse(s, I, lam)
    errors["bse"] = relative(np.stack([s.bk.to_numpy(c) for c in parts]), expected)
    errors["residual"] = relative(decode(r), cross(s, expected) - I)

    # Use independent complex directions, including those absent in physical starts.
    rng = np.random.default_rng(73)
    dy = s.bk.asarray(
        rng.standard_normal(comp.shape) + 1j * rng.standard_normal(comp.shape)
    )
    dI = decode(dy)
    h = 1e-4
    plus = dense_bse(s, I + h * dI, lam)
    minus = dense_bse(s, I - h * dI, lam)
    # Remove the trivial -dy term before comparing the nontrivial derivative.
    expected_tangent = cross(s, (plus - minus) / (2 * h))
    actual = decode(comp.tangent(dy, factors) + dy)
    errors["tangent"] = relative(actual, expected_tangent)
    return comp.rank, errors


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--device", default="numpy", choices=["numpy", "torch-cpu", "cuda"]
    )
    bk = get_backend(parser.parse_args().device)
    box = FreqBox(beta=2.0, niw=2, niv=2)
    aim = ed_lehmann.Impurity(u=2.0, mu=0.85, beta=box.beta, ligands=[(0.0, 0.5)])
    ref = complete_reference(aim, box, bk)
    passed = True
    for nk, nf in ((4, 1), (4, 5), (6, 5), (6, 9), (16, 5)):
        cos = np.cos(2 * np.pi * np.arange(nk) / nk)
        ek = -0.5 * (cos[:, None] + cos) + 0.2 * np.outer(cos, cos)
        s = FDParquet2DTU(ek, aim.siw, aim.mu, box, ref, nf, bk)
        rank, metrics = check(s)
        print(
            f"nk={nk} n_ff={nf} rank={rank}",
            " ".join(f"{k}={v:.2e}" for k, v in metrics.items()),
        )
        passed &= all(
            v < (1e-7 if k == "tangent" else 1e-11) for k, v in metrics.items()
        )
    raise SystemExit(0 if passed else 1)
