"""Finite-box pairing, magnetic three-leg and native self-energy diagnostics.

Conventions follow FDParquet2DTU. All vertex inputs are converged full-zone
NumPy arrays, in (q, w, nu*l, nu'*l') order. No additional nonlinear solve.
"""
from __future__ import annotations

import numpy as np

from .fd_parquet import FreqCrossingMaps, TUCrossingMaps2D, build_square_form_factors


def _encode(z):
    return {"re": z.real.tolist(), "im": z.imag.tolist()}


def _cross_d(phi, box, bonds, U, harmonics):
    """Project both ph->pp crossings at zero total transfer onto B1g only.

    At zero outgoing momentum the synthesis phase is one. Sum the q-dependent
    bond weights before applying the frequency maps, avoiding full-zone pp arrays.
    """
    nq, nw, m, _ = phi.shape
    nk, nf, nv = int(np.sqrt(nq)), len(bonds), box.n_v
    maps, freq = TUCrossingMaps2D(nk, bonds), FreqCrossingMaps(box)
    q = np.array(list(np.ndindex(nk, nk)))
    nd = len(harmonics)
    out = np.zeros((nv, nd, nv, nd), complex)
    x = phi.reshape(nq, nw, nv, nf, nv, nf)
    for name, route in (("ph2pp", "ph2pp_dir"), ("pb2pp", "ph2pp_cr")):
        dst, src = (getattr(freq, route + suffix) for suffix in ("_dst", "_src"))
        take = dst[0] == box.niw
        i, j = dst[1][take], dst[2][take]
        w, a, b = (v[take] for v in src)
        weights = np.zeros((nd, nd, nq, nf, nf), complex)
        for c, d, _, _, l, r, rx, ry in getattr(maps, name + "_rules"):
            left, right = U[harmonics, c].conj(), U[harmonics, d]
            if not left.any() or not right.any():
                continue
            phase = np.exp(2j * np.pi * (q @ [rx, ry]) / nk) / nq
            weights += np.einsum("i,j,q,l,r->ijqlr", left, right, phase, U[:, l], U[:, r].conj())
        for k in range(nw):
            y = w == k
            blocks = x[:, k][:, a[y], :, b[y], :]
            out[i[y], :, j[y], :] += np.einsum("pqab,ijqab->pij", blocks, weights)
    return out.reshape(nd * nv, nd * nv)


def pairing_pieces(box, bonds, U, pi_pp, verts, f, expected):
    """Return even-frequency irreducible pieces and the pair bubble separately."""
    nf = len(bonds)
    h = [2, 10] if nf == 13 else [2]
    indices = (np.arange(box.n_v)[:, None] * nf + h).ravel()
    half = np.eye(box.n_v)[box.niv:]
    even = np.kron((half + half[:, ::-1]) / np.sqrt(2), np.eye(len(h)))
    def project(x):
        return even @ x[np.ix_(indices, indices)] @ even.T

    pp = np.zeros((box.n_v * nf,) * 2, complex)
    for i, block in enumerate(pi_pp):
        sl = slice(i * nf, (i + 1) * nf)
        pp[sl, sl] = block
    bubble = project(pp)
    total = project(verts["I_S"][0, box.niw])
    pieces = {}
    for ch, weight in (("M", -1.5), ("D", 0.5)):
        phi = verts["F_" + ch] - verts["I_" + ch]
        phi -= f[ch][None]
        pieces[ch] = weight * even @ _cross_d(phi, box, bonds, U, h) @ even.T
        del phi
    err = np.linalg.norm(sum(pieces.values()) - total) / max(np.linalg.norm(total), 1e-15)
    values, vecs = np.linalg.eig(total @ bubble)
    ix = np.argmax(values.real)
    right = vecs[:, ix]
    # Dual left vector, normalized so left @ right = 1, even for nonnormal K.
    left = np.linalg.inv(vecs)[ix]
    parts = {k: left @ mat @ bubble @ right for k, mat in pieces.items()}
    closure = abs(sum(parts.values()) - expected)
    if max(err, closure, abs(values[ix] - expected)) > 1e-6:
        raise ArithmeticError(f"Pairing projection failed: {err=}, {closure=}")
    return dict(lambda_parts={k: float(z.real) for k, z in parts.items()},
                parts_imag={k: float(z.imag) for k, z in parts.items()},
                relative_matrix_error=float(err), eigenvalue_error=float(closure),
                V={k: _encode(v) for k, v in pieces.items()}, Pi=_encode(bubble))


def analyze(s, verts, u, result):
    """Use identical finite sums for the three-leg numerator and susceptibility."""
    b, nk, nf = s.box, s.nk, s.n_ff
    bonds, U, fk = build_square_form_factors(nk, nf)
    q, w = nk // 2 * nk + nk // 2, b.niw
    ph = s.bk.to_numpy(s.Pi_ph)
    leg = ph[q, w, :, :, 0].ravel()
    bare = np.zeros(leg.shape, complex)
    bare[::nf] = 1
    gamma = bare + verts["F_M"][q, w] @ leg
    chi = -ph[q, w, :, 0, :].ravel() @ gamma
    if abs(chi - result["chi_M_pi_pi"]) > 1e-7:
        raise ArithmeticError("Magnetic susceptibility mismatch")
    coeff = gamma.reshape(b.n_v, nf)[b.niv] / (1 + u * chi)
    hedin = np.einsum("l,lxy->xy", coeff, fk)
    n, an = (nk // 4, nk // 4), (nk // 2, 0)
    out = dict(hedin_box=_encode(hedin), hedin_coeff=_encode(coeff),
               re_hedin_N=float(hedin[n].real), re_hedin_AN=float(hedin[an].real))
    f = {c: s.bk.to_numpy(getattr(s, "f_" + c)) for c in "DMS"}
    pp = s.bk.to_numpy(s.Pi_pp)
    if nf > 1:
        out["pairing"] = pairing_pieces(b, bonds, U.conj(), pp[0, w], verts, f, result["lambda_d"])

    # Native SDE at nu=pi T. The impurity subtraction cancels in N minus AN.
    # Keep the local seed separate, since the finite transfer box can matter.
    g = s.gk_all_np
    pieces = {}
    for c, scale in (("D", -0.5), ("M", 1.5), ("S", 1.0), ("local", -0.5)):
        p = pp if c == "S" else ph
        freq = b.w_idx - 1 if c == "S" else -b.w_idx
        sl = slice(b.niv * nf, (b.niv + 1) * nf)
        if c == "local":
            rows = (f["D"][:, sl] - f["M"][:, sl])[None]
        else:
            rows = verts["F_" + c][:, :, sl] - verts["I_" + c][:, :, sl] - f[c][None, :, sl]
        vertex = np.einsum("qwlm,qwm->qwl", rows, p[..., 0].reshape(nk**2, b.n_w, -1))
        def sigma(k):
            green = np.roll(g[freq + b.niw + b.niv], k, axis=(1, 2))
            return np.einsum("qwl,l,wq->wq", vertex, fk[:, k[0], k[1]], green.reshape(b.n_w, -1))
        split = (sigma(n) - sigma(an)).imag * (scale * u / (b.beta * nk**2))
        pieces[c] = float(split.sum())
        if c == "M":
            out["magnetic_split_q"] = split.sum(axis=0).reshape(nk, nk).tolist()
            out["magnetic_split_w"] = split.sum(axis=1).tolist()
    an_raw, n_raw = result["im_sigma_raw_an_nod"]
    error = abs(sum(pieces.values()) - (n_raw - an_raw))
    if error > 1e-7:
        raise ArithmeticError(f"SDE projection failed: {error}")
    out.update(split_parts=pieces, split_error=error)
    return out
