#!/usr/bin/env python3
"""Exact diagonalization and exact Lehmann one- and two-particle Green's functions of a small impurity model
(Hubbard atom; one correlated d orbital hybridized with ligand orbitals), in the w2dynamics/DGAmore conventions.

Two-particle Green's function (w2dynamics WormPHConvention = 1, the layout DGAmore reads):

    G2_{s1 s2 s3 s4}(w, v, v') = (1/beta^2) int_0^beta dt1..dt4 exp(i [v t1 - (v - w) t2 + (v' - w) t3 - v' t4])
                                  <T c_{s1}(t1) c+_{s2}(t2) c_{s3}(t3) c+_{s4}(t4)>

(equal to (1/beta) times the integral over t1, t2, t3 at t4 = 0, which is what the code evaluates)

all four operators on the d orbital. Time-translation invariance fixes t4 = 0, leaving the 3! orderings of
(t1, t2, t3) in (0, beta). Each ordering is a sum over eigenstate paths of the simplex integral

    int_{beta > ta > tb > tc > 0} exp(z1 ta + z2 tb + z3 tc) = f[0, z1, z1 + z2, z1 + z2 + z3],   f(x) = exp(beta x),

a third divided difference, evaluated in closed form including the confluent cases (z1 + z2 = 0 and/or z2 + z3 = 0;
the other node pairs differ by a fermionic Matsubara frequency and never coincide).
"""

from __future__ import annotations

import itertools
from collections import defaultdict

import numpy as np

DEG_TOL = 1e-9  # energies closer than this are treated as degenerate (exact multiplets; no near-degeneracies occur)


class Impurity:
    """One correlated d orbital (spin-orbitals 0 = down, 1 = up, the w2dynamics order) plus n_lig ligand orbitals.
    H = eps_d n_d + U n_d,up n_d,dn + sum_l [eps_l n_l + V_l sum_s (d+_s p_ls + h.c.)] - mu N."""

    def __init__(
        self, u: float, mu: float, beta: float, eps_d: float = 0.0, ligands: tuple = ()
    ):
        self.u, self.mu, self.beta, self.eps_d, self.ligands = (
            u,
            mu,
            beta,
            eps_d,
            tuple(ligands),
        )
        n_so = 2 + 2 * len(self.ligands)
        dim = 2**n_so
        self.c = np.zeros((n_so, dim, dim))
        for so in range(n_so):
            for state in range(dim):
                if state >> so & 1:
                    sign = (-1) ** bin(state & ((1 << so) - 1)).count("1")
                    self.c[so, state ^ (1 << so), state] = sign
        cd = self.c.transpose(0, 2, 1)
        num = [cd[i] @ self.c[i] for i in range(n_so)]
        h = (eps_d - mu) * (num[0] + num[1]) + u * num[1] @ num[0]
        for l, (eps_l, v_l) in enumerate(self.ligands):
            for s in (0, 1):
                p = 2 + 2 * l + s
                h += (eps_l - mu) * num[p] + v_l * (
                    cd[s] @ self.c[p] + cd[p] @ self.c[s]
                )
        self.energies, self.vecs = np.linalg.eigh(h)
        self.energies -= self.energies.min()
        boltz = np.exp(-beta * self.energies)
        self.weights = boltz / boltz.sum()
        tr = lambda op: self.vecs.T @ op @ self.vecs
        self.c_eig = np.array(
            [tr(self.c[s]) for s in (0, 1)]
        )  # d-orbital annihilators in the eigenbasis
        self.cd_eig = self.c_eig.transpose(0, 2, 1)
        self.n_d = float(
            sum(np.einsum("n,nn->", self.weights, tr(num[s])) for s in (0, 1))
        )
        self.docc = float(np.einsum("n,nn->", self.weights, tr(num[1] @ num[0])))
        self.m_eig = tr(num[1] - num[0])

    def giw(self, vn: np.ndarray) -> np.ndarray:
        """G_d(i vn) (spin-diagonal, spin-averaged): sum_{mn} (w_m + w_n) |<m|c|n>|^2 / (i vn + E_m - E_n)."""
        g = np.zeros(len(vn), dtype=np.complex128)
        for s in (0, 1):
            amp = (self.weights[:, None] + self.weights[None, :]) * self.c_eig[s] ** 2
            de = self.energies[:, None] - self.energies[None, :]
            keys = defaultdict(float)
            for m, n in zip(*np.nonzero(np.abs(amp) > 1e-15)):
                keys[round(de[m, n], 9)] += amp[m, n]
            for d, a in keys.items():
                g += 0.5 * a / (1j * vn + d)
        return g

    def hybridization(self, vn: np.ndarray) -> np.ndarray:
        return sum(
            (v_l**2 / (1j * vn + self.mu - eps_l) for eps_l, v_l in self.ligands),
            np.zeros(len(vn), dtype=complex),
        )

    def siw(self, vn: np.ndarray) -> np.ndarray:
        """Self-energy from Dyson with the exact hybridization, Sigma = i vn + mu - eps_d - Delta - 1/G."""
        return (
            1j * vn + self.mu - self.eps_d - self.hybridization(vn) - 1.0 / self.giw(vn)
        )

    def chi_sp_static(self) -> float:
        """DGAmore magnetic convention chi_m(i Omega_0) = (1/2) int_0^beta <m(t) m(0)> dt, m = n_up - n_dn
        (beta/4 for the U = 0 half-filled atom, beta/2 for a free local moment)."""
        de = self.energies[:, None] - self.energies[None, :]
        deg = np.abs(de) < DEG_TOL
        safe = np.where(deg, 1.0, de)
        kern = np.where(deg, self.beta, np.expm1(self.beta * safe) / safe)
        return float(0.5 * np.sum(self.weights[:, None] * self.m_eig**2 * kern))

    def g2(self, spins: tuple[int, int, int, int], niw: int, niv: int) -> np.ndarray:
        """G2_{s1 s2 s3 s4}(w, v, v') on w in [-niw, niw], v, v' in [-niv, niv), shape [2 niw + 1, 2 niv, 2 niv]."""
        beta, en, wts = self.beta, self.energies, self.weights
        vn = (2 * np.arange(-niv, niv) + 1) * np.pi / beta
        wn = 2 * np.arange(-niw, niw + 1) * np.pi / beta
        s1, s2, s3, s4 = spins
        freqs = [
            1j * vn[None, :, None] + 0 * wn[:, None, None],
            -1j * (vn[None, :, None] - wn[:, None, None]),
            1j * (vn[None, None, :] - wn[:, None, None]),
        ]
        ops = [self.c_eig[s1], self.cd_eig[s2], self.c_eig[s3]]
        op4 = self.cd_eig[s4]
        total = np.zeros((2 * niw + 1, 2 * niv, 2 * niv), dtype=np.complex128)
        for perm in itertools.permutations(range(3)):
            inversions = sum(
                1 for i in range(3) for j in range(i + 1, 3) if perm[i] > perm[j]
            )
            sgn = -1.0 if inversions % 2 else 1.0
            a_op, b_op, c_op = (ops[p] for p in perm)
            fa, fb, fc = (freqs[p] for p in perm)
            # group eigenstate paths n0 -> n1 -> n2 -> n3 -> n0 by their energy differences
            paths: dict[tuple, float] = defaultdict(float)
            for n0 in range(
                len(wts)
            ):  # no cut on w_n0: the kernel carries exp(beta (E_n0 - E_n)) factors
                for n1 in np.nonzero(np.abs(a_op[n0]) > 1e-13)[0]:
                    for n2 in np.nonzero(np.abs(b_op[n1]) > 1e-13)[0]:
                        t3 = c_op[n2] * op4[:, n0]
                        for n3 in np.nonzero(np.abs(t3) > 1e-13)[0]:
                            key = (
                                round(en[n0] - en[n1], 9),
                                round(en[n1] - en[n2], 9),
                                round(en[n2] - en[n3], 9),
                            )
                            paths[key] += (
                                sgn * wts[n0] * a_op[n0, n1] * b_op[n1, n2] * t3[n3]
                            )
            for (d1, d2, d3), amp in paths.items():
                # no cut on amp alone: the kernel carries exp(beta x_i) at the nodes 0, d1, d1 + d2, d1 + d2 + d3
                if (
                    abs(amp) * np.exp(beta * max(0.0, d1, d1 + d2, d1 + d2 + d3))
                    > 1e-22
                ):
                    total += amp * simplex_kernel(d1 + fa, d2 + fb, d3 + fc, beta)
        return total / beta

    def g2_dens_magn(self, niw: int, niv: int) -> tuple[np.ndarray, np.ndarray, dict]:
        """SU(2)-symmetrized density and magnetic combinations as dgamore.symmetrize builds them, and the components."""
        comp = {
            "dddd": self.g2((0, 0, 0, 0), niw, niv),
            "dduu": self.g2((0, 0, 1, 1), niw, niv),
            "uddu": self.g2((1, 0, 0, 1), niw, niv),
        }
        g2_d = comp["dddd"] + comp["dduu"]
        g2_m = 0.5 * (comp["uddu"] + comp["dddd"] - comp["dduu"])
        return g2_d, g2_m, comp


def simplex_kernel(z1, z2, z3, beta: float) -> np.ndarray:
    """f[0, x1, x2, x3] of f(x) = exp(beta x) with x1 = z1, x2 = z1 + z2, x3 = z1 + z2 + z3 (broadcast arrays).
    x1 and x3 carry fermionic frequencies (never zero, never equal to x2); x2 = 0 and x1 = x3 can occur."""
    x1, x2, x3 = np.broadcast_arrays(z1, z1 + z2, z1 + z2 + z3)
    out = np.empty(x1.shape, dtype=np.complex128)
    c0 = np.abs(x2) < DEG_TOL
    c13 = np.abs(x1 - x3) < DEG_TOL
    e = lambda x: np.exp(beta * x)

    m = ~c0 & ~c13  # four distinct nodes 0, x1, x2, x3
    a, b, c = x1[m], x2[m], x3[m]
    out[m] = (
        -1.0 / (a * b * c)
        + e(a) / (a * (a - b) * (a - c))
        + e(b) / (b * (b - a) * (b - c))
        + e(c) / (c * (c - a) * (c - b))
    )

    def dd_ppqr(p, q, r):  # f[p, p, q, r] = d/dp f[p, q, r]
        return (
            beta * e(p) / ((p - q) * (p - r))
            - e(p) * (1.0 / (p - q) + 1.0 / (p - r)) / ((p - q) * (p - r))
            + e(q) / ((q - p) ** 2 * (q - r))
            + e(r) / ((r - p) ** 2 * (r - q))
        )

    m = c0 & ~c13  # nodes 0, 0, x1, x3
    out[m] = dd_ppqr(np.zeros(m.sum(), dtype=complex), x1[m], x3[m])
    m = ~c0 & c13  # nodes x1, x1, 0, x2
    out[m] = dd_ppqr(x1[m], np.zeros(m.sum(), dtype=complex), x2[m])
    m = (
        c0 & c13
    )  # nodes 0, 0, x1, x1: d/dp d/dq (e^{beta p} - e^{beta q}) / (p - q) at p = 0, q = x1
    q = x1[m]
    out[m] = (
        beta * (1.0 + e(q)) / q**2 - 2.0 * (e(q) - 1.0) / q**3
    )  # (p - q)^2 = q^2, (p - q)^3 = -q^3
    return out
