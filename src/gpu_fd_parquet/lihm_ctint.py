"""Read the published CT-INT DMFT reference for the Wu point in Lihm et al.

Source conventions are those of fdDGAsolver.jl (Ref. 112 of arXiv:2505.20116v2),
src/{utility/load_triqs,convention,refvertex,vertex,channel,models/hubbard}.jl.
Run python -m gpu_fd_parquet.lihm_ctint --download to obtain the pinned input and check it.
Runtime requires only numpy and h5py. Downloads are explicit and optional.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import h5py
import numpy as np

DATA = Path("Wu_point_U5.6.h5")
REVISION = "2881f04fa36ccf0ac15602bf83403405514a4cb4"
URL = f"https://raw.githubusercontent.com/jaemolihm/fdDGAsolver.jl/{REVISION}/data/{DATA.name}"
SHA256 = "8506bba4c21b5221385bdbc158eb96b65c0265f87032ebc8b3fd5f6358f2fa7e"


def _verify(data):
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("Wu CT-INT input differs from the verified source")


def _at(table, *args):
    """Evaluate integer Matsubara arguments with zero outside each stored class."""
    coords = [x + n // 2 for x, n in zip(args, table.shape)]
    valid = True
    for i, n in zip(coords, table.shape):
        valid = valid & (i >= 0) & (i < n)
    return np.where(
        valid, table[tuple(i.clip(0, n - 1) for i, n in zip(coords, table.shape))], 0.0
    )


class _Reference:
    def __init__(self, src):
        self.u = float(src["params/U"][()])
        self.beta = 1.0 / float(src["params/T"][()])
        self.n = float(src["occ"][()])
        self.mu = float(src["params/μ"][()]) + self.u / 2
        # Julia stores iG and i(Σ-U/2). The same U/2 shift applies to μ.
        self.g = -1j * src["G/data"][:]
        self.sigma = self.u / 2 - 1j * src["Σ/data"][:]
        # h5py sees Julia dimensions in reverse order.
        self.core = {
            key: src[f"Γ/F0/F{key}/data"][:].T for key in ("t_p", "t_x", "p_p")
        }
        self.channels = {
            ch: (src[f"Γ/γ{ch}/K1/data"][:], src[f"Γ/γ{ch}/K2/data"][:].T)
            for ch in ("a", "t", "p")
        }

    def _index(self, vn):
        vn = np.asarray(vn, dtype=np.float64)
        return (
            np.rint(vn * (self.beta / (2 * np.pi)) - 0.5).astype(np.int64)
            + self.g.size // 2
        )

    def giw(self, vn):
        i = self._index(vn)
        if np.any((i < 0) | (i >= self.g.size)):
            raise ValueError("CT-INT impurity G needs |ν| ≤ 255πT")
        return self.g[i]

    def siw(self, vn):
        i = self._index(vn)
        # Only the thermodynamic sums need the moments beyond the data window.
        tail = self.u * self.n + self.u**2 * self.n * (1 - self.n) / (
            1j * np.asarray(vn)
        )
        return np.where(
            (i >= 0) & (i < self.g.size), self.sigma[i.clip(0, self.g.size - 1)], tail
        )

    def _gamma(self, ch, w, v, vp):
        k1, k2 = self.channels[ch]
        return _at(k1, w) + _at(k2, w, v) + _at(k2, w, vp)

    def _vertex(self, ch, w, v, vp):
        """Parallel spin component in source convention, integer w and v."""
        if ch == "t":
            core = _at(self.core["t_p"], w, v, vp)
            t, a, p = (w, v, vp), (vp - v, w + v, v), (w + v + vp + 1, vp, v)
        elif ch == "a":
            core = -_at(self.core["t_x"], w, vp, v)
            t, a, p = (v - vp, vp, w + vp), (w, v, vp), (w + vp + v + 1, w + vp, vp)
        else:
            core = _at(self.core["p_p"], w, v, vp)
            t, a, p = (w - v - vp - 1, vp, v), (v - vp, w - v - 1, vp), (w, v, vp)
        return (
            self.u
            + core
            + self._gamma("t", *t)
            + self._gamma("a", *a)
            + self._gamma("p", *p)
        )

    def vertices(self, box):
        # Our ph propagators are G(v) G(v-w), Julia uses G(v) G(v+w).
        # The conversion t -> p exchanges v,v' in Julia. The +1 in v+v'+1
        # and -1 in w-v-1 account for the fermionic half shift.
        w, v, vp = np.ix_(box.w_idx, box.v_idx, box.v_idx)
        direct = self._vertex("t", -w, v, vp)
        crossed = -self._vertex("a", -w, v, vp)
        pp = self._vertex("p", w, vp, v)
        pp_ex = -self._vertex("p", w, vp, w - v - 1)
        g = self.giw(box.vn)[None, :]
        return {
            "f_D": 2 * direct + crossed,
            "f_M": crossed,
            "f_S": pp - pp_ex,
            "f_T": pp + pp_ex,
            "pi_ph": g * self.giw(box.vn[None, :] - box.wn[:, None]) / box.beta,
            "pi_pp": -0.5 * g * self.giw(box.wn[:, None] - box.vn[None, :]) / box.beta,
        }

    def docc(self):
        # Hartree subtraction and leading 1/(iν)^2 tail in the Galitskii-Migdal sum.
        vn = (2 * np.arange(-128, 128) + 1) * np.pi / self.beta
        tail = (
            -(self.u**2)
            * self.n
            * (1 - self.n)
            * (self.beta / 4 - np.sum(1 / vn**2) / self.beta)
        )
        dynamic = np.sum(self.g * (self.sigma - self.u * self.n)).real / self.beta
        return float(self.n**2 + (dynamic + tail) / self.u)


def load_ctint(box, path=DATA):
    """Return (dmft, ref) at U=5.6, t'=-0.3, T=0.2 and n≈0.96."""
    _verify(Path(path).read_bytes())
    with h5py.File(path, "r") as src:
        imp = _Reference(src)
    if box.beta != imp.beta:
        raise ValueError("The CT-INT input applies only to β=5.")
    dmft = dict(
        imp=imp,
        mu=imp.mu,
        n_imp=2 * imp.n,
        docc=imp.docc(),
        history=[],
        source=URL,
        sha256=SHA256,
    )
    return dmft, imp.vertices(box)


def _delta_chi(solver, channel, irreducible, left, right, u):
    """S29a+b. Use the same linear operator as the fd-BSE, one RHS per q,w."""
    bk = solver.bk
    f = getattr(solver, "f_" + channel)[None]
    pi = solver.pi_ph[None]
    fpi = solver._mul_right_bubble(f, pi)
    mul = solver._mul_right_bubble
    batch = max(1, 2_000_000 // (solver.box.n_w * solver.M**2))
    result = []
    for start in range(0, solver.nk2, batch):
        chunk = slice(start, start + batch)
        Pi = solver.Pi_ph[chunk]
        dPi = solver.dPi_ph[chunk]
        ip = mul(bk.asarray(irreducible[chunk]), Pi)
        a = solver.eye_M - mul(f, dPi) - ip - bk.matmul(fpi, ip)
        # S29a and S29b sum to A F012 = f012, A = 1−fΔΠ−(1+fπ)IΠ.
        rhs = bk.asarray(
            np.broadcast_to(right[None, :, :, None], (*a.shape[:-1], 1)).copy()
        )
        x = bk.solve(a, rhs)
        # Contract the two legs of f012^T (ΔΠ+π I Π) F012 without conjugation.
        sl = (len(x), solver.box.n_w, solver.box.n_v, solver.n_ff, 1)
        dpx = bk.matmul(dPi, x.reshape(sl))
        pipx = bk.matmul(pi, bk.matmul(ip, x).reshape(sl))
        result.append(
            np.einsum(
                "wm,qwm->qw", left, bk.to_numpy(dpx + pipx).reshape(*x.shape[:-1])
            )
        )
    return -np.concatenate(result) / u**2


def _tail_sum(chi, beta):
    # S6 uses extrapolation in inverse cutoff. Use the upper half of available
    # CT-INT cumulative sums, including both signs of each boson frequency.
    m = len(chi) // 2
    cut = np.arange(m // 2, m + 1)
    cs = np.array([chi[m - i : m + i + 1].real.sum() / beta for i in cut])
    return float(np.polyfit(1 / (cut + 0.5), cs, 1)[1])


def ctint_sums(imp, solver, verts):
    """S29 asymptotic susceptibility diagnostic. Only for the pinned CT-INT input.

    Evaluate the local K1 tail to infinity and the nonlocal correction in the
    actual box. The interior K3 solution is unchanged. Report separately from
    direct contractions, since the omitted nonlocal tail remains uncontrolled.
    """
    b, nf = solver.box, solver.n_ff
    if not isinstance(imp, _Reference) or b.beta != imp.beta:
        raise ValueError("S29 diagnostic needs the Wu point CT-INT data")
    out = {}
    w, v = np.ix_(-b.w_idx, b.v_idx)
    for ch in ("D", "M"):
        k1, k2 = (-x for x in imp.channels["a"])
        bare = -imp.u
        if ch == "D":
            k1 += 2 * imp.channels["t"][0]
            k2 += 2 * imp.channels["t"][1]
            bare = imp.u
        f012 = np.zeros((b.n_w, solver.M), dtype=np.complex128)
        f012[:, ::nf] = bare + _at(k1, w) + _at(k2, w, v)
        delta = _delta_chi(solver, ch, verts["I_" + ch], f012, f012, imp.u)
        local = -k1 / imp.u**2
        loc_sum = _tail_sum(local, b.beta)
        out["local_sum_chi_" + ch] = loc_sum
        out["sum_chi_" + ch] = loc_sum + float(delta.real.sum() / (solver.nk2 * b.beta))
        q = solver.nk // 2
        out["chi_" + ch + "_pi_pi"] = float(
            (local[len(local) // 2] + delta[q * solver.nk + q, b.niw]).real
        )
    out["sum_chi_ss"] = (out["sum_chi_D"] + out["sum_chi_M"]) / 2
    out["docc_chi"] = imp.n**2 + (out["sum_chi_D"] - out["sum_chi_M"]) / 2
    return out


if __name__ == "__main__":
    import argparse

    from gpu_fd_parquet.fd_parquet import FreqBox

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    if parser.parse_args().download and not DATA.exists():
        import urllib.request

        with urllib.request.urlopen(URL, timeout=30) as stream:
            data = stream.read()
        _verify(data)
        DATA.write_bytes(data)
    dmft, ref = load_ctint(FreqBox(5.0, 12, 20))
    print({k: v for k, v in dmft.items() if k != "imp"})
