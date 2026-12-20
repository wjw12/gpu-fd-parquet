"""Checks on the optional projections using the uncompressed crossing and SDE."""
import numpy as np
import pytest

from gpu_fd_parquet import FreqBox, FDParquet2DTU, get_backend
from gpu_fd_parquet.physics import _cross_d, analyze


def tiny_solver(nf):
    nk = 8
    box = FreqBox(beta=2., niw=1, niv=2)
    k = np.cos(np.arange(nk) * (2*np.pi/nk))
    ek = -2 * (k[:, None] + k) + 1.2 * k[:, None] * k
    unit = np.ones((box.n_w, box.n_v, box.n_v), complex)
    ref = dict(f_D=unit, f_M=-unit, f_S=2*unit, f_T=0*unit,
               pi_ph=0*unit[..., 0], pi_pp=0*unit[..., 0])
    return FDParquet2DTU(ek, np.zeros_like, -0.3, box, ref, nf, get_backend("numpy"))


@pytest.mark.parametrize("nf", [5, 9, 13])
def test_crossed_d_projection(nf):
    s = tiny_solver(nf)
    rng = np.random.default_rng(42)
    shape = (s.nk2, s.box.n_w, s.M, s.M)
    phi = rng.normal(size=shape) + 1j*rng.normal(size=shape)
    h = [2, 10] if nf == 13 else [2]
    d = (np.arange(s.box.n_v)[:, None] * nf + h).ravel()
    realspace = s._to_bond_realspace(phi)
    full = sum(s._from_bond_realspace(s._project_channel(realspace, key))[0, s.box.niw]
               for key in ("ph2pp", "pb2pp"))
    np.testing.assert_allclose(_cross_d(phi, s.box, s.bonds, s.U, h),
                               full[np.ix_(d, d)], atol=1e-12)


def test_ladder_and_sde():
    # A momentum independent bare magnetic ladder has exactly unit Hedin vertex.
    s = tiny_solver(1)
    v = {}
    for c in "DMS":
        v["F_"+c] = np.broadcast_to(getattr(s, "f_"+c), (s.nk2, s.box.n_w, s.M, s.M)).copy()
        v["I_"+c] = np.zeros_like(v["F_"+c])
    u = 1.
    chi0 = -s.Pi_ph[..., 0, 0].sum(axis=2)
    v["F_M"][:] = (-u / (1 - u * chi0))[..., None, None]
    chi = s.physical_susceptibilities(v)["chi_M"][4, 4, s.box.niw]
    raw = s.compute_sde_2d(u, .96, v)
    r = analyze(s, v, u, {"chi_M_pi_pi": chi.real,
                           "im_sigma_raw_an_nod": raw[[4, 2], [0, 2], s.box.niv].imag})
    np.testing.assert_allclose(r["hedin_box"]["re"], 1., atol=1e-12)
    np.testing.assert_allclose(r["hedin_box"]["im"], 0., atol=1e-12)
    assert r["split_error"] < 1e-12
