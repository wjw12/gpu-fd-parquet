"""Independent controls for the Wu CT-INT impurity, Fig. 4 and Eq. S29."""

import json

import numpy as np
from gpu_fd_parquet.backend import get_backend
from gpu_fd_parquet.fd_parquet import (
    FDParquet2DTU,
    FreqBox,
    check_crossing_symmetry_0d,
    compute_sde_0d,
)
from gpu_fd_parquet.lihm_ctint import _delta_chi, _tail_sum, load_ctint
from gpu_fd_parquet.lihm_fig4 import REFERENCE, compare_fig4


def dispersion(n):
    c = np.cos(2 * np.pi * np.arange(n) / n)
    return -2 * (c[:, None] + c[None, :]) + 1.2 * c[:, None] * c[None, :]


def validate_impurity():
    box = FreqBox(5.0, 20, 32)
    dmft, ref = load_ctint(box)
    imp = dmft["imp"]
    vn = (2 * np.arange(-128, 128) + 1) * np.pi / 5
    gloc = np.mean(
        1
        / (
            1j * vn[:, None, None]
            + imp.mu
            - dispersion(48)
            - imp.siw(vn)[:, None, None]
        ),
        axis=(1, 2),
    )
    err_g = np.max(abs(gloc - imp.giw(vn)))
    assert err_g < 1e-11

    source = json.loads(REFERENCE.read_text())
    err_sig = np.max(abs(imp.siw(vn[128:138]).imag - np.array(source["dmft"])))
    assert err_sig < 1e-5
    assert abs(imp.docc() - 0.094) < 5e-4

    # The charge and spin channels follow from the source's two spin structures.
    a = imp.channels["a"][0]
    t = imp.channels["t"][0]
    sums = [_tail_sum(x / imp.u**2, imp.beta) for x in (a, a - 2 * t)]
    assert np.max(abs(np.array(sums) - [0.386, 0.114])) < 5e-4
    print(
        f"48² local G error {err_g:.2e}, Fig. 4 DMFT error {err_sig:.2e}, "
        f"DMFT ΣχM {sums[0]:.6f}, ΣχD {sums[1]:.6f}, D {imp.docc():.6f}"
    )

    # Conjugation is exact. Independent Monte Carlo estimators and unequal
    # core supports introduce small differences upon rechanneling.
    for ch in "DMST":
        f = ref["f_" + ch]
        assert np.max(abs(f - np.flip(f).conj())) < 1e-11
    d, m = ref["f_D"], ref["f_M"]
    cross = check_crossing_symmetry_0d(d, m, box)
    assert cross < 0.005
    sig_sde = compute_sde_0d(imp.u, 2 * imp.n, imp.giw, d, m, box)
    sl = slice(box.niv, box.niv + 2)
    sde_err = np.max(abs(sig_sde[sl] - imp.siw(box.vn[sl])))
    assert sde_err < 0.01
    print(f"20/32 impurity crossing {cross:.3g}, first two Σ SDE error {sde_err:.3g}")

    # Use published panel (b) as a separate momentum interpolation control.
    i = np.arange(16) * 3
    j = np.minimum(i, 48 - i)
    delta = np.array(source["delta_sigma_quadrant"])[np.ix_(j, j)]
    sigma = np.zeros((16, 16, 4), dtype=np.complex128)
    sigma[:, :, 2] = 1j * delta
    check = compare_fig4(sigma)
    assert check["delta_sigma_max_abs_error"] < 0.005
    assert check["hierarchy"] and check["map_mae"] == 0.0
    print(
        "Panel (b) decimated to 16², ΔΣ discrepancy vs (a) "
        f"{check['delta_sigma_max_abs_error']:.4g}"
    )

    # Eq. S40 and spectral positivity give a model-independent upper bound
    # on the first Matsubara difference. The reference is an approximation
    # and can exceed it. Count unsaturated color cells well above the bound.
    x = 3 + 4 * np.sqrt(3)
    bound = imp.u**2 / 4 * imp.beta / np.pi * (3 / (x + 9) - 1 / (x + 1))
    j = np.minimum(np.arange(48), 48 - np.arange(48))
    panel = np.array(source["delta_sigma_quadrant"])[np.ix_(j, j)]
    count = np.count_nonzero((panel > bound + 0.1) & (panel < 0.99))
    print(
        f"Fig. 4(b) ΔΣ bound with positive spectrum and S40, any density "
        f"{bound:.6f}, unsaturated cells over by >0.1t {count}"
    )


def validate_triplet():
    """S15 at zero transfer uses the exchanged fermion at the internal leg.

    Test the bilinear contraction with the same source tensor on both sides.
    Exchanging v and -v leaves the singlet unchanged and reverses the triplet.
    The measured Monte Carlo tensor is only approximately symmetric.
    """
    b = FreqBox(5.0, 12, 20)
    dmft, ref = load_ctint(b)
    imp = dmft["imp"]
    v = b.v_idx
    direct = imp._vertex("p", np.array(0), v[None, :], v[:, None])
    bubble = imp.giw(b.vn) * imp.giw(-b.vn) / b.beta
    s, t = ref["f_S"][b.niw], ref["f_T"][b.niw]
    source = -direct @ (bubble[:, None] * direct[::-1])
    singlet = -s @ (bubble[:, None] * s) / 4
    triplet = t @ (bubble[:, None] * t) / 4
    relative = lambda x: np.max(abs(x - source)) / np.max(abs(source))
    err = relative(singlet + triplet)
    wrong = relative(singlet - triplet)
    print(
        f"S15 CT-INT spin contraction at Ω=0, error {err:.3g}, reversed sign {wrong:.3g}"
    )
    assert err < 0.002 and wrong > 0.1

    # Test the sign used by the solver, and the independent recoupling of
    # the triplet into the magnetic and density channels. All entries use
    # physical source data in the common support of the two routings.
    from gpu_fd_parquet.compact import CompactTU

    solver = FDParquet2DTU(
        dispersion(4), imp.siw, imp.mu, b, ref, 1, get_backend("numpy")
    )
    blocks = list(CompactTU(solver).blocks(1.0))
    for i, sign in ((2, -1), (3, 1)):
        assert np.max(abs(blocks[i][1][0, :, 0, 0] - sign * bubble / 2)) < 1e-14
    fm = solver.f_maps
    d, m, s, t = (ref["f_" + ch] for ch in "DMST")
    pairs = [
        (m[fm.pp2ph_dst], ((-s + t) / 2)[fm.pp2ph_src]),
        (d[fm.pp2ph_dst], ((s + 3 * t) / 2)[fm.pp2ph_src]),
        (t[fm.ph2pp_dir_dst], ((d + m) / 2)[fm.ph2pp_dir_src]),
        (t[fm.ph2pp_cr_dst], (-(d + m) / 2)[fm.ph2pp_cr_src]),
    ]
    errors = [np.max(abs(x - y)) / np.max(abs(x)) for x, y in pairs]
    print(
        "CT-INT spin crossing into M, D, T, crossed T",
        " ".join(f"{e:.4g}" for e in errors),
    )
    assert max(errors) < 0.006


def validate_s29(nf):
    # Replace measured K1 and K2 with the truncated-bubble leg factors.
    # S29 must then equal a direct contraction of the full fd-BSE vertex for
    # arbitrary I, even for non-diagonal form-factor bubbles.
    b = FreqBox(5.0, 2, 4)
    dmft, ref = load_ctint(b)
    imp = dmft["imp"]
    s = FDParquet2DTU(dispersion(4), imp.siw, imp.mu, b, ref, nf, get_backend("numpy"))
    rng = np.random.default_rng(10)
    I = rng.normal(size=(s.nk2, b.n_w, s.M, s.M)).astype(np.complex128)
    verts = {}
    for ch in "DMS":
        if nf == 1:
            kind = "ph" if ch in "DM" else "pp"
            local = getattr(s, "f_" + ch + "_s")
            J = rng.normal(size=s.state_shape[1:]).astype(np.complex128)
            J[:, 0] = (J[:, 0] + J[:, 0, ::-1, ::-1].conj()) / 2
            phi = s._implicit_fd_bse_tu(
                local,
                getattr(s, "pi_" + kind + "_s"),
                getattr(s, "Pi_" + kind + "_s"),
                getattr(s, "dPi_" + kind + "_s"),
                J,
            )
            verts["I_" + ch] = s.sym.expand_channel(J)
            verts["F_" + ch] = s.sym.expand_channel(phi + local + J)
        if ch == "S":
            break
        f = getattr(s, "f_" + ch)
        phi = s._implicit_fd_bse_tu(f, s.pi_ph, s.Pi_ph, s.dPi_ph, I)
        full = f[None] + phi + I
        chi = s.physical_susceptibilities({"F_D": full, "F_M": full})["chi_D"]
        f, pi = ref["f_" + ch], ref["pi_ph"]
        local = -pi.sum(axis=1) - np.einsum("wi,wij,wj->w", pi, f, pi)
        left = np.zeros((b.n_w, s.M), dtype=np.complex128)
        right = np.zeros_like(left)
        left[:, ::nf] = imp.u * (1 + np.einsum("wi,wij->wj", pi, f))
        right[:, ::nf] = imp.u * (1 + np.einsum("wij,wj->wi", f, pi))
        delta = _delta_chi(s, ch, I, left, right, imp.u)
        err = np.max(abs(delta + local - chi.reshape(delta.shape)))
        assert err < 1e-11
        print(f"S29 {ch}, N_ff={nf}, finite-box identity {err:.2e}")
    if nf == 1:
        from gpu_fd_parquet.lihm_ctint import ctint_sums
        from gpu_fd_parquet.sc_reference import asymptotic_sde

        native = s.compute_sde_2d(imp.u, 2 * imp.n, verts)
        alt, _ = asymptotic_sde(s, imp, verts, finite=True)
        err = np.max(abs(native - alt))
        assert err < 1e-11
        print(f"S29 SDE vs direct native channel contraction {err:.2e}")
        _, reduced = asymptotic_sde(s, imp, verts)
        direct = ctint_sums(imp, s, verts)
        assert (
            max(abs(direct[k] - reduced[k]) for k in direct.keys() & reduced.keys())
            < 1e-11
        )


def validate_joint_sde(nq, nk):
    """Compare the correction and its linearization to independent contractions."""
    from gpu_fd_parquet.sc_reference import S29Coupled, asymptotic_sde

    from validate_compact import check
    from validate_coupled import tangent_errors

    b = FreqBox(5.0, 2, 4)
    dmft, ref = load_ctint(b)
    imp = dmft["imp"]
    s = FDParquet2DTU(dispersion(nq), imp.siw, imp.mu, b, ref, 1, get_backend("numpy"))
    if nq % 2:
        _, metrics = check(s)
        print(f"Odd-grid compact vs full {nq}²", metrics)
        assert all(
            err < (1e-7 if k == "tangent" else 1e-11) for k, err in metrics.items()
        )
    c = S29Coupled(s, imp, dispersion(nk))
    rng = np.random.default_rng(74)
    z = c.initial(None)
    z[:] = 0.01 * (rng.normal(size=len(z)) + 1j * rng.normal(size=len(z)))
    # Move the trial point away from the narrow magnetic pole of the
    # noninteracting continuation before differencing with h=10^-5.
    z[c.ny : -1] -= 0.2j * c.balance
    # Match conjugation on the Ω=0 plane.
    y = c.unpack(z)[0]
    y[:, :, 0] = (y[:, :, 0] + y[:, :, 0, ::-1, ::-1].conj()) / 2
    for lam in (0.6, 1.0):
        r, _, saved = c.evaluate(z, lam, linearize=True)
        errors = tangent_errors(c, z, lam, saved)
        print(f"Joint S29 tangent λ={lam}", errors)
        assert max(errors.values()) < 1e-7
    c.vertex_state(z, 1.0)
    verts = {
        "I_" + ch: s.sym.expand_channel(c.expand(y[i])) for i, ch in enumerate("DMS")
    }
    check, _ = asymptotic_sde(s, imp, verts)
    joint = c.sigma_box + c.unpack(r)[1].transpose(1, 2, 0)
    err = np.max(abs(c.lift_numpy(check) - joint))
    print(f"Direct S29 vs joint SDE q={nq}, k={nk} {err:.2e}")
    assert err < 1e-11


if __name__ == "__main__":
    validate_impurity()
    validate_triplet()
    for nf in (1, 5):
        validate_s29(nf)
    validate_joint_sde(4, 4)
    validate_joint_sde(15, 48)
