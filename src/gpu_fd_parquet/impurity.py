"""Bath fitting, ED-DMFT and thermal two-particle Lehmann sums."""

from __future__ import annotations

import numpy as np

from gpu_fd_parquet import ed_lehmann
from gpu_fd_parquet.fd_parquet import FreqBox, extract_local_vertices_from_g2
from gpu_fd_parquet.sc_dyson import adjust_mu_bisection


def _eval_bath_delta(params: np.ndarray, vn: np.ndarray, mu: float) -> np.ndarray:
    """Evaluate Delta_ED(i vn) = sum_l V_l^2 / (i vn + mu - eps_l) for params = [eps_0, V_0, ...]."""
    n_b = len(params) // 2
    out = np.zeros(len(vn), dtype=np.complex128)
    for l in range(n_b):
        eps_l = params[2 * l]
        v_l = params[2 * l + 1]
        out += (v_l * v_l) / (1j * vn + mu - eps_l)
    return out


def fit_bath_lm(
    delta_target: np.ndarray,
    vn: np.ndarray,
    mu: float,
    params_init: np.ndarray,
    n_steps: int = 80,
) -> tuple[np.ndarray, float]:
    """Damped Levenberg-Marquardt fit of N_bath ligand levels (eps_l, V_l) to Delta_target(i vn)
    using pure NumPy (zero SciPy dependency) with 1/|vn| Matsubara weights.
    """
    p = np.array(params_init, dtype=np.float64)
    w = 1.0 / np.sqrt(np.abs(vn))
    w = w / np.linalg.norm(w)

    def residuals(pv: np.ndarray) -> np.ndarray:
        diff = (_eval_bath_delta(pv, vn, mu) - delta_target) * w
        return np.concatenate([diff.real, diff.imag])

    r = residuals(p)
    cost = float(np.dot(r, r))
    lam = 1e-2
    eps_fd = 1e-6

    for _ in range(n_steps):
        J = np.empty((len(r), len(p)), dtype=np.float64)
        for j in range(len(p)):
            dp = np.zeros_like(p)
            dp[j] = eps_fd
            J[:, j] = (residuals(p + dp) - r) / eps_fd
        JTJ = J.T @ J
        g = J.T @ r
        diag = np.maximum(np.diag(JTJ), 1e-6)
        try:
            step = -np.linalg.solve(JTJ + lam * np.diag(diag), g)
        except np.linalg.LinAlgError:
            lam *= 10.0
            continue
        p_new = p + step
        # Keep bath energies bounded and V_l positive
        for l in range(len(p) // 2):
            p_new[2 * l] = float(np.clip(p_new[2 * l], -12.0, 12.0))
            p_new[2 * l + 1] = float(np.clip(abs(p_new[2 * l + 1]), 1e-3, 6.0))
        r_new = residuals(p_new)
        cost_new = float(np.dot(r_new, r_new))
        if cost_new < cost:
            rel_imp = (cost - cost_new) / max(cost, 1e-30)
            p, r, cost = p_new, r_new, cost_new
            lam = max(lam * 0.3, 1e-7)
            if rel_imp < 1e-10:
                break
        else:
            lam = min(lam * 5.0, 1e6)

    rel_err = float(np.sqrt(cost) / max(np.linalg.norm(delta_target * w), 1e-15))
    return p, rel_err


def solve_ed_dmft(
    ek: np.ndarray,
    u: float,
    beta: float,
    target_n: float,
    n_bath: int = 2,
    n_dmft: int = 25,
    mixing: float = 0.5,
) -> dict:
    """Self-consistent 2D Hubbard ED-DMFT solver (pure NumPy + ed_lehmann.py)."""
    nk = ek.shape[0]
    niv_fit = 64
    v_pos = np.arange(0, niv_fit, dtype=np.int64)
    vn_pos = (2.0 * v_pos + 1.0) * np.pi / beta

    box_dmft = FreqBox(beta=beta, niw=1, niv=niv_fit)
    vn_full = box_dmft.vn

    # Initial bath parameters (particle-hole asymmetric for doped t' != 0)
    if n_bath == 1:
        params = np.array([0.0, 1.2], dtype=np.float64)
    elif n_bath == 2:
        params = np.array([-1.2, 1.0, 1.2, 1.0], dtype=np.float64)
    else:
        raise ValueError("n_bath must be 1 or 2 for fast exact Lehmann G2 extraction.")

    mu = 0.5 * u * target_n - 1.0
    sig_pos = np.full(niv_fit, 0.5 * u * target_n, dtype=np.complex128)
    history = []
    imp = None

    for it in range(1, n_dmft + 1):
        # Build symmetric sigma on [-niv_fit, niv_fit)
        sig_sym = np.concatenate([np.conj(sig_pos[::-1]), sig_pos])
        sig_box_k = np.broadcast_to(
            sig_sym[None, None, :], (nk, nk, len(vn_full))
        ).copy()
        hartree = 0.5 * u * target_n
        mu, n_lat = adjust_mu_bisection(
            ek, sig_box_k, hartree, target_n, beta, box_dmft, mu, tol=1e-9
        )

        # Lattice local Green's function on positive frequencies
        gk = 1.0 / (
            1j * vn_pos[:, None, None] + mu - ek[None, :, :] - sig_pos[:, None, None]
        )
        g_loc = np.mean(gk, axis=(1, 2))
        delta_target = 1j * vn_pos + mu - sig_pos - 1.0 / g_loc

        params, fit_err = fit_bath_lm(delta_target, vn_pos, mu, params)
        ligands = tuple(
            (float(params[2 * l]), float(params[2 * l + 1])) for l in range(n_bath)
        )
        imp = ed_lehmann.Impurity(u=u, mu=mu, beta=beta, ligands=ligands)
        sig_imp_new = imp.siw(vn_pos)

        diff = float(np.max(np.abs(sig_imp_new - sig_pos)))
        sig_pos = (1.0 - mixing) * sig_pos + mixing * sig_imp_new
        history.append(
            {
                "iter": it,
                "mu": float(mu),
                "n_lat": float(n_lat),
                "n_imp": float(imp.n_d),
                "docc": float(imp.docc),
                "bath_fit_rel_err": fit_err,
                "delta_sigma": diff,
                "im_sigma_v0": float(sig_imp_new[0].imag),
            }
        )
        if diff < 1e-5 and it >= 4:
            break

    assert imp is not None
    return {
        "imp": imp,
        "mu": float(mu),
        "ligands": [(float(e), float(v)) for e, v in imp.ligands],
        "n_imp": float(imp.n_d),
        "docc": float(imp.docc),
        "chi_sp_loc": float(imp.chi_sp_static()),
        "history": history,
    }


def _simplex_kernel_torch(z1, z2, z3, beta: float):
    """Exact PyTorch FP64 port of ed_lehmann.simplex_kernel supporting batched path dim [P, n_w, n_v, n_v]."""
    import torch  # type: ignore

    x1 = z1
    x2 = z1 + z2
    x3 = x2 + z3
    deg_tol = 1e-9

    c0 = torch.abs(x2) < deg_tol
    c13 = torch.abs(x1 - x3) < deg_tol

    # Safe denominators to avoid 0/0 in masked branches
    s_x1 = torch.where(torch.abs(x1) < deg_tol, torch.ones_like(x1), x1)
    s_x2 = torch.where(c0, torch.ones_like(x2), x2)
    s_x3 = torch.where(torch.abs(x3) < deg_tol, torch.ones_like(x3), x3)
    s_12 = torch.where(torch.abs(x1 - x2) < deg_tol, torch.ones_like(x1), x1 - x2)
    s_13 = torch.where(c13, torch.ones_like(x1), x1 - x3)
    s_23 = torch.where(torch.abs(x2 - x3) < deg_tol, torch.ones_like(x2), x2 - x3)

    e1 = torch.exp(beta * x1)
    e2 = torch.exp(beta * x2)
    e3 = torch.exp(beta * x3)

    # 1. Generic 4 distinct nodes (0, x1, x2, x3)
    out = (
        -1.0 / (s_x1 * s_x2 * s_x3)
        + e1 / (s_x1 * s_12 * s_13)
        + e2 / (s_x2 * (-s_12) * s_23)
        + e3 / (s_x3 * (-s_13) * (-s_23))
    )

    def dd_ppqr(p, q, r, ep, eq, er):
        pq = torch.where(torch.abs(p - q) < deg_tol, torch.ones_like(p), p - q)
        pr = torch.where(torch.abs(p - r) < deg_tol, torch.ones_like(p), p - r)
        qr = torch.where(torch.abs(q - r) < deg_tol, torch.ones_like(q), q - r)
        return (
            beta * ep / (pq * pr)
            - ep * (1.0 / pq + 1.0 / pr) / (pq * pr)
            + eq / (pq * pq * qr)
            + er / (pr * pr * (-qr))
        )

    # 2. c0 & ~c13: nodes (0, 0, x1, x3)
    m2 = c0 & (~c13)
    if torch.any(m2):
        z0 = torch.zeros_like(x1)
        one = torch.ones_like(e1)
        out = torch.where(m2, dd_ppqr(z0, x1, x3, one, e1, e3), out)

    # 3. ~c0 & c13: nodes (x1, x1, 0, x2)
    m3 = (~c0) & c13
    if torch.any(m3):
        z0 = torch.zeros_like(x1)
        one = torch.ones_like(e1)
        out = torch.where(m3, dd_ppqr(x1, z0, x2, e1, one, e2), out)

    # 4. c0 & c13: nodes (0, 0, x1, x1)
    m4 = c0 & c13
    if torch.any(m4):
        v4 = beta * (1.0 + e1) / (s_x1 * s_x1) - 2.0 * (e1 - 1.0) / (s_x1 * s_x1 * s_x1)
        out = torch.where(m4, v4, out)

    return out


def g2_dens_magn_fast(
    imp: ed_lehmann.Impurity,
    niw: int,
    niv: int,
    bk,
    batch_paths: int = 256,
    *,
    ph_indices=None,
):
    """Lehmann G2 on the full ph box or a list of integer (m, v, v') triples.

    The latter lets the pp vertex sample its own transfer frequencies without
    constructing an enlarged rectangular ph grid.
    """
    if not bk.is_torch and ph_indices is None:
        g2_d, g2_m, _ = imp.g2_dens_magn(niw, niv)
        return g2_d, g2_m

    import itertools
    from collections import defaultdict

    beta, en, wts = imp.beta, imp.energies, imp.weights
    if ph_indices is None:
        m = np.arange(-niw, niw + 1)[:, None, None]
        v = np.arange(-niv, niv)[None, :, None]
        vp = np.arange(-niv, niv)[None, None, :]
    else:
        m, v, vp = (x[:, None, None] for x in ph_indices)
    wn = 2 * m * np.pi / beta
    vn = (2 * v + 1) * np.pi / beta
    vpn = (2 * vp + 1) * np.pi / beta
    freqs_t = [bk.asarray(x) for x in (1j * vn, -1j * (vn - wn), 1j * (vpn - wn))]
    shape = np.broadcast_shapes(m.shape, v.shape, vp.shape)
    simplex = _simplex_kernel_torch if bk.is_torch else ed_lehmann.simplex_kernel
    if not bk.is_torch:
        batch_paths = min(batch_paths, max(1, 500_000 // int(np.prod(shape))))

    d_key_mat = np.round((en[:, None] - en[None, :]) * 1e9).astype(np.int64)
    n_st = len(wts)

    def eval_spin_comp(spins: tuple[int, int, int, int]) -> np.ndarray:
        s1, s2, s3, s4 = spins
        ops = [imp.c_eig[s1], imp.cd_eig[s2], imp.c_eig[s3]]
        op4 = imp.cd_eig[s4]
        op4_nz = [np.nonzero(np.abs(op4[:, n0]) > 1e-13)[0] for n0 in range(n_st)]
        total = bk.zeros(shape)
        for perm in itertools.permutations(range(3)):
            inversions = sum(
                1 for i in range(3) for j in range(i + 1, 3) if perm[i] > perm[j]
            )
            sgn = -1.0 if inversions % 2 else 1.0
            a_op, b_op, c_op = (ops[p] for p in perm)
            fa, fb, fc = (freqs_t[p] for p in perm)
            a_nz = [np.nonzero(np.abs(a_op[n0]) > 1e-13)[0] for n0 in range(n_st)]
            b_nz = [np.nonzero(np.abs(b_op[n1]) > 1e-13)[0] for n1 in range(n_st)]

            paths: dict[tuple[int, int, int], float] = defaultdict(float)
            for n0 in range(n_st):
                nz3_base = op4_nz[n0]
                if nz3_base.size == 0:
                    continue
                w0_s = sgn * wts[n0]
                op4_col = op4[nz3_base, n0]
                for n1 in a_nz[n0]:
                    k1 = int(d_key_mat[n0, n1])
                    w01 = w0_s * a_op[n0, n1]
                    for n2 in b_nz[n1]:
                        k2 = int(d_key_mat[n1, n2])
                        w012 = w01 * b_op[n1, n2]
                        t3 = c_op[n2, nz3_base] * op4_col
                        for idx3 in np.nonzero(np.abs(t3) > 1e-13)[0]:
                            n3 = int(nz3_base[idx3])
                            paths[(k1, k2, int(d_key_mat[n2, n3]))] += w012 * t3[idx3]

            kept = []
            for (k1, k2, k3), amp in paths.items():
                d1, d2, d3 = k1 * 1e-9, k2 * 1e-9, k3 * 1e-9
                if (
                    abs(amp) * np.exp(beta * max(0.0, d1, d1 + d2, d1 + d2 + d3))
                    > 1e-22
                ):
                    kept.append((d1, d2, d3, amp))
            if not kept:
                continue
            arr = np.asarray(kept, dtype=np.float64)
            d1_all, d2_all, d3_all = (
                bk.asarray(x, complex_type=False) for x in arr.T[:3]
            )
            amp_all = bk.asarray(arr[:, 3])

            n_p = len(kept)
            for start in range(0, n_p, batch_paths):
                end = min(start + batch_paths, n_p)
                z1 = d1_all[start:end, None, None, None] + fa[None, :, :, :]
                z2 = d2_all[start:end, None, None, None] + fb[None, :, :, :]
                z3 = d3_all[start:end, None, None, None] + fc[None, :, :, :]
                kern = simplex(z1, z2, z3, beta)
                total += bk.einsum("p,pwvu->wvu", amp_all[start:end], kern)
        return bk.to_numpy(total / beta)

    dddd = eval_spin_comp((0, 0, 0, 0))
    dduu = eval_spin_comp((0, 0, 1, 1))
    uddu = eval_spin_comp((1, 0, 0, 1))
    g2_d = dddd + dduu
    g2_m = 0.5 * (uddu + dddd - dduu)
    return g2_d, g2_m


def complete_reference(
    imp: ed_lehmann.Impurity, box: FreqBox, bk
) -> dict[str, np.ndarray]:
    """Extract local ph and pp vertices with no zero padding inside either box.

    A pp transfer m_pp requires m_ph = v + v' + 1 - m_pp. Evaluate positive
    out-of-box transfers directly, using complex conjugation for negative ones.
    The ph transfer is nonzero here so there is no disconnected density term.
    """
    gd, gm = g2_dens_magn_fast(imp, box.niw, box.niv, bk)
    ref = extract_local_vertices_from_g2(imp.giw, gd, gm, box)
    m_ph = (
        box.v_idx[None, :, None]
        + box.v_idx[None, None, :]
        + 1
        - box.w_idx[:, None, None]
    )
    iw, iv, ip = np.where(m_ph > box.niw)
    v, vp = box.v_idx[iv], box.v_idx[ip]
    m = m_ph[iw, iv, ip]
    gd_extra, gm_extra = g2_dens_magn_fast(
        imp, box.niw, box.niv, bk, ph_indices=(m, v, vp)
    )

    # v - m_ph = m_pp - v' - 1, hence all four G legs fit this smaller grid.
    width = box.niv + box.niw
    g = imp.giw((2 * np.arange(-width, width) + 1) * np.pi / box.beta)
    chi_v = -box.beta * g[v + width] * g[v - m + width]
    chi_p = -box.beta * g[vp + width] * g[vp - m + width]
    bare = chi_v * (iv == ip)
    scale = -(box.beta**2) / (chi_v * chi_p)
    fd = scale * (box.beta * gd_extra.ravel() - bare)
    fm = scale * (box.beta * gm_extra.ravel() - bare)
    for key, values in (("f_S", 0.5 * (fd - 3 * fm)), ("f_T", 0.5 * (fd + fm))):
        ref[key][iw, iv, ip] = values
        ref[key][-1 - iw, -1 - iv, -1 - ip] = values.conj()
    return ref


def c4_rel_err(arr_2d: np.ndarray) -> float:
    nk = arr_2d.shape[0]
    rot = np.zeros_like(arr_2d)
    for ix in range(nk):
        for iy in range(nk):
            rot[ix, iy] = arr_2d[(-iy) % nk, ix]
    scale = max(float(np.max(np.abs(arr_2d))), 1e-15)
    return float(np.max(np.abs(arr_2d - rot)) / scale)
