"""GPU/CPU Finite-Difference Parquet DGA (fd-pDGA) solver in strict FP64 (complex128).

Implements Eq. (5) and Eq. (8) of Lihm, Kiese, Lee, Kugler, PNAS 123, e2525308123 (2026)
[arXiv:2505.20116] in SU(2) spin-diagonalized channels (D, M, S, T):

    Phi_tilde_r = f_r Pi_tilde_r F_r + I_tilde_r Pi_r F_r
                  + f_r pi_r I_tilde_r Pi_r F_r + f_r pi_r I_tilde_r

and its exact implicit per-(q, omega) linear form:

    [1 - f_r Pi_tilde_r - (1 + f_r pi_r) I_tilde_r Pi_r] F_r = f_r + (1 + f_r pi_r) I_tilde_r
    Phi_tilde_r = F_r - f_r - I_tilde_r

Supports:
- 0D (AIM / Hubbard atom / molecule) exact frequency-box fd-pDGA
- 2D square-lattice multi-form-factor Truncated Unity (TU) fd-pDGA (N_ff in {1, 5, 9, 13})
- Exact w >= 0 bosonic conjugation + D4 IBZ symmetry reduction (~10.6x fewer stored transfer points at 16x16, niw=12)
- Two-level n_ff=1 coarse-grid right-preconditioner (FGMRES) + GCRO-DR Krylov recycling
- Exact ladder-DGA limit (ladder_only=True sets I_tilde_r = 0)
- Schwinger-Dyson equation (SDE) with optional Lihm et al. Eq. (8) local-Sigma correction
- Physical susceptibilities, nonsingular Eliashberg pairing eigenvalues, and Table S2 sum-rules
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from gpu_fd_parquet.backend import Backend, get_backend
from gpu_fd_parquet.jfnk import (
    SolverResult,
    _gmres_matrix_free,
    solve_anderson,
    solve_jfnk,
    solve_picard,
)

# ---------------------------------------------------------------------------
# Frequency box & exact local vertex extraction (matching ed_lehmann.py)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FreqBox:
    beta: float
    niw: int  # bosonic m in [-niw, ..., +niw], length 2*niw + 1
    niv: int  # fermionic n in [-niv, ..., +niv - 1], length 2*niv

    @property
    def n_w(self) -> int:
        return 2 * self.niw + 1

    @property
    def n_w_pos(self) -> int:
        return self.niw + 1

    @property
    def n_v(self) -> int:
        return 2 * self.niv

    @property
    def w_idx(self) -> np.ndarray:
        return np.arange(-self.niw, self.niw + 1, dtype=np.int64)

    @property
    def v_idx(self) -> np.ndarray:
        return np.arange(-self.niv, self.niv, dtype=np.int64)

    @property
    def wn(self) -> np.ndarray:
        return 2.0 * np.pi * self.w_idx / self.beta

    @property
    def vn(self) -> np.ndarray:
        return (2.0 * self.v_idx + 1.0) * np.pi / self.beta


def extract_local_vertices_from_g2(
    g_fn,
    g2_d: np.ndarray,
    g2_m: np.ndarray,
    box: FreqBox,
) -> dict[str, np.ndarray]:
    """Extract full local vertices f_D, f_M (in ph convention) and f_S, f_T (in pp convention)
    from ed_lehmann.py's g2_dens_magn(niw, niv) output (WormPHConvention=1).

    In WormPHConvention=1:
      chi_m(w, v, v') = beta * g2_m(w, v, v')
      chi_d(w, v, v') = beta * [g2_d(w, v, v') - 2 * G(v) * G(v') * delta_{w,0}]
      chi_0(w, v)     = -beta * G(v) * G(v - w)
      chi_r(w, v, v') = chi_0(w, v) delta_{v,v'} - (1/beta^2) chi_0(w, v) f_r(w, v, v') chi_0(w, v')
    => f_r(w, v, v') = -beta^2 * [chi_r(w, v, v') - chi_0(w, v) delta_{v,v'}] / [chi_0(w, v) chi_0(w, v')].
    """
    beta = box.beta
    w_idx = box.w_idx
    v_idx = box.v_idx
    n_w, n_v = box.n_w, box.n_v

    v_min = int(v_idx.min() - w_idx.max())
    v_max = int(v_idx.max() - w_idx.min())
    all_v_int = np.arange(v_min, v_max + 1, dtype=np.int64)
    all_vn = (2.0 * all_v_int + 1.0) * np.pi / beta
    g_all = np.asarray(g_fn(all_vn), dtype=np.complex128)

    def g_at(n_arr: np.ndarray) -> np.ndarray:
        return g_all[n_arr - v_min]

    g_v = g_at(v_idx)
    g_vmw = g_at(v_idx[None, :] - w_idx[:, None])
    chi0 = -beta * g_v[None, :] * g_vmw

    chi_m = beta * np.asarray(g2_m, dtype=np.complex128)
    chi_d = beta * np.asarray(g2_d, dtype=np.complex128)
    w0 = box.niw
    chi_d[w0] = chi_d[w0] - 2.0 * beta * np.outer(g_v, g_v)

    eye_v = np.eye(n_v, dtype=np.complex128)[None, :, :]
    denom = chi0[:, :, None] * chi0[:, None, :]
    f_d = -(beta**2) * (chi_d - chi0[:, :, None] * eye_v) / denom
    f_m = -(beta**2) * (chi_m - chi0[:, :, None] * eye_v) / denom

    f_s = np.zeros((n_w, n_v, n_v), dtype=np.complex128)
    f_t = np.zeros((n_w, n_v, n_v), dtype=np.complex128)
    m_ph = v_idx[None, :, None] + v_idx[None, None, :] + 1 - w_idx[:, None, None]
    in_box = (m_ph >= -box.niw) & (m_ph <= box.niw)
    wi, vi, vpi = np.where(in_box)
    w_src = m_ph[wi, vi, vpi] + box.niw
    fd_src = f_d[w_src, vi, vpi]
    fm_src = f_m[w_src, vi, vpi]
    f_s[wi, vi, vpi] = 0.5 * (fd_src - 3.0 * fm_src)
    f_t[wi, vi, vpi] = 0.5 * (fd_src + fm_src)

    v_pp_min = int(w_idx.min() - v_idx.max() - 1)
    v_pp_max = int(w_idx.max() - v_idx.min() - 1)
    all_v_pp = np.arange(v_pp_min, v_pp_max + 1, dtype=np.int64)
    g_pp_all = np.asarray(
        g_fn((2.0 * all_v_pp + 1.0) * np.pi / beta), dtype=np.complex128
    )
    g_wm_v = g_pp_all[(w_idx[:, None] - v_idx[None, :] - 1) - v_pp_min]

    pi_ph = (1.0 / beta) * g_v[None, :] * g_vmw
    # Our outgoing pp frequency v' labels the second spin. Exchanging
    # the internal lines reverses the triplet, not the singlet (S9/S15).
    # pi_pp stores the singlet bubble. Triplet BSEs use its negative.
    pi_pp = -(0.5 / beta) * g_v[None, :] * g_wm_v

    return {
        "f_D": f_d,
        "f_M": f_m,
        "f_S": f_s,
        "f_T": f_t,
        "pi_ph": pi_ph,
        "pi_pp": pi_pp,
        "chi_d": chi_d,
        "chi_m": chi_m,
        "chi0": chi0,
    }


def check_crossing_symmetry_0d(f_d: np.ndarray, f_m: np.ndarray, box: FreqBox) -> float:
    """Verify exact SU(2) crossing symmetry on overlapping (w, v, v') box points."""
    w_idx = box.w_idx
    v_idx = box.v_idx
    m_c, vp_c = np.broadcast_arrays(
        v_idx[None, :, None] - v_idx[None, None, :],
        v_idx[None, :, None] - w_idx[:, None, None],
    )
    mask = (m_c >= -box.niw) & (m_c <= box.niw) & (vp_c >= -box.niv) & (vp_c < box.niv)
    wi, vi, vpi = np.where(mask)
    w_src = m_c[wi, vi, vpi] + box.niw
    vp_src = vp_c[wi, vi, vpi] + box.niv
    fd_c = -0.5 * f_d[w_src, vi, vp_src] - 1.5 * f_m[w_src, vi, vp_src]
    fm_c = -0.5 * f_d[w_src, vi, vp_src] + 0.5 * f_m[w_src, vi, vp_src]
    err_d = np.max(np.abs(f_d[wi, vi, vpi] - fd_c))
    err_m = np.max(np.abs(f_m[wi, vi, vpi] - fm_c))
    scale = max(
        float(np.max(np.abs(f_d[wi, vi, vpi]))),
        float(np.max(np.abs(f_m[wi, vi, vpi]))),
        1e-12,
    )
    return float(max(err_d, err_m) / scale)


# ---------------------------------------------------------------------------
# Precomputed frequency-crossing index maps (used by both 0D and 2D TU)
# ---------------------------------------------------------------------------


class FreqCrossingMaps:
    """Exact integer index maps between ph, ph-bar, and pp frequency grids."""

    def __init__(self, box: FreqBox):
        self.box = box
        w = box.w_idx
        v = box.v_idx
        niw, niv = box.niw, box.niv

        # 1. ph -> ph_bar: at (w, v, v'), source is (w' = v - v', v, v - w)
        m_pb, vp_pb = np.broadcast_arrays(
            v[None, :, None] - v[None, None, :],
            v[None, :, None] - w[:, None, None],
        )
        mask_pb = (m_pb >= -niw) & (m_pb <= niw) & (vp_pb >= -niv) & (vp_pb < niv)
        self.pb_dst = np.where(mask_pb)
        self.pb_src = (
            m_pb[self.pb_dst] + niw,
            self.pb_dst[1],
            vp_pb[self.pb_dst] + niv,
        )

        # 2. pp -> ph: at ph (w, v, v'), source pp is (w_pp = v + v' + 1 - w, v, v')
        m_pp = v[None, :, None] + v[None, None, :] + 1 - w[:, None, None]
        mask_pp2ph = (m_pp >= -niw) & (m_pp <= niw)
        self.pp2ph_dst = np.where(mask_pp2ph)
        self.pp2ph_src = (
            m_pp[self.pp2ph_dst] + niw,
            self.pp2ph_dst[1],
            self.pp2ph_dst[2],
        )

        # 3. ph -> pp (direct): identical index mapping to pp -> ph
        self.ph2pp_dir_dst = self.pp2ph_dst
        self.ph2pp_dir_src = self.pp2ph_src

        # 4. ph_bar -> pp (crossed): at pp (w_pp, v, v'), source ph is (w' = v - v', v, w_pp - v' - 1)
        m_cr, vp_cr = np.broadcast_arrays(
            v[None, :, None] - v[None, None, :],
            w[:, None, None] - v[None, None, :] - 1,
        )
        mask_cr = (m_cr >= -niw) & (m_cr <= niw) & (vp_cr >= -niv) & (vp_cr < niv)
        self.ph2pp_cr_dst = np.where(mask_cr)
        self.ph2pp_cr_src = (
            m_cr[self.ph2pp_cr_dst] + niw,
            self.ph2pp_cr_dst[1],
            vp_cr[self.ph2pp_cr_dst] + niv,
        )


# ---------------------------------------------------------------------------
# 0D Finite-Difference Parquet Solver (exact benchmark & divergence tests)
# ---------------------------------------------------------------------------


class FDParquet0D:
    """0D SU(2) finite-difference parquet solver (Lihm et al. PNAS 2026 Eq. 5)."""

    def __init__(
        self,
        box: FreqBox,
        ref: dict[str, np.ndarray],
        pi_target_ph: np.ndarray,
        pi_target_pp: np.ndarray,
        backend: Backend | None = None,
        ladder_only: bool = False,
    ):
        self.box = box
        self.bk = backend or get_backend("auto")
        self.ladder_only = ladder_only
        self.maps = FreqCrossingMaps(box)

        self.f_D = self.bk.asarray(ref["f_D"])
        self.f_M = self.bk.asarray(ref["f_M"])
        self.f_S = self.bk.asarray(ref["f_S"])
        self.f_T = self.bk.asarray(ref["f_T"])

        self.pi_ph = self.bk.asarray(ref["pi_ph"])
        self.pi_pp = self.bk.asarray(ref["pi_pp"])
        self.Pi_ph = self.bk.asarray(pi_target_ph)
        self.Pi_pp = self.bk.asarray(pi_target_pp)
        self.dPi_ph = self.Pi_ph - self.pi_ph
        self.dPi_pp = self.Pi_pp - self.pi_pp

        self.eye_v = self.bk.eye(box.n_v)[None, :, :]

    def _unpack(self, x):
        return x[0], x[1], x[2], x[3]

    def _compute_I_tilde(self, phi_D, phi_M, phi_S, phi_T):
        shape = (self.box.n_w, self.box.n_v, self.box.n_v)
        if self.ladder_only:
            z = self.bk.zeros(shape)
            return z, z, z, z

        I_D = self.bk.zeros(shape)
        I_M = self.bk.zeros(shape)
        I_S = self.bk.zeros(shape)
        I_T = self.bk.zeros(shape)

        d_dst, d_src = self.maps.pb_dst, self.maps.pb_src
        fd_pb = phi_D[d_src]
        fm_pb = phi_M[d_src]
        I_D[d_dst] = I_D[d_dst] - 0.5 * fd_pb - 1.5 * fm_pb
        I_M[d_dst] = I_M[d_dst] - 0.5 * fd_pb + 0.5 * fm_pb

        p_dst, p_src = self.maps.pp2ph_dst, self.maps.pp2ph_src
        fs_p = phi_S[p_src]
        ft_p = phi_T[p_src]
        I_D[p_dst] = I_D[p_dst] + 0.5 * fs_p + 1.5 * ft_p
        I_M[p_dst] = I_M[p_dst] - 0.5 * fs_p + 0.5 * ft_p

        pd_dst, pd_src = self.maps.ph2pp_dir_dst, self.maps.ph2pp_dir_src
        fd_dir = phi_D[pd_src]
        fm_dir = phi_M[pd_src]
        I_S[pd_dst] = I_S[pd_dst] + 0.5 * fd_dir - 1.5 * fm_dir
        I_T[pd_dst] = I_T[pd_dst] + 0.5 * fd_dir + 0.5 * fm_dir

        pc_dst, pc_src = self.maps.ph2pp_cr_dst, self.maps.ph2pp_cr_src
        fd_cr = phi_D[pc_src]
        fm_cr = phi_M[pc_src]
        I_S[pc_dst] = I_S[pc_dst] + 0.5 * fd_cr - 1.5 * fm_cr
        I_T[pc_dst] = I_T[pc_dst] - 0.5 * fd_cr - 0.5 * fm_cr

        return I_D, I_M, I_S, I_T

    def _implicit_fd_bse(self, f_r, pi_r, Pi_r, dPi_r, I_tilde_r):
        A_I = I_tilde_r + self.bk.matmul(f_r * pi_r[:, None, :], I_tilde_r)
        K = f_r * dPi_r[:, None, :] + A_I * Pi_r[:, None, :]
        lhs = self.eye_v - K
        rhs = f_r + A_I
        F_r = self.bk.solve(lhs, rhs)
        return F_r - f_r - I_tilde_r

    def fixed_point_map(self, x):
        phi_D, phi_M, phi_S, phi_T = self._unpack(x)
        I_D, I_M, I_S, I_T = self._compute_I_tilde(phi_D, phi_M, phi_S, phi_T)

        new_D = self._implicit_fd_bse(
            self.f_D, self.pi_ph, self.Pi_ph, self.dPi_ph, I_D
        )
        new_M = self._implicit_fd_bse(
            self.f_M, self.pi_ph, self.Pi_ph, self.dPi_ph, I_M
        )
        new_S = self._implicit_fd_bse(
            self.f_S, self.pi_pp, self.Pi_pp, self.dPi_pp, I_S
        )
        new_T = self._implicit_fd_bse(
            self.f_T, -self.pi_pp, -self.Pi_pp, -self.dPi_pp, I_T
        )
        return self.bk.stack([new_D, new_M, new_S, new_T], axis=0)

    def explicit_eq5_residual(self, x) -> float:
        phi_D, phi_M, phi_S, phi_T = self._unpack(x)
        I_D, I_M, I_S, I_T = self._compute_I_tilde(phi_D, phi_M, phi_S, phi_T)
        max_res = 0.0
        for phi_r, f_r, pi_r, Pi_r, dPi_r, I_r in (
            (phi_D, self.f_D, self.pi_ph, self.Pi_ph, self.dPi_ph, I_D),
            (phi_M, self.f_M, self.pi_ph, self.Pi_ph, self.dPi_ph, I_M),
            (phi_S, self.f_S, self.pi_pp, self.Pi_pp, self.dPi_pp, I_S),
            (phi_T, self.f_T, -self.pi_pp, -self.Pi_pp, -self.dPi_pp, I_T),
        ):
            F_r = f_r + I_r + phi_r
            term1 = self.bk.matmul(f_r * dPi_r[:, None, :], F_r)
            term2 = self.bk.matmul(I_r * Pi_r[:, None, :], F_r)
            term3 = self.bk.matmul(f_r * pi_r[:, None, :], term2)
            term4 = self.bk.matmul(f_r * pi_r[:, None, :], I_r)
            rhs = term1 + term2 + term3 + term4
            max_res = max(max_res, self.bk.max_abs(phi_r - rhs))
        return max_res

    def full_vertices(self, x) -> dict[str, np.ndarray]:
        phi_D, phi_M, phi_S, phi_T = self._unpack(x)
        I_D, I_M, I_S, I_T = self._compute_I_tilde(phi_D, phi_M, phi_S, phi_T)
        return {
            "F_D": self.bk.to_numpy(self.f_D + I_D + phi_D),
            "F_M": self.bk.to_numpy(self.f_M + I_M + phi_M),
            "F_S": self.bk.to_numpy(self.f_S + I_S + phi_S),
            "F_T": self.bk.to_numpy(self.f_T + I_T + phi_T),
            "Phi_D": self.bk.to_numpy(phi_D),
            "Phi_M": self.bk.to_numpy(phi_M),
            "Phi_S": self.bk.to_numpy(phi_S),
            "Phi_T": self.bk.to_numpy(phi_T),
        }

    def solve(
        self,
        method: str = "jfnk",
        tol: float = 1e-10,
        max_iter: int = 100,
        mixing: float = 0.5,
        x0=None,
    ) -> tuple[SolverResult, dict[str, np.ndarray]]:
        if x0 is None:
            x0 = self.bk.zeros((4, self.box.n_w, self.box.n_v, self.box.n_v))
        if self.ladder_only:
            x1 = self.fixed_point_map(x0)
            res = SolverResult(
                x=x1,
                converged=True,
                iterations=1,
                n_evals=1,
                residual_norm=0.0,
                history=[0.0],
                method="ladder-direct",
            )
            return res, self.full_vertices(x1)

        if method == "picard":
            res = solve_picard(
                self.fixed_point_map,
                x0,
                self.bk,
                tol=tol,
                max_iter=max_iter,
                mixing=mixing,
            )
        elif method == "anderson":
            res = solve_anderson(
                self.fixed_point_map,
                x0,
                self.bk,
                tol=tol,
                max_iter=max_iter,
                beta_mix=mixing,
            )
        elif method == "jfnk":
            res = solve_jfnk(
                self.fixed_point_map, x0, self.bk, tol=tol, max_iter=max_iter
            )
        else:
            raise ValueError(f"Unknown method '{method}'.")
        return res, self.full_vertices(res.x)


def compute_sde_0d(
    u: float,
    n_occ: float,
    g_fn,
    f_d: np.ndarray,
    f_m: np.ndarray,
    box: FreqBox,
) -> np.ndarray:
    """Schwinger-Dyson equation in 0D:
    Sigma(i nu) = U*n/2 - (U / (2*beta^2)) sum_{w, v'} G(v - w) G(v') G(v' - w) [F_D - F_M](w, v, v')
    """
    beta = box.beta
    w_idx = box.w_idx
    v_idx = box.v_idx
    v_min = int(v_idx.min() - w_idx.max())
    v_max = int(v_idx.max() - w_idx.min())
    all_v = np.arange(v_min, v_max + 1, dtype=np.int64)
    g_all = np.asarray(g_fn((2.0 * all_v + 1.0) * np.pi / beta), dtype=np.complex128)
    g_v = g_all[v_idx - v_min]
    g_vmw = g_all[(v_idx[None, :] - w_idx[:, None]) - v_min]

    f_ud = 0.5 * (f_d - f_m)
    gv_gvmw = g_v[None, :] * g_vmw
    sigma_corr = -(u / (beta**2)) * np.einsum(
        "wv,wvp,wp->v", g_vmw, f_ud, gv_gvmw, optimize=True
    )
    return 0.5 * u * n_occ + sigma_corr


# ---------------------------------------------------------------------------
# 2D Square-Lattice Multi-Form-Factor Truncated Unity (TU) fd-pDGA
# ---------------------------------------------------------------------------


def build_square_form_factors(
    nk: int, n_ff: int = 5
) -> tuple[list[tuple[int, int]], np.ndarray, np.ndarray]:
    """Orthonormal 2D square-lattice form factors for N_ff in {1, 5, 9, 13}.

    Returns:
      bonds: list of (dx, dy) integer lattice vectors of length n_ff
      U_fb:  [n_ff, n_ff] unitary matrix mapping bond plane waves e^{i k.b} -> f_l(k)
      fk:    [n_ff, nk, nk] form-factor values f_l(kx, ky)
    """
    if n_ff == 1:
        bonds = [(0, 0)]
        U = np.array([[1.0]], dtype=np.complex128)
    elif n_ff == 5:
        bonds = [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)]
        U = np.array(
            [
                [1.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.5, 0.5, 0.5, 0.5],
                [0.0, 0.5, 0.5, -0.5, -0.5],
                [0.0, -1j / np.sqrt(2), 1j / np.sqrt(2), 0.0, 0.0],
                [0.0, 0.0, 0.0, -1j / np.sqrt(2), 1j / np.sqrt(2)],
            ],
            dtype=np.complex128,
        )
    elif n_ff == 9:
        bonds = [
            (0, 0),
            (1, 0),
            (-1, 0),
            (0, 1),
            (0, -1),
            (1, 1),
            (1, -1),
            (-1, 1),
            (-1, -1),
        ]
        U = np.zeros((9, 9), dtype=np.complex128)
        U[0, 0] = 1.0
        U[1, 1:5] = [0.5, 0.5, 0.5, 0.5]
        U[2, 1:5] = [0.5, 0.5, -0.5, -0.5]
        U[3, 1:3] = [-1j / np.sqrt(2), 1j / np.sqrt(2)]
        U[4, 3:5] = [-1j / np.sqrt(2), 1j / np.sqrt(2)]
        U[5, 5:9] = [0.5, 0.5, 0.5, 0.5]
        U[6, 5:9] = [-0.5, 0.5, 0.5, -0.5]
        U[7, 5:9] = [-0.5j, -0.5j, 0.5j, 0.5j]
        U[8, 5:9] = [-0.5j, 0.5j, -0.5j, 0.5j]
    elif n_ff == 13:
        bonds, U9, _ = build_square_form_factors(nk, 9)
        bonds = bonds + [(2, 0), (-2, 0), (0, 2), (0, -2)]
        U = np.zeros((13, 13), dtype=np.complex128)
        U[:9, :9] = U9
        U[9, 9:13] = [0.5, 0.5, 0.5, 0.5]
        U[10, 9:13] = [0.5, 0.5, -0.5, -0.5]
        U[11, 9:11] = [-1j / np.sqrt(2), 1j / np.sqrt(2)]
        U[12, 11:13] = [-1j / np.sqrt(2), 1j / np.sqrt(2)]
    else:
        raise ValueError(f"n_ff must be 1, 5, 9, or 13; got {n_ff}.")

    k_1d = 2.0 * np.pi * np.arange(nk) / nk
    kx, ky = np.meshgrid(k_1d, k_1d, indexing="ij")
    phase = np.stack([np.exp(1j * (bx * kx + by * ky)) for bx, by in bonds], axis=0)
    fk = np.einsum("lb,bxy->lxy", U, phase)
    return bonds, U, fk


def _apply_d4_op(g: int, qx: int, qy: int, nk: int) -> tuple[int, int]:
    """Apply the g-th D4 square-lattice point-group operation (g in 0..7) to (qx, qy) mod nk."""
    if g == 0:
        return qx % nk, qy % nk
    if g == 1:
        return (-qy) % nk, qx % nk
    if g == 2:
        return (-qx) % nk, (-qy) % nk
    if g == 3:
        return qy % nk, (-qx) % nk
    if g == 4:
        return qx % nk, (-qy) % nk
    if g == 5:
        return (-qx) % nk, qy % nk
    if g == 6:
        return qy % nk, qx % nk
    if g == 7:
        return (-qy) % nk, (-qx) % nk
    raise ValueError(f"Invalid D4 element g={g}")


class SymmetryMap2D:
    """Exact D4 IBZ + bosonic w >= 0 conjugation reduction for 2D square-lattice TU vertices.

    Exploits two exact symmetries that hold for arbitrary doping n and hopping t':
      1. Bosonic conjugation: Phi(q, -w, -v, l1, -v', l2) = conj(Phi(q, w, v, l1, v', l2))
         (since all square form factors f_l(k) are real and G(k, -iv) = G*(k, iv)).
      2. D4 point group: Phi(g q, w) = (I_{nv} x R_g) Phi(q, w) (I_{nv} x R_g^T)
         where R_g is an exact signed permutation matrix on the n_ff form factors.

    Reduces state vector, Krylov basis, and batched BSE solves by:
      - 4x4:   16 -> 6  (2.67x) x ~1.8x(w>=0) = ~4.8x
      - 8x8:   64 -> 15 (4.27x) x ~1.8x(w>=0) = ~7.7x
      - 16x16: 256 -> 45 (5.69x) x 1.86x(w>=0) = 10.57x
      - 32x32: 1024 -> 153 (6.69x) x 1.92x(w>=0) = 12.86x
    """

    def __init__(
        self, nk: int, n_ff: int, box: FreqBox, fk_np: np.ndarray, bk: Backend
    ):
        self.nk = nk
        self.nk2 = nk * nk
        self.n_ff = n_ff
        self.box = box
        self.bk = bk
        self.n_w = box.n_w
        self.n_w_pos = box.n_w_pos
        self.n_v = box.n_v
        self.M = self.n_v * n_ff

        # 1. Build IBZ representatives 0 <= qy <= qx <= nk // 2
        self.ibz_coords: list[tuple[int, int]] = [
            (qx, qy) for qx in range(nk // 2 + 1) for qy in range(qx + 1)
        ]
        self.n_ibz = len(self.ibz_coords)
        ibz_lookup = {coord: idx for idx, coord in enumerate(self.ibz_coords)}
        ibz_flat_np = np.array(
            [qx * nk + qy for qx, qy in self.ibz_coords], dtype=np.int64
        )
        self.ibz_flat_np = ibz_flat_np

        # 2. Map every full-BZ q = (qx, qy) to (ibz_idx, g) with g(q_ibz) == q
        q_to_ibz = np.empty(self.nk2, dtype=np.int64)
        q_to_g = np.empty(self.nk2, dtype=np.int64)
        mult_q = np.zeros(self.n_ibz, dtype=np.float64)
        for qx in range(nk):
            for qy in range(nk):
                q_flat = qx * nk + qy
                found = False
                for g_cand in range(8):
                    cx, cy = _apply_d4_op(g_cand, qx, qy, nk)
                    if (cx, cy) in ibz_lookup:
                        for g_fwd in range(8):
                            fx, fy = _apply_d4_op(g_fwd, cx, cy, nk)
                            if fx == qx and fy == qy:
                                idx = ibz_lookup[(cx, cy)]
                                q_to_ibz[q_flat] = idx
                                q_to_g[q_flat] = g_fwd
                                mult_q[idx] += 1.0
                                found = True
                                break
                        if found:
                            break
                assert found, f"Failed to map q=({qx},{qy}) to D4 IBZ"

        assert int(np.sum(mult_q)) == self.nk2
        self.q_to_ibz_np = q_to_ibz
        self.q_to_g_np = q_to_g
        self.mult_q_np = mult_q

        # 3. Derive exact signed-permutation matrices R_g on form factors directly from fk_np
        #    f_a(g k) = sum_b R_g[a, b] f_b(k) = sign[g, a] * f_{perm[g, a]}(k)
        # Note: if nk == 2, sin(k)=0 everywhere so we use a 4x4 probe grid to get the true analytic R_g!
        nk_probe = max(nk, 4)
        _, _, fk_probe = build_square_form_factors(nk_probe, n_ff)
        perm_np = np.zeros((8, n_ff), dtype=np.int64)
        sign_np = np.zeros((8, n_ff), dtype=np.float64)
        for g in range(8):
            fk_rot = np.zeros_like(fk_probe)
            for ix in range(nk_probe):
                for iy in range(nk_probe):
                    gx, gy = _apply_d4_op(g, ix, iy, nk_probe)
                    fk_rot[:, ix, iy] = fk_probe[:, gx, gy]
            R_g = np.einsum("axy,bxy->ab", fk_rot, np.conj(fk_probe)) / (
                nk_probe * nk_probe
            )
            R_round = np.round(R_g.real)
            if np.max(np.abs(R_g - R_round)) > 1e-11:
                raise RuntimeError(
                    f"Form factors do not form a signed-permutation rep under D4 g={g}"
                )
            for a in range(n_ff):
                nz = np.where(np.abs(R_round[a]) > 0.5)[0]
                assert len(nz) == 1, f"Non-permutation row in R_g for g={g}, a={a}"
                perm_np[g, a] = int(nz[0])
                sign_np[g, a] = float(R_round[a, nz[0]])
        self.perm_np = perm_np
        self.sign_np = sign_np

        # 4. Group full-BZ q indices by g for vectorized scatter-free expansion
        self.q_by_g: list = []
        self.ibz_by_g: list = []
        self.perm_t: list = []
        self.sign_mat_t: list = []
        for g in range(8):
            q_idx_g = np.where(q_to_g == g)[0].astype(np.int64)
            ibz_idx_g = q_to_ibz[q_idx_g].astype(np.int64)
            s_mat = np.outer(sign_np[g], sign_np[g]).reshape(1, 1, 1, n_ff, 1, n_ff)
            if bk.is_torch:
                import torch  # type: ignore

                self.q_by_g.append(
                    torch.as_tensor(q_idx_g, dtype=torch.int64, device=bk.device)
                )
                self.ibz_by_g.append(
                    torch.as_tensor(ibz_idx_g, dtype=torch.int64, device=bk.device)
                )
                self.perm_t.append(
                    torch.as_tensor(perm_np[g], dtype=torch.int64, device=bk.device)
                )
                self.sign_mat_t.append(
                    torch.as_tensor(s_mat, dtype=torch.float64, device=bk.device)
                )
            else:
                self.q_by_g.append(q_idx_g)
                self.ibz_by_g.append(ibz_idx_g)
                self.perm_t.append(perm_np[g])
                self.sign_mat_t.append(s_mat)

        if bk.is_torch:
            import torch  # type: ignore

            self.ibz_flat_t = torch.as_tensor(
                ibz_flat_np, dtype=torch.int64, device=bk.device
            )
            self.q_to_ibz_t = torch.as_tensor(
                q_to_ibz, dtype=torch.int64, device=bk.device
            )
        else:
            self.ibz_flat_t = ibz_flat_np
            self.q_to_ibz_t = q_to_ibz

        # 5. Exact orbit-multiplicity weights for reduced-space inner products:
        #    sum(weights * |x_red|^2) == sum(|x_full|^2)
        mult_w = np.full(self.n_w_pos, 2.0, dtype=np.float64)
        mult_w[0] = 1.0  # w = 0 is self-conjugate
        w_np = mult_q[None, :, None, None, None] * mult_w[None, None, :, None, None]
        self.inner_weights = bk.asarray(w_np, complex_type=False)

    def expand_channel(self, phi_red):
        """Expand single channel [n_ibz, n_w_pos, M, M] -> full BZ [nk2, n_w, M, M]."""
        n_v, n_ff = self.n_v, self.n_ff
        if n_ff == 1:
            phi_pos = phi_red[self.q_to_ibz_t]  # [nk2, n_w_pos, n_v, n_v]
            if self.box.niw == 0:
                return phi_pos
            if self.bk.is_torch:
                import torch  # type: ignore

                phi_neg = torch.conj(torch.flip(phi_pos[:, 1:, :, :], dims=(1, 2, 3)))
                return torch.cat([phi_neg, phi_pos], dim=1)
            phi_neg = np.conj(phi_pos[:, 1:, :, :][:, ::-1, ::-1, ::-1])
            return np.concatenate([phi_neg, phi_pos], axis=1)

        phi_red_6d = phi_red.reshape(self.n_ibz, self.n_w_pos, n_v, n_ff, n_v, n_ff)
        phi_pos_6d = self.bk.zeros((self.nk2, self.n_w_pos, n_v, n_ff, n_v, n_ff))
        for g in range(8):
            q_idx = self.q_by_g[g]
            if (int(q_idx.numel()) if self.bk.is_torch else int(q_idx.size)) == 0:
                continue
            src = phi_red_6d[self.ibz_by_g[g]]
            if g == 0:
                phi_pos_6d[q_idx] = src
            else:
                p = self.perm_t[g]
                # Permute form-factor axes (3 and 5) and apply sign outer product
                if self.bk.is_torch:
                    rot = src.index_select(3, p).index_select(5, p) * self.sign_mat_t[g]
                else:
                    rot = src[:, :, :, p, :, :][:, :, :, :, :, p] * self.sign_mat_t[g]
                phi_pos_6d[q_idx] = rot

        if self.box.niw == 0:
            return phi_pos_6d.reshape(self.nk2, self.n_w, self.M, self.M)

        if self.bk.is_torch:
            import torch  # type: ignore

            phi_neg_6d = torch.conj(
                torch.flip(phi_pos_6d[:, 1:, :, :, :, :], dims=(1, 2, 4))
            )
            full_6d = torch.cat([phi_neg_6d, phi_pos_6d], dim=1)
        else:
            phi_neg_6d = np.conj(
                phi_pos_6d[:, 1:, :, :, :, :][:, ::-1, ::-1, :, ::-1, :]
            )
            full_6d = np.concatenate([phi_neg_6d, phi_pos_6d], axis=1)
        return full_6d.reshape(self.nk2, self.n_w, self.M, self.M)

    def restrict_channel(self, phi_full):
        """Restrict full-BZ channel [nk2, n_w, M, M] -> [n_ibz, n_w_pos, M, M]."""
        return phi_full[self.ibz_flat_t][:, self.box.niw :, :, :]

    def restrict_pos_channel(self, phi_pos_full):
        """Restrict w>=0 full-BZ channel [nk2, n_w_pos, M, M] -> [n_ibz, n_w_pos, M, M]."""
        return phi_pos_full[self.ibz_flat_t]

    def expand_state(self, x_red):
        """Expand 4-channel reduced state [4, n_ibz, n_w_pos, M, M] -> [4, nk2, n_w, M, M]."""
        return self.bk.stack([self.expand_channel(x_red[c]) for c in range(4)], axis=0)

    def restrict_state(self, x_full):
        """Restrict 4-channel full state [4, nk2, n_w, M, M] -> [4, n_ibz, n_w_pos, M, M]."""
        return self.bk.stack(
            [self.restrict_channel(x_full[c]) for c in range(4)], axis=0
        )


class TUCrossingMaps2D:
    """Sparse real-space bond-shift tables for exact multi-form-factor TU channel projections."""

    def __init__(self, nk: int, bonds: list[tuple[int, int]]):
        self.nk = nk
        self.n_ff = len(bonds)

        # On a finite torus all bond momenta are defined modulo nk. In particular,
        # +2 and -2 on a 4×4 grid are the same shift and must be counted once.
        def periodic(x, y):
            return x % nk, y % nk

        bond_to_idx = {periodic(*b): i for i, b in enumerate(bonds)}
        if len(bond_to_idx) != self.n_ff:
            raise ValueError(f"Form-factor bonds alias on the {nk}×{nk} momentum grid")

        pb_rules = []
        for i1, (b1x, b1y) in enumerate(bonds):
            for i2, (b2x, b2y) in enumerate(bonds):
                for j2, (rx, ry) in enumerate(bonds):
                    b1_out = periodic(b1x + rx - b2x, b1y + ry - b2y)
                    if b1_out in bond_to_idx:
                        j1 = bond_to_idx[b1_out]
                        pb_rules.append(
                            (j1, j2, b2x % nk, b2y % nk, i1, i2, rx % nk, ry % nk)
                        )
        self.pb_rules = pb_rules

        ph2pp_rules = []
        cand_R = set()
        for b1 in bonds:
            for b_out in bonds:
                cand_R.add(periodic(b_out[0] - b1[0], b_out[1] - b1[1]))
        for i1, (b1x, b1y) in enumerate(bonds):
            for i2, (b2x, b2y) in enumerate(bonds):
                for rx, ry in cand_R:
                    b1_pp = periodic(b1x + rx, b1y + ry)
                    b2_pp = periodic(b2x - rx, b2y - ry)
                    if b1_pp in bond_to_idx and b2_pp in bond_to_idx:
                        j1 = bond_to_idx[b1_pp]
                        j2 = bond_to_idx[b2_pp]
                        ph2pp_rules.append(
                            (j1, j2, (-rx) % nk, (-ry) % nk, i1, i2, rx % nk, ry % nk)
                        )
        self.ph2pp_rules = ph2pp_rules

        self.pp2ph_rules = [
            (i1, i2, rx, ry, j1, j2, rpx, rpy)
            for (j1, j2, rpx, rpy, i1, i2, rx, ry) in ph2pp_rules
        ]

        pb2pp_rules = []
        for i1, (b1x, b1y) in enumerate(bonds):
            for i2, (b2x, b2y) in enumerate(bonds):
                for rx, ry in cand_R:
                    b1_pp = periodic(b1x + rx, b1y + ry)
                    b2_pp = periodic(rx - b2x, ry - b2y)
                    if b1_pp in bond_to_idx and b2_pp in bond_to_idx:
                        j1 = bond_to_idx[b1_pp]
                        j2 = bond_to_idx[b2_pp]
                        pb2pp_rules.append(
                            (j1, j2, (-b2x) % nk, (-b2y) % nk, i1, i2, rx % nk, ry % nk)
                        )
        self.pb2pp_rules = pb2pp_rules


def compute_lattice_bubbles_tu(
    ek: np.ndarray,
    sigma_loc,
    mu: float,
    box: FreqBox,
    n_ff: int = 5,
    bk: Backend | None = None,
    sigma_k_all: np.ndarray | None = None,
) -> tuple[object, object, np.ndarray]:
    """Compute 2D lattice TU bubbles Pi_ph[qx, qy, w, v, l1, l2] and Pi_pp[qx, qy, w, v, l1, l2]
    using 2D FFT convolutions (O(N_k log N_k) per frequency/form-factor pair).
    """
    bk = bk or get_backend("auto")
    nk = ek.shape[0]
    _, _, fk_np = build_square_form_factors(nk, n_ff)
    fk = bk.asarray(fk_np)

    w_idx = box.w_idx
    v_idx = box.v_idx
    v_min = int(min(v_idx.min() - w_idx.max(), w_idx.min() - v_idx.max() - 1))
    v_max = int(max(v_idx.max() - w_idx.min(), w_idx.max() - v_idx.min() - 1))
    all_v = np.arange(v_min, v_max + 1, dtype=np.int64)
    all_vn = (2.0 * all_v + 1.0) * np.pi / box.beta

    if sigma_k_all is not None:
        sig_k = np.asarray(sigma_k_all, dtype=np.complex128)
        gk_all_np = 1.0 / (1j * all_vn[:, None, None] + mu - ek[None, :, :] - sig_k)
    else:
        sig_all = np.asarray(sigma_loc(all_vn), dtype=np.complex128)
        gk_all_np = 1.0 / (
            1j * all_vn[:, None, None] + mu - ek[None, :, :] - sig_all[:, None, None]
        )
    gk_all = bk.asarray(gk_all_np)

    g_v = gk_all[v_idx - v_min]
    ff_prod = bk.conj(fk)[:, None, :, :] * fk[None, :, :, :]
    A_k = g_v[:, None, None, :, :] * ff_prod[None, :, :, :, :]
    A_r = bk.ifft2(A_k, axes=(-2, -1))

    G_fft = bk.fft2(gk_all, axes=(-2, -1)) / (nk * nk)
    G_ifft = bk.ifft2(gk_all, axes=(-2, -1))

    idx_ph = (v_idx[None, :] - w_idx[:, None]) - v_min
    idx_pp = (w_idx[:, None] - v_idx[None, :] - 1) - v_min

    B_ph_r = G_fft[idx_ph]
    B_pp_r = G_ifft[idx_pp]

    Pi_ph = (1.0 / box.beta) * bk.fft2(
        A_r[None, :, :, :, :, :] * B_ph_r[:, :, None, None, :, :], axes=(-2, -1)
    )
    Pi_pp = -(0.5 / box.beta) * bk.fft2(
        A_r[None, :, :, :, :, :] * B_pp_r[:, :, None, None, :, :], axes=(-2, -1)
    )
    Pi_ph = (
        Pi_ph.transpose(4, 5, 0, 1, 2, 3)
        if not bk.is_torch
        else Pi_ph.permute(4, 5, 0, 1, 2, 3)
    )
    Pi_pp = (
        Pi_pp.transpose(4, 5, 0, 1, 2, 3)
        if not bk.is_torch
        else Pi_pp.permute(4, 5, 0, 1, 2, 3)
    )
    return Pi_ph, Pi_pp, gk_all_np


class FDParquet2DTU:
    """2D square-lattice Multi-Form-Factor Truncated Unity fd-pDGA solver (FP64).

    When `use_symmetry=True` (default), solves in the exact reduced
    D4 IBZ + bosonic w >= 0 subspace of shape [4, n_ibz, n_w_pos, M, M] with exact
    orbit-weighted inner products, expanding to full BZ [nk2, n_w, M, M] on output.
    """

    def __init__(
        self,
        ek: np.ndarray,
        sigma_loc_fn,
        mu: float,
        box: FreqBox,
        ref: dict[str, np.ndarray],
        n_ff: int = 5,
        backend: Backend | None = None,
        ladder_only: bool = False,
        sigma_k_all: np.ndarray | None = None,
        use_symmetry: bool = True,
        _precomputed_bubbles: tuple[object, object, np.ndarray] | None = None,
    ):
        self.ek = np.asarray(ek, dtype=np.float64)
        self.nk = self.ek.shape[0]
        self.nk2 = self.nk * self.nk
        self.mu = mu
        self.box = box
        self.n_ff = n_ff
        self.M = box.n_v * n_ff
        self.bk = backend or get_backend("auto")
        self.ladder_only = ladder_only
        self.sigma_loc_fn = sigma_loc_fn
        self.sigma_k_all = sigma_k_all
        self._ref_np = ref
        self.use_symmetry = bool(use_symmetry)

        self.bonds, U_np, self.fk_np = build_square_form_factors(self.nk, n_ff)
        # ifft2 on q reconstructs exp(-i q·R). The crossing rules require the
        # same sign on the first fermion leg, exp(-i k·b1 + i k'·b2).
        # For real form factors the coefficients in that basis are U_np*.
        self.U = self.bk.asarray(U_np.conj())
        self.U_dag = (
            self.bk.conj(self.U.T)
            if not self.bk.is_torch
            else torch_transpose_conj(self.U)
        )
        self.f_maps = FreqCrossingMaps(box)
        self.tu_maps = TUCrossingMaps2D(self.nk, self.bonds)

        # Full-w TU rules (used by _project_channel and non-symmetry mode)
        self._tu_compiled = {
            "pb": self._compile_tu_rules(
                self.tu_maps.pb_rules,
                self.f_maps.pb_dst,
                self.f_maps.pb_src,
                pos_w_only=False,
            ),
            "pp2ph": self._compile_tu_rules(
                self.tu_maps.pp2ph_rules,
                self.f_maps.pp2ph_dst,
                self.f_maps.pp2ph_src,
                pos_w_only=False,
            ),
            "ph2pp": self._compile_tu_rules(
                self.tu_maps.ph2pp_rules,
                self.f_maps.ph2pp_dir_dst,
                self.f_maps.ph2pp_dir_src,
                pos_w_only=False,
            ),
            "pb2pp": self._compile_tu_rules(
                self.tu_maps.pb2pp_rules,
                self.f_maps.ph2pp_cr_dst,
                self.f_maps.ph2pp_cr_src,
                pos_w_only=False,
            ),
        }

        if self.use_symmetry:
            self.sym: SymmetryMap2D | None = SymmetryMap2D(
                self.nk, n_ff, box, self.fk_np, self.bk
            )
            self._tu_compiled_pos = {
                "pb": self._compile_tu_rules(
                    self.tu_maps.pb_rules,
                    self.f_maps.pb_dst,
                    self.f_maps.pb_src,
                    pos_w_only=True,
                ),
                "pp2ph": self._compile_tu_rules(
                    self.tu_maps.pp2ph_rules,
                    self.f_maps.pp2ph_dst,
                    self.f_maps.pp2ph_src,
                    pos_w_only=True,
                ),
                "ph2pp": self._compile_tu_rules(
                    self.tu_maps.ph2pp_rules,
                    self.f_maps.ph2pp_dir_dst,
                    self.f_maps.ph2pp_dir_src,
                    pos_w_only=True,
                ),
                "pb2pp": self._compile_tu_rules(
                    self.tu_maps.pb2pp_rules,
                    self.f_maps.ph2pp_cr_dst,
                    self.f_maps.ph2pp_cr_src,
                    pos_w_only=True,
                ),
            }
            self.n_q_state = self.sym.n_ibz
            self.n_w_state = box.n_w_pos
        else:
            self.sym = None
            self._tu_compiled_pos = None
            self.n_q_state = self.nk2
            self.n_w_state = box.n_w

        if _precomputed_bubbles is not None:
            Pi_ph_flat, Pi_pp_flat, self.gk_all_np = _precomputed_bubbles
            self.Pi_ph = Pi_ph_flat
            self.Pi_pp = Pi_pp_flat
        else:
            Pi_ph_6d, Pi_pp_6d, self.gk_all_np = compute_lattice_bubbles_tu(
                self.ek,
                sigma_loc_fn,
                mu,
                box,
                n_ff=n_ff,
                bk=self.bk,
                sigma_k_all=sigma_k_all,
            )
            self.Pi_ph = Pi_ph_6d.reshape(self.nk2, box.n_w, box.n_v, n_ff, n_ff)
            self.Pi_pp = Pi_pp_6d.reshape(self.nk2, box.n_w, box.n_v, n_ff, n_ff)

        def embed_local_f(f_loc_np: np.ndarray):
            arr = np.zeros((box.n_w, box.n_v, n_ff, box.n_v, n_ff), dtype=np.complex128)
            arr[:, :, 0, :, 0] = f_loc_np
            return self.bk.asarray(arr.reshape(box.n_w, self.M, self.M))

        self.f_D = embed_local_f(ref["f_D"])
        self.f_M = embed_local_f(ref["f_M"])
        self.f_S = embed_local_f(ref["f_S"])
        self.f_T = embed_local_f(ref["f_T"])

        def embed_local_pi(pi_loc_np: np.ndarray):
            arr = np.zeros((box.n_w, box.n_v, n_ff, n_ff), dtype=np.complex128)
            arr[:, :, 0, 0] = pi_loc_np
            return self.bk.asarray(arr)

        self.pi_ph = embed_local_pi(ref["pi_ph"])
        self.pi_pp = embed_local_pi(ref["pi_pp"])
        self.dPi_ph = self.Pi_ph - self.pi_ph[None, :, :, :, :]
        self.dPi_pp = self.Pi_pp - self.pi_pp[None, :, :, :, :]
        self.eye_M = self.bk.eye(self.M)[None, None, :, :]

        # Reduced-space slices for IBZ + w >= 0 BSE solves
        if self.use_symmetry and self.sym is not None:
            w0 = box.niw
            ibz = self.sym.ibz_flat_t
            self.f_D_s = self.f_D[w0:]
            self.f_M_s = self.f_M[w0:]
            self.f_S_s = self.f_S[w0:]
            self.f_T_s = self.f_T[w0:]
            self.pi_ph_s = self.pi_ph[w0:]
            self.pi_pp_s = self.pi_pp[w0:]
            self.Pi_ph_s = self.Pi_ph[ibz][:, w0:]
            self.Pi_pp_s = self.Pi_pp[ibz][:, w0:]
            self.dPi_ph_s = self.dPi_ph[ibz][:, w0:]
            self.dPi_pp_s = self.dPi_pp[ibz][:, w0:]
        else:
            self.f_D_s, self.f_M_s, self.f_S_s, self.f_T_s = (
                self.f_D,
                self.f_M,
                self.f_S,
                self.f_T,
            )
            self.pi_ph_s, self.pi_pp_s = self.pi_ph, self.pi_pp
            self.Pi_ph_s, self.Pi_pp_s = self.Pi_ph, self.Pi_pp
            self.dPi_ph_s, self.dPi_pp_s = self.dPi_ph, self.dPi_pp

    @property
    def state_shape(self) -> tuple[int, int, int, int, int]:
        return (4, self.n_q_state, self.n_w_state, self.M, self.M)

    @property
    def inner_weights(self):
        return (
            self.sym.inner_weights
            if (self.use_symmetry and self.sym is not None)
            else None
        )

    def _compile_tu_rules(self, rules, f_dst, f_src, pos_w_only: bool = False):
        """Precompile flat 1D gather/scatter index arrays for zero-Python-loop TU projection."""
        nk, n_w_src, n_v, n_ff = self.nk, self.box.n_w, self.box.n_v, self.n_ff
        w_d, v_d, vp_d = (np.asarray(a, dtype=np.int64) for a in f_dst)
        w_s, v_s, vp_s = (np.asarray(a, dtype=np.int64) for a in f_src)

        if pos_w_only:
            mask = w_d >= self.box.niw
            w_d = w_d[mask] - self.box.niw
            v_d = v_d[mask]
            vp_d = vp_d[mask]
            w_s = w_s[mask]
            v_s = v_s[mask]
            vp_s = vp_s[mask]
            n_w_dst = self.box.n_w_pos
        else:
            n_w_dst = n_w_src

        n_f = len(w_d)
        n_r = len(rules)
        if n_r == 0 or n_f == 0:
            dst_idx = np.empty(0, dtype=np.int64)
            src_idx = np.empty(0, dtype=np.int64)
        else:
            r_arr = np.asarray(rules, dtype=np.int64)
            j1, j2, rox, roy, i1, i2, rix, riy = [
                r_arr[:, c][:, None] for c in range(8)
            ]
            dst_flat = (
                (
                    (((rox * nk + roy) * n_w_dst + w_d[None, :]) * n_v + v_d[None, :])
                    * n_ff
                    + j1
                )
                * n_v
                + vp_d[None, :]
            ) * n_ff + j2
            src_flat = (
                (
                    (((rix * nk + riy) * n_w_src + w_s[None, :]) * n_v + v_s[None, :])
                    * n_ff
                    + i1
                )
                * n_v
                + vp_s[None, :]
            ) * n_ff + i2
            dst_idx = dst_flat.ravel()
            src_idx = src_flat.ravel()

        if self.bk.is_torch:
            import torch  # type: ignore

            return (
                torch.as_tensor(dst_idx, dtype=torch.int64, device=self.bk.device),
                torch.as_tensor(src_idx, dtype=torch.int64, device=self.bk.device),
            )
        return dst_idx, src_idx

    def _to_bond_realspace(self, phi_q):
        """Convert Phi[nk2, n_w, M, M] -> Phi_bond[nk, nk, n_w, n_v, n_ff, n_v, n_ff] in real space."""
        n_w, n_v, n_ff = self.box.n_w, self.box.n_v, self.n_ff
        x = phi_q.reshape(self.nk, self.nk, n_w, n_v, n_ff, n_v, n_ff)
        if n_ff == 1:
            return self.bk.ifft2(x, axes=(0, 1))
        x_r = self.bk.matmul(x, self.bk.conj(self.U))
        x_rt = x_r.transpose(-3, -1) if self.bk.is_torch else np.swapaxes(x_r, -3, -1)
        x_bt = self.bk.matmul(x_rt, self.U)
        x_b = x_bt.transpose(-3, -1) if self.bk.is_torch else np.swapaxes(x_bt, -3, -1)
        return self.bk.ifft2(x_b, axes=(0, 1))

    def _from_bond_realspace(self, phi_r):
        """Convert Phi_bond[nk, nk, n_w_out, n_v, b1, n_v', b2] -> Phi[nk2, n_w_out, M, M]."""
        n_w_out = phi_r.shape[2]
        n_ff = self.n_ff
        x_q = self.bk.fft2(phi_r, axes=(0, 1))
        if n_ff == 1:
            return x_q.reshape(self.nk2, n_w_out, self.M, self.M)
        x_r = self.bk.matmul(x_q, self.U.T)
        x_rt = x_r.transpose(-3, -1) if self.bk.is_torch else np.swapaxes(x_r, -3, -1)
        x_ft = self.bk.matmul(x_rt, self.U_dag)
        x_ff = x_ft.transpose(-3, -1) if self.bk.is_torch else np.swapaxes(x_ft, -3, -1)
        return x_ff.reshape(self.nk2, n_w_out, self.M, self.M)

    def _project_channel_add_pair_(
        self,
        out1_flat,
        c1: float,
        out2_flat,
        c2: float,
        src_flat,
        key: str,
        pos_w_only: bool = False,
        chunk: int = 16_000_000,
    ):
        table = (
            self._tu_compiled_pos
            if (pos_w_only and self._tu_compiled_pos is not None)
            else self._tu_compiled
        )
        dst_idx, src_idx = table[key]
        n = int(dst_idx.numel()) if self.bk.is_torch else int(dst_idx.size)
        if n == 0:
            return
        if self.bk.is_torch:
            for start in range(0, n, chunk):
                end = min(start + chunk, n)
                d_sl = dst_idx[start:end]
                vals = src_flat.index_select(0, src_idx[start:end])
                if c1 != 0.0:
                    out1_flat.index_add_(0, d_sl, vals, alpha=c1)
                if c2 != 0.0:
                    out2_flat.index_add_(0, d_sl, vals, alpha=c2)
        else:
            for start in range(0, n, chunk):
                end = min(start + chunk, n)
                d_sl = dst_idx[start:end]
                vals = src_flat[src_idx[start:end]]
                if c1 != 0.0:
                    np.add.at(out1_flat, d_sl, c1 * vals)
                if c2 != 0.0:
                    np.add.at(out2_flat, d_sl, c2 * vals)

    def _project_channel(self, src_r, key, f_dst=None, f_src=None):
        """Apply vectorized real-space TU bond-shift + frequency crossing map (zero Python loops)."""
        shape = src_r.shape
        out_flat = self.bk.zeros((int(np.prod(shape)),))
        self._project_channel_add_pair_(
            out_flat, 1.0, None, 0.0, src_r.reshape(-1), key, pos_w_only=False
        )
        return out_flat.reshape(shape)

    def _compute_I_all_realspace(
        self,
        phi_D,
        phi_M,
        phi_S,
        phi_T,
        pos_w_only: bool = False,
        expand_sym: bool = False,
    ):
        """Compute all 4 crossed-channel irreducible differences in real space while transforming
        each of (phi_D, phi_M, phi_S, phi_T) only ONCE.
        When `pos_w_only=True`, outputs only w >= 0 (halving peak real-space buffer VRAM).
        When `expand_sym=True`, expands each reduced [n_ibz, n_w_pos, M, M] channel one at a time.
        """
        n_w_out = self.box.n_w_pos if pos_w_only else self.box.n_w
        r_shape = (
            self.nk,
            self.nk,
            n_w_out,
            self.box.n_v,
            self.n_ff,
            self.box.n_v,
            self.n_ff,
        )
        n_elem = int(np.prod(r_shape))
        I_D_flat = self.bk.zeros((n_elem,))
        I_M_flat = self.bk.zeros((n_elem,))
        I_S_flat = self.bk.zeros((n_elem,))
        I_T_flat = self.bk.zeros((n_elem,))

        def to_r(phi_c):
            if expand_sym and self.sym is not None:
                phi_full = self.sym.expand_channel(phi_c)
                out = self._to_bond_realspace(phi_full).reshape(-1)
                del phi_full
                return out
            return self._to_bond_realspace(phi_c).reshape(-1)

        r_D = to_r(phi_D)
        self._project_channel_add_pair_(
            I_D_flat, -0.5, I_M_flat, -0.5, r_D, "pb", pos_w_only=pos_w_only
        )
        self._project_channel_add_pair_(
            I_S_flat, 0.5, I_T_flat, 0.5, r_D, "ph2pp", pos_w_only=pos_w_only
        )
        self._project_channel_add_pair_(
            I_S_flat, 0.5, I_T_flat, -0.5, r_D, "pb2pp", pos_w_only=pos_w_only
        )
        del r_D

        r_M = to_r(phi_M)
        self._project_channel_add_pair_(
            I_D_flat, -1.5, I_M_flat, 0.5, r_M, "pb", pos_w_only=pos_w_only
        )
        self._project_channel_add_pair_(
            I_S_flat, -1.5, I_T_flat, 0.5, r_M, "ph2pp", pos_w_only=pos_w_only
        )
        self._project_channel_add_pair_(
            I_S_flat, -1.5, I_T_flat, -0.5, r_M, "pb2pp", pos_w_only=pos_w_only
        )
        del r_M

        r_S = to_r(phi_S)
        self._project_channel_add_pair_(
            I_D_flat, 0.5, I_M_flat, -0.5, r_S, "pp2ph", pos_w_only=pos_w_only
        )
        del r_S

        r_T = to_r(phi_T)
        self._project_channel_add_pair_(
            I_D_flat, 1.5, I_M_flat, 0.5, r_T, "pp2ph", pos_w_only=pos_w_only
        )
        del r_T

        return I_D_flat, I_M_flat, I_S_flat, I_T_flat, r_shape

    def _compute_I_tilde(self, phi_D, phi_M, phi_S, phi_T):
        """Compute full-BZ [nk2, n_w, M, M] crossed-channel I_tilde_r from full-BZ inputs."""
        shape = (self.nk2, self.box.n_w, self.M, self.M)
        if self.ladder_only:
            z = self.bk.zeros(shape)
            return z, z, z, z
        I_D_f, I_M_f, I_S_f, I_T_f, r_shape = self._compute_I_all_realspace(
            phi_D, phi_M, phi_S, phi_T, pos_w_only=False, expand_sym=False
        )
        I_D = self._from_bond_realspace(I_D_f.reshape(r_shape))
        del I_D_f
        I_M = self._from_bond_realspace(I_M_f.reshape(r_shape))
        del I_M_f
        I_S = self._from_bond_realspace(I_S_f.reshape(r_shape))
        del I_S_f
        I_T = self._from_bond_realspace(I_T_f.reshape(r_shape))
        del I_T_f
        return I_D, I_M, I_S, I_T

    def _mul_right_bubble(self, A, B_block):
        n_v, n_ff = self.box.n_v, self.n_ff
        if n_ff == 1:
            return A * B_block[..., 0, 0][..., None, :]
        lead = A.shape[:-2]
        A_v = A.reshape(*lead, self.M, n_v, n_ff)
        A_t = A_v.transpose(-3, -2) if self.bk.is_torch else np.swapaxes(A_v, -3, -2)
        out_t = self.bk.matmul(A_t, B_block)
        out = (
            out_t.transpose(-3, -2) if self.bk.is_torch else np.swapaxes(out_t, -3, -2)
        )
        return out.reshape(*out.shape[:-3], self.M, self.M)

    def _implicit_fd_bse_tu(
        self, f_r, pi_r, Pi_r, dPi_r, I_tilde_r, max_chunk_elems: int = 16_000_000
    ):
        """Batched GPU/CPU implicit fd-BSE over (q, w) with automatic q-chunking to cap peak VRAM."""
        n_q = I_tilde_r.shape[0]
        n_w = I_tilde_r.shape[1]
        f_b = f_r[None, :, :, :]
        f_pi = self._mul_right_bubble(f_b, pi_r[None, :, :, :, :])
        per_q = n_w * self.M * self.M
        if n_q * per_q <= max_chunk_elems:
            A_I = I_tilde_r + self.bk.matmul(f_pi, I_tilde_r)
            K = self._mul_right_bubble(f_b, dPi_r) + self._mul_right_bubble(A_I, Pi_r)
            F_r = self.bk.solve(self.eye_M - K, f_b + A_I)
            return F_r - f_b - I_tilde_r

        q_chunk = max(1, max_chunk_elems // per_q)
        out = self.bk.zeros((n_q, n_w, self.M, self.M))
        for q0 in range(0, n_q, q_chunk):
            q1 = min(q0 + q_chunk, n_q)
            I_sl = I_tilde_r[q0:q1]
            A_I = I_sl + self.bk.matmul(f_pi, I_sl)
            K = self._mul_right_bubble(f_b, dPi_r[q0:q1]) + self._mul_right_bubble(
                A_I, Pi_r[q0:q1]
            )
            F_r = self.bk.solve(self.eye_M - K, f_b + A_I)
            out[q0:q1] = F_r - f_b - I_sl
        return out

    def fixed_point_map(self, x):
        phi_D, phi_M, phi_S, phi_T = x[0], x[1], x[2], x[3]
        if self.ladder_only:
            z = self.bk.zeros((self.n_q_state, self.n_w_state, self.M, self.M))
            new_D = self._implicit_fd_bse_tu(
                self.f_D_s, self.pi_ph_s, self.Pi_ph_s, self.dPi_ph_s, z
            )
            new_M = self._implicit_fd_bse_tu(
                self.f_M_s, self.pi_ph_s, self.Pi_ph_s, self.dPi_ph_s, z
            )
            new_S = self._implicit_fd_bse_tu(
                self.f_S_s, self.pi_pp_s, self.Pi_pp_s, self.dPi_pp_s, z
            )
            new_T = self._implicit_fd_bse_tu(
                self.f_T_s, -self.pi_pp_s, -self.Pi_pp_s, -self.dPi_pp_s, z
            )
            return self.bk.stack([new_D, new_M, new_S, new_T], axis=0)

        if self.use_symmetry and self.sym is not None:
            I_D_f, I_M_f, I_S_f, I_T_f, r_shape = self._compute_I_all_realspace(
                phi_D, phi_M, phi_S, phi_T, pos_w_only=True, expand_sym=True
            )
            I_D = self.sym.restrict_pos_channel(
                self._from_bond_realspace(I_D_f.reshape(r_shape))
            )
            del I_D_f
            new_D = self._implicit_fd_bse_tu(
                self.f_D_s, self.pi_ph_s, self.Pi_ph_s, self.dPi_ph_s, I_D
            )
            del I_D
            I_M = self.sym.restrict_pos_channel(
                self._from_bond_realspace(I_M_f.reshape(r_shape))
            )
            del I_M_f
            new_M = self._implicit_fd_bse_tu(
                self.f_M_s, self.pi_ph_s, self.Pi_ph_s, self.dPi_ph_s, I_M
            )
            del I_M
            I_S = self.sym.restrict_pos_channel(
                self._from_bond_realspace(I_S_f.reshape(r_shape))
            )
            del I_S_f
            new_S = self._implicit_fd_bse_tu(
                self.f_S_s, self.pi_pp_s, self.Pi_pp_s, self.dPi_pp_s, I_S
            )
            del I_S
            I_T = self.sym.restrict_pos_channel(
                self._from_bond_realspace(I_T_f.reshape(r_shape))
            )
            del I_T_f
            new_T = self._implicit_fd_bse_tu(
                self.f_T_s, -self.pi_pp_s, -self.Pi_pp_s, -self.dPi_pp_s, I_T
            )
            del I_T
            return self.bk.stack([new_D, new_M, new_S, new_T], axis=0)

        I_D_f, I_M_f, I_S_f, I_T_f, r_shape = self._compute_I_all_realspace(
            phi_D, phi_M, phi_S, phi_T, pos_w_only=False, expand_sym=False
        )
        I_D = self._from_bond_realspace(I_D_f.reshape(r_shape))
        del I_D_f
        new_D = self._implicit_fd_bse_tu(
            self.f_D, self.pi_ph, self.Pi_ph, self.dPi_ph, I_D
        )
        del I_D
        I_M = self._from_bond_realspace(I_M_f.reshape(r_shape))
        del I_M_f
        new_M = self._implicit_fd_bse_tu(
            self.f_M, self.pi_ph, self.Pi_ph, self.dPi_ph, I_M
        )
        del I_M
        I_S = self._from_bond_realspace(I_S_f.reshape(r_shape))
        del I_S_f
        new_S = self._implicit_fd_bse_tu(
            self.f_S, self.pi_pp, self.Pi_pp, self.dPi_pp, I_S
        )
        del I_S
        I_T = self._from_bond_realspace(I_T_f.reshape(r_shape))
        del I_T_f
        new_T = self._implicit_fd_bse_tu(
            self.f_T, -self.pi_pp, -self.Pi_pp, -self.dPi_pp, I_T
        )
        del I_T
        return self.bk.stack([new_D, new_M, new_S, new_T], axis=0)

    def _build_nff1_precond_factory(
        self,
        coarse_gmres_iter: int = 16,
        coarse_tol: float = 0.1,
        fd_eps: float = 1e-7,
    ):
        """Build a two-level n_ff=1 coarse-grid right-preconditioner factory for FGMRES.

        Reuses the l=l'=0 slice of self.Pi_ph / self.Pi_pp with zero redundant FFTs.
        At each outer Newton step x, precond(v) solves the cheap n_ff=1 Jacobian on the
        s-wave (l=l'=0) block and leaves higher form-factor blocks unchanged.
        """
        Pi_ph_s = self.Pi_ph[:, :, :, 0:1, 0:1]
        Pi_pp_s = self.Pi_pp[:, :, :, 0:1, 0:1]
        coarse = FDParquet2DTU(
            ek=self.ek,
            sigma_loc_fn=self.sigma_loc_fn,
            mu=self.mu,
            box=self.box,
            ref=self._ref_np,
            n_ff=1,
            backend=self.bk,
            ladder_only=False,
            sigma_k_all=self.sigma_k_all,
            use_symmetry=self.use_symmetry,
            _precomputed_bubbles=(Pi_ph_s, Pi_pp_s, self.gk_all_np),
        )
        n_v, n_ff = self.box.n_v, self.n_ff
        n_q, n_w = self.n_q_state, self.n_w_state
        w_coarse = coarse.inner_weights

        def extract_s(x_hi):
            return x_hi.reshape(4, n_q, n_w, n_v, n_ff, n_v, n_ff)[:, :, :, :, 0, :, 0]

        def precond_factory(x_hi):
            x_s = extract_s(x_hi)
            r_s = coarse.fixed_point_map(x_s) - x_s
            x_s_norm = float(
                np.sqrt(
                    max(
                        (
                            self.bk.vdot(x_s, w_coarse * x_s).real
                            if w_coarse is not None
                            else self.bk.norm(x_s) ** 2
                        ),
                        0.0,
                    )
                )
            )

            def jv_s(v_s):
                v_norm = float(
                    np.sqrt(
                        max(
                            (
                                self.bk.vdot(v_s, w_coarse * v_s).real
                                if w_coarse is not None
                                else self.bk.norm(v_s) ** 2
                            ),
                            0.0,
                        )
                    )
                )
                if v_norm == 0.0:
                    return self.bk.zeros(tuple(v_s.shape), complex_type=True)
                h = fd_eps * (1.0 + x_s_norm) / v_norm
                rp = coarse.fixed_point_map(x_s + h * v_s) - (x_s + h * v_s)
                return (rp - r_s) * (1.0 / h)

            def apply_precond(v_hi):
                v_s = extract_s(v_hi)
                z_s, _ = _gmres_matrix_free(
                    jv_s,
                    v_s,
                    self.bk,
                    tol=coarse_tol,
                    max_iter=coarse_gmres_iter,
                    restarts=1,
                    weights=w_coarse,
                    real_linear=self.use_symmetry,
                )
                # Since r(x) = G(x) - x, J = dG/dx - I ~ -I on higher form-factor blocks
                # (so M_hi^{-1} = -I aligns the spectrum with J_s M_s^{-1} ~ +I on the s-wave block).
                z_hi = -self.bk.clone(v_hi)
                z_view = z_hi.reshape(4, n_q, n_w, n_v, n_ff, n_v, n_ff)
                z_view[:, :, :, :, 0, :, 0] = z_s
                return z_hi

            return apply_precond

        return precond_factory

    def _normalize_x0(self, x0):
        """Accept either reduced-state or full-BZ x0 cleanly."""
        if x0 is None:
            return self.bk.zeros(self.state_shape)
        if tuple(x0.shape) == self.state_shape:
            return x0
        if (
            self.use_symmetry
            and self.sym is not None
            and tuple(x0.shape) == (4, self.nk2, self.box.n_w, self.M, self.M)
        ):
            return self.sym.restrict_state(x0)
        raise ValueError(
            f"x0 shape {tuple(x0.shape)} does not match expected state shape {self.state_shape}."
        )

    def solve(
        self,
        method: str = "anderson",
        tol: float = 1e-8,
        max_iter: int = 80,
        mixing: float = 0.5,
        x0=None,
        gmres_max_iter: int = 60,
        gmres_restarts: int = 2,
        forcing_eta: float = 0.05,
        anderson_pre_iters: int = 10,
        rel_tol: float = 0.0,
        precond_nff1: bool = False,
        recycle_k: int = 0,
        recycle_state: dict | None = None,
        log_fn=None,
        return_vertices: bool = True,
    ) -> tuple[SolverResult, dict[str, np.ndarray]]:
        x_init = self._normalize_x0(x0)
        weights = self.inner_weights
        real_lin = self.use_symmetry
        precond_factory = (
            self._build_nff1_precond_factory()
            if (precond_nff1 and self.n_ff > 1 and not self.ladder_only)
            else None
        )

        if self.ladder_only:
            x1 = self.fixed_point_map(x_init)
            res = SolverResult(
                x=x1,
                converged=True,
                iterations=1,
                n_evals=1,
                residual_norm=0.0,
                history=[0.0],
                method="ladder-direct",
            )
        elif method == "picard":
            res = solve_picard(
                self.fixed_point_map,
                x_init,
                self.bk,
                tol=tol,
                max_iter=max_iter,
                mixing=mixing,
                weights=weights,
            )
        elif method == "anderson":
            res = solve_anderson(
                self.fixed_point_map,
                x_init,
                self.bk,
                tol=tol,
                max_iter=max_iter,
                beta_mix=mixing,
                weights=weights,
                real_linear=real_lin,
            )
        elif method == "jfnk":
            res = solve_jfnk(
                self.fixed_point_map,
                x_init,
                self.bk,
                tol=tol,
                max_iter=max_iter,
                gmres_max_iter=gmres_max_iter,
                gmres_restarts=gmres_restarts,
                forcing_eta=forcing_eta,
                rel_tol=rel_tol,
                weights=weights,
                precond_factory=precond_factory,
                recycle_k=recycle_k,
                recycle_state=recycle_state,
                real_linear=real_lin,
                log_fn=log_fn,
            )
        elif method == "hybrid":
            res_a = solve_anderson(
                self.fixed_point_map,
                x_init,
                self.bk,
                tol=tol,
                max_iter=anderson_pre_iters,
                m=6,
                beta_mix=mixing,
                weights=weights,
                real_linear=real_lin,
            )
            if res_a.converged:
                res = res_a
            else:
                x_start = (
                    res_a.x
                    if (res_a.history and res_a.residual_norm < res_a.history[0])
                    else x_init
                )
                res_j = solve_jfnk(
                    self.fixed_point_map,
                    x_start,
                    self.bk,
                    tol=tol,
                    max_iter=max_iter,
                    gmres_max_iter=gmres_max_iter,
                    gmres_restarts=gmres_restarts,
                    forcing_eta=forcing_eta,
                    rel_tol=rel_tol,
                    weights=weights,
                    precond_factory=precond_factory,
                    recycle_k=recycle_k,
                    recycle_state=recycle_state,
                    real_linear=real_lin,
                )
                res = SolverResult(
                    x=res_j.x,
                    converged=res_j.converged,
                    iterations=res_a.iterations + res_j.iterations,
                    n_evals=res_a.n_evals + res_j.n_evals,
                    residual_norm=res_j.residual_norm,
                    history=res_a.history + res_j.history,
                    method="hybrid-anderson-jfnk",
                )
        else:
            raise ValueError(f"Unknown method '{method}'.")

        if not return_vertices or not res.converged:
            return res, {}
        if self.use_symmetry and self.sym is not None:
            phi_D = self.sym.expand_channel(res.x[0])
            phi_M = self.sym.expand_channel(res.x[1])
            phi_S = self.sym.expand_channel(res.x[2])
            phi_T = self.sym.expand_channel(res.x[3])
        else:
            phi_D, phi_M, phi_S, phi_T = res.x[0], res.x[1], res.x[2], res.x[3]

        I_D, I_M, I_S, I_T = self._compute_I_tilde(phi_D, phi_M, phi_S, phi_T)
        out = {
            "F_D": self.bk.to_numpy(self.f_D[None] + I_D + phi_D),
            "F_M": self.bk.to_numpy(self.f_M[None] + I_M + phi_M),
            "F_S": self.bk.to_numpy(self.f_S[None] + I_S + phi_S),
            "F_T": self.bk.to_numpy(self.f_T[None] + I_T + phi_T),
            "I_D": self.bk.to_numpy(I_D),
            "I_M": self.bk.to_numpy(I_M),
            "I_S": self.bk.to_numpy(I_S),
            "I_T": self.bk.to_numpy(I_T),
        }
        return res, out

    def solve_homotopy(
        self,
        lambdas: tuple[float, ...] = (0.4, 0.75, 1.0),
        method: str = "jfnk",
        tol: float = 1e-9,
        max_iter: int = 20,
        mixing: float = 0.5,
        x0=None,
        gmres_max_iter: int = 60,
        gmres_restarts: int = 2,
        forcing_eta: float = 0.05,
        rel_tol: float = 0.0,
        precond_nff1: bool = False,
        recycle_k: int = 0,
        recycle_state: dict | None = None,
        verbose: bool = False,
        log_fn=None,
    ) -> tuple[SolverResult, dict[str, np.ndarray]]:
        """Homotopy continuation scaling dPi -> lam * dPi from local limit (lam=0) to lattice (lam=1)."""
        import time as _time

        orig_dPi_ph, orig_dPi_pp = self.dPi_ph, self.dPi_pp
        orig_Pi_ph, orig_Pi_pp = self.Pi_ph, self.Pi_pp
        orig_dPi_ph_s, orig_dPi_pp_s = self.dPi_ph_s, self.dPi_pp_s
        orig_Pi_ph_s, orig_Pi_pp_s = self.Pi_ph_s, self.Pi_pp_s

        x_cur = self._normalize_x0(x0)
        if recycle_k > 0 and recycle_state is None:
            recycle_state = {}
        res = None
        verts = None
        try:
            for idx, lam in enumerate(lambdas):
                t_step = _time.perf_counter()
                is_last = idx == len(lambdas) - 1
                self.dPi_ph = lam * orig_dPi_ph
                self.dPi_pp = lam * orig_dPi_pp
                self.Pi_ph = self.pi_ph[None, :, :, :, :] + self.dPi_ph
                self.Pi_pp = self.pi_pp[None, :, :, :, :] + self.dPi_pp
                self.dPi_ph_s = lam * orig_dPi_ph_s
                self.dPi_pp_s = lam * orig_dPi_pp_s
                self.Pi_ph_s = self.pi_ph_s[None, :, :, :, :] + self.dPi_ph_s
                self.Pi_pp_s = self.pi_pp_s[None, :, :, :, :] + self.dPi_pp_s

                step_tol = tol if is_last else max(tol, 1e-5)
                step_rel_tol = (
                    rel_tol
                    if is_last
                    else (max(rel_tol, 5e-3) if rel_tol > 0.0 else 0.0)
                )
                res, verts = self.solve(
                    return_vertices=is_last,
                    log_fn=log_fn,
                    method=method,
                    tol=step_tol,
                    max_iter=max_iter,
                    mixing=mixing,
                    x0=x_cur,
                    gmres_max_iter=gmres_max_iter,
                    gmres_restarts=gmres_restarts,
                    forcing_eta=forcing_eta,
                    rel_tol=step_rel_tol,
                    precond_nff1=precond_nff1,
                    recycle_k=recycle_k,
                    recycle_state=recycle_state,
                )
                x_cur = res.x
                if verbose or log_fn is not None:
                    w_in = self.inner_weights
                    xn = float(
                        np.sqrt(
                            max(
                                (
                                    self.bk.vdot(x_cur, w_in * x_cur).real
                                    if w_in is not None
                                    else self.bk.norm(x_cur) ** 2
                                ),
                                0.0,
                            )
                        )
                    )
                    msg = (
                        f"  [homotopy N_ff={self.n_ff} lam={lam:.2f}] ({_time.perf_counter() - t_step:.1f}s) "
                        f"conv={res.converged} iters={res.iterations} evals={res.n_evals} "
                        f"rel={res.residual_norm / max(xn, 1.0):.2e}"
                    )
                    if log_fn is not None:
                        log_fn(msg)
                    else:
                        print(msg, flush=True)
                if not res.converged:
                    raise RuntimeError(
                        f"Unconverged N_ff={self.n_ff}, lambda={lam}, residuals={res.history}"
                    )
        finally:
            self.dPi_ph, self.dPi_pp = orig_dPi_ph, orig_dPi_pp
            self.Pi_ph, self.Pi_pp = orig_Pi_ph, orig_Pi_pp
            self.dPi_ph_s, self.dPi_pp_s = orig_dPi_ph_s, orig_dPi_pp_s
            self.Pi_ph_s, self.Pi_pp_s = orig_Pi_ph_s, orig_Pi_pp_s
        assert res is not None and verts is not None
        return res, verts

    def solve_nff_homotopy(
        self,
        x0_nff1,
        alphas: tuple[float, ...] = (0.4, 0.75, 1.0),
        method: str = "jfnk",
        tol: float = 1e-6,
        max_iter: int = 15,
        mixing: float = 0.5,
        gmres_max_iter: int = 40,
        gmres_restarts: int = 2,
        forcing_eta: float = 0.05,
        rel_tol: float = 1e-3,
        precond_nff1: bool = True,
        recycle_k: int = 6,
        recycle_state: dict | None = None,
        verbose: bool = False,
    ) -> tuple[SolverResult, dict[str, np.ndarray]]:
        """Smooth non-s form-factor homotopy starting from an exact embedded N_ff=1 solution.

        Scales all non-s bubble entries (l1 != 0 or l2 != 0) by alpha in (0, 1], keeping
        the s-wave (0, 0) block at full strength. At alpha = 0, embed_from_lower_nff(x0_nff1, 1)
        is an exact fixed point, keeping JFNK inside its quadratic convergence basin at strong U.
        """
        if self.n_ff == 1:
            return self.solve(
                method=method,
                tol=tol,
                max_iter=max_iter,
                mixing=mixing,
                x0=x0_nff1,
                gmres_max_iter=gmres_max_iter,
                gmres_restarts=gmres_restarts,
                forcing_eta=forcing_eta,
                rel_tol=rel_tol,
                precond_nff1=False,
                recycle_k=recycle_k,
                recycle_state=recycle_state,
            )

        orig_dPi_ph, orig_dPi_pp = self.dPi_ph, self.dPi_pp
        orig_Pi_ph, orig_Pi_pp = self.Pi_ph, self.Pi_pp
        orig_dPi_ph_s, orig_dPi_pp_s = self.dPi_ph_s, self.dPi_pp_s
        orig_Pi_ph_s, orig_Pi_pp_s = self.Pi_ph_s, self.Pi_pp_s

        x_cur = self._normalize_x0(x0_nff1)
        if recycle_k > 0 and recycle_state is None:
            recycle_state = {}
        res = None
        verts = None
        total_iters = 0
        total_evals = 0
        hist_all: list[float] = []
        try:
            for idx, alpha in enumerate(alphas):
                is_last = idx == len(alphas) - 1
                mask_np = np.full(
                    (1, 1, 1, self.n_ff, self.n_ff), float(alpha), dtype=np.float64
                )
                mask_np[0, 0, 0, 0, 0] = 1.0
                mask = self.bk.asarray(mask_np, complex_type=False)

                self.dPi_ph = orig_dPi_ph * mask
                self.dPi_pp = orig_dPi_pp * mask
                self.Pi_ph = self.pi_ph[None, :, :, :, :] + self.dPi_ph
                self.Pi_pp = self.pi_pp[None, :, :, :, :] + self.dPi_pp
                self.dPi_ph_s = orig_dPi_ph_s * mask
                self.dPi_pp_s = orig_dPi_pp_s * mask
                self.Pi_ph_s = self.pi_ph_s[None, :, :, :, :] + self.dPi_ph_s
                self.Pi_pp_s = self.pi_pp_s[None, :, :, :, :] + self.dPi_pp_s

                step_tol = tol if is_last else max(tol, 1e-4)
                step_rel_tol = (
                    rel_tol
                    if is_last
                    else (max(rel_tol, 5e-3) if rel_tol > 0.0 else 0.0)
                )
                res, verts = self.solve(
                    method=method,
                    tol=step_tol,
                    max_iter=max_iter,
                    mixing=mixing,
                    x0=x_cur,
                    gmres_max_iter=gmres_max_iter,
                    gmres_restarts=gmres_restarts,
                    forcing_eta=forcing_eta,
                    rel_tol=step_rel_tol,
                    precond_nff1=precond_nff1,
                    recycle_k=recycle_k,
                    recycle_state=recycle_state,
                )
                total_iters += res.iterations
                total_evals += res.n_evals
                hist_all.extend(res.history)
                x_cur = res.x
                if verbose:
                    w_in = self.inner_weights
                    xn = float(
                        np.sqrt(
                            max(
                                (
                                    self.bk.vdot(x_cur, w_in * x_cur).real
                                    if w_in is not None
                                    else self.bk.norm(x_cur) ** 2
                                ),
                                0.0,
                            )
                        )
                    )
                    print(
                        f"  [nff-homotopy alpha={alpha:.2f}] conv={res.converged} "
                        f"iters={res.iterations} evals={res.n_evals} "
                        f"rel={res.residual_norm / max(xn, 1.0):.2e}",
                        flush=True,
                    )
        finally:
            self.dPi_ph, self.dPi_pp = orig_dPi_ph, orig_dPi_pp
            self.Pi_ph, self.Pi_pp = orig_Pi_ph, orig_Pi_pp
            self.dPi_ph_s, self.dPi_pp_s = orig_dPi_ph_s, orig_dPi_pp_s
            self.Pi_ph_s, self.Pi_pp_s = orig_Pi_ph_s, orig_Pi_pp_s
        assert res is not None and verts is not None
        agg_res = SolverResult(
            x=res.x,
            converged=res.converged,
            iterations=total_iters,
            n_evals=total_evals,
            residual_norm=res.residual_norm,
            history=hist_all,
            method=f"nff-homotopy-{res.method}",
        )
        return agg_res, verts

    def embed_from_lower_nff(self, x_low, n_ff_low: int):
        """Embed a converged solution x_low from n_ff_low (e.g. 1) into self.n_ff (e.g. 5 or 9)
        in either reduced (IBZ + w>=0) or full-BZ representation.
        """
        x_low_np = self.bk.to_numpy(x_low)
        n_q = x_low_np.shape[1]
        n_w = x_low_np.shape[2]
        x_low_7d = x_low_np.reshape(
            4, n_q, n_w, self.box.n_v, n_ff_low, self.box.n_v, n_ff_low
        )
        x_hi = np.zeros(
            (4, n_q, n_w, self.box.n_v, self.n_ff, self.box.n_v, self.n_ff),
            dtype=np.complex128,
        )
        x_hi[:, :, :, :, :n_ff_low, :, :n_ff_low] = x_low_7d
        x_hi_t = self.bk.asarray(x_hi.reshape(4, n_q, n_w, self.M, self.M))
        return self._normalize_x0(x_hi_t)

    def pairing_analysis(self, verts: dict[str, np.ndarray]) -> dict:
        """Compute static singlet pairing susceptibilities chi0_pp, chi_S_pp per form factor
        and nonsingular fd-pDGA Eliashberg eigenvalues of K_S(q=0, w_pp=0):
           K_S = f_S dPi_pp + (1 + f_S pi_pp) I_tilde_S Pi_pp

        With Pi_pp = -GG/(2 beta) and f_S -> 2U for bare Hubbard,
        chi_S = -2 (Pi_pp + Pi_pp F_S Pi_pp) for the up-down pair.
        The d-wave form factor is cos(kx)-cos(ky), of unit mean square.
        Only the local s-wave has a reference f_S, so on B1g the fd
        kernel reduces to the ordinary irreducible I_tilde_S Pi_pp.
        The A1g eigenvalues are those of the fd kernel, including extended s.
        """
        w0 = self.box.niw
        n_v, n_ff = self.box.n_v, self.n_ff
        Pi_pp_0 = self.bk.to_numpy(self.Pi_pp[0, w0])
        dPi_pp_0 = self.bk.to_numpy(self.dPi_pp[0, w0])
        pi_pp_0 = self.bk.to_numpy(self.pi_pp[w0])
        f_S_0 = self.bk.to_numpy(self.f_S[w0])
        F_S_0 = verts["F_S"][0, w0]
        I_S_0 = verts["I_S"][0, w0]

        ff_names_map = {
            1: ["s"],
            5: ["s", "s*", "d_x2-y2", "px", "py"],
            9: ["s", "s*", "d_x2-y2", "px", "py", "s_nnn", "d_xy", "px_nnn", "py_nnn"],
        }
        ff_names_map[13] = ff_names_map[9] + ["s_3nn", "d_x2-y2_3nn", "px_3nn", "py_3nn"]
        names = ff_names_map.get(n_ff, [f"ff_{i}" for i in range(n_ff)])

        chi0_pp: dict[str, float] = {}
        chi_S_pp: dict[str, float] = {}
        for l_idx, name in enumerate(names):
            c0 = float((-2.0 * np.sum(Pi_pp_0[:, l_idx, l_idx])).real)
            left = Pi_pp_0[:, l_idx, :].reshape(self.M)
            right = Pi_pp_0[:, :, l_idx].reshape(self.M)
            corr = complex(left @ F_S_0 @ right)
            chi0_pp[name] = c0
            chi_S_pp[name] = float(c0 - 2.0 * corr.real)

        def mul_r(A: np.ndarray, B_blk: np.ndarray) -> np.ndarray:
            return np.einsum(
                "mva,vab->mvb", A.reshape(self.M, n_v, n_ff), B_blk
            ).reshape(self.M, self.M)

        A_I = I_S_0 + mul_r(f_S_0, pi_pp_0) @ I_S_0
        K_S = mul_r(f_S_0, dPi_pp_0) + mul_r(A_I, Pi_pp_0)

        # Singlet exchange enforces Delta(k,nu)=Delta(-k,-nu). Project both
        # legs onto (|nu>+|-nu>)/sqrt(2) for these even spatial irreps.
        # Selecting by eigenvector weight is ambiguous at degeneracies. Keep
        # the imaginary part of the leading eigenvalue even for complex pairs.
        half = n_v // 2
        even = (np.eye(n_v)[half:] + np.eye(n_v)[half - 1 :: -1]) / np.sqrt(2.0)

        def sector_eigs(indices):
            P = np.kron(even, np.eye(n_ff)[indices])
            values, vectors = np.linalg.eig(P @ K_S @ P.T)
            i = np.argmax(values.real)
            dominant = values[np.argmax(np.abs(values))]
            return float(values[i].real), float(dominant.real), float(values[i].imag), vectors[:, i]

        lam_s, lam_s_dom, _, _ = sector_eigs([l for l in (0, 1, 5, 9) if l < n_ff])
        d_ff = [l for l in (2, 10) if l < n_ff]
        lam_d, _, lam_d_im, gap = sector_eigs(d_ff) if d_ff else (None, None, None, None)
        # The right eigenvector is the gap function. Its first two entries
        # are the cos k and cos 2k d-wave components at +-i pi T.
        gap_ratio = complex(gap[1] / gap[0]) if len(d_ff) == 2 else None
        from_F_err = None
        if lam_d is not None:
            # At convergence F_d Pi_d = (1-K_d)^(-1) K_d. Recover the
            # leading lambda from the full vertex independently of I_tilde.
            d = (np.arange(n_v)[:, None] * n_ff + np.array(d_ff)).ravel()
            Pi_d = np.zeros((d.size, d.size), dtype=np.complex128)
            for v in range(n_v):
                blk = slice(v * len(d_ff), (v + 1) * len(d_ff))
                Pi_d[blk, blk] = Pi_pp_0[v][np.ix_(d_ff, d_ff)]
            E = np.kron(even, np.eye(len(d_ff)))
            mu = np.linalg.eigvals(E @ F_S_0[np.ix_(d, d)] @ Pi_d @ E.T)
            mu = mu[mu != -1.0]
            if mu.size:
                from_F_err = float(
                    np.min(np.abs(mu / (1.0 + mu) - complex(lam_d, lam_d_im)))
                )
        eigvals = np.linalg.eigvals(K_S)

        return {
            "chi0_pp": chi0_pp,
            "chi_S_pp": chi_S_pp,
            "lambda_s": lam_s,
            "lambda_s_dominant": lam_s_dom,
            "lambda_d_x2_y2": lam_d,
            "lambda_d_imag": lam_d_im,
            "lambda_d_from_F_err": from_F_err,
            "gap_cos2k_over_cosk": None if gap_ratio is None else [gap_ratio.real, gap_ratio.imag],
            "top_eigs_real": [float(x) for x in np.sort(eigvals.real)[::-1][:6]],
        }

    def physical_susceptibilities(
        self, verts: dict[str, np.ndarray]
    ) -> dict[str, np.ndarray]:
        """Compute static & dynamic physical susceptibilities chi_D(q, w), chi_M(q, w)
        on the s-wave (l=l'=0) projection.
        """
        Pi_ph = self.bk.to_numpy(self.Pi_ph)
        chi0 = -np.sum(Pi_ph[:, :, :, 0, 0], axis=2)
        left = Pi_ph[:, :, :, 0, :].reshape(self.nk2, self.box.n_w, self.M)
        right = Pi_ph[:, :, :, :, 0].reshape(self.nk2, self.box.n_w, self.M)
        out = {"chi0": chi0.reshape(self.nk, self.nk, self.box.n_w)}
        for key, vkey in (("chi_D", "F_D"), ("chi_M", "F_M")):
            F_r = verts[vkey]
            corr = np.einsum("qwm,qwmn,qwn->qw", left, F_r, right, optimize=True)
            out[key] = (chi0 - corr).reshape(self.nk, self.nk, self.box.n_w)
        return out

    def compute_sde_2d(
        self,
        u: float,
        n_occ: float,
        verts: dict[str, np.ndarray],
        g_loc_fn=None,
        sigma_loc_fn=None,
        use_eq8: bool = False,
    ) -> np.ndarray:
        """Native-channel SDE (S36–S39). Eq. 8 replaces the momentum mean.

        The local f and the three reducible terms must be contracted *before*
        changing channels. Reconstructing only the ph projection loses momentum
        dependence even for one form factor. The triplet cancels by exchange.
        """
        nk = self.nk
        n_w, n_v, n_ff = self.box.n_w, self.box.n_v, self.n_ff
        w, v = self.box.w_idx[:, None], self.box.v_idx[None, :]
        offset = self.box.niv + self.box.niw
        fk = self.fk_np.transpose(1, 2, 0)

        def contract(channel, bubble, indices, subtract_crossed):
            right = self.bk.to_numpy(bubble)[..., 0].reshape(self.nk2, n_w, self.M)

            def apply(matrix):
                return np.einsum("qwmn,qwn->qwm", matrix, right, optimize=True)

            gamma = apply(verts["F_" + channel]) - apply(verts["I_" + channel])
            if subtract_crossed:
                # Remove the local f from f + Phi.
                gamma -= apply(self.bk.to_numpy(getattr(self, "f_" + channel))[None])
            gamma = gamma.reshape(nk, nk, n_w, n_v, n_ff)
            # G(q-k) = G(k-q) for the inversion-symmetric lattice.
            g = self.gk_all_np[indices + offset].transpose(2, 3, 0, 1)
            conv = np.fft.ifft2(
                np.fft.fft2(gamma, axes=(0, 1))
                * np.fft.fft2(g, axes=(0, 1))[..., None],
                axes=(0, 1),
            )
            return np.einsum("xywvl,xyl->xyv", conv, fk, optimize=True)

        # F_ud = (f_D-f_M)/2 + (Phi_D-3 Phi_M)/2 + Phi_S/2
        # in the respective native coordinates. Pi_pp includes -1/2.
        corr = 0.5 * contract("D", self.Pi_ph, v - w, False)
        corr -= 0.5 * contract("M", self.Pi_ph, v - w, False)
        corr -= contract("M", self.Pi_ph, v - w, True)
        corr -= contract("S", self.Pi_pp, w - v - 1, True)
        raw = 0.5 * u * n_occ - u * corr / (self.box.beta * self.nk2)
        if not use_eq8:
            return raw
        sig_fn = sigma_loc_fn if sigma_loc_fn is not None else self.sigma_loc_fn
        return (
            raw - raw.mean(axis=(0, 1)) + np.asarray(sig_fn(self.box.vn))[None, None, :]
        )

    def compute_sum_rules(
        self,
        u: float,
        n_occ: float,
        mu: float,
        verts: dict[str, np.ndarray],
        sigma_k_box: np.ndarray,
        susc: dict[str, np.ndarray] | None = None,
        niv_tail: int = 512,
    ) -> dict[str, float]:
        """Compute Lihm et al. (PNAS 2026) Table S2 susceptibility sum-rules & thermodynamic diagnostics.

        Returns:
          sum_chi_M:        (1/(beta*Nk)) sum_{q,w} chi_M(q, w)
          sum_chi_D:        (1/(beta*Nk)) sum_{q,w} chi_D(q, w)
          sum_chi_ss:       0.5 * (sum_chi_D + sum_chi_M)  [exact Pauli target: n_s * (1 - n_s)]
          pauli_exact:      n_s * (1 - n_s)
          docc_chi:         n_s^2 + 0.5 * (sum_chi_D - sum_chi_M)
          docc_gm:          (1 / (U * beta * Nk)) sum_{k,v} G(k, iv) Sigma(k, iv)  [Galitskii-Migdal]
          neg_e_kin:        -(2 / Nk) sum_k e_k <n_{k,sigma}>   [total kinetic energy, both spins]
          neg_e_kin_spin:   -(1 / Nk) sum_k e_k <n_{k,sigma}>   [per-spin kinetic energy]
        """
        if susc is None:
            susc = self.physical_susceptibilities(verts)

        beta = self.box.beta
        nk2 = self.nk2
        n_s = 0.5 * n_occ
        pauli_exact = float(n_s * (1.0 - n_s))
        # Exact infinite-frequency bare-bubble sum is identically n_s*(1 - n_s).
        # Separating chi_r = chi_0 + Delta_chi_r eliminates the O(0.1) bare-bubble
        # box-truncation deficit while preserving the exact connected vertex sums.
        sum_chi0_box = float(np.sum(susc["chi0"]).real / (beta * nk2))
        sum_chi_M_box = float(np.sum(susc["chi_M"]).real / (beta * nk2))
        sum_chi_D_box = float(np.sum(susc["chi_D"]).real / (beta * nk2))
        delta_chi_M = sum_chi_M_box - sum_chi0_box
        delta_chi_D = sum_chi_D_box - sum_chi0_box
        sum_chi_M = pauli_exact + delta_chi_M
        sum_chi_D = pauli_exact + delta_chi_D
        sum_chi_ss = 0.5 * (sum_chi_D + sum_chi_M)
        docc_chi = float(n_s * n_s + 0.5 * (sum_chi_D - sum_chi_M))

        # Single-particle Matsubara sums with analytic 1/(iv) tail and Hartree-aligned Sigma_loc outside box
        v_full = np.arange(-niv_tail, niv_tail, dtype=np.int64)
        vn_full = (2.0 * v_full + 1.0) * np.pi / beta
        hartree = 0.5 * u * n_occ
        sig_tail = np.asarray(self.sigma_loc_fn(vn_full), dtype=np.complex128)
        sig_tail_inf = float(
            np.asarray(self.sigma_loc_fn(np.array([1e6])), dtype=np.complex128)[0].real
        )
        sig_tail = sig_tail + (hartree - sig_tail_inf)
        sig_full = np.broadcast_to(
            sig_tail[:, None, None], (len(v_full), self.nk, self.nk)
        ).copy()
        sl = slice(niv_tail - self.box.niv, niv_tail + self.box.niv)
        sig_full[sl] = sigma_k_box.transpose(2, 0, 1)

        gk = 1.0 / (1j * vn_full[:, None, None] + mu - self.ek[None, :, :] - sig_full)

        # Sum the static propagator exactly. The remaining density
        # integrand is O(1/nu^3), with even part O(1/nu^4).
        static = 0.5 - 0.5 * np.tanh(0.5 * beta * (self.ek + hartree - mu))
        g_static = 1 / (1j * vn_full[:, None, None] + mu - self.ek - hartree)
        n_k_sigma = static + np.sum(gk - g_static, axis=0).real / beta
        neg_e_kin_spin = float(-np.mean(self.ek * n_k_sigma))
        neg_e_kin = 2.0 * neg_e_kin_spin

        # Fig. S6(d) uses n_sigma^2 and the dynamic self-energy.
        # Outside the summed grid add the exact Hubbard leading moment.
        missing = beta / 4 - np.sum(1 / vn_full**2) / beta
        gm_dyn = np.sum(gk * (sig_full - hartree)).real / (beta * nk2)
        gm_dyn -= missing * u**2 * pauli_exact
        docc_gm = float(n_s**2 + gm_dyn / u) if u != 0.0 else float(n_s**2)

        return {
            "sum_chi_M": sum_chi_M,
            "sum_chi_D": sum_chi_D,
            "sum_chi_ss": sum_chi_ss,
            "pauli_exact": pauli_exact,
            "sum_chi0_box": sum_chi0_box,
            "sum_chi_M_box": sum_chi_M_box,
            "sum_chi_D_box": sum_chi_D_box,
            "docc_chi": docc_chi,
            "docc_gm": docc_gm,
            "neg_e_kin": neg_e_kin,
            "neg_e_kin_spin": neg_e_kin_spin,
            "density_dyson": float(2 * n_k_sigma.mean()),
        }


def torch_transpose_conj(t):
    import torch  # type: ignore

    return torch.conj(t.transpose(-2, -1))
