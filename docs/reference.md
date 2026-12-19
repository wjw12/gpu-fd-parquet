# Lihm Hubbard reference

[Lihm et al., arXiv:2505.20116v2](https://arxiv.org/pdf/2505.20116v2) use finite differences about a CT-INT impurity. See [PNAS 123, e2525308123](https://doi.org/10.1073/pnas.2525308123). The point has $t=1$, $t'=-0.3$, $U=5.6$, $\beta=5$ and nominal density 0.96. The published vertex calculation uses a single form factor with 15×15 bosonic momentum points, 48×48 for $G,\Sigma$, 111 bosonic frequencies for $K_1$, and 27×28×28 for $K_3$ (Table S1). The paper iterates the vertex, self-energy and chemical potential together. Its Eq. (8) replaces the momentum average of the lattice self-energy with the DMFT self-energy. Table S2 leaves the susceptibility unchanged under that replacement.

## Replay

From the project root after installing the data extra, run the following to obtain the checksum-verified CT-INT file and check it against the independent constraints. Validation uses NumPy and h5py.

```sh
python -m gpu_fd_parquet.lihm_ctint --download
python tests/validate_lihm.py
```

The [authors' HDF5 input](https://github.com/jaemolihm/fdDGAsolver.jl/blob/2881f04fa36ccf0ac15602bf83403405514a4cb4/data/Wu_point_U5.6.h5) has per-spin density 0.4798972348. Its DMFT self-energy agrees with all ten digitized points within $6\times10^{-6}t$. The similarly named Wu_point.h5 gives a first-frequency discrepancy of $2.7\times10^{-4}t$. The conversion in [lihm_ctint.py](../src/gpu_fd_parquet/lihm_ctint.py) reverses the Julia array axes and restores $U/2$ to both $\mu$ and $\Sigma$. It reconstructs the local vertex from the stored core and all three channel asymptotes using [the source frequency routing](https://github.com/jaemolihm/fdDGAsolver.jl/blob/2881f04fa36ccf0ac15602bf83403405514a4cb4/src/convention.jl) and [spin convention](https://github.com/jaemolihm/fdDGAsolver.jl/blob/2881f04fa36ccf0ac15602bf83403405514a4cb4/src/vertex.jl). The particle-hole transfer in this solver has the opposite sign. Source conjugation is exact to roundoff, while crossing between noisy channel estimates has a relative maximum discrepancy of 0.0038 in the 20/32 box.

## Fig. 4

[lihm_fig4.json](../src/gpu_fd_parquet/lihm_fig4.json) stores the positive-frequency $\operatorname{Im}\Sigma$ curves from panel (a) in units of $t$, indexed by $j=0,\dots,9$ for $\nu_j=(2j+1)\pi T$. Filled markers are parquet DΓA, hollow markers are DiagMC, and black circles are DMFT. The solver compares only to the parquet curve at the three momenta in the caption. To regenerate from the exact revision, run the following from the repository root with PyMuPDF installed.

```sh
python -m gpu_fd_parquet.lihm_fig4 /path/to/2505.20116v2.pdf
```

The script checks the PDF hash and each vector-path vertex against the independent marker center and Matsubara abscissa. Panel (b) uses nearest RGB matching to the embedded colorbar before vector overlays. The stored quadrant samples $\Delta\Sigma=\operatorname{Im}\Sigma(i\pi T)-\operatorname{Im}\Sigma(3i\pi T)$ on $k_{x,y}=2\pi j/48,\ j=0,\dots,24$. Map comparisons exclude upper saturation at values ≥0.99 and use coincident momenta. Panel (b) is approximate because of colormap quantization. The two panels provide a control on the choice of interpolation. Sampling panel (b) every third point and applying periodic Fourier interpolation recovers all three panel (a) differences within $0.004t$. Bilinear interpolation at this resolution flips the sign at the hot spot. The code reports both. These discrepancies describe extraction and interpolation, and do not bound the finite-grid error of the many-body calculation.

### Causality check on the reference map

For a causal self-energy with real Hartree term and nonnegative spectral density $\rho_k$, the exact Hubbard asymptote (Eq. S40) requires $\int \rho_k(E)\,dE=U^2 n_\sigma(1-n_\sigma)$ at each momentum. Put $x=(E/\pi T)^2$. The first two Matsubara points obey

$$
\Delta\Sigma_k=\frac{1}{\pi T}\int dE\,\rho_k(E)
\left[\frac{3}{x+9}-\frac{1}{x+1}\right]
\leq\frac{U^2 n_\sigma(1-n_\sigma)}{\pi T}\frac{2-\sqrt3}{4}.
$$

The kernel attains its maximum at $x=3+4\sqrt3$. The bound is $0.83451t$ at $n_\sigma=0.48$, and at most $0.83586t$ for any occupation. The independent check in `validate_lihm.py` finds 68 unsaturated grid cells near $(\pi,\pi)$ above the latter bound by more than $0.1t$. Consequently the digitized pDΓA map is incompatible with simultaneously imposing the exact local-interaction moment and spectral positivity at every momentum. This argument neither identifies which condition the reference violates nor establishes a violation of the sign of its first Matsubara point. Our direct check of that sign at $\Gamma=(0,0)$ is separate.

## Table S2

The six scalar columns in the driver use Eqs. S87, S88b and S89b with total kinetic energy summed over both spins. The direct bare-bubble subtraction assumes the target density and retains only the finite-box connected contribution. The separate CT-INT diagnostic `s29` evaluates the measured local $K_1$ sum with a linear extrapolation in inverse bosonic cutoff over the upper half of available symmetric cutoffs. It adds only the in-box lattice change. In this solver's conventions the measured $k_{j,M}=-\gamma_{a,j}$, $k_{j,D}=2\gamma_{t,j}-\gamma_{a,j}$ and $\chi^\mathrm{loc}_r=-k_{1,r}/U^2$.

Combining Eqs. S29a–b gives an independent solve for one asymptotic leg per transfer. With $I=\widetilde I_r$, $\Delta\Pi=\Pi-\pi$ and $f_{012}=u_r+k_{1,r}+k_{2,r}$, where $u_D=U$ and $u_M=-U$,

$$
[1-f\Delta\Pi-(1+f\pi)I\Pi]F_{012}=f_{012},
\qquad
\Delta\chi_r=-f_{012}^{\mathsf T}(\Delta\Pi+\pi I\Pi)F_{012}/U^2.
$$

The local leg occupies the onsite form factor. [validate_lihm.py](../tests/validate_lihm.py) checks the identity against direct full-vertex contractions by replacing the measured legs with their finite-box counterparts for one and five form factors. This diagnostic does not update the interior solution or restore the omitted nonlocal tail. Frequency and momentum convergence must still be tested separately.

## Particle-particle sign

The exchange in Eq. S15 reverses the internal fermion leg. Write $B_{\nu\nu'}=\delta_{\nu\nu'}G(\nu)G(\Omega-\nu)/\beta$. In our convention $F_p^{=}=(F_S+F_T)/2$. Reflection $\nu\mapsto\Omega-\nu$ is even on $S$ and odd on $T$, while $B$ is invariant. For exchange-complete sums the direct contraction is therefore

$$
-I_p^{=} B F_p^{=}(\Omega,\Omega-\nu,\nu')
=\tfrac14(-I_S B F_S+I_T B F_T).
$$

The channel bubbles are $-B/2$ and $+B/2$, respectively. To check the bilinear identity directly, use the measured local vertex on both legs at $\Omega=0$, where the box closes under reflection. With 40 fermionic frequencies the relative maximum error is 0.000993. Using $-B/2$ for both gives 0.372. The smaller discrepancy is consistent with the independent Monte Carlo crossing check. At finite transfer the reflected partner can leave the retained frequency box. This test isolates the sign at zero transfer.

## Self-consistent CT-INT check

The reference calculation uses one form factor and the authors' per-spin occupation. The numerical check requires low-frequency causal self-energy, positive static magnetic response, relative vertex residual below $10^{-6}$, a maximum Dyson update below $2\times10^{-5}t$ and a density difference below $10^{-5}$. The reproduction check requires the signs and ranking $\Delta\Sigma_{AN}<\Delta\Sigma_{HS}<0<\Delta\Sigma_N$, maximum absolute discrepancy below $0.05t$ on panel (a), and all six Table S2 Eq. (8) observables within 5%. Compare S29 susceptibilities and density-matched one-particle sums, with fixed-μ postprocessing reported separately. We expect extraction and interpolation discrepancies around $0.005t$ for the first two frequencies, with the broader thresholds allowing for the frequency and momentum grids. Benchmarks are numerical reference checks, with no parameters fitted to the plotted points.

[sc_reference.py](../src/gpu_fd_parquet/sc_reference.py) solves the compact vertex, the raw SDE and the number equation in one Newton iteration loop. The node, hot spot and antinode comparisons use Eq. (8) at the converged endpoint. To reproduce, download the pinned input, install the data and torch extras, and run the tests. The following command runs one H100 benchmark from the repository root. Substitute a pair of cutoffs from the results table for the other runs.

```sh
python -m gpu_fd_parquet.sc_reference --device cuda --output matched.json --nk 48 --nq 15 --niw 13 --niv 14
```

For the SDE let $A$ denote the matrix multiplying $F_{012}$ above, and $e$ the constant leg. The difference $d=f_{012}/u_r-(1+f\pi)e$ corrects the local finite-box leg. Solving $Ax=d$ adds $x-d$ to the native-channel $\widetilde\Phi\Pi e$, including the singlet with $u_S=2U$. We add the measured impurity self-energy and subtract the same impurity SDE contraction used in the lattice calculation. The number equation uses all 128 positive measured fermionic frequencies with an analytic static tail. The vertex still truncates the internal frequencies uniformly. In particular the paper's separate $K_1$ and $K_{2,3}$ supports and symmetry averaging of these classes are not reproduced here.

The separate-grid calculation follows the [authors' real-space bubble](https://github.com/jaemolihm/fdDGAsolver.jl/blob/2881f04fa36ccf0ac15602bf83403405514a4cb4/src/nonlocal/bubble.jl) on the Table S1 momentum grids. It restricts $G(\mathbf R)$ to $|R_i|\le7$ and reconstructs the SDE self-energy on 48² points. On the 15² transfer mesh, the corner is $(14\pi/15,14\pi/15)$, so the reported susceptibility there is a nearest sample. The validation compares both grids to independent FFT projections, full-zone crossing and centered directional derivatives of the coupled equations. The output JSON separates algebraic convergence from the physical checks. The companion NPZ holds complex128 arrays ordered by $(k_x,k_y,\nu)$ for raw and corrected self-energy, plus additive raw SDE terms $f,D,M,S$. The impurity subtraction and tail are assigned to $f$.

## Frequency-box comparison

**The combined check fails in every box.** Each row solves the same CT-INT one-form-factor problem on 15² transfer and 48² fermionic momentum points. The cutoffs `niw/niv` give $2\,\text{niw}+1$ transfer and $2\,\text{niv}$ fermion frequencies. Only 13/14 matches the paper's core dimensions. The spin contraction, S29 finite-box identities and derivative checks pass. The relative full vertex residual is below $3.6\times10^{-8}$, the maximum Dyson error below $6\times10^{-9}t$ and the density discrepancy below $7.2\times10^{-7}$ in every row. All four fixed points violate causality.

| Box | ΣχM | ΣχD | Σχσσ | Dχ | DGM, Eq. (8) | −Ekin, Eq. (8) | DGM, raw | χM nearest (π,π) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Table S2 | 0.406 | 0.128 | 0.267 | 0.091 | 0.075 | 1.160 | 0.058 | — |
| 13/14 | 0.39938 | 0.12074 | 0.26006 | 0.09098 | 0.07378 | 1.17549 | 0.06067 | 13.146 |
| 12/20 | 0.39679 | 0.11911 | 0.25795 | 0.09146 | 0.07410 | 1.17679 | 0.05978 | 12.853 |
| 20/32 | 0.40212 | 0.12117 | 0.26164 | 0.08983 | 0.07315 | 1.17440 | 0.05729 | 13.546 |
| 32/48 | 0.40556 | 0.12252 | 0.26404 | 0.08878 | 0.07236 | 1.17187 | 0.05538 | 14.178 |

Susceptibility columns and $D_\chi$ use `s29` in the JSON. One-particle sums use `eq8_fixed_density`. Holding the raw chemical potential after Eq. (8) changes the filling to 0.9687–0.9694. Those values are in `eq8`. The 32/48 box passes the six scalar tolerances, with a largest discrepancy of 4.28% in the density channel. The 12/20 box passes both Fig. 4(a) requirements but misses the density channel by 6.94%. Selecting different boxes per observable would hide the sensitivity to the truncation.

| Box | ΔΣ N | ΔΣ HS | ΔΣ AN | Max error (a) | Mean abs. error (b) | Im Σ Γ, raw | Im Σ Γ, Eq. (8) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fig. 4 | 0.10896 | −0.02161 | −0.13468 | — | — | — | — |
| 13/14 | 0.08865 | −0.04717 | −0.13766 | 0.05082 | 0.01641 | +0.02846 | +0.33143 |
| 12/20 | 0.09980 | −0.03457 | −0.12619 | 0.03489 | 0.01269 | +0.01852 | +0.32104 |
| 20/32 | 0.06850 | −0.06975 | −0.16040 | 0.07637 | 0.02730 | +0.04899 | +0.35039 |
| 32/48 | 0.03866 | −0.10191 | −0.18924 | 0.11457 | 0.04599 | +0.06622 | +0.37100 |

The sign violations are confined to the first Matsubara point among the positive frequencies. Their minimum $|\varepsilon_k+\operatorname{Re}\Sigma_k(i\pi T)-\mu|$ exceeds $2.80t$ raw and $2.18t$ after Eq. (8) with the density-matched chemical potential. They are largest at Γ. For example, at 32/48 the four raw contributions $(f,D,M,S)$ there are $(-0.11509,-0.03023,+0.05018,+0.16136)t$. Their sum is already positive. Eq. (8) shifts it by another $+0.30479t$. Agreement with the signs at the three reference momenta does not justify using these fixed points as causal input to a prediction.

| Box | Data | Solver seconds | H100 attempt seconds | Peak tensor GiB |
|---|---|---:|---:|---:|
| 13/14 | [JSON](../benchmarks/results/s29-k48-q15-13-14.json) | 19.41 | 23.56 | 0.41 |
| 12/20 | [JSON](../benchmarks/results/s29-k48-q15-12-20.json) | 19.94 | 23.69 | 0.77 |
| 20/32 | [JSON](../benchmarks/results/s29-k48-q15-20-32.json) | 36.40 | 40.88 | 3.14 |
| 32/48 | [JSON](../benchmarks/results/s29-k48-q15-32-48.json) | 50.18 | 53.55 | 11.07 |

The separate 16² common-grid test at 20/32 stopped at the final continuation step with no decreasing Newton update. Its endpoint is excluded. The earlier sequential Dyson iteration also failed on the common grid.
