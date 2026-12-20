# Numerical benchmarks

The acceptance checks separate three questions. Did the nonlinear equations converge at the requested endpoint? Do the returned arrays satisfy basic physical constraints? Do they reproduce the published calculation? A pass at one level does not imply a pass at the next.

[All archived endpoints](benchmarks/results/) include cutoffs, parameters, residuals, timings, device and version information. A failed continuation leaves no observables for that point. Results below are in hopping units with $t=1$ and $t'=-0.3$. Density includes both spins.

## Published 2D Hubbard test

**The combined check fails.** [Lihm et al.](https://arxiv.org/pdf/2505.20116v2) studied $U=5.6$, $\beta=5$, $n\approx0.96$. We use the authors' CT-INT reference, their 15×15 transfer and 48×48 fermion grids, one form factor, S29 asymptotic legs, a coupled raw Dyson solve and the Eq. (8) local replacement afterwards. We use a common frequency box for the interior vertex. The paper uses separate supports for different asymptotic classes.

- At 32/48 all six Table S2 Eq. (8) values are within 4.28%. The largest absolute discrepancy in the 30 Fig. 4(a) points is 0.115.
- At 12/20 the node, hot spot and antinode have the published ordering and signs. The mean absolute error in Fig. 4(a) is 0.00593 and the maximum is 0.03489. The charge sum is low by 6.94%.
- In all four boxes, the first positive Matsubara frequency gives a **positive imaginary self-energy** near Γ. The raw solution already violates the sign condition. The local correction increases this error. None of these runs qualifies as causal across the Brillouin zone.

![Computed and digitized imaginary self-energies](docs/fig4.png)

[Reference methods, all four cutoff comparisons and extraction checks](docs/reference.md) include the 13/14 core and 20/32 calculation. The thresholds require a maximum Fig. 4(a) error below 0.05, the correct slope ordering and each Table S2 discrepancy below 5%, together with the numerical and sign checks. No fit uses the plotted values.

### Fixed-propagator ED check

This separate 16×16 control uses a fitted two-level bath at the nominal density and a single form factor. The impurity self-energy defines the lattice propagator. Susceptibilities use a target-density bare-bubble tail plus the in-box connected term. The last two columns use the Eq. (8) self-energy at the original chemical potential. The numbers compare truncations of this calculation, which differs from the CT-INT protocol above.

| niw/niv | ΣχM | ΣχD | Σχσσ | Dχ | DGM | −Ekin |
|---|---:|---:|---:|---:|---:|---:|
| 8/16 | 0.39600 | 0.15935 | 0.27768 | 0.11207 | 0.08191 | 1.21162 |
| 12/20 | 0.39727 | 0.14622 | 0.27175 | 0.10488 | 0.08160 | 1.21204 |
| 20/32 | 0.40458 | 0.13196 | 0.26827 | 0.09409 | 0.08121 | 1.21215 |
| Table S2 Eq. (8) | 0.406 | 0.128 | 0.267 | 0.091 | 0.075 | 1.160 |
| Table S2 DiagMC | 0.4044(5) | 0.0948(5) | 0.2496 | 0.0755(5) | 0.0755(5) | 1.112(6) |

The 20/32 solver took 8.41 s, or 45.45 s with impurity preparation on H100. Its relative vertex residual was $2.18\times10^{-12}$. The remaining discrepancy in DGM is 8.3% against Eq. (8). The closer agreement in Dχ and charge does not establish a converged tail.

## Five form factors

These calculations solve the vertex, Dyson and number equations together on 16×16, with two bath levels fitted independently at each point. Reported endpoints have relative reconstructed vertex residual below $10^{-4}$, independent SDE error below $10^{-5}$, density error below $10^{-6}$ under the static tail, nonnegative static density and magnetic response, and negative imaginary self-energy on the positive Matsubara grid in both conventions. We require $|\mathrm{Im}\,\lambda_d|$ and the full-vertex eigenvalue discrepancy below $10^{-4}$. See [the derivation](docs/method.md).

### Interaction and temperature

| β | n | U | Box | λd | χd | χM(π,π) | Relative Φ residual |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 0.96 | 3.0 | 8/16 | 0.12012 | 0.57347 | 1.35997 | 1.09e−11 |
| 5 | 0.96 | 3.5 | 8/16 | 0.16903 | 0.52929 | 1.76945 | 2.97e−11 |
| 5 | 0.96 | 4.0 | 8/16 | 0.23608 | 0.48705 | 2.48867 | 6.67e−11 |
| 5 | 0.96 | 4.5 | 8/16 | 0.34219 | 0.44818 | 4.27583 | 1.32e−9 |
| 5 | 0.96 | 4.5 | 12/20 | 0.33586 | 0.44983 | 4.24750 | 3.55e−10 |
| 5 | 0.96 | 4.8 | 12/20 | 0.43259 | 0.43505 | 6.57041 | 3.49e−9 |
| 10 | 0.96 | 4.0 | 8/16 | 0.38231 | 0.72154 | 4.63696 | 1.52e−12 |
| 10 | 0.96 | 4.5 | 8/16 | 0.51508 | 0.65916 | 13.26791 | 6.55e−12 |
| 10 | 0.96 | 3.0 | 12/20 | 0.20119 | 0.83563 | 1.79570 | 3.24e−12 |
| 10 | 0.96 | 4.0 | 12/20 | 0.36902 | 0.72138 | 4.52817 | 6.18e−13 |
| 10 | 0.96 | 4.5 | 12/20 | 0.47702 | 0.65706 | 9.97664 | 1.87e−10 |

**At U=4.5, cooling increases the pairing eigenvalue in both boxes.** At 12/20 the eigenvalue rises by 42.0%, χd by 46.1% and χM(π,π) by 134.9%. At β=10 the change from 8/16 to 12/20 lowers the magnetic peak by 24.8% and λd by 7.4%. The relative bath fit error increases from 0.062 to 0.107 on cooling. The trend survives this cutoff comparison. Its magnitude remains uncertain.

At the colder 12/20 endpoint, the raw antinodal and nodal imaginary self-energies at the first Matsubara frequency are −0.510 and −0.368. The corresponding first-minus-second differences are +0.100 and +0.153. Stronger pairing and magnetism coexist here with positive slopes by this convention.

### Low-temperature density scan

![Accepted points at three interactions](docs/pairing.png)

Here $T=0.1$. The two self-energy columns give the raw $\mathrm{Im}\,\Sigma(i\pi T)$ at $(\pi,0)$ and $(\pi/2,\pi/2)$. At each point the full frequency series and Eq. (8) alternative are stored in JSON.

| n | U | Box | λd | χd | χM(π,π) | AN | N |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.84 | 2 | 8/16 | 0.07483 | 1.01847 | 0.82764 | −0.06835 | −0.05429 |
| 0.90 | 2 | 8/16 | 0.08051 | 0.97679 | 0.85444 | −0.06333 | −0.05017 |
| 0.96 | 2 | 8/16 | 0.07863 | 0.91453 | 0.89288 | −0.05357 | −0.04358 |
| 0.84 | 3 | 8/16 | 0.16996 | 0.85345 | 1.14714 | −0.16978 | −0.12684 |
| 0.90 | 3 | 8/16 | 0.19744 | 0.84909 | 1.44379 | −0.16887 | −0.12261 |
| 0.96 | 3 | 8/16 | 0.20232 | 0.83058 | 1.73454 | −0.15145 | −0.11360 |
| 0.84 | 5.6 | 8/16 | 0.06278 | 0.32139 | 1.03657 | −0.59124 | −0.53269 |
| 0.84 | 5.6 | 12/20 | 0.05691 | 0.32525 | 1.10890 | −0.59375 | −0.53245 |
| 0.86 | 5.6 | 8/16 | 0.06892 | 0.30990 | 1.01706 | −0.60276 | −0.54289 |

At U=5.6 and n=0.84, the box increase changes λd by −9.35% and χM(π,π) by +6.98%. On 12/20 the magnetic peak lies at index (6,8) or an equivalent momentum. The raw first-minus-second differences are +0.301 and +0.319. The alternative dynamical tail yields n=0.84352. Dχ=0.09543 versus DGM=0.04903 after Eq. (8) illustrates the thermodynamic inconsistency that remains. The positive differences at these points do not locate a pseudogap onset. Fixed index cutoffs also shrink the physical frequency range when the temperature is halved.

### Form-factor convergence

On the 16×16 coupled 8/16 endpoint ($U=4.5$, $\beta=5$, $n=0.96$, shared 2-bath ED reference taking 9.16 s), expanding the spatial form-factor basis from $N_{\mathrm{ff}}=1$ ($s$) to $N_{\mathrm{ff}}=5$ ($s$ + nearest-neighbor shell) and $N_{\mathrm{ff}}=9$ ($s$ + nearest- and next-nearest-neighbor shells) produces a quantitative convergence check archived in [preprint_suite_h100.json](benchmarks/results/preprint_suite_h100.json) (1× NVIDIA H100 80GB, FP64).

| $N_{\mathrm{ff}}$ | Spatial rank / full | Compression | $\chi_M(\pi,\pi)$ | $\chi_d$ | $\lambda_d$ | Raw AN / N | Solve (s) | Peak GiB | Relative $\Phi$ residual |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 / 45 | 45.0× | 3.83183 | — | — | −0.7190 / −0.5638 | 4.04 | 0.38 | 1.64e−12 |
| 5 | 18 / 1125 | 62.5× | 4.27583 | 0.44818 | 0.34219 | −0.6614 / −0.5246 | 13.98 | 11.19 | 1.31e−9 |
| 9 | 74 / 3645 | 49.3× | 3.80757 | 0.45116 | 0.25388 | −0.5230 / −0.4754 | 54.37 | 36.37 | 1.85e−9 |

All three runs converge in 17–20 JFNK iterations, preserve $C_4$ symmetry to $\sim 10^{-16}$, and remain causal across the Brillouin zone in both raw and Eq. (8) self-energy conventions. Going from $N_{\mathrm{ff}}=5$ to $N_{\mathrm{ff}}=9$ leaves the $d$-wave susceptibility $\chi_d$ nearly unchanged (+0.67%), reduces $\chi_M(\pi,\pi)$ by 10.95% and $\lambda_d$ by 25.81%, and narrows the antinodal–nodal self-energy gap while keeping $D_{\mathrm{GM}}$ closer to $D_\chi$ (0.11231 vs. 0.14291 at $N_{\mathrm{ff}}=9$).

The same comparison across interaction, temperature, lattice size and doping (8/16 box unless noted; 16×16 runs on one H100, 24×24 on one B200, 8×8 with NumPy on a laptop CPU):

| Lattice | $T$ | $U$ | $n$ | $\lambda_d$ (5 → 9) | $\chi_M(\pi,\pi)$ (5 → 9) | Raw N − AN at $i\pi T$ (5 → 9) | File |
|---|---:|---:|---:|---:|---:|---:|---|
| 16×16 | 0.2 | 3.0 | 0.96 | 0.1201 → 0.1159 | 1.360 → 1.375 | 0.043 → 0.033 | [ed-joint-b5-n0.96-u3-k16-f5-9-8-16.json](benchmarks/results/ed-joint-b5-n0.96-u3-k16-f5-9-8-16.json) |
| 16×16 | 0.2 | 3.5 | 0.96 | 0.1690 → 0.1572 | 1.769 → 1.779 | 0.067 → 0.045 | [ed-joint-b5-n0.96-u3.5-k16-f5-9-8-16.json](benchmarks/results/ed-joint-b5-n0.96-u3.5-k16-f5-9-8-16.json) |
| 16×16 | 0.2 | 4.0 | 0.96 | 0.2361 → 0.2054 | 2.489 → 2.448 | 0.097 → 0.055 | [ed-joint-b5-n0.96-u4-k16-f5-9-8-16.json](benchmarks/results/ed-joint-b5-n0.96-u4-k16-f5-9-8-16.json) |
| 24×24 | 0.2 | 4.5 | 0.96 | 0.3418 → 0.2538 | 4.270 → 3.801 | 0.137 → 0.048 | [ed-joint-b5-n0.96-u4.5-k24-f5-9-8-16.json](benchmarks/results/ed-joint-b5-n0.96-u4.5-k24-f5-9-8-16.json) |
| 8×8, 4/8 box | 0.2 | 4.5 | 0.96 | 0.4266 → 0.2787 | 5.211 → 3.942 | 0.120 → 0.020 | [ed-joint-b5-n0.96-u4.5-k8-f1-5-9-4-8-tp-0.3.json](benchmarks/results/ed-joint-b5-n0.96-u4.5-k8-f1-5-9-4-8-tp-0.3.json) |
| 8×8, 4/8 box, t′=0 | 0.2 | 4.5 | 0.96 | 0.4297 → 0.2928 | 6.826 → 5.525 | 0.085 → -0.011 | [ed-joint-b5-n0.96-u4.5-k8-f1-5-9-4-8-tp0.json](benchmarks/results/ed-joint-b5-n0.96-u4.5-k8-f1-5-9-4-8-tp0.json) |
| 16×16 | 0.1 | 4.0 | 0.96 | 0.3823 → 0.3679 | 4.637 → 4.719 | 0.102 → 0.075 | [ed-joint-b10-n0.96-u4-k16-f5-9-8-16.json](benchmarks/results/ed-joint-b10-n0.96-u4-k16-f5-9-8-16.json) |
| 16×16 | 0.1 | 4.5 | 0.96 | 0.5151 → 0.4520 | 13.268 → 9.449 | 0.147 → 0.099 | [ed-joint-b10-n0.96-u4.5-k16-f5-9-8-16.json](benchmarks/results/ed-joint-b10-n0.96-u4.5-k16-f5-9-8-16.json) |
| 16×16 | 0.1 | 5.6 | 0.84 | 0.0628 → 0.0711 | 1.037 → 1.246 | 0.059 → -0.001 | [ed-joint-b10-n0.84-u5.6-k16-f5-9-8-16.json](benchmarks/results/ed-joint-b10-n0.84-u5.6-k16-f5-9-8-16.json) |

The 24×24 lattice reproduces the 16×16 values at $U=4.5$, $\beta=5$ to 0.1%. At $n=0.96$ the reduction of $\lambda_d$ grows with $U$, and every point keeps a smaller antinode–node self-energy difference at $N_{\mathrm{ff}}=9$.

$N_{\mathrm{ff}}=13$ adds the third-neighbor bonds $(\pm2,0)$, $(0,\pm2)$ and with them a second $d$-wave form factor, $\cos 2k_x-\cos 2k_y$. Its compact rank is 208 on every lattice from 12×12 to 64×64. Each 16×16 point below took 1.9–7.7 min on one B200, including impurity preparation, with a peak of 76.3 GiB. The gap column is the $\cos 2k$ to $\cos k$ coefficient ratio of the leading $d$-wave gap function at $\pm i\pi T$.

| $T$ | $U$ | $n$ | $\lambda_d$ (9 → 13) | $\chi_M(\pi,\pi)$ (9 → 13) | Raw N − AN (9 → 13) | Gap ratio | File |
|---:|---:|---:|---:|---:|---:|---:|---|
| 0.2 | 3.0 | 0.96 | 0.1159 → 0.1171 | 1.375 → 1.372 | 0.033 → 0.033 | −0.021 | [ed-joint-b5-n0.96-u3-k16-f13-8-16.json](benchmarks/results/ed-joint-b5-n0.96-u3-k16-f13-8-16.json) |
| 0.2 | 3.5 | 0.96 | 0.1572 → 0.1593 | 1.779 → 1.772 | 0.045 → 0.046 | −0.028 | [ed-joint-b5-n0.96-u3.5-k16-f13-8-16.json](benchmarks/results/ed-joint-b5-n0.96-u3.5-k16-f13-8-16.json) |
| 0.2 | 4.0 | 0.96 | 0.2054 → 0.2087 | 2.448 → 2.433 | 0.055 → 0.055 | −0.037 | [ed-joint-b5-n0.96-u4-k16-f13-8-16.json](benchmarks/results/ed-joint-b5-n0.96-u4-k16-f13-8-16.json) |
| 0.2 | 4.5 | 0.96 | 0.2539 → 0.2593 | 3.808 → 3.792 | 0.048 → 0.048 | −0.054 | [ed-joint-b5-n0.96-u4.5-k16-f13-8-16.json](benchmarks/results/ed-joint-b5-n0.96-u4.5-k16-f13-8-16.json) |
| 0.1 | 4.0 | 0.96 | 0.3679 → 0.3667 | 4.719 → 4.421 | 0.075 → 0.072 | −0.041 | [ed-joint-b10-n0.96-u4-k16-f13-8-16.json](benchmarks/results/ed-joint-b10-n0.96-u4-k16-f13-8-16.json) |
| 0.1 | 4.5 | 0.96 | 0.4520 → 0.4424 | 9.449 → 7.661 | 0.099 → 0.083 | −0.058 | [ed-joint-b10-n0.96-u4.5-k16-f13-8-16.json](benchmarks/results/ed-joint-b10-n0.96-u4.5-k16-f13-8-16.json) |
| 0.1 | 5.6 | 0.84 | 0.0711 → 0.4428 | 1.246 → 0.928 | −0.001 → 0.102 | +0.547 | [ed-joint-b10-n0.84-u5.6-k16-f13-8-16.json](benchmarks/results/ed-joint-b10-n0.84-u5.6-k16-f13-8-16.json) |

At $n=0.96$, $\lambda_d$ changes by at most 2.1% and the gap stays close to $\cos k_x-\cos k_y$. At $T=0.1$ and $U=4.5$, $\chi_M(\pi,\pi)$ is not converged. At $U=5.6$, $n=0.84$ the expansion is not converged. There $\lambda_d$ grows sixfold, the magnetic peak moves from $(\pi,3\pi/4)$ to $(7\pi/8,3\pi/4)$ and grows from 1.423 to 1.764, and the antinode–node difference returns. Sum rules and double occupancies are unchanged.

With a one-level ED bath at $U=4.5$, $\beta=5$, $n=0.96$, $\lambda_d$ is 0.3274, 0.2652 and 0.2680 for $N_{\mathrm{ff}}=5$, 9 and 13 ([ed-joint-b5-n0.96-u4.5-k16-f5-9-13-8-16-bath1.json](benchmarks/results/ed-joint-b5-n0.96-u4.5-k16-f5-9-13-8-16-bath1.json)). The reduction from 5 to 9 is 19%, compared with 26% for the two-level bath.

Rerun the GPU points with `modal run benchmarks/modal_runs.py`. Use `--only k16-f13` for a subset. Each log line starts with the point name and has a timestamp, and GMRES reports progress every 20 products.

### Pairing and magnetic vertex diagnostics

At $n=0.96$, $T=0.2$ and $t'=-0.3$, the five- and nine-form-factor solutions share a single spatial $B_{1g}$ harmonic. In that subspace the onsite vertex projects out. The two particle–hole crossings give magnetic and density matrices $V_M,V_D$ in the irreducible singlet vertex. The reducible singlet term has no independent weight in this vertex. For each solution, we contract each matrix times the singlet bubble with the normalized left and right eigenvectors of the full kernel. The magnetic share is the change in this projected term divided by the change in the eigenvalue.

| Lattice | $U$ | Box | $\lambda_d$ (5 → 9) | Magnetic share | $\lambda(V_5\Pi_9)$ | $\lambda(V_9\Pi_5)$ |
|---|---:|---:|---:|---:|---:|---:|
| 16×16 | 4.5 | 8/16 | 0.3422 → 0.2539 | 74.7% | 0.3963 | 0.2192 |
| 16×16 | 4.5 | 12/20 | 0.3359 → 0.2499 | 74.3% | 0.3880 | 0.2163 |
| 16×16 | 4.0 | 8/16 | 0.2361 → 0.2054 | 81.8% | 0.2542 | 0.1907 |
| 8×8 | 4.5 | 4/8 | 0.4266 → 0.2787 | 83.0% | 0.5265 | 0.2261 |

The last two columns recombine converged interactions and bubbles and diagonalize the resulting matrices. They are diagnostic calculations. Only the matched pairs satisfy the joint self-consistency equations. The 13-form-factor basis has a second spatial harmonic and is excluded from these swaps.

The pairing table in the [manuscript](paper/main.pdf) gives the terms of the self-consistent eigenvalue and the static susceptibility. The mixed kernels above test the direction of each change. Their eigenvalue shifts need not add. In the first row, replacing $V_M$ alone lowers the eigenvalue by 0.111–0.129 across the four choices of $V_D$ and $\Pi$. Replacing $V_D$ alone lowers it by 0.011–0.014.

The [magnetic vertex figure](paper/figures/magnetic_vertex.pdf) compares the 9- and 13-form-factor estimates at $\mathbf q=(\pi,\pi)$, $\omega=0$, $\nu=\pi T$. The path follows $\Gamma\to(\pi,0)\to(\pi/2,\pi/2)\to\Gamma$ with the horizontal axis proportional to distance in momentum space. The map shows the signed difference (13 minus 9). The plotting script evaluates the Fourier series on a fine grid and checks the original 16×16 values to within $10^{-12}$. The node and antinode coincide for the first two bases. The diagonal and third-neighbor harmonics contribute $2c_5$ and $-4c_9$ to the difference, with zero-based indices into the real part of `hedin_coeff`. For 13 form factors the contributions are 0.02814 and 0.04406.

The archived native Schwinger–Dyson terms provide a separate check. In the first row, the nodal minus antinodal imaginary self-energy changes from 0.13683 to 0.04757. Its magnetic term changes from 0.13387 to 0.10303, its density term from −0.00449 to −0.02402, its singlet term from −0.01066 to −0.05372 and its impurity vertex contribution from 0.01812 to 0.02228. The local self-energy subtraction cancels in this difference. Unlike the gap kernel, the self-energy includes the reducible singlet vertex directly.

Run the checks and regenerate the magnetic vertex figure from the four archived JSON files without a GPU.

```sh
uv run python benchmarks/check.py --strict benchmarks/results/physics-*.json
uv run --extra plots python paper/diagnostics.py
```

The original scalar summaries lack the vertex tensors needed for these projections. For new calculations, add `--diagnostics` to the benchmark command. The [B200 runner](benchmarks/modal_physics.py) streams each completed basis to disk. The [8×8 control](benchmarks/results/physics-k8-u4.5-b5-n0.96-w4-v8.json) combines three NumPy replays. Use `benchmarks/replay.py` with the desired JSON file to inspect its solver command.

### Matched-grid GPU vs. CPU speedup

On an 8×8 coupled 4/8 benchmark at $N_{\mathrm{ff}}=5$ ($U=4.5$, $\beta=5$, $n=0.96$, identical solver settings and 13 JFNK iterations), the same FP64 codebase runs across CUDA (1× H100 80GB), PyTorch CPU (8 vCPU), and NumPy (8 vCPU):

| Backend | Solve (s) | Speedup vs. CUDA | Evals | Relative $\Phi$ residual | $\lambda_d$ | $\chi_M(\pi,\pi)$ |
|---|---:|---:|---:|---:|---:|---:|
| CUDA (H100) | 2.45 | 1.00× | 463 | 4.60e−9 | 0.42664728 | 5.21058114 |
| PyTorch CPU (8 vCPU) | 17.64 | 7.20× | 462 | 5.75e−9 | 0.42664728 | 5.21058114 |
| NumPy (8 vCPU) | 59.50 | 24.26× | 467 | 4.46e−9 | 0.42664728 | 5.21058114 |

All three backends agree to 8 significant digits on both $\lambda_d$ and $\chi_M(\pi,\pi)$.

## Convergence limits

At β=5 and U=5.6 the requested n=0.96 five-form-factor endpoint remains unresolved. Direct ED continuation stalled on the 12/20 box at 0.65 with Dyson feedback and at 0.70 for the fixed propagator. In the 8/16 box the fixed and coupled ED paths and the coupled CT-INT path stalled at 0.70. The full lattice is reached only at 1. A warm 12/20 interaction scan reached U=4.8 and stopped at U=5.0. The Krylov bases remained resident in FP64. In a fixed ED 8/16 run the final GMRES step attained a relative linear residual of 0.00203, but the step norm grew to 65,300 and the nonlinear line search failed. A separate pseudo-arclength corrector stalled near 0.65. These tests do not establish a physical instability or rule out another solution path. At β=10, increasing density from 0.84 reached 0.86 and stopped at 0.88. Independent U=5.6 starts at n=0.90 and 0.96 also failed. No unconverged observable is used here.

## Independent numerical controls

The CPU tests exercise the noninteracting Lindhard limit, exact atom and small Anderson impurities, continuation through a singular local density response, and direct comparisons with full momentum sums. The strong-coupling 4×4 regression uses converged U=2.8 and 2.9 states to initialize the U=3.0 full-state Newton solve. The endpoint residual threshold remains $10^{-9}$. The cold start stalled. Two independent tests check the sign of the triplet bubble, one with an analytic unsplit spin ladder and one using the published Monte Carlo input. The latter also checks the asymptotic legs against finite-box contractions and the split momentum meshes against direct FFT results.

With the optional input present, run all 19 tests on each CPU backend as described in the [README](README.md). Set `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1` to avoid overhead from tiny matrix solves. Without the downloaded input, 18 tests run and one skips. GPU measurements below come from the benchmark drivers. The full test suite was exercised on the CPU backends.

## Timing and replay

Times are single observations, with no statistical speed claim. The β=10, n=0.96 warm scan at U=3, 4 and 4.5 took 112 s on one H100 at 12/20, including all three impurity calculations. The solve column starts after impurity preparation and includes measurement. Total includes bath fitting and the two-particle reference. It omits queue, image preparation and transfer. Peak is the PyTorch tensor allocator high-water mark, excluding CPU arrays and non-PyTorch GPU allocations. Early scans measured this cumulatively within an attempt.

| GPU | β | n | U | Box | Solve (s) | Total (s) | Peak GiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| H100 | 5 | 0.96 | 4.5 | 8/16 | 27.78 | 39.35 | 11.19 |
| B200 | 5 | 0.96 | 4.5 | 12/20 | 32.08 | 44.68 | 25.40 |
| H100 | 10 | 0.84 | 5.6 | 8/16 | 39.61 | 48.20 | 11.19 |
| H100 | 10 | 0.84 | 5.6 | 12/20 | 103.64 | 118.16 | 25.40 |

The GPUs ran NumPy 2.5.5 and PyTorch 2.16.0+cu132. Algebraically identical solves can take different Newton paths. The ED path groups nearly degenerate energy differences at $10^{-9}t$ and filters negligible transition weights. FP64 arithmetic does not remove discretization, bath, frequency, continuation or truncation errors. Some early number residuals were recorded to nine decimal places in the run log. Those JSONs explicitly include a rounding bound.

```sh
python benchmarks/check.py
python benchmarks/replay.py benchmarks/results/ed-joint-b5-n0.96-u4.5-k16-f5-8-16.json
python -m pip install '.[plots]'
python tools/plot.py
```

The checker verifies endpoint consistency and prints physical flags. Add `--strict` to return failure on a missed physical or reproduction check. The full archive includes intentionally flagged reference results. Replay prints the local command. Add `--run` to execute it, including preceding warm starts when required. For S29 download the [verified CT-INT input](docs/reference.md) first. The figure generator uses only the archived numerical data.
