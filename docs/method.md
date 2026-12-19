# From the impurity to the pairing kernel

The code treats the paramagnetic single-band Hubbard model on a periodic square lattice. The dispersion in the CLI is
$\epsilon_k=-2t(\cos k_x+\cos k_y)-4t'\cos k_x\cos k_y$.
Energies are in units of $t$ in the examples. Momenta run from zero to $2\pi$ with the upper endpoint excluded. Density counts both spins.

## Frequency and spin conventions

`FreqBox(beta, niw, niv)` uses integer bosonic indices from `-niw` to `niw` inclusive and fermionic indices from `-niv` to `niv-1`. Their frequencies are $2m\pi/\beta$ and $(2j+1)\pi/\beta$. The particle-hole pair is $G(v)G(v-\omega)$, the particle-particle pair is $G(v)G(\Omega-v)$. In integer indices the latter partner is `m-j-1`. A crossing leaving the nonlocal box contributes zero. The ED driver evaluates additional local transfers explicitly so that both local channels have complete boxes.

The density and magnetic vertices are $D=F_{\uparrow\uparrow}+F_{\uparrow\downarrow}$ and $M=F_{\uparrow\uparrow}-F_{\uparrow\downarrow}$. At the corresponding leg permutation, $S=(D-3M)/2$ and $T=(D+M)/2$. The outgoing free particle-particle frequency labels the **second** spin. Thus the internal exchange in the opposite-spin ladder reverses the triplet sign. For the matrix equation below the bubble prefactors multiplying $GG/\beta$ are

| D | M | S | T |
|---:|---:|---:|---:|
| 1 | 1 | −1/2 | +1/2 |

The arrays named `pi_pp` and `Pi_pp` store the singlet convention. The triplet equation negates both. The independent [unsplit spin test](../tests/test_newton.py) checks the recombined ladder against a direct contraction at zero total frequency.

## Finite differences and truncated unity

Use the full local impurity vertex $f$ and its bubble $\pi$ as reference. For each channel, the crossed sum of the other channels' reducible corrections is $\widetilde I$. At fixed transfer, matrices have combined fermionic-frequency and form-factor indices. Define

$$
 A=(1+f\pi)\widetilde I,\qquad
 K=f(\Pi-\pi)+A\Pi,\qquad
 (1-K)F=f+A,\qquad
 \widetilde\Phi=F-f-\widetilde I .
$$

This is Eq. (5) of [Lihm et al.](https://arxiv.org/pdf/2505.20116v2) solved implicitly. It avoids the local irreducible vertex inversion. Singular lattice ladders and ill-conditioned nonlinear equations remain possible. The supplied one-, five-, nine- and thirteen-function sets span the onsite, nearest-neighbor, diagonal and third-neighbor bonds in successive shells. Thirteen form factors need at least an 8×8 lattice, since the bonds $(\pm2,0)$ alias on 4×4. The truncated-unity projection itself is an approximation.

### Why the Krylov vectors are small

At fixed frequency triple each crossing maps a finite set of real-space bond coefficients to the target transfer mesh. Write this spatial map as $B A_c$, where $A_c$ extracts the allowed source coefficients and $B$ synthesizes their phases on the target. Average the synthesis columns under simultaneous square-lattice rotations and reflections of momenta and form factors. Stack them across all crossing types. An orthonormal basis $Q$ for the resulting column space uses the full-zone metric $W$ of momentum orbit multiplicities.

[compact.py](../src/gpu_fd_parquet/compact.py) computes an SVD of the columns weighted by $\sqrt W$, discards singular values below $10^{-12}$ of the maximum and verifies the relative reconstruction error is below $10^{-11}$. It stores the coordinates of $\widetilde I=Qy$, with an extra $\sqrt 2$ weight on positive bosonic transfers. The new unknown has no redundant directions outside the range of crossing. The frequency permutations and spin coefficients still act separately. At 16×16 with five form factors there are 18 spatial coordinates in place of $45\times25=1125$ per channel and frequency triple. This reduces vector storage by 62.5×. The dense ladder factors, returned full-zone vertices and output arrays still consume memory.

The tangent follows by differentiating the matrix solve at fixed reference,

$$
 \delta F=(1+F\Pi)\delta\widetilde I(1+\Pi F)+F\delta\Pi F,\qquad
 \delta\widetilde\Phi=\delta F-\delta\widetilde I .
$$

Negative bosonic transfers are reconstructed by conjugation and frequency reversal. The resulting Newton operator is real-linear. GMRES uses the real part of the complex inner product and FP64 basis storage. CUDA checks the basis budget before allocating and raises if insufficient. This is a basis estimate only. Each accepted final solution is reconstructed and checked by a separate FFT crossing and fresh BSE in the original $\widetilde\Phi$ coordinates.

## Self-energy and density

`CompactTU` fixes the input propagator. `CoupledTU` also varies the positive-frequency self-energy and the chemical potential. It builds both bubble differentials by the product rule with $\delta G=G^2(\delta\Sigma-\delta\mu)$. The continuation parameter scales the bubble difference and the nonlocal self-energy correction from zero to one. The charge, magnetic and singlet terms in the Schwinger–Dyson equation are contracted in their native channels before summation.

In the coupled ED calculation the raw self-energy equals the impurity self-energy plus the difference between lattice and impurity finite-box SDE contractions. Outside the vertex box the input self-energy remains local. The number equation subtracts a static Hartree propagator and sums its infinite tail analytically. The thermodynamic report independently uses a dynamical impurity tail, so its density can differ. Eq. (8) is a separate postprocessing step,

$$
 \Sigma_8(k,v)=\Sigma_{\rm raw}(k,v)-\langle\Sigma_{\rm raw}(k,v)\rangle_k+\Sigma_{\rm imp}(v).
$$

The [CT-INT reference calculation](reference.md) has a different asymptotic treatment. Compare like estimators and inspect how each changes with cutoff. Static response positivity and negative imaginary self-energy at the sampled positive Matsubara frequencies are necessary consistency checks. They do not establish real-axis causality.

## Observables

At $q=0,\Omega=0$, the even-frequency $B_{1g}$ block of the singlet kernel has no onsite component. Here $K_d=\widetilde I_d\Pi_d$ with unit-mean-square $d(k)=\cos k_x-\cos k_y$. The reported $\lambda_d$ has largest real part in this block. Its imaginary part is retained separately. An eigenvalue $m$ of the projected $F_d\Pi_d$ should recover $\lambda_d=m/(1+m)$. The static susceptibility uses $-2(\Pi+\Pi F_S\Pi)$ contracted with the d-wave leg and summed over the finite box. These are normal-state quantities. A transition temperature requires further convergence and a controlled approach to an instability.

The CLI records the first Matsubara value and the first-minus-second difference at $(\pi,0)$ and $(\pi/2,\pi/2)$, in that order. These grid points differ from the interpolated momenta in Fig. 4. A negative difference is a low-frequency diagnostic. Inferring a spectral gap, an onset temperature or a transport coefficient requires additional physics.
