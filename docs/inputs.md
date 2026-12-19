# Supplying a reference problem

The minimal interface is the one used in [the fixed-bath example](../examples/minimal.py). Use an impurity and lattice with the same interaction, temperature, spin convention and choice of energy zero. The reference vertex is full and amputated. Supplying a channel-irreducible vertex changes the equations.

## Data contract

Let `W = 2*niw+1`, `V = 2*niv`, `L = n_ff` and `M = V*L`. Use NumPy arrays at the API boundary. Real dispersion values are float64 and propagators and vertices are complex128. See [the frequency conventions](method.md) for the order of the indices.

| Input | Shape | Meaning |
|---|---|---|
| `ek` | `(nk, nk)` | Band energy without chemical potential, with Γ at index (0,0) |
| `imp.siw(vn)` | same as `vn` | Impurity self-energy including Hartree shift |
| `imp.giw(vn)` | same as `vn` | Impurity Green function, required by the joint engine |
| `ref["f_D"]`, `f_M`, `f_S`, `f_T` | `(W, V, V)` | Local full vertices in their own transfer channel |
| `ref["pi_ph"]`, `pi_pp` | `(W, V)` | Local bubble diagonals including temperature and singlet factors |
| `sigma_k_all` | `(2*(niv+niw), nk, nk)` | Optional lattice self-energy for a fixed-propagator calculation |

The callables take **real frequency values** $(2j+1)\pi/\beta$, returning values at imaginary arguments. Cover at least the extended grid from index `-(niv+niw)` to `niv+niw-1`. Thermodynamic sums may query the self-energy beyond this range. Supply a physical high-frequency tail. The compact path requires square-lattice symmetry of the dispersion and the state, including inversion. A custom self-energy violating these assumptions invalidates the wedge reduction.

For ED, use `complete_reference(imp, box, backend)`. The low-level `extract_local_vertices_from_g2` takes spin-combined four-point arrays in the convention documented in [ed_lehmann.py](../src/gpu_fd_parquet/ed_lehmann.py). A rectangular particle-hole input cannot supply every particle-particle transfer. The low-level extractor sets missing entries to zero. The ED driver evaluates the missing data directly. If exchanging data with another solver, check the crossing identities and compare the local SDE with the input self-energy.

The optional `w2dyn_io.load_w2dyn_checkpoint` reader targets a specific symmetrized single-orbital layout with density and magnetic groups. It takes the first four-point component, transposes the fermion axes and uses the rectangular extractor. It has no independent end-to-end benchmark here. Do not use it to infer a general multi-orbital vertex.

## Returned state

Both compact engines return `(result, vertices)` and raise on failure. `result.x` holds the four reducible corrections in symmetry-reduced coordinates. The full-zone `vertices` dictionary contains `F_D`, `F_M`, `F_S`, `F_T` and the four crossed corrections `I_D`, `I_M`, `I_S`, `I_T`. Each is a NumPy array of shape `(nk**2, W, M, M)`, with transfer index `qx*nk+qy` and leg index `v_index*L+form_factor`. Plan host memory for all eight arrays. Compact Krylov storage reduces device requirements while this output cost remains.

- `lattice.physical_susceptibilities(vertices)` gives `chi0`, `chi_M` and `chi_D` in `(nk, nk, W)`. The static slice is `box.niw`.
- `lattice.pairing_analysis(vertices)` returns finite-box responses and the even-frequency eigenvalues. Use at least five functions for $d_{x^2-y^2}$.
- After `CoupledTU.solve`, the lattice chemical potential and bubbles represent the final iterate. `solver.sigma_box` has shape `(nk, nk, V)`. The independently summed `solver.raw_sigma` should agree with it. In the ordinary coupled solver, `solver.filling` is the static-tail density.
- For restarts, the fixed-propagator engine accepts the previous reduced vertex state as `x0`. The joint engine instead uses `solver.last_z` in its own compact basis. For changes in interaction, density or temperature prefer the CLI's warm scans, which transport the basis and extrapolate the last two points.

The compact Newton history records norms in the compact coordinates. The returned final residual is measured after reconstruction. Compare the latter across different solvers.
