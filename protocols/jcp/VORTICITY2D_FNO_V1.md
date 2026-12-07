# Stage B: 2D Periodic Vorticity Navier–Stokes (Kolmogorov Flow) (`vorticity2d_fno_v1`)

## Scientific goal

In 1D Burgers, diffusion (`nu u_xx`) coincides up to sign with second-derivative smoothing, enabling tuned spatial curvature smoothing to match the PDE residual in scalar `L2` field error. Moving to **2D incompressible vorticity Navier–Stokes** introduces nonlocal divergence-free velocity coupling (`-Delta psi = omega`, `u = (psi_y, -psi_x)`) and nonlinear vortex advection (`u . nabla omega`), creating a multi-scale kinetic energy spectrum `E(k)` and enstrophy trajectory `Z(t)`.

This study tests two hypotheses under sparse endpoint time supervision (`t in {0, 1.0}` observed, interior times `{0.25, 0.5, 0.75}` unobserved):
1. Isotropic Laplacian curvature smoothing (`||Delta omega||_2^2`) cannot substitute for the 2D vorticity transport residual: smoothing suppresses multi-scale vortex advection and distorts the radial energy spectrum `E(k)` and enstrophy `Z(t)`, whereas the 2x-dealiased 2D PDE residual accurately reconstructs interior flow fields, velocity, and physical spectra.
2. **2D Band-Split Dynamic PINO (`band_split_dynamic_2d`)** — combining the exact Hard-IC evolution ansatz, low-band (`|mx|, |my| <= 8`) dealiased vorticity transport residual (`rho_pde = 1.0`), orthogonal high-mode (`max(|mx|, |my|) > 8`) Laplacian damping (`rho_tail = 0.3`), and periodic EMA gradient balancing — achieves Pareto dominance across vorticity `RelL2`, velocity `RelL2`, spatial vorticity-gradient `RelL2`, radial energy spectrum fidelity, enstrophy accuracy, and exact `t = 0` satisfaction.

## Reference solver QA and disjoint cohorts

- Governing equation on `[0, 1)^2` periodic, `t in [0, 1.0]`, `nu = 1e-3`:
  `omega_t + u . nabla omega = nu Delta omega + 0.1 (sin(2 pi (x + y)) + cos(2 pi (x + y)))`.
- Solver QA cohort (`IDs 500000..500007`): Verify integrating-factor RK4 pseudospectral solver via time-step halving (`dt = 2e-3` vs `1e-3`) and spatial resolution doubling (`64x64` vs `128x128` restricted to `64x64`).
- Reference generation: Solve on fine `128x128` grid (`dt = 2e-3`, Orszag 2/3 dealiasing) and subsample onto `64x64` nodes at `t in {0.0, 0.25, 0.5, 0.75, 1.0}`.
- Disjoint cohorts:
  - Training: 60 trajectories (`IDs 510000..510059`)
  - Development: 40 trajectories (`IDs 520000..520039`)
  - Locked test confirmation: 100 trajectories (`IDs 530000..530099`)

## Matched 2D FNO arms (`TimeFNO2d`, `width=20, modes=8, layers=4`, seeds `0, 1, 2`)

- Shared budget: 1,000 warm data-only updates (`lr = 1e-3 -> 1e-5`) + 500 forked continuation updates (`lr = 3e-4 -> 1e-5`, `batch_size = 12`).
- Six arms:
  1. `soft_data_only`: Standard soft-IC `TimeFNO2d`, data loss only (`rho = 0`).
  2. `soft_curv_full`: Standard soft-IC + full-spectrum 2D Laplacian penalty `||Delta omega||_2^2` (`rho = 1.0`).
  3. `soft_pde_low`: Standard soft-IC + resolved low-band (`|mx|, |my| <= 8`) 2x-dealiased vorticity PDE residual (`rho = 1.0`).
  4. `soft_band_split_2d`: Standard soft-IC + low-band PDE residual (`rho_pde = 1.0`) + orthogonal high-band Laplacian damping (`rho_tail = 0.3`) + 25-step EMA gradient-ratio tracking.
  5. `hard_ic_data_only`: Hard-IC ansatz `omega(0) == omega_0`, data loss only (`rho = 0`).
  6. `band_split_dynamic_2d`: Hard-IC ansatz + low-band PDE residual (`rho_pde = 1.0`) + orthogonal high-band Laplacian damping (`rho_tail = 0.3`) + 25-step EMA gradient-ratio tracking.
