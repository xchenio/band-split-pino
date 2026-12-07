# Burgers high-strength apex extension (`burgers_strength_apex_v1`)

## Motivation and scope

In `burgers_strength_extension_v1`, expanding the initial penalty-to-data gradient-norm ratio grid from `{0.03, 0.1, 0.3}` to `{0.03, 0.1, 0.3, 1, 3}` revealed interior optima at `rho = 1` for both gradient smoothing (`0.264472`) and curvature smoothing (`0.262701`), whereas the resolved PDE residual continued to decrease monotonically through `rho = 3` (`0.262428`), hitting the upper grid boundary.

This development-only study adds two higher ratios, `rho in {10, 30}`, for all three penalty families (`physics`, `gradient`, `curvature`) and all three original seeds (`0, 1, 2`), adding 18 paired 750-step continuations on the same 100 training and 200 development trajectories. Combined with `fno_regularization_v1` (30 runs) and `burgers_strength_extension_v1` (18 runs), this completes a seven-point logarithmic grid `{0.03, 0.1, 0.3, 1, 3, 10, 30}` (66 regularized runs plus 3 data-only runs) to determine whether the PDE penalty reaches a true interior U-shaped optimum or over-regularizes at high ratios.

## Fixed pairing rules

1. Reuse the audited 1,500-step warm checkpoints from `results/time_fno_baseline_v1/s{0,1,2}/checkpoints/latest.pt` read-only.
2. Inherit the exact minibatch stream, collocation time stream, AdamW state, learning-rate schedule, spectral band (`modes 0..16`), and initial probe gradient calibration from `fno_regularization_v1`.
3. Verify `initial`, `batch_hash`, `collocation_hash`, `parameters_real`, and `calibration` bitwise/exact equality against each seed's historical `r0.3` record.
4. Do not open or score the remaining 171 untouched Burgers trajectories in this development-grid study.
