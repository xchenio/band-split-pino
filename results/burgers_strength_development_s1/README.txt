Supplementary Data S1. Burgers regularization strength

The 200 trajectory IDs refer to zero-based rows of the PDEBench 1D viscous
Burgers dataset, parameter epsilon=0.001 (https://doi.org/10.18419/darus-2986).
All records in this supplement use the same previously used development split.

per_trajectory_development.csv has one row per fit and trajectory. The field
error is the mean relative L2 error at t = 0.1, 0.25, 0.5 and 1.0. 'none' is
data-only training. 'physics', 'gradient', and 'curvature' are the resolved
PDE-residual, first-derivative and second-derivative penalties. rho is the
target penalty-to-data gradient norm ratio at the shared warm start.

burgers_strength_development.csv gives each seed's mean error over trajectories
and the mean over the three seeds. Run python replay_strengths.py (Python 3.9+,
standard library) in this directory to verify these aggregates and reproduce
both strength selections. The original grid uses 0.03, 0.1 and 0.3. The
extension adds 1 and 3. Selection uses the lowest three-seed development mean,
breaking ties in favor of the smaller strength. The 500-case holdout was used
only for the original frozen comparison and is excluded from this supplement.

new_fit_timings.csv lists the timed optimizer loop for the 18 additional
750-step training runs on one NVIDIA GeForce RTX 5060 Laptop GPU. Calibration,
evaluation, checkpointing and file I/O fall outside this timer.
