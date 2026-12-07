# Unconditional multi-split / multi-seed Burgers comparison (`burgers_multiseed_unconditional_v1`)

## Motivation

A primary limitation noted in Section 4.1 of the manuscript is that all Burgers confidence intervals condition on a single 100-trajectory training set and three fixed initialization seeds (`0, 1, 2`). Replication across independent training-set draws and weight initializations remained open.

## Protocol

1. **Zero new holdout consumption**: Pool the 300 already-consumed Burgers trajectories from `physics_token_v1` (`100 train + 200 val`), preserving all 171 remaining untouched PDEBench Burgers IDs for Stage C blind confirmation.
2. **Eight independent data-split and initialization replicates (`rep = 0..7`)**:
   - For each `rep`, draw a fresh `100 train / 200 eval` partition of the 300-case pool using `np.random.default_rng(2026120700 + rep)`.
   - Fit normalization statistics and loss weights strictly on that replicate's 100 training trajectories.
   - Train a fresh 1,500-step data-only warm start (`TimeFNO1d`, initialization seed `100 + rep`).
   - Fork three paired 750-step continuations from the replicate's warm checkpoint using identical minibatches and collocation streams:
     - `none` (`rho = 0`)
     - `physics_r3` (`kind = 'physics', rho = 3.0`, the interior optimum confirmed in Stage A1)
     - `curvature_r1` (`kind = 'curvature', rho = 1.0`, the interior optimum confirmed in Stage A1)
3. **Unconditional inference across training replicates**:
   - Treat the replicate-level mean differences `Delta_rep` (`r = 0..7`) as the primary unconditional units capturing training-sample, initialization, and optimizer randomness.
   - Report replicate-level mean, sample SD, 95% paired t-interval, exact two-sided sign-flip permutation p-value (`2^8 = 256` states), and a 10,000-draw two-level hierarchical bootstrap interval (resampling replicates with replacement, then trajectories within each sampled replicate).
