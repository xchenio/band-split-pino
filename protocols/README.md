# Experimental protocols and data

The JSON files in `results/<study>/` contain the recorded design, selections and scores. Trajectory IDs identify simulation realizations. A training seed identifies a model fit. Comparisons between losses pair the same trajectory and the same training seed.

## Burgers data

Retrieve the one-dimensional file `1D_Burgers_Sols_Nu0.001.hdf5` from [PDEBench Datasets on DaRUS](https://doi.org/10.18419/darus-2986). The recorded field has shape `(10000, 201, 1024)`. Its file SHA-256 is `afeeed1c40ce01d2ba5e1702f4f66b6bf95c65943eb0e4847691e9a10d1cb50d`. The primary model consumes every fourth spatial sample. The physical diffusion coefficient for this file is 0.001 divided by pi.

| Experiment | Records and interpretation |
| --- | --- |
| Continuous-time model, development | [Initial training](../results/time_fno_baseline_v1/plan.json) fixes 100 training IDs, 200 development IDs and the observed times. [Regularization grid](../results/fno_regularization_v1/plan.json) specifies three seeds, matched spectral modes and candidate strengths. Each of the 30 final run records gives its gradient calibration, field metrics, histories and pairing hashes. |
| Locked comparison | [Confirmation plan](../results/fno_regularization_confirmation_v1/plan.json) orders the 500 held-out IDs. In each [run](../results/fno_regularization_confirmation_v1/runs), `per_sample[i]` belongs to `confirmation_ids[i]`. Average the three seeds for each trajectory before paired trajectory resampling. The five registered contrasts compare three penalties to data-only training and compare the residual to each spatial control. |
| Label sparsity and noise | [Stress protocol](../results/physics_stress_v1/plan.json) records observed, held-out and scored time columns and the fixed noise generation rule. Its 48 run records cover Burgers and the preliminary Allen–Cahn control. Scores are descriptive. |
| Sampling rate and training count | [Two-output study](../results/physics_vs_smoothness_v1/) contains the search grid and 150 per-run records. The four [cache protocols](burgers_two_output/) give split IDs, sampled indices, stride and normalization at each future time. Within each stride, models predict indices 100 and 150 from index 0. The field metric averages errors at the two outputs in physical units. Training evaluates its nonlinear residual in standardized output coordinates. Runs using 20, 50 or 100 optimizer examples retain normalization statistics from the original 1,000-trajectory training pool. |

For a partial copy of the results, pass its root to `python reproduce.py --results PATH`. Include `time_fno_baseline_v1/plan.json` alongside the three study directories to check the Burgers training, development and holdout IDs for overlap. The script reports when this plan is absent and still replays the archived contrasts.

## Allen–Cahn data

Both NPZs contain only numeric NumPy arrays and load with `numpy.load(path, allow_pickle=False)`. Each has keys `ids` (trajectory IDs), `x` (initial fields with shape `[case, space]`), `y` (reference fields with shape `[case, time, space]`), `times` and `grid`. The stored periodic grid has coordinates 2j/256 for j = 0 through 255. There are five stored times, 0, 0.05, 0.125, 0.25 and 0.5. The spatial grid is `grid`; `x` stores one initial field per trajectory.

| Experiment | Records and interpretation |
| --- | --- |
| Development trajectories | [Portable numerical data](../data/allen_cahn_development.npz) contains IDs 200000–200299 in order. [Conversion record](allen_cahn_development_data.json) identifies the six hash-verified original data chunks. The archived `ids`, `x` and `y` arrays preserve their values and precision. Each experiment's plan identifies which rows were used for fitting or assessment. Historical splits overlap across experiments. |
| Interval penalty and time-pointwise control | [Pointwise comparison](../results/allen_pointwise_control_v1/) gives the split and 24 run records. [Earlier interval protocol](../results/allen_interval_pilot_v1/) and [repartition and warm-start protocol](../results/allen_interval_replication_v1/) describe the origins of the interval arm and its six warm fits. |
| Evaluation on new trajectories | [Original confirmation NPZ](../results/allen_cahn_fresh_confirmation_v2/confirmation_data.npz) contains IDs 320000–320199 and has SHA-256 `50a7375941f2577f10abff9bd70996fd576ebbbcca0c9cb33fd29d5ec15abfed`. The [plan](../results/allen_cahn_fresh_confirmation_v2/plan.json) defines two paired comparisons. The [24 run records](../results/allen_cahn_fresh_confirmation_v2/runs/) include trajectory IDs, per-case field scores and structural diagnostics. The new cases evaluated frozen models from the earlier study. Intervals condition on the three fitted seeds. These evaluation cases have already been used. |
| Coupling study | [Development protocol and records](../results/allen_coupling_dev_v1/) describe the 100/100 tuning and assessment partition within historical development data. Each condition provides the selected strengths and per-seed field scores on the same three interior times. The 66 continuation records preserve the training and calibration results. The study stopped under the rule recorded in the plan and summary. |

## Historical file identifiers

[Portable source paths](portable_source_paths.json) lists the five JSON records where the original machine's absolute HDF5 path was replaced by a repository-relative path. It includes both versions' file hashes. Digests recorded inside the original plans and run receipts identify the inputs of the historical runs. Some refer to intermediate files, checkpoint files or historical source versions that are outside this archive. The released scores permit replay of the comparisons without model weights. Re-evaluating the identical trained networks additionally requires the original weights.
