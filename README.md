# PDE residuals and smoothness in Fourier neural operators

Reproducibility materials for experiments on one-dimensional viscous Burgers and periodic Allen–Cahn dynamics. The comparisons hold the operator architecture fixed and vary the training penalty. This archive contains executable code, protocols, split records, numerical results, and synthetic reference data.

The original experiments are archived at [commit 26f39cc](https://github.com/xchenio/pde-physics-vs-smoothness-repro/tree/26f39cccbe531c0418255b2e21e4b6dc4654bd24). The Burgers holdout results below use the development grid of three penalty strengths (0.03, 0.1 and 0.3).

## Recompute the reported comparisons

From the archive root, with Python and NumPy installed:

```sh
python reproduce.py
```

The [replay script](reproduce.py) checks that the 100 Burgers training, 200 development and 500 holdout trajectories are disjoint, recomputes the paired contrasts and verifies the synthetic evaluation data. It runs on CPU using the archived records. The uncertainty intervals in the two confirmation experiments resample trajectories conditional on the fitted training seeds.

| Comparison | Evidence in this archive | What to look for |
|---|---|---|
| Burgers, locked holdout | [Paired errors](results/fno_regularization_confirmation_v1/runs) on 500 trajectories, three model seeds, [five prespecified contrasts](results/fno_regularization_confirmation_v1/plan.json) | Mean relative field errors are 0.290253 (data only), 0.286260 (PDE), 0.286076 (gradient), and 0.282820 (curvature). |
| Burgers, sparse/noisy labels and sample-count/resolution | Archived secondary comparisons on reused splits | In the two-output study, the residual operates on standardized predictions. The small-sample fits share normalization from the original 1,000-trajectory pool. |
| Allen–Cahn, interval versus pointwise residual | [Development records](results/allen_pointwise_control_v1/summary.json) and [evaluation of 24 frozen fits](results/allen_cahn_fresh_confirmation_v2/summary.json) on 200 newly generated trajectories | On the 200 trajectories, interval minus pointwise mean field error is about +4.52e-7 with dense labels and -8.15e-6 with endpoint labels. These trajectories have already been evaluated. |
| Allen–Cahn, residual cross term | [Strength selection and held-back assessment](results/allen_coupling_dev_v1/summary.json) within the historical development pool | With endpoint labels, mean interior errors are 0.125062 (selected curvature), 0.062358 (complete residual), and 0.057811 (separate squared terms). The latter incurs higher endpoint errors. The prespecified rule stopped the experiment at development. |

See the [experiment and data index](protocols/README.md) for the split records, calibration rules and paths to each study.

## Replay the Burgers strength extension

[Supplementary Data S1](results/burgers_strength_development_s1/) contains 9,600 field-error scores from 48 fits on the same 200 development trajectories. The extension added two strengths (1 and 3) for all three penalties. Run the following command from the archive root with Python 3.9 or later. It uses only the standard library.

```sh
python results/burgers_strength_development_s1/replay_strengths.py
```

At each family's best strength, the PDE residual gave higher mean relative field error than curvature smoothing on the original grid (difference +0.002327) and slightly lower error on the expanded grid (−0.000273). The residual selected the largest tested strength, 3. Both rankings use the development trajectories that selected those strengths. The 18 added fits received no new holdout evaluation.

## Data

The original Burgers input is [PDEBench Datasets on DaRUS](https://doi.org/10.18419/darus-2986). For training use `1D_Burgers_Sols_Nu0.001.hdf5` with SHA-256 `afeeed1c40ce01d2ba5e1702f4f66b6bf95c65943eb0e4847691e9a10d1cb50d`. It contains 10,000 trajectories, 201 stored times and 1,024 spatial points. The PDE residual in the primary study uses diffusion coefficient 0.001/pi.

The synthetic [Allen–Cahn evaluation data](results/allen_cahn_fresh_confirmation_v2/confirmation_data.npz) are included directly. The file has SHA-256 `50a7375941f2577f10abff9bd70996fd576ebbbcca0c9cb33fd29d5ec15abfed`. Its periodic spatial grid has 256 nodes at x_j = 2j/256 on [0, 2). Its 200 initial conditions have IDs 320000–320199. They evaluated already fitted models from the same initial-condition distribution. Exact re-inference with those historical weights requires the original checkpoints, which are not distributed.

## Train a new model

Training uses Python, PyTorch, NumPy, SciPy and h5py. The release checks used Python 3.11, NumPy 2.4 and PyTorch 2.14. Choose a PyTorch build compatible with your hardware. The 300 synthetic development trajectories are in [data/allen_cahn_development.npz](data/allen_cahn_development.npz), with array layout and hashes in [the data protocol](protocols/allen_cahn_development_data.json).

For a short CPU test of the Allen–Cahn training path:

```sh
python -m scripts.train allen --condition sparse --arm pointwise_nodes --seed 0 --device cpu --warm-steps 2 --steps 2
```

For a full-budget fit, use the default 1,500 warm-start and 750 continuation updates. These examples run one seed and one selected loss per command. Supply the Burgers file you obtained from DaRUS as the argument to `--source`.

```sh
python -m scripts.train allen --condition sparse --arm pointwise_nodes --seed 0
python -m scripts.train burgers --arm curvature --strength 0.3 --seed 0 --source /path/to/1D_Burgers_Sols_Nu0.001.hdf5
python -m scripts.train allen-coupling --condition sparse --arm coupled --strength 10 --seed 0 --group assessment
```

Outputs default to `retraining/`, separate from the archived numbers in `results/`. To resume an interrupted run, repeat its command with the same output directory. The training engines save model weights, optimizer state and random-number state every 50 updates and at the end of the continuation. Use `python -m scripts.train --help` for other arms and conditions. Development scores from a newly trained model and the archived confirmation scores answer different questions.

A newly trained primary Burgers or Allen interval/pointwise checkpoint can also be scored on the corresponding historical evaluation set:

```sh
python -m scripts.evaluate path/to/checkpoints/final.pt --output generated/confirmation_scores.json
```

For Burgers, also pass `--source /path/to/1D_Burgers_Sols_Nu0.001.hdf5`. Use a new output filename for each evaluation. The protocol index explains which comparisons use independent trajectories and which reuse development splits.

## Regenerate plots

With NumPy and Matplotlib installed, run any of the following commands from the root. They write to `generated/`.

```sh
python plots/plot_summary.py
python plots/plot_paired_burgers_differences.py
python plots/plot_field_contrasts.py
```

The first plot uses the tabulated field means in `plots/plot_data.csv`. The second also exports a CSV of the 500 paired Burgers differences. The third shows per-seed and aggregate differences in the exploratory Allen–Cahn study.
