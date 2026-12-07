# Burgers confirmation after strength selection

The [protocol](../../docs/BURGERS_STRENGTH_CONFIRMATION_V2.md), [checkpoint and trajectory list](plan.json) and [historical ID audit](registry.json) were committed at `7f394cb` before label extraction. The audit excluded 8,829 documented or conservatively reserved IDs. A fixed random draw selected 1,000 trajectories from the remaining 1,171. These 1,000 trajectories have now been evaluated.

All four settings used three frozen fits. Mean relative field errors on the same new trajectories were:

| Strength selection | PDE | Curvature | PDE minus curvature |
|---|---:|---:|---:|
| Original, 0.3 for both | 0.298088 | 0.294096 | +0.003992 |
| Expanded, 3 and 1 | 0.289046 | 0.288390 | +0.000655 |

For the primary expanded contrast, the 95% paired trajectory-bootstrap interval was [+0.000102, +0.001219]. Relative to the curvature mean, PDE error was 0.227% higher (95% interval +0.035% to +0.425%). The interval falls inside the prespecified ±1% scale reference. Seed-paired absolute differences were −0.000354, +0.002045 and +0.000275. The apparent expanded-grid PDE advantage on the 200 development trajectories did not carry over. The curvature advantage on the new trajectories narrowed by 0.003336 under the expanded selections. All intervals condition on the existing fits; the training trajectories, warm starts and seeds were reused.

The [summary](summary.json) includes all group means, seed contrasts and the descriptive change across grids. Each [model record](runs/) gives the case IDs and paired trajectory scores. [CPU replay](audit.json) independently re-extracted the reference fields from HDF5 and reproduced all twelve CUDA score vectors to within a maximum absolute difference of 4.52e−7. A separate calculation from the stored scores replicated both percentile intervals to absolute tolerance 1e−14. Run the protocol's audit command to repeat the field and interval checks.
