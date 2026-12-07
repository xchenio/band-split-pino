# Orthogonal Spectral Band-Splitting and Conservation-Preserving Hard Initial Conditions for Physics-Informed Neural Operators

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24935700.svg)](https://doi.org/10.5281/zenodo.24935700)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Official open-source implementation, pre-registered experimental protocols, pseudospectral reference solvers, unit test suite, and lightweight CPU replay archive for:

> **Orthogonal spectral band-splitting and conservation-preserving hard initial conditions for physics-informed neural operators**  
> *Xiaochen Yan and Shuxuan Li*

---

## Method Overview

1. **Orthogonal Spectral Band-Splitting** ($`\mathcal{P}_{\le M}\mathcal{R}(u) \perp \Delta\mathcal{P}_{\gt M}u`$)

   Decomposes the Fourier spectrum at the resolved cutoff $`M`$: enforces dealiased governing PDE dynamics $`\mathcal{P}_{\le M}\mathcal{R}(u)`$ (3/2-rule quadratic Burgers / 2D vorticity advection; $`2\times`$-grid cubic Allen–Cahn reaction) exclusively on low wavenumbers $`|k|_\infty \le M`$, while applying fourth-order coercive biharmonic tail damping $`\|\Delta\mathcal{P}_{\gt M}u\|_2^2`$ exclusively on unresolved modes $`|k|_\infty \gt M`$, balanced via a clamped 25-step exponential moving average (EMA-25) of parameter-gradient norms. By Parseval's identity, the two operators act on mutually orthogonal subspaces: zero smoothing bias enters the resolved physical manifold, while nonlinear high-to-low wavenumber backscatter is suppressed during multi-step rollouts.

2. **Conservation-Preserving Convex-Relaxation Hard-IC**

   Standard additive Hard-IC parameterizations $`u_0(x) + g(t)N_\theta`$ carry a stationary-fluctuation transport tax whenever advective shock translation decorrelates $`u(t)`$ from $`u_0`$, compounded by horizon-gate gradient starvation at early times. Our partition-of-unity Convex-Relaxation Hard-IC ansatz:

   ```math
   \widehat{u}_\theta(t, x) = u_0(x) - \bigl(1 - e^{-t/\tau_{\mathrm{ic}}}\bigr)\bigl(u_0(x) - \bar{u}_0\bigr) + \bigl(1 - e^{-t/\tau_{\mathrm{ic}}}\bigr) s N_\theta(t, x, u_0), \qquad \tau_{\mathrm{ic}} = \tfrac{1}{2} t_1
   ```

   guarantees bit-exact IEEE-754 initial-condition identity at $`t = 0`$ (`0` ULPs via `-torch.expm1(-t / tau)`), preserves spatial mean mass $`\bar{u}_0`$ as $`t`$ grows, and eliminates both phase-decorrelation norm inflation and early-time gradient starvation.

---

## Quick Start: 3-Second CPU Reproducibility Replay

With Python 3.10+ and NumPy installed, replay all seven pre-registered computational studies, cryptographic `plan.json` / source SHA-256 digests, non-overlapping trajectory holdout registries, paired bootstrap 95% confidence intervals, and solver QA receipts directly on CPU:

```bash
python reproduce_jcp.py
python reproduce.py
python results/burgers_strength_development_s1/replay_strengths.py
```

To run the neural operator, spectral orthogonality, 0-ULP Hard-IC, non-spectral periodic U-Net, and 2D Navier–Stokes rollout unit tests (requires PyTorch and SciPy):

```bash
python -m unittest discover -s tests -v
```

---

## Summary of the 7 Pre-Registered Studies

| # | Study & PDE Regime | Backbone | Key Quantitative Finding |
| :---: | :--- | :--- | :--- |
| **1** | **[Strength Calibration](results/burgers_strength_apex_v1/)**<br>1D Burgers, dense 5-time | 1D Time-FNO<br>(34,209 params) | Strict interior PDE optimum at $`\rho = 3`$ (`0.2624`);<br>`+0.23%` parity on [1,000](results/burgers_strength_confirmation_v2/) & [171](results/band_split_pino_1d_v1/) blind holdouts. |
| **2** | **[Multi-Split Parity](results/burgers_multiseed_unconditional_v1/)**<br>1D Burgers, 8 fresh splits | 1D Time-FNO<br>(32 fresh fits) | `8/8` wins over data-only ($`p = 0.0078`$); unconditional<br>PDE vs. curvature diff `-0.0007` ($`p = 0.484`$). |
| **3** | **[Convex-Relax Hard-IC](results/burgers_filtered_hard_ic_v1/)**<br>1D Burgers, 101-step shock | Convex-Relax FNO<br>(34,209 params) | Cuts Hard-IC error by **41.82%** (`0.4320` → `0.2513`);<br>beats Soft-IC PDE (**-4.23%**) with `0`-ULP $`t = 0`$ error. |
| **4** | **[Sparse 1D Band-Split](results/band_split_pino_1d_v1/)**<br>1D Allen–Cahn, endpoints | Periodic 1D FNO<br>(34,209 params) | Interior `RelL2 = 0.1070` (**-14.19%** vs. smoothing);<br>**-41.64%** [free-energy MAE](results/allen_energy_diagnostic_v1/), `10.4×` tail suppression. |
| **5** | **[Non-Spectral U-Net](results/cross_backbone_band_split_v1/)**<br>1D Allen–Cahn, endpoints | Spatial 1D U-Net<br>(34,225, 0 FFT) | Cuts pure-CNN error by **74.55%** (`0.4127` → `0.1050`);<br>`312 → 0` energy violations; `0.0945` on shared `320k`. |
| **6** | **[2D Vorticity NS](results/vorticity2d_fno_v1/)**<br>2D Kolmogorov, $`t \in [0, 1]`$ | 2D Time-FNO<br>($`64^2`$, $`M = 8`$) | Soft Band-Split `0.2455` (**-12.02%**, best $`E(k)`$ `1.41`);<br>Band-Split Dynamic 2D `0.2321` (**-16.82%**, vel `0.0944`). |
| **7** | **[2D 5× Long Rollout](results/vorticity2d_rollout_v1/)**<br>2D Kolmogorov, $`t \in [0, 5]`$ | Frozen 2D FNO<br>(zero retraining) | Low-PDE drifts past smoothing at $`t = 5`$; Band-Split 2D<br>cuts enstrophy MAE **65.7%**, $`\omega`$ **-11.38%**, $`\mathbf{u}`$ **-20.9%**. |

<details>
<summary><strong>Expand archive directory index &amp; non-overlapping holdout cohorts in <code>results/</code></strong></summary>

<br>

| Archive Directory | Evaluation Cohort & Non-Overlapping Trajectory IDs |
| :--- | :--- |
| `results/burgers_strength_apex_v1/` | 7-point logarithmic calibration grid $`\rho \in \{0.03, 0.1, 0.3, 1, 3, 10, 30\}`$ on 200 registered validation cases |
| `results/fno_regularization_confirmation_v1/` | Initial 500-trajectory blind PDEBench Burgers holdout ($`\rho = 0.3`$ grid, 5 Bonferroni contrasts) |
| `results/burgers_strength_confirmation_v2/` | Expanded 1,000-trajectory blind PDEBench Burgers holdout (12,000 per-case scores, $`\rho_{\mathrm{PDE}}=3`$ vs. $`\rho_{\mathrm{curv}}=1`$) |
| `results/burgers_multiseed_unconditional_v1/` | 8 independent `100 train / 200 val` splits × fresh initializations (24 continuation runs) |
| `results/burgers_filtered_hard_ic_v1/` | `2×2` Hard-IC factorial ablation across 200 validation cases × 101 dense steps $`t \in [0.00, 1.00]`$ |
| `results/band_split_pino_1d_v1/` | 200 fresh Allen–Cahn cases (`320000..320199`) + final 171 untouched blind Burgers cases |
| `results/allen_energy_diagnostic_v1/` | 24,000 per-trajectory Ginzburg–Landau free-energy rows across 200 fresh Allen–Cahn cases (`320k`) |
| `results/cross_backbone_band_split_v1/` | 200 fresh Allen–Cahn cases (`420000..420199`) + cross-backbone comparison on `320000..320199` |
| `results/vorticity2d_fno_v1/` | 100 fresh 2D Navier–Stokes cases (`530000..530099`, $`128^2 \to 64^2`$; solver QA `500000..500007`) |
| `results/vorticity2d_rollout_v1/` | 60 fresh 2D `5×` rollout cases (`630000..630059`, 21 snapshots $`t \in [0, 5]`$; solver QA `600000..600003`) |

</details>

---

## Repository Structure

- `src/band_split_fno.py` — 1D orthogonal spectral band-splitting (`|k| <= M` dealiased PDE + `|k| > M` biharmonic tail curvature) and clamped EMA-25 dynamic gradient balancer.
- `src/filtered_hard_ic_fno.py` — Conservation-preserving Convex-Relaxation Hard-IC (`GeneralizedHardICFNO1d`) with `0`-ULP $t=0$ floating-point identity and JVP temporal differentiation.
- `src/time_unet1d.py` — Non-spectral `PeriodicTimeUNet1d` (`34,225` real parameters) with circular boundary padding and periodic dyadic multigrid restriction/prolongation.
- `src/vorticity2d_fno.py` — 2D Kolmogorov vorticity Navier–Stokes integrating-factor RK4 pseudospectral solver, Biot–Savart velocity reconstruction, radial kinetic energy spectrum, and `TimeFNO2d` Band-Split operators.
- `scripts/` — Pre-registered experiment runners, deterministic data loaders, and scoring pipelines (`run_band_split_1d.py`, `run_burgers_filtered_hard_ic.py`, `run_cross_backbone_band_split.py`, `run_vorticity2d_experiment.py`, `run_vorticity2d_rollout.py`, etc.).
- `protocols/jcp/` — Pre-registered experimental specifications and formal proofs of Propositions 1–3 (`ANALYTICAL_PROPOSITIONS_JCP.md`).
- `results/` — Hash-sealed `plan.json` files, solver QA receipts, and per-trajectory/per-seed JSON & CSV evaluation records.
- `tests/` — Unit tests verifying Parseval orthogonality, `0`-ULP Hard-IC exactness, circular U-Net shift equivariance, 2D Taylor–Green exact decay, divergence-free Biot–Savart fields, and semigroup rollout continuity.

---

## Upstream Data Provenance

- **1D Burgers (`1D_Burgers_Sols_Nu0.001.hdf5`)**: Publicly hosted on DaRUS ([PDEBench Datasets v8.0, DOI `10.18419/darus-2986`](https://doi.org/10.18419/darus-2986)), SHA-256 `afeeed1c40ce01d2ba5e1702f4f66b6bf95c65943eb0e4847691e9a10d1cb50d`.
- **1D Allen–Cahn (`200k` dev & `320k` confirmation)**: Included directly in `data/allen_cahn_development.npz` and `results/allen_cahn_fresh_confirmation_v2/confirmation_data.npz` (`50a7375941f2577f10abff9bd70996fd576ebbbcca0c9cb33fd29d5ec15abfed`); `420k` cohort generated deterministically via `scripts/run_cross_backbone_band_split.py`.
- **2D Kolmogorov Vorticity Navier–Stokes (`500k..530k` & `600k..630k`)**: Generated deterministically from seeded initial-condition IDs via `src/vorticity2d_fno.py` (`128×128` dealiased integrating-factor RK4 downsampled spectrally to `64×64`).

## Citation

```bibtex
@software{yan2026bandsplit,
  author    = {Yan, Xiaochen and Li, Shuxuan},
  title     = {Orthogonal Spectral Band-Splitting and Conservation-Preserving Hard Initial Conditions for Physics-Informed Neural Operators},
  year      = {2026},
  publisher = {Zenodo},
  version   = {v1.0.0},
  doi       = {10.5281/zenodo.24935700},
  url       = {https://doi.org/10.5281/zenodo.24935700}
}
```

## License

Released under the [MIT License](LICENSE).
