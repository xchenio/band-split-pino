# Orthogonal Spectral Band-Splitting and Conservation-Preserving Hard Initial Conditions for Physics-Informed Neural Operators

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

## Summary of the 7 Pre-Registered Studies Archived in `results/`

| Study | PDE & Supervision | Backbone (`~34.2k` params) | Cohort & Registry | Headline Outcome |
| :--- | :--- | :--- | :--- | :--- |
| **1. Calibration & Parity** (`burgers_strength_apex_v1`, `burgers_strength_confirmation_v2`, `burgers_multiseed_unconditional_v1`) | 1D viscous Burgers ($\nu=10^{-3}/\pi$), dense 5-time labels | `TimeFNO1d` (`34,209`) | 7-pt grid `{0.03..30}`, `500` + `1,000` + `171` blind holdouts, `8` fresh `100/200` splits | Strict interior PDE apex at $\rho=3$ (`0.262428`); `< 0.3%` unconditional parity with calibrated curvature (`-0.000735`, 95% CI `[-0.002668, +0.000990]`, $p=0.484$). |
| **2. Convex-Relaxation Hard-IC** (`burgers_filtered_hard_ic_v1`) | 1D viscous Burgers, `2×2` Hard-IC factorial + 101-step shock evaluation | `GeneralizedHardICFNO1d` (`34,209`) | `100` train / `200` val $\times$ 101 dense steps $t \in [0, 1]$ | Cuts Hard-IC error by **41.82%** (`0.432020 -> 0.251328`), beats best Soft-IC PDE (`0.262428`, `-4.23%`) with `0.000000` (`0` ULP) $t=0$ error. |
| **3. Sparse Reaction–Diffusion** (`band_split_pino_1d_v1`, `allen_energy_diagnostic_v1`) | 1D periodic Allen–Cahn, sparse endpoints $t \in \{0, 0.5\}$ | `PositionTimeFNO1d` (`34,209`) | `200` fresh blind cases (`320000..320199`) | Interior `RelL2 = 0.107032` (`-14.19%` vs full smoothing), `-41.64%` Ginzburg–Landau free-energy MAE (`0.043098`), `0 / 2,400` thermodynamic rises, `10.4x` high-mode curvature suppression. |
| **4. Cross-Backbone Spatial U-Net** (`cross_backbone_band_split_v1`) | 1D periodic Allen–Cahn, sparse endpoints $t \in \{0, 0.5\}$ | `PeriodicTimeUNet1d` (`34,225`, zero FFT layers) | `200` fresh blind cases (`420000..420199`) + shared `320k` | Cuts pure-CNN interior error by **74.55%** (`0.412676 -> 0.105043`), eliminates all `312` free-energy rises (`0 / 2,400`), reaches `0.094500` on `320k` (surpassing FNO). |
| **5. 2D Single-Horizon Vorticity NS** (`vorticity2d_fno_v1`) | 2D Kolmogorov Navier–Stokes ($\nu=10^{-3}$), endpoints $t \in \{0, 1\}$ | `TimeFNO2d` (`12×12` modes, width `20`) | `100` fresh blind cases (`530000..530099`, $128^2 \to 64^2$) | Soft Band-Split `0.245461` (`-12.02%` vs smoothing, best $E(k)$ `1.4111`); Band-Split Dynamic 2D `0.232077` (`-16.82%`, velocity `0.094399`). |
| **6. 2D Zero-Shot `5×` Long Rollout** (`vorticity2d_rollout_v1`) | 2D Kolmogorov Navier–Stokes, 5 autoregressive cycles $t \in [0, 5]$ (21 steps) | Frozen `TimeFNO2d` checkpoints (zero retraining) | `60` fresh blind cases (`630000..630059`, $128^2 \to 64^2$) | Unregularized low-PDE drifts past smoothing (`0.4836 > 0.4776` at $t=5$); Band-Split Dynamic 2D enforces `0.000000` stitch jump, `-65.7%` enstrophy MAE, `-11.38%` $t=5$ vorticity (`0.423255`), and `-20.9%` velocity (`0.315304`). |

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

## License

Released under the [MIT License](LICENSE).
