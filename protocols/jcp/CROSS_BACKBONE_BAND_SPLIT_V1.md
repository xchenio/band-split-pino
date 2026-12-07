# Pre-Registered Cross-Architecture Study: Band-Split Dynamic PINO on a Non-Spectral Periodic 1D U-Net (`cross_backbone_band_split_v1`)

## 1. Scientific Hypothesis

A natural question for *Journal of Computational Physics* reviewers is whether the **Spectral Bias–Variance / Aliasing Trade-off** and the superiority of **Orthogonal Band-Split Dynamic PINO** (`pde_low + curv_tail`) depend specifically on FNO's truncated Fourier layers (`modes = 16`), or whether they constitute a **backbone-universal PDE regularization principle** that holds equally for purely spatial-domain multi-scale convolutional operators.

To test universality without architectural confounding, we evaluate a parameter-matched (**34,225 real parameters** vs FNO's **34,209 real parameters**, a `0.047%` difference) non-spectral continuous-time periodic 1D U-Net (`PeriodicTimeUNet1d`, zero FFT layers in the network, circular 3-tap convolutions across `256 -> 128 -> 64` dyadic scales) on endpoint-supervised 1D periodic Allen–Cahn ($t \in \{0, 0.5\}$ observed; interior $t \in \{0.05, 0.125, 0.25\}$ unobserved).

## 2. Fresh Disjoint Confirmation Cohort (`IDs 420000..420199`)

All models are trained solely on the historical 100-train / 100-val development split (`results/allen_interval_replication_v1/plan.json`, sparse condition) across 3 seeds (`0, 1, 2`, `1,500` warm + `750` continuation steps) and evaluated once on:
1. **Primary Disjoint Confirmation Set**: 200 brand-new synthetic Allen–Cahn trajectories (`IDs 420000..420199`, disjoint from all historical pools `200000..320199`) solved via the verified Strang-splitting Fourier solver (`dt = 5e-4`).
2. **Cross-Backbone Reference Set**: The archived 200-trajectory cohort (`IDs 320000..320199`) for direct table-level comparison against `PositionTimeFNO1d` from `band_split_pino_1d_v1`.

## 3. Pre-Registered Arms & Contrasts

1. `unet_soft_data_only`: Soft-IC ($\bar{u}_0 + s N_\theta$), data-only continuation.
2. `unet_soft_curv_full`: Soft-IC, full-spectrum curvature penalty ($\rho = 1.0$, EMA-25).
3. `unet_soft_pde_low`: Soft-IC, dealiased low-band ($0..16$) Allen–Cahn PDE residual ($\rho = 1.0$, EMA-25).
4. `unet_soft_band_split`: Soft-IC, low-band PDE ($\rho = 1.0$) + orthogonal high-mode ($17..128$) tail curvature ($\rho = 0.3$, EMA-25).
5. `unet_band_split_dynamic`: Hard-IC ($u_0 + \tanh(t/0.5)\,s N_\theta$) + Band-Split (`pde_low = 1.0, curv_tail = 0.3`, EMA-25).
