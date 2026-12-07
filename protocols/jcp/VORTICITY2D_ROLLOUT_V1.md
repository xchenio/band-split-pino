# Pre-Registered Zero-Shot Long-Horizon Rollout Study: 2D Kolmogorov Vorticity Navier–Stokes (`vorticity2d_rollout_v1`)

## 1. Scientific Purpose

A central JCP criterion for neural PDE operators is **multi-step autoregressive rollout stability** well beyond the training horizon ($t \in [0, 1]$). Because Kolmogorov-forced 2D periodic vorticity Navier–Stokes
$$\partial_t \omega + \mathbf{u}\cdot\nabla\omega = \nu \Delta \omega + f(x, y), \qquad \nu = 10^{-3}, \quad f(x,y) = 0.1\big(\sin 2\pi(x+y) + \cos 2\pi(x+y)\big)$$
is strictly autonomous, any single-horizon continuous-time operator $\mathcal{G}_\theta(\omega_{\mathrm{in}}, \tau)$ ($\tau \in [0, 1]$) induces a 5-cycle stitched continuous-time rollout over $t \in [0, 5]$ ($5\times$ temporal extrapolation, 21 snapshots $\Delta t = 0.25$) via $\widehat{\omega}^{(s)} = \mathcal{G}_\theta(\widehat{\omega}^{(s-1)}, 1.0)$ for $s = 1, \dots, 5$.

This pre-registered zero-shot rollout study tests all **18 frozen checkpoints** (6 arms $\times$ 3 seeds, zero retraining or hyperparameter tuning) from `results/vorticity2d_fno_v1/` on a **disjoint 60-trajectory long-horizon confirmation cohort (`IDs 630000..630059`)** solved at $128 \times 128$ (`dt = 2e-3`, integrating-factor RK4 with Orszag $2/3$ dealiasing) and spectrally subsampled to $64 \times 64$.

## 2. Long-Horizon Solver QA (`IDs 600000..600003`)

Before scoring any model, `solver_qa_rollout.json` verifies on 4 disjoint QA trajectories (`600000..600003`) over the full $t \in [0, 5]$ interval (`21` timestamps):
1. Time-step halving accuracy at $128 \times 128$ (`dt = 2e-3` vs `dt = 1e-3`): tolerance `< 1e-4` max relative $L^2$.
2. Spatial resolution convergence (`64 x 64` vs `128 x 128` at `dt = 1e-3`): tolerance `< 2e-2` max relative $L^2$ at $t = 5.0$.

## 3. Pre-Registered Rollout Metrics & Contrasts

Evaluated across all 20 post-initial snapshots $t \in \{0.25, 0.50, \dots, 5.00\}$ and per cycle $t \in \{1, 2, 3, 4, 5\}$:
- **Primary**: Mean rollout vorticity `RelL2` over $t \in [0.25, 5.00]$ (20 snapshots) and terminal horizon $t = 5.0$ vorticity `RelL2`.
- **Multi-Scale Physical Diagnostics**:
  1. Reconstructed velocity field $\mathbf{u} = \nabla^\perp (-\Delta)^{-1}\omega$ `RelL2` over $t \in [0.25, 5.00]$ and at $t = 5.0$.
  2. Radial kinetic energy spectrum $E(k)$ $\log_{10}$-MAE across shells $k \in [1, 24]$ and unresolved shells $k \in [9, 24]$ at $t = 5.0$ and over $t \in [0.25, 5.00]$.
  3. Enstrophy $Z(t) = \frac{1}{2}\int \omega^2\,dx\,dy$ trajectory MAE over $[0, 5]$.
  4. **Autoregressive Stitch Jump Discontinuity**: mean relative jump $\|\mathcal{G}_\theta(\widehat{\omega}^{(s)}, 0) - \widehat{\omega}^{(s)}\|_2 / \|\widehat{\omega}^{(s)}\|_2$ across cycle handoffs $s \in \{0, 1, 2, 3, 4\}$.
