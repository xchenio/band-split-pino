# Pre-Registered Mechanistic Study: Conservation-Preserving Convex Relaxation Hard-IC on 1D Viscous Burgers (`burgers_filtered_hard_ic_v1`)

## 1. Scientific Question & Diagnostic Discovery

In Stage C (`band_split_pino_1d_v1`), naive horizon-scale additive Hard-IC
$$\widehat{u}_{\mathrm{naive}}(t, x) = u_0(x) + \tanh(t / T)\,s\,N_\theta(\tilde{u}_0, t, x), \qquad T = 1.0,$$
improved periodic Allen–Cahn (`0.107032` vs `0.114506`) and 2D Kolmogorov vorticity Navier–Stokes (`0.232077` vs `0.245461`), yet degraded 1D viscous Burgers from `~0.293` to `~0.453` on the 171-case blind holdout (and from `~0.262` to `~0.427` on the 200-case development split).

Spectral diagnosis on the registered 200-case development validation split reveals that initial unresolved energy $\|\mathcal{P}_{>16} u_0\|_2$ accounts for less than `0.008` `RelL2`; instead, the degradation is driven by **two coupled advective-transport mechanisms**:
1. **Early-Transient Gate Starvation**: Shocks steepen rapidly by $t_1 = 0.1$ ($\|u(0.1) - u_0\|_2 / \|u(0.1)\|_2 = 0.5987$), whereas $\tanh(0.1 / 1.0) \approx 0.0997$ inflates required network outputs $6\times$ while suppressing backpropagation gradients by $\tanh^2(0.1) \approx 0.0099$ ($100\times$).
2. **Phase-Decorrelation Stationary-IC Subtraction Tax**: By $t \in \{0.25, 0.5, 1.0\}$, nonlinear wave advection shifts the field across the domain so $\|u(t) - u_0\|_2 / \|u(t)\|_2$ reaches `[0.9118, 1.1695, 1.4649]` ($> \sqrt{2}$ at $t = 1$, i.e., negative spatial correlation with $u_0 - \bar{u}_0$). Permanently pinning $+1 \cdot (u_0(x) - \bar{u}_0)$ forces $N_\theta$ to spend capacity subtracting an anti-correlated initial profile at all future horizons.

## 2. Conservation-Preserving Convex Relaxation Hard-IC Ansatz

We formulate a unified operator family preserving conserved zero-mode mass $\bar{u}_0 = \frac{1}{L}\int_0^L u_0(x)\,dx$:
$$\widehat{u}_\theta(t, x) = u_0(x) - \big(1 - \alpha(t)\big)\big(u_0(x) - \bar{u}_0\big) + \beta(t)\,s\,N_\theta(\tilde{u}_0, t, x).$$
Setting $\alpha(t) = e^{-t / \tau_{\mathrm{ic}}}$ and $\beta(t) = 1 - e^{-t / \tau_{\mathrm{ic}}}$ with $\tau_{\mathrm{ic}} = \Delta t_1 / 2 = 0.05$ yields **Convex Relaxation Hard-IC**:
- **Bit-exact Initial Condition**: $1 - \alpha(0) = \beta(0) = 0 \implies \widehat{u}_\theta(0, x) \equiv u_0(x)$ (`0` ULPs in IEEE-754).
- **Partition of Unity (Steady-State Consistency)**: $\alpha(t) + \beta(t) \equiv 1$ for all $t \ge 0$ (zero overshoot).
- **Full Late-Time Release**: $\alpha(t) \to 0, \beta(t) \to 1$ for $t \ge 0.25$, eliminating 99.3%+ of the phase-decorrelated stationary-IC subtraction tax while retaining exact spatial mean conservation $\bar{u}_0$.

## 3. Scope Boundary & Factorial Design

Because all 10,000 PDEBench 1D Burgers trajectories have been accounted for in the holdout registry (`8,829 + 1,000 + 171`), this experiment is explicitly pre-registered as a **mechanistic factorial ablation on the fixed 100-train / 200-validation development split** (`external_data/physics_token_v1/development.pt`), augmented with dense 201-timestamp continuous-time evaluation (`dt = 0.005`, including the 19 unseen early-shock timestamps $t \in [0.005, 0.095]$) on the exact same 200 registered `val_ids`.

All new arms share bit-identical `TimeFNO1d(width=16, modes=16, layers=4)` initializations (`seed + 2000`), minibatch streams (`seed + 3000`), and collocation streams (`seed + 4000`) with historical `fno_regularization_v1` across 3 seeds (`0, 1, 2`, `1,500` warm + `750` continuation steps):
1. `naive_hard_ic_band_split`: $\alpha(t)=1, \beta(t)=\tanh(t/1.0)$, Band-Split (`pde_low=3.0, curv_tail=0.3`, EMA-25).
2. `fast_gate_hard_ic_band_split`: $\alpha(t)=1, \beta(t)=1-e^{-t/0.05}$, Band-Split (`pde_low=3.0, curv_tail=0.3`, EMA-25) — isolates gate conditioning alone.
3. `relax_hard_ic_data_only`: $\alpha(t)=e^{-t/0.05}, \beta(t)=1-e^{-t/0.05}$, Data-only continuation — isolates Band-Split regularization inside Convex Relaxation Hard-IC.
4. `relax_hard_ic_band_split`: $\alpha(t)=e^{-t/0.05}, \beta(t)=1-e^{-t/0.05}$, Band-Split (`pde_low=3.0, curv_tail=0.3`, EMA-25) — full proposed method.
5. `soft_band_split`: $\alpha(t)=0, \beta(t)=1$, Band-Split (`pde_low=3.0, curv_tail=0.3`, EMA-25) — direct Soft-IC Band-Split comparator alongside archived `soft_data_only`, `soft_curvature_r1`, and `soft_physics_r3`.
