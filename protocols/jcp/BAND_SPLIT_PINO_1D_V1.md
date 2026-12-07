# Stage C: Band-Split Dynamic PINO on 1D Allen–Cahn and Burgers (`band_split_pino_1d_v1`)

## Methodological motivation from Stages A and original diagnostics

Our controlled baselines exposed three structural trade-offs in standard continuous-time FNO physics training:
1. **Initial-condition degradation**: Adding strong PDE or derivative penalties consistently worsened error at `t = 0` due to gradient competition between future-time residuals and initial-state fitting.
2. **Low-band dynamics vs. high-band derivative trade-off**: Projecting the PDE residual onto FNO-resolved modes (`0..16`) improved unobserved interior fields and free-energy tracking under sparse endpoint labels, but left pointwise-GELU harmonic leakage in unresolved modes (`17..128`) undamped, yielding worse spatial derivative errors than full-spectrum curvature smoothing. Conversely, full-spectrum curvature damped true low-mode physical curvature.
3. **Static calibration drift**: One-shot warm-start gradient calibration allows the effective penalty-to-data gradient ratio to drift during continuation.

## Proposed zero-parameter-overhead method (`band_split_dynamic`)

1. **Exact Hard-IC evolution ansatz**:
   `u_hat(t, x) = u0(x) + tanh(t / tau) * scale * N_theta(u0_norm, t, x)` with `tau = T`.
   Guarantees zero error at `t = 0`, starts warm training from the exact identity initial field (`N_theta = 0` at initialization), and preserves learnable nonzero initial velocity `u_t(0, x) = (scale / tau) * N_theta(u0_norm, 0, x)`.
2. **Orthogonal Fourier band-split regularization**:
   - Low resolved band (`k in 0..16`): Dealiased PDE residual energy (`2x` Burgers, `4x` Allen–Cahn).
   - High unresolved tail (`k in 17..128`): Subgrid spatial curvature damping energy `||(I - P_16) u_xx||_2^2`.
   By Parseval orthogonality, tail curvature suppresses high-frequency GELU aliasing artifacts without over-smoothing low-mode physical fronts.
3. **Periodic EMA gradient-ratio tracking**:
   Separate warm-start unit calibration for low-band PDE (`rho_pde`) and tail curvature (`rho_tail = 0.3`), refreshed every 25 updates via clamped EMA (`decay = 0.8`, clamp `[0.25x, 4.0x]` of initial unit weight).

## Experimental matrix and blind holdout confirmation

1. **1D Periodic Allen–Cahn (Endpoint supervision, `t in {0, 0.5}` observed, interior `{0.05, 0.125, 0.25}` unobserved)**:
   - 3 seeds (`0, 1, 2`), 1,500 warm updates + 750 forked continuation updates (`hard_ic_none`, `hard_ic_pde_low`, `hard_ic_curv_full`, `band_split_dynamic` with `rho_pde = 1.0, rho_tail = 0.3`).
   - Evaluated on the 200 independent confirmation trajectories (`320000..320199`) across all five metrics: interior field `RelL2`, interior gradient `RelL2`, interior curvature `RelL2`, `t=0` field error, and five-time physical free-energy MAE.
2. **1D Viscous Burgers — Blind confirmation on the final 171 untouched PDEBench trajectories**:
   - 3 seeds (`0, 1, 2`) on the primary 100 training trajectories, 1,500 Hard-IC warm updates + 750 forked continuation updates (`hard_ic_none`, `hard_ic_curv_low` at `rho=1`, `hard_ic_pde_low` at `rho=3`, `band_split_dynamic` at `rho_pde=3.0, rho_tail=0.3`).
   - Sealed evaluation on the **171 remaining untouched trajectories** (`10,000` minus `8,829` prior registry exclusions minus `1,000` `burgers_strength_confirmation_v2` IDs), comparing directly against the frozen historical soft-IC winners (`Data only`, `Curvature r=1`, `PDE r=3`) on field, gradient, curvature, and `t=0` errors.
