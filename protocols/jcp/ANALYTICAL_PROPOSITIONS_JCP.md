# Analytical Foundations for JCP Manuscript: Spectral Orthogonality, Rollout Aliasing Control, and Conservation-Preserving Convex Hard-IC

This document records the three self-contained analytical propositions and proofs supporting the *Journal of Computational Physics* (JCP) manuscript.

---

## Proposition 1 (Parseval Orthogonality & Zero-Bias Low-Mode Optimality of Band-Split Regularization)

### Statement

Let $`\Omega = [0, L)^d`$ ($`d \in \{1, 2\}`$) be the periodic torus equipped with spatial RMS inner product $`\langle f, g \rangle = L^{-d} \int_\Omega f(x) g(x)\,dx`$ and Fourier expansion $`u(t, x) = \sum_{k \in \mathbb{Z}^d} \widehat{u}_k(t)\, e^{2\pi i k \cdot x / L}`$. For cut-off integer wavenumber $`M \ge 1`$, define the $`L^2`$-orthogonal projectors:

```math
\mathcal{P}_{\le M} u = \sum_{|k|_\infty \le M} \widehat{u}_k e^{2\pi i k \cdot x / L}, \qquad \mathcal{P}_{\gt M} u = (I - \mathcal{P}_{\le M}) u = \sum_{|k|_\infty \gt M} \widehat{u}_k e^{2\pi i k \cdot x / L}.
```

Let $`u^\star(t, x)`$ solve the periodic evolution PDE $`\mathcal{R}(u^\star) := \partial_t u^\star + \mathcal{F}(u^\star) = 0`$. Compare the variational functionals around $`u`$:

1. **Full-Spectrum Curvature Regularization**:

   ```math
   \mathcal{J}_{\mathrm{curv}}(u) = \frac{1}{2}\|u - u^\star_{\mathrm{obs}}\|_{\mathrm{obs}}^2 + \frac{\lambda}{2} \int_{t_0}^T \|\Delta u(t)\|_{L^2}^2\,dt, \qquad \lambda \gt 0.
   ```

2. **Orthogonal Band-Split Regularization**:

   ```math
   \mathcal{J}_{\mathrm{BS}}(u) = \frac{1}{2}\|u - u^\star_{\mathrm{obs}}\|_{\mathrm{obs}}^2 + \frac{\mu}{2} \int_{t_0}^T \|\mathcal{P}_{\le M}\mathcal{R}(u(t))\|_{L^2}^2\,dt + \frac{\lambda_{\mathrm{tail}}}{2} \int_{t_0}^T \|\Delta \mathcal{P}_{\gt M} u(t)\|_{L^2}^2\,dt.
   ```

Then:

1. **(Exact Parseval Curvature Decomposition & Variational Orthogonality)** For every $`u \in H^2_{\mathrm{per}}(\Omega)`$,

   ```math
   \|\Delta u\|_{L^2}^2 = \|\Delta \mathcal{P}_{\le M} u\|_{L^2}^2 + \|\Delta \mathcal{P}_{\gt M} u\|_{L^2}^2,
   ```

   and the Fréchet derivative of the tail-curvature penalty vanishes identically along every low-band variation $`\delta u \in \mathrm{Ran}(\mathcal{P}_{\le M})`$:

   ```math
   \left\langle D_u \!\left(\frac{1}{2}\|\Delta \mathcal{P}_{\gt M} u\|_{L^2}^2\right),\, \delta u \right\rangle = \langle \Delta^2 \mathcal{P}_{\gt M} u,\, \mathcal{P}_{\le M}\delta u \rangle = 0.
   ```

2. **(First-Order Low-Mode Shrinkage Bias of Full Curvature)** Even at exact supervised observation match, the Euler–Lagrange equation of $`\mathcal{J}_{\mathrm{curv}}`$ at unobserved interior times $`t \notin \mathcal{T}_{\mathrm{obs}}`$ imposes a non-vanishing stationary gradient $`\lambda (2\pi |k|/L)^4 \widehat{u}^\star_k(t) \neq 0`$ on every active physical mode $`0 \lt |k|_\infty \le M`$. Under quadratic surrogate observation fidelity $`\|u(t) - u^\star(t)\|_{L^2}^2`$, the minimizer attenuates every resolved mode by:

   ```math
   \widehat{u}_{\mathrm{curv}, k}(t) = \frac{1}{1 + \lambda (2\pi |k| / L)^4}\,\widehat{u}^\star_k(t),
   ```

   incurring strict low-band relative error $`\ge \frac{\lambda (2\pi/L)^4}{1 + \lambda (2\pi/L)^4}`$ whenever $`\widehat{u}^\star_k(t) \neq 0`$.

3. **(Unbiased Low-Mode Consistency & Fourth-Order Coercive Tail Damping of Band-Split)** At the true solution $`u = u^\star`$, $`\mathcal{P}_{\le M}\mathcal{R}(u^\star) \equiv 0`$ identically (zero low-band PDE residual bias), while on $`\mathrm{Ran}(\mathcal{P}_{\gt M})`$ the tail penalty is fourth-order coercive:

   ```math
   \|\Delta \mathcal{P}_{\gt M} u\|_{L^2}^2 = \sum_{|k|_\infty \gt M} \left(\frac{2\pi |k|}{L}\right)^4 |\widehat{u}_k|^2 \ge \left(\frac{2\pi (M + 1)}{L}\right)^4 \|\mathcal{P}_{\gt M} u\|_{L^2}^2.
   ```

### Proof

Since $`\{e^{2\pi i k \cdot x / L}\}_{k \in \mathbb{Z}^d}`$ is an orthonormal basis of $`L^2_{\mathrm{per}}(\Omega)`$ and $`\Delta e^{2\pi i k \cdot x / L} = -(2\pi |k|/L)^2 e^{2\pi i k \cdot x / L}`$ is diagonal in Fourier space, $`\Delta`$ commutes with $`\mathcal{P}_{\le M}`$ and $`\mathcal{P}_{\gt M}`$, and $`\mathcal{P}_{\le M}\mathcal{P}_{\gt M} = 0`$. Parseval's theorem gives:

```math
\|\Delta u\|_{L^2}^2 = \sum_{k \in \mathbb{Z}^d} \left(\frac{2\pi |k|}{L}\right)^4 |\widehat{u}_k|^2 = \sum_{|k|_\infty \le M} \left(\frac{2\pi |k|}{L}\right)^4 |\widehat{u}_k|^2 + \sum_{|k|_\infty \gt M} \left(\frac{2\pi |k|}{L}\right)^4 |\widehat{u}_k|^2 = \|\Delta \mathcal{P}_{\le M} u\|_{L^2}^2 + \|\Delta \mathcal{P}_{\gt M} u\|_{L^2}^2.
```

For any variation $`\delta u \in \mathrm{Ran}(\mathcal{P}_{\le M})`$, $`\mathcal{P}_{\gt M}\delta u = 0`$, so:

```math
\left.\frac{d}{d\varepsilon}\right|_{\varepsilon=0} \frac{1}{2}\|\Delta \mathcal{P}_{\gt M}(u + \varepsilon \delta u)\|_{L^2}^2 = \langle \Delta \mathcal{P}_{\gt M} u,\, \Delta \mathcal{P}_{\gt M} \delta u \rangle = 0,
```

proving Claim 1. Claim 2 follows directly by differentiating $`\frac{1}{2}\sum_k |\widehat{u}_k - \widehat{u}^\star_k|^2 + \frac{\lambda}{2}\sum_k (2\pi |k|/L)^4 |\widehat{u}_k|^2`$ mode-by-mode. For Claim 3, exact PDE satisfaction $`\mathcal{R}(u^\star) = 0`$ implies $`\mathcal{P}_{\le M}\mathcal{R}(u^\star) = 0`$ when $`\mathcal{F}`$ is evaluated with exact $`2\times`$ (quadratic) or $`3\times`$ (cubic) zero-padded dealiasing; and every mode with $`|k|_\infty \gt M`$ satisfies $`|k|_2 \ge |k|_\infty \ge M + 1`$, giving the lower bound $`(2\pi(M+1)/L)^4 \|\mathcal{P}_{\gt M} u\|_{L^2}^2`$. $`\blacksquare`$

---

## Proposition 2 (Nonlinear Backscatter Control & Stitch Continuity in Multi-Step Autoregressive Rollouts)

### Statement

Consider an autonomous quadratic advection PDE on $`\Omega = [0, L)^d`$ ($`d \in \{1, 2\}`$), such as 1D viscous Burgers $`\mathcal{N}(u) = \partial_x(\frac{1}{2}u^2)`$ or 2D incompressible vorticity Navier–Stokes $`\mathcal{N}(\omega) = \nabla\cdot(\mathbf{u}\omega)`$ with $`\mathbf{u} = \nabla^\perp (-\Delta)^{-1}\omega`$. Decompose a predicted state into its resolved low-band component and unresolved high-band perturbation:

```math
w = w_{\le M} + \eta_{\gt M}, \qquad w_{\le M} = \mathcal{P}_{\le M} w, \quad \eta_{\gt M} = \mathcal{P}_{\gt M} w, \quad \mathcal{E}_{\mathrm{tail}}(\eta_{\gt M}) := \|\Delta \eta_{\gt M}\|_{L^2}^2.
```

1. **(High-to-Low Nonlinear Backscatter Bound via Tail Curvature)** Define $`k_{\mathrm{cut}} := \frac{2\pi (M + 1)}{L}`$ and $`C_d(M) := \left(\sum_{|m|_\infty \gt M} (2\pi |m|/L)^{-4}\right)^{1/2} \lt \infty`$ ($`d \in \{1, 2\}`$). The spurious nonlinear forcing injected into the resolved low band $`|k|_\infty \le M`$ by the unresolved tail $`\eta_{\gt M}`$ satisfies:
   - In 1D Burgers ($`w = u`$):

     ```math
     \|\mathcal{P}_{\le M}\big(\mathcal{N}(u_{\le M} + \eta_{\gt M}) - \mathcal{N}(u_{\le M})\big)\|_{L^2} \le \frac{2\pi M}{L} \left( \frac{\|u_{\le M}\|_{L^\infty}}{k_{\mathrm{cut}}^2}\,\mathcal{E}_{\mathrm{tail}}(\eta_{\gt M})^{1/2} + \frac{C_1(M)}{2 k_{\mathrm{cut}}^2}\,\mathcal{E}_{\mathrm{tail}}(\eta_{\gt M}) \right).
     ```

   - In 2D Vorticity Navier–Stokes ($`w = \omega`$):

     ```math
     \|\mathcal{P}_{\le M}\big(\mathcal{N}(\omega_{\le M} + \eta_{\gt M}) - \mathcal{N}(\omega_{\le M})\big)\|_{L^2} \le \frac{2\sqrt{2}\pi M}{L} \left( \frac{\|\mathbf{u}_{\le M}\|_{L^\infty} + k_{\mathrm{cut}}^{-1}\|\omega_{\le M}\|_{L^\infty}}{k_{\mathrm{cut}}^2}\,\mathcal{E}_{\mathrm{tail}}(\eta_{\gt M})^{1/2} + \frac{C_2(M)}{k_{\mathrm{cut}}^3}\,\mathcal{E}_{\mathrm{tail}}(\eta_{\gt M}) \right).
     ```

2. **(Exact $`C^0`$ Stitch Continuity in Autoregressive Rollouts)** For an $`S`$-cycle stitched continuous-time rollout $`\widehat{w}(s + \tau) = \mathcal{G}_\theta(\widehat{w}^{(s)}, \tau)`$ ($`\tau \in [0, 1]`$, $`\widehat{w}^{(s)} := \widehat{w}(s)`$), any Hard-IC operator satisfying $`\mathcal{G}_\theta(w_{\mathrm{in}}, 0) \equiv w_{\mathrm{in}}`$ enforces zero inter-cycle jump discontinuity:

   ```math
   J_s := \lim_{\tau \to 0^+} \|\widehat{w}(s + \tau) - \widehat{w}(s^-)\|_{L^2} = \|\mathcal{G}_\theta(\widehat{w}^{(s)}, 0) - \widehat{w}^{(s)}\|_{L^2} \equiv 0 \qquad \forall s \in \{0, 1, \dots, S-1\}.
   ```

### Proof

For any divergence-form quadratic nonlinearity $`\mathcal{N}(w) = \nabla\cdot \mathbf{F}(w)`$, every mode $`|k|_\infty \le M`$ satisfies $`|k|_2 \le \sqrt{d}\,M`$, so $`\|\mathcal{P}_{\le M} \nabla\cdot \mathbf{G}\|_{L^2} \le \frac{2\pi \sqrt{d} M}{L} \|\mathbf{G}\|_{L^2}`$. By Proposition 1(3), $`\|\eta_{\gt M}\|_{L^2} \le k_{\mathrm{cut}}^{-2}\mathcal{E}_{\mathrm{tail}}^{1/2}`$, and Cauchy–Schwarz in Fourier space gives $`\|\eta_{\gt M}\|_{L^\infty} \le \sum_{|m|_\infty \gt M} |\widehat{\eta}_m| \le C_d(M)\,\mathcal{E}_{\mathrm{tail}}^{1/2}`$ since $`\sum_{r \gt M} r^{d-1} r^{-4}`$ converges for $`d \le 3`$.

- In 1D Burgers, $`F(u_{\le M} + \eta_{\gt M}) - F(u_{\le M}) = u_{\le M}\eta_{\gt M} + \frac{1}{2}\eta_{\gt M}^2`$, whose $`L^2`$ norm is bounded by $`\|u_{\le M}\|_{L^\infty} k_{\mathrm{cut}}^{-2}\mathcal{E}_{\mathrm{tail}}^{1/2} + \frac{1}{2} C_1(M) k_{\mathrm{cut}}^{-2}\mathcal{E}_{\mathrm{tail}}`$.
- In 2D Vorticity Navier–Stokes, $`\mathbf{u} = \mathbf{u}_{\le M} + \mathbf{u}_{\gt M}`$ with $`\|\mathbf{u}_{\gt M}\|_{L^2} = \|\nabla^\perp (-\Delta)^{-1}\eta_{\gt M}\|_{L^2} \le k_{\mathrm{cut}}^{-1}\|\eta_{\gt M}\|_{L^2} \le k_{\mathrm{cut}}^{-3}\mathcal{E}_{\mathrm{tail}}^{1/2}`$. Hence:

  ```math
  \|\mathbf{u}_{\le M}\eta_{\gt M} + \mathbf{u}_{\gt M}\omega_{\le M} + \mathbf{u}_{\gt M}\eta_{\gt M}\|_{L^2} \le \left(\|\mathbf{u}_{\le M}\|_{L^\infty} k_{\mathrm{cut}}^{-2} + \|\omega_{\le M}\|_{L^\infty} k_{\mathrm{cut}}^{-3}\right)\mathcal{E}_{\mathrm{tail}}^{1/2} + C_2(M) k_{\mathrm{cut}}^{-3}\mathcal{E}_{\mathrm{tail}}.
  ```

Multiplying by $`\frac{2\pi \sqrt{d} M}{L}`$ establishes Claim 1. Claim 2 is immediate from continuity of $`\tau \mapsto \mathcal{G}_\theta(\widehat{w}^{(s)}, \tau)`$ at $`\tau = 0`$ and the Hard-IC identity $`\mathcal{G}_\theta(w_{\mathrm{in}}, 0) = w_{\mathrm{in}}`$. $`\blacksquare`$

---

## Proposition 3 (Transport Decorrelation Variance Tax & Convex Relaxation Hard-IC Recovery)

### Statement

Let $`u(t, x)`$ solve a mass-conserving periodic PDE with $`\bar{u}(t) := L^{-d}\int_\Omega u(t, x)\,dx \equiv \bar{u}_0`$, and denote fluctuations $`\tilde{u}(t) := u(t) - \bar{u}_0`$, $`\tilde{u}_0 := u_0 - \bar{u}_0`$, with normalized spatial correlation:

```math
\varrho(t) := \frac{\langle \tilde{u}(t),\, \tilde{u}_0 \rangle}{\|\tilde{u}(t)\|_{L^2}\,\|\tilde{u}_0\|_{L^2}} \in [-1, 1], \qquad \kappa(t) := \frac{\|\tilde{u}_0\|_{L^2}}{\|\tilde{u}(t)\|_{L^2}} \gt 0.
```

Consider the generalized conservation-preserving ansatz:

```math
\widehat{u}_\theta(t, x) = \bar{u}_0 + \alpha(t)\,\tilde{u}_0(x) + \beta(t)\,s\,N_\theta(u_0, t, x), \qquad \alpha(0) = 1, \quad \beta(0) = 0, \quad \beta(t) \gt 0 \;\;(t \gt 0).
```

1. **(Exact Target Energy & Gradient Conditioning Formula)** To match $`u(t, x)`$ exactly at $`t \gt 0`$, the neural network $`N_\theta`$ must represent the target field $`Y^\star(t) = \frac{\tilde{u}(t) - \alpha(t)\tilde{u}_0}{\beta(t) s}`$, whose $`L^2`$ energy ratio relative to the Soft-IC target $`Y^\star_{\mathrm{soft}}(t) = \tilde{u}(t) / s`$ ($`\alpha \equiv 0, \beta \equiv 1`$) is:

   ```math
   \frac{\|Y^\star(t)\|_{L^2}^2}{\|Y^\star_{\mathrm{soft}}(t)\|_{L^2}^2} = \frac{1 + \alpha(t)^2 \kappa(t)^2 - 2\alpha(t)\kappa(t)\varrho(t)}{\beta(t)^2},
   ```

   while the data-loss gradient norm with respect to $`N_\theta(u_0, t, \cdot)`$ scales as $`\|\nabla_{N_\theta}\mathcal{L}_t\| \propto \beta(t)^2 \|N_\theta - Y^\star(t)\|_{L^2}`$ (i.e., Hessian curvature w.r.t. $`N_\theta`$ is attenuated by $`\beta(t)^2`$).

2. **(Transport Subtraction Tax of Stationary Additive Hard-IC)** Under additive Hard-IC ($`\alpha(t) \equiv 1`$), whenever advective phase transport reduces spatial correlation below $`\varrho(t) \lt \frac{1}{2}\kappa(t)`$ (and in particular whenever $`\varrho(t) \le 0`$), the numerator satisfies:

   ```math
   1 + \kappa(t)^2 - 2\kappa(t)\varrho(t) \gt 1 \quad \big(\text{and } \ge 1 + \kappa(t)^2 \gt 2 \text{ when } \varrho(t) \le 0, \kappa(t) \ge 1\big).
   ```

   Combined with a horizon-scale gate $`\beta(t) = \tanh(t / T)`$ at early shock time $`t_1 \ll T`$, target energy is amplified by $`\gtrsim (T / t_1)^2`$ while Hessian curvature is suppressed by $`\tanh^2(t_1 / T) \approx (t_1 / T)^2`$.

3. **(Simultaneous Optimality of Partition-of-Unity Convex Relaxation Hard-IC)** Setting $`\alpha(t) = e^{-t / \tau_{\mathrm{ic}}}`$ and $`\beta(t) = 1 - e^{-t / \tau_{\mathrm{ic}}}`$ with $`\tau_{\mathrm{ic}} = t_1 / 2`$ guarantees:
   - **(i) Bit-exact IC**: $`\widehat{u}_\theta(0, x) \equiv u_0(x)`$;
   - **(ii) Partition of Unity / Steady-State Invariance**: $`\alpha(t) + \beta(t) \equiv 1`$ for all $`t \ge 0`$, so $`s N_\theta \equiv \tilde{u}_0 \implies \widehat{u}_\theta(t, x) \equiv u_0(x)`$ without overshoot;
   - **(iii) Early-Horizon Conditioning**: At $`t = t_1 = 2\tau_{\mathrm{ic}}`$, $`\beta(t_1)^2 = (1 - e^{-2})^2 \approx 0.748`$;
   - **(iv) Exponential Elimination of Decorrelated IC Tax**: For $`t \gg \tau_{\mathrm{ic}}`$,

     ```math
     \frac{\|Y^\star_{\mathrm{relax}}(t)\|_{L^2}^2}{\|Y^\star_{\mathrm{soft}}(t)\|_{L^2}^2} = 1 + O\!\left(e^{-t / \tau_{\mathrm{ic}}}\right) \longrightarrow 1.
     ```

### Proof

Expanding $`\|\tilde{u}(t) - \alpha(t)\tilde{u}_0\|_{L^2}^2 = \|\tilde{u}(t)\|_{L^2}^2 + \alpha(t)^2\|\tilde{u}_0\|_{L^2}^2 - 2\alpha(t)\langle \tilde{u}(t), \tilde{u}_0\rangle`$ and dividing by $`\beta(t)^2 \|\tilde{u}(t)\|_{L^2}^2`$ yields Claim 1; differentiating $`\frac{1}{2s^2}\|\bar{u}_0 + \alpha(t)\tilde{u}_0 + \beta(t) s N_\theta - u(t)\|_{L^2}^2 = \frac{\beta(t)^2}{2}\|N_\theta - Y^\star(t)\|_{L^2}^2`$ yields the Hessian factor $`\beta(t)^2`$. Setting $`\alpha(t) = 1`$ gives $`1 + \kappa(t)^2 - 2\kappa(t)\varrho(t) \gt 1 \iff \varrho(t) \lt \frac{1}{2}\kappa(t)`$, proving Claim 2. Substituting $`\alpha(t) = e^{-t/\tau_{\mathrm{ic}}}`$ and $`\beta(t) = 1 - e^{-t/\tau_{\mathrm{ic}}}`$ immediately satisfies $`\alpha(0) = 1`$, $`\beta(0) = 0`$, $`\alpha(t) + \beta(t) \equiv 1`$, $`\beta(2\tau_{\mathrm{ic}})^2 = (1 - e^{-2})^2 = 0.74767`$, and $`\frac{1 + e^{-2t/\tau_{\mathrm{ic}}}\kappa^2 - 2e^{-t/\tau_{\mathrm{ic}}}\kappa\varrho}{(1 - e^{-t/\tau_{\mathrm{ic}}})^2} = 1 + 2(1 - \kappa\varrho)e^{-t/\tau_{\mathrm{ic}}} + O(e^{-2t/\tau_{\mathrm{ic}}})`$, completing Claim 3. $`\blacksquare`$
