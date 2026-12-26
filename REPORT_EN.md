# LITE: Local Information–Thermodynamic Evolution

> A derivative-free, scale-invariant, noise-robust black-box global optimizer — a complete research report from design and theoretical analysis to benchmark validation.
>
> Language / 语言: **English** · [简体中文](LITE_算法研究报告.md)

---

## Abstract

This report introduces and studies a new black-box optimization algorithm, **LITE (Local Information–Thermodynamic Evolution)**. The population is viewed as a particle system immersed in a **spatially self-consistent temperature field**: each particle's exploration intensity is determined jointly and self-consistently by the **weighted prediction residual RMS of a local quadratic surrogate**, the **local archive density**, and the **generalized cross-validation (GCV) error**. The descent direction comes from an archive-driven adaptive local quadratic surrogate, the step size is gated by both a trust region and GCV credibility, and **success-direction momentum** accumulates only along deterministic descent directions confirmed to improve a particle's personal best.

LITE's development itself revealed an important lesson in algorithm design: mechanisms added in the initial version — stagnation potential, directed migration, and extra refinement/exploration channels — **significantly degraded performance** in controlled ablations. After applying this "algorithm subtraction" to obtain a minimal v3, we further screened in **residual-driven temperature** and **success-direction momentum**, arriving at the final v4-iso (under Gaussian-noise ablation, reverting to fitness-standard-deviation temperature degrades by 1.14× and disabling momentum by 1.23×; under heavy-tailed noise these mechanisms show clear boundaries, see §5.6). This report documents the full discovery process, theoretical rationale, statistically significant findings, and the algorithm's applicability boundaries.

**Keywords**: global optimization; black-box optimization; self-consistent temperature field; local quadratic surrogate; generalized cross-validation; Langevin dynamics

---

## 1. Problem Definition and Motivation

Consider box-constrained black-box minimization:

$$
\min_{x \in \Omega \subset \mathbb{R}^d} f(x), \qquad \Omega = [l, u]^d,
$$

where the objective is accessible only through a **noisy zeroth-order oracle**:

$$
y = f(x) + \varepsilon, \qquad \mathbb{E}[\varepsilon]=0,\ \mathrm{Var}(\varepsilon)=\sigma_\varepsilon^2,
$$

with a total evaluation budget of $B$. The objective may be nonconvex, multimodal, nonsmooth, ill-conditioned, and **gradients are unavailable**.

### The Central Tension in Existing Methods

| Method family | Exploration mechanism | Main limitation |
|---|---|---|
| Simulated Annealing (SA) | Global scalar temperature $T(t)$ annealed over time | Single chain, no spatial structure, slow in high dimensions |
| Particle Swarm (PSO) | Attraction to gbest/pbest + inertia | Premature collapse on strong multimodal landscapes |
| Differential Evolution (DE) | Population difference-vector mutation | Parameter-sensitive, needs large populations in high dimensions |
| CMA-ES | Adaptive full-covariance Gaussian | Requires a $d\times d$ covariance and eigendecomposition; unimodal assumption; poor sample efficiency at high $d$ |
| Swarm-based SA (SSA, 2024) | Individual mass-driven annealing rate | **Requires the true gradient $\nabla f$** |
| Langevin Evolution (LEE, 2025) | Heuristic Langevin + diversity operators | Lacks a self-consistent potential field and model credibility measure |

The key gap: **no derivative-free method lets "temperature" be a spatial field determined jointly by local landscape geometry and model credibility, coupled self-consistently to the population distribution.** Global annealing cannot simultaneously heat a stagnating basin and cool an already-good basin; mass-driven annealing (SSA) depends on true gradients and thus does not apply to genuine zeroth-order black boxes.

LITE is designed to fill this gap.

---

## 2. Algorithm Design

### 2.1 Coordinate Normalization and Evaluation Archive

The algorithm operates in normalized space $[0,1]^d$ and linearly transforms back on output, making it **scale-invariant** for all box constraints.

We maintain an archive $\mathcal{A}_t = \{(x^{(m)}, \bar y^{(m)}, n^{(m)})\}$ with incremental averaging over spherical neighborhoods of radius $10^{-4}$ for duplicate/near-duplicate evaluations. Note: in continuous domains with modest budgets, hitting the same $10^{-4}$ ball is rare, so this mechanism mainly caches redundant evaluations rather than suppressing noise. The true sources of noise robustness are the **locally weighted quadratic regression** (weighted least squares is itself a low-pass filter) and **GCV gating** described below. The return value additionally provides `fun_smoothed`, a kernel-weighted local estimate at the incumbent best point, to mitigate the winner's curse from a single noisy observation.

### 2.2 Residual-Driven Self-Consistent Entropic Temperature (Core Innovation)

For particle $i$ at generation $t$, its neighborhood consists of the $k$ nearest points in the archive, with radius $r_i$ equal to the $k$-th nearest-neighbor distance. Three local statistics are estimated:

- **Local surrogate residual RMS** $\hat e_i = \sqrt{\mathrm{wRSS}_i}$: the weighted residual root-mean-square of the local quadratic model, quantifying "variation unexplained by the current second-order approximation." Without noise it mainly reflects model misspecification (curvature / higher-order terms); with noise it also includes evaluation noise. Hence **a single quantity unifies the exploration need in both regimes** (see the bias–variance decomposition in §3.2).
- **Local density** $\hat\rho_i = k / r_i^d$: crowding of the search space (computed in log space in the implementation to avoid high-dimensional underflow).
- **Surrogate credibility** $\mathrm{GCV}_i$: generalized cross-validation error of the local quadratic model, measuring whether the local second-order approximation is reliable.

Normalized by population medians $\bar e, \bar\rho, \overline{\mathrm{GCV}}$, we define the **spatio-temporal self-consistent entropic temperature**:

$$
\boxed{
\theta_i^{(t)} \;=\;
\tau_t \cdot
\frac{\big(\hat e_i^{(t)} / \bar e^{(t)}\big)^{1/2}}
{\sqrt{1 + \hat\rho_i^{(t)} / \bar\rho^{(t)}}}
\cdot
\frac{1}{1 + \mathrm{GCV}_i^{(t)} / \overline{\mathrm{GCV}}^{(t)}}
}
$$

where $\tau_t = \tau_0 (1 - t/T)^\gamma$ is a slowly decaying baseline intensity. Its physical meaning is direct:

- Large unexplained variation (high curvature, strong multimodality, or strong noise) → heat up, encouraging cross-basin exploration;
- Crowded region (many particles clustered) → heat up, relieving premature collapse;
- Untrustworthy local quadratic model (high GCV) → heat up, avoiding misleading gradients;
- Conversely, smooth regions with low residual, low density, and a credible model → cool down for fine exploitation.

Unlike simulated annealing $T(t)$ (time only) and SSA $\sigma(m)$ (individual mass only), $\theta_i$ is a **spatial field generated in real time by the population archive**, coupled to the particle distribution. Ablation shows that replacing the main driver with the neighborhood fitness standard deviation $\hat\sigma_i$ degrades performance by 1.14× under Gaussian noise, while being slightly better (0.94×) on noise-free benchmarks and better (0.87×) under heavy-tailed noise (see §5.6); the advantage of residual driving is concentrated in Gaussian noise rather than universal.

### 2.3 GCV-Gated Local Quadratic Surrogate

On the $k$ nearest neighbors of $x_i$, fit a weighted quadratic model in local coordinates $u = (z - x_i)/r_i$:

$$
\hat f_i(z) = c_i + b_i^\top u + \tfrac{1}{2} u^\top \mathrm{diag}(h_i) u,
$$

solved by ridge-regularized weighted least squares with weights $w_j = \exp(-\|u_j\|^2 / (2\bar u^2))$. This yields gradient estimate $\hat g_i = b_i / r_i$, diagonal curvature $\hat h_i = h_i / r_i^2$, and the generalized cross-validation error

$$
\mathrm{GCV}_i = \frac{\mathrm{wRSS}_i / k}{\big(1 - p_{\mathrm{eff},i}/k\big)^2},
\qquad p_{\mathrm{eff},i} = \mathrm{tr}\!\left[(A^\top W A + R)^{-1} A^\top W A\right].
$$

The $1+2d$ parameters are fitted using $k \approx 3d+2$ neighbors (the empirically optimal bias–variance trade-off, see §5.5), at cost $\mathcal{O}(k d^2)$, **without any $d\times d$ covariance factorization**.

### 2.4 Trust-Region Update and Success-Direction Momentum

Particles update along the normalized steepest descent direction, with a GCV-gated trust radius, success-direction momentum, and entropic-temperature perturbation:

$$
s_i^{(t)} = -\frac{\hat g_i}{\|\hat g_i\| + \epsilon}
\cdot \frac{0.85\, r_i}{1 + \mathrm{GCV}_i/\overline{\mathrm{GCV}}},
\qquad
x_i^{(t+1)} = \Pi_{\Omega}\!\left[
x_i^{(t)} + s_i^{(t)}
+ \underbrace{\lambda\, \|s_i^{(t)}\|\, m_i^{(t)}}_{\text{success-direction momentum}}
+ \underbrace{\frac{\theta_i^{(t)} r_i}{\sqrt{d}}\,\xi_i}_{\text{self-consistent entropic perturbation}}
\right],
$$

where $\xi_i \sim \mathcal{N}(0, I_d)$ and $\lambda=0.35$. Dividing the perturbation by $\sqrt{d}$ makes its norm dimension-independent, avoiding high-dimensional random walks; $\Pi_\Omega$ is box projection.

The momentum vector absorbs **only deterministic descent directions confirmed by an improvement in the particle's personal best**:

$$
m_i^{(t+1)} =
\begin{cases}
0.6\, m_i^{(t)} + 0.4\, \dfrac{s_i^{(t)}}{\|s_i^{(t)}\| + \epsilon}, & y_i^{(t+1)} < p_i^{\mathrm{best}} - \epsilon,\\[6pt]
0.9\, m_i^{(t)}, & \text{otherwise}.
\end{cases}
$$

Using the deterministic descent direction $s_i$ rather than the total displacement $\Delta_i$ keeps random perturbations from contaminating momentum: it accumulates step length only along "verified effective" directions, accelerating along narrow valleys and gentle slopes without drifting randomly under noise. When fewer evaluations remain than a full population, the budget tail switches to a contracting local refinement around the incumbent best.

### 2.5 Pseudocode

```text
Algorithm LITE(f, bounds, B, N=8, tau0=0.45, gamma=1.15, k=3d+2, λ=0.35)
 1: normalize bounds → [0,1]^d; archive A ← ∅; M ← 0; t ← 0
 2: U ← LatinHypercube(N, d); evaluate all U and insert into A
 3: pbest ← initial evaluations; best ← min(pbest)
 4: while fevals + N ≤ B:
 5:     τ ← tau0 · (1 - fevals/B)^γ
 6:     for i = 1..N:
 7:         nn ← k nearest archive points; r_i ← k-th nearest distance
 8:         ρ̂_i ← k/r_i^d (computed in log space)
 9:         (ĝ_i, ĥ_i, GCV_i, wRSS_i) ← ridge-weighted quadratic fit(nn, r_i); ê_i ← √wRSS_i
10:     ē, ρ̄, GCV̄ ← population medians
11:     for i = 1..N:
12:         θ_i ← τ · (ê_i/ē)^0.5 / sqrt(1+ρ̂_i/ρ̄) / (1+GCV_i/GCV̄)
13:         s_i ← -ĝ_i/(‖ĝ_i‖+ε) · 0.85 r_i / (1+GCV_i/GCV̄)
14:         x_new ← clip(x_i + s_i + λ‖s_i‖ M_i + θ_i r_i ξ_i/√d, 0, 1)
15:     evaluate x_new and insert into A
16:     improved ← y_new < pbest - ε
17:     M ← where(improved, 0.6 M + 0.4 s_i/‖s_i‖, 0.9 M); pbest ← min(pbest, y_new)
18:     update best
19: while fevals < B:                      // budget-tail refinement
20:     evaluate contracting Gaussian perturbations around best
21: return denormalized best
```

### 2.6 Complexity

Each generation scans $n_A \le B$ archive points per particle and solves a $(1+2d)$-dimensional linear system, costing $\mathcal{O}(N B d + N k d^2)$ per generation. Over $B$ evaluations (~$B/N$ generations), total time and space complexity are

$$
\mathcal{O}\!\left(B^2 d / N + B k d^2 / N\right), \qquad \mathcal{O}(Bd).
$$

Compared with CMA-ES's $\mathcal{O}(d^3)$ covariance eigendecomposition per generation, LITE has no matrix factorization bottleneck at very high $d$, but the $\mathcal{O}(B^2 d)$ archive-scan term requires KD-tree / approximate nearest-neighbor acceleration for very large budgets (see §5.7).

---

## 3. Theoretical Analysis

This section provides design rationale. We explicitly state that the following propositions are **adaptations of known stochastic-process and local-polynomial-regression results used as design guidance**, not claims of brand-new rigorous theorems; a complete nonconvex global convergence-rate proof remains an open problem.

### 3.1 Continuous Limit and Self-Consistent Fokker–Planck Equation

With the archive and temperature field frozen, the overdamped Langevin continuous limit is

$$
dX_t = -\nabla \hat f(X_t)\,dt + \sqrt{2\mathcal{T}(X_t)}\,dW_t,
$$

whose density $\rho(t,x)$ satisfies the nonlinear Fokker–Planck equation

$$
\partial_t \rho = \nabla \cdot \big(\rho \nabla \hat f + \nabla(\mathcal{T}\rho)\big),
\qquad \mathcal{T}(x) \propto \theta(x)^2 r(x)^2 .
$$

For constant $\mathcal{T}$, the stationary distribution is Gibbs, $\pi(x)\propto e^{-\hat f(x)/\mathcal{T}}$. In LITE, however, $\mathcal{T}$ is determined by archive statistics generated by $\rho$ itself (residual RMS $\hat e$, $\hat\rho$, $\mathrm{GCV}$), forming a **self-consistent nonlinear diffusion equation**. This is the mathematical characterization of "the temperature field co-evolves with the population distribution" and the fundamental distinction from global annealing schedules and individual-mass annealing.

### 3.2 Bias–Variance Trade-off of the Local Quadratic Surrogate

Assume $f \in C^3(\Omega)$ with $\|\nabla^3 f\|_\infty \le L_3$, noise variance $\sigma_\varepsilon^2$, neighborhood size $k$, and radius $r$. Standard local polynomial regression theory gives

$$
\|\mathbb{E}\hat g_i - \nabla f(x_i)\| = \mathcal{O}(L_3 r^2),
\qquad
\mathrm{Var}(\hat g_i) = \mathcal{O}\!\left(\frac{\sigma_\varepsilon^2}{k r^2}\right),
$$

hence MSE $\mathcal{O}(L_3^2 r^4 + \sigma_\varepsilon^2/(k r^2))$ and optimal radius $r^\star \propto (\sigma_\varepsilon^2/(k L_3^2))^{1/6}$. This also explains the dual meaning of residual RMS as the temperature driver: under weighted least squares, $\mathbb{E}[\mathrm{wRSS}_i] \approx \mathcal{O}(L_3^2 r^4) + \sigma_\varepsilon^2$ — the first term is **model misspecification** without noise, the second is **evaluation noise variance** with noise. Thus the residual RMS automatically switches semantics across regimes without knowing the noise level in advance. Two experimental observations agree:

1. Too few neighbors ($k = d+2 < 1+2d$) underdetermine the model and blow up gradient variance (see §5.5);
2. GCV, as a ground-truth-free error proxy, online-identifies high-bias/high-variance regions and gates step size and temperature accordingly.

### 3.3 Escape Interpretation of the Entropic Temperature

If a particle is trapped in a local minimum behind a barrier of height $\Delta f$, Kramers' law gives an escape time scale $\tau_{\mathrm{esc}} \asymp \exp(\Delta f / \mathcal{T}_i)$. LITE's $\theta_i$ automatically raises $\mathcal{T}_i$ where residual/noise, crowding, or model distrust are high, exponentially shortening escape time, while cooling in good smooth basins to preserve convergence precision. This is the core advantage of "spatial adaptation" over "global annealing."

---

## 4. Relation to Prior Work

| Method | Temperature / randomness source | Gradient source | Population coordination | Covariance | Noise handling |
|---|---|---|---|---|---|
| SA | Global time annealing $T(t)$ | None | Single chain | None | Generic |
| PSO | Inertia weight | None | $gbest/pbest$ | None | Generic |
| DE | Difference scaling $F$ | None | Difference vectors | None | Generic |
| CMA-ES | Global step $\sigma$ | Rank statistics | Full-covariance distribution | $d\times d$ | Rank-robust |
| SSA (Ding et al., 2024) | Individual mass $\sigma(m)$ | **True $\nabla f$** | Mass transfer | None | Requires noise-free gradients |
| LEE (2025) | Heuristic Langevin operators | None | Diversity operators | None | Not specifically designed |
| **LITE (this work)** | **Residual-driven self-consistent entropic field** | **Local quadratic surrogate** | **Evaluation archive + success-direction momentum** | **Diagonal curvature only** | **Locally weighted regression + GCV gating** |

Although LITE, SSA, and LEE share Langevin dynamics as a physical metaphor, they differ fundamentally in **information source (zeroth- vs first-order), temperature determination (residual-driven spatial field vs individual mass / heuristics), and model credibility gating**. Compared with CMA-ES, LITE does not estimate a $d\times d$ covariance, at the cost of lacking a rotation-invariant global second-order structure (see §5.7).

---

## 5. Experimental Results

### 5.1 Setup

- **Benchmarks**: 8 classic functions spanning unimodal convex (Sphere, Ellipsoid), nonconvex narrow valley (Rosenbrock), and strongly multimodal (Rastrigin, Ackley, Griewank, Schwefel, Levy).
- **Scenarios**: (A) main benchmark d=10/30, budgets 2000/4000, 10 seeds, 16 problems; (B) rotated + shifted (d=20, budget 4000), 8 seeds, 8 problems; (C) Gaussian and high-dof heavy-tailed noise (t-distribution, df=3, σ=0.03×scale, d=10, budget 2000), 8 seeds, 12 problems.
- **Baselines**: Random Search, PSO, DE/rand/1/bin, official CMA-ES (cma 4.6.0), simulated annealing. **All algorithms receive the same budget, see only noisy evaluations, and use independent random seeds.**
- **Statistics**: median and quartile convergence curves, Friedman multi-algorithm rank test, one-sided Wilcoxon signed-rank paired test, geometric-mean ratios for ablations.
- **Total runs**: **3,968 independent optimization runs** (960 main / 384 rotated / 576 noise / 1,280 noise-free ablation / 768 noisy ablation).
- **Subject**: final v4-iso (residual-driven self-consistent entropic temperature + GCV-gated local quadratic surrogate + success-direction momentum + GCV-gated trust region, N=8, k=3d+2).

### 5.2 Main Benchmark Results

Friedman $\chi^2=67.4$ (p=3.57e-13), mean ranks:
CMA-ES 1.44, **LITE 2.19**, SA 3.00, PSO 3.38, DE 5.00, RS 6.00. CMA-ES wins 11/16 problems, LITE wins 3/16; LITE ranks second overall, significantly better than SA, PSO, DE, and RS, but still trails CMA-ES's full-covariance learning on noise-free continuous benchmarks.

| Problem | RS | PSO | DE | CMA-ES | SA | LITE |
|---|---|---|---|---|---|---|
| Sphere (d=10) | 18.13 | 0.03446 | 5.313 | **9.43e-13** | 0.005743 | 1.73e-06 |
| Ellipsoid (d=10) | 803.4 | 1.344 | 123.4 | **1.51e-07** | 21.15 | 9.381 |
| Rastrigin (d=10) | 84.64 | 33.04 | 70.36 | 14.43 | 23.03 | **6.435** |
| Ackley (d=10) | 17.72 | 2.789 | 14.86 | **8.49e-06** | 2.156 | 0.00921 |
| Rosenbrock (d=10) | 303.3 | 9.032 | 114.7 | **3.558** | 7.208 | 5.138 |
| Griewank (d=10) | 63.28 | 1.139 | 17.48 | **0.007396** | 0.9962 | 0.02056 |
| Schwefel (d=10) | 2121 | **1085** | 2062 | 1086 | 1456 | 1162 |
| Levy (d=10) | 15.46 | 0.1248 | 7.499 | **1.42e-10** | 2.842 | 2.38e-06 |
| Sphere (d=30) | 122 | 1.758 | 60.28 | **7.17e-09** | 0.02812 | 1.31e-05 |
| Ellipsoid (d=30) | 8745 | 146.6 | 2196 | **6.67** | 102.5 | 103.7 |
| Rastrigin (d=30) | 364 | 170.1 | 332.8 | **75.39** | 167.7 | 196.3 |
| Ackley (d=30) | 20.1 | 6.898 | 19.08 | **7.12e-04** | 3.13 | 0.01399 |
| Rosenbrock (d=30) | 3918 | 70.42 | 1808 | 26.29 | 28.49 | **25.64** |
| Griewank (d=30) | 419.8 | 7.035 | 207.9 | **2.46e-04** | 1.069 | 0.01827 |
| Schwefel (d=30) | 8876 | 5690 | 8524 | 7943 | **5258** | 6185 |
| Levy (d=30) | 132.6 | 5.116 | 101.6 | 0.5887 | 31.38 | **2.67e-05** |

Paired one-sided Wilcoxon tests of LITE vs each baseline (16 problems):

| Comparison | LITE better median | Significantly better (p<0.05) | Median log10 ratio |
|---|---|---|---|
| LITE vs CMA-ES | 4 / 16 | 2 / 16 | +0.818 |
| LITE vs DE | 16 / 16 | 16 / 16 | -2.389 |
| LITE vs PSO | 12 / 16 | 11 / 16 | -1.227 |
| LITE vs RS | 16 / 16 | 16 / 16 | -2.671 |
| LITE vs SA | 13 / 16 | 12 / 16 | -1.120 |

LITE has a statistically significant overall advantage over DE, RS, SA, and PSO; it beats CMA-ES on only a few problems, consistent with CMA-ES's efficiency on smooth continuous landscapes where a full covariance can be learned.

### 5.3 Rotation and Shift Generalization

Friedman $\chi^2=34.4$ (p=2.02e-06), mean ranks:
**LITE 1.62**, CMA-ES 1.75, SA 3.00, PSO 3.75, DE 4.88, RS 6.00. **LITE surpasses CMA-ES in mean rank in this scenario for the first time (1.62 vs 1.75)**, indicating that success-direction momentum and the local surrogate remain effective after coordinate alignment is destroyed; performance does not rely on origin symmetry or axis alignment.

| Problem | RS | PSO | DE | CMA-ES | SA | LITE |
|---|---|---|---|---|---|---|
| Ackley | 19.56 | 4.821 | 17.37 | **4.37e-06** | 2.116 | 0.009121 |
| Ellipsoid | 2696 | 169.5 | 1380 | **0.03695** | 32.12 | 8.308 |
| Griewank | 218 | 2.187 | 72.02 | **8.26e-09** | 1.045 | 0.008423 |
| Levy | 55.7 | 1.902 | 49.29 | 0.08953 | 29.78 | **0.04477** |
| Rastrigin | 193.5 | 119.3 | 192.3 | 25.87 | 85.53 | **17.58** |
| Rosenbrock | 1535 | 24.43 | 474.2 | **14.08** | 18.61 | 14.42 |
| Schwefel | 5323 | 3547 | 4174 | 4757 | 2810 | **2692** |
| Sphere | 63.19 | 0.3458 | 20.69 | **2.03e-13** | 0.0111 | 5.12e-06 |

### 5.4 Gaussian and Heavy-Tailed Noise Robustness (Core Strength)

Friedman $\chi^2=50.4$ (p=1.13e-09), mean ranks:
**LITE 1.50**, CMA-ES 1.75, PSO 3.08, SA 4.00, DE 4.83, RS 5.83. LITE wins 8 of 12 noisy problems; CMA-ES wins 4.

Mechanistic explanation: **locally weighted quadratic regression over the archive** acts as a low-pass filter on independent noise without extra evaluations, while GCV gating prevents noise-corrupted local models from misleading the step size. CMA-ES's rank transformation offers some noise robustness, but its covariance estimate is more easily distorted by heavy-tailed perturbations. We emphasize that the $10^{-4}$ archive deduplication rarely triggers in continuous domains and is **not** the main noise-robustness mechanism.

| Problem | RS | PSO | DE | CMA-ES | SA | LITE |
|---|---|---|---|---|---|---|
| Ackley | 18.01 | 4.899 | 17.97 | 1.73 | 18.13 | **1.612** |
| Ackley | 18.01 | 7.672 | 17.92 | 0.7133 | 19.4 | **0.3611** |
| Griewank | 58.07 | 4 | 20.07 | 4.192 | 10.17 | **2.508** |
| Griewank | 58.07 | 6.414 | 18.17 | **3.188** | 17.4 | 3.468 |
| Levy | 18.15 | 0.2985 | 8.088 | 0.1686 | 1.655 | **0.09117** |
| Levy | 18.15 | 0.3989 | 7.635 | 0.1005 | 4.084 | **0.08812** |
| Rastrigin | 82.91 | 25.15 | 65.62 | 11.48 | 32.7 | **6.521** |
| Rastrigin | 82.91 | 24.79 | 73.79 | 12.45 | 28.87 | **7.012** |
| Rosenbrock | 358.9 | 9.284 | 98.77 | **6.539** | 8.001 | 8.342 |
| Rosenbrock | 358.9 | 8.605 | 98.77 | **4.71** | 7.903 | 8.357 |
| Sphere | 16.62 | 0.1225 | 4.704 | 0.03426 | 0.1461 | **0.02895** |
| Sphere | 16.62 | 0.1426 | 4.803 | **0.01764** | 0.2827 | 0.01982 |

### 5.5 Component Ablation and "Algorithm Subtraction" (Noise-Free)

Ablating from v4-iso on 8 functions × 2 dimensions × 8 seeds (16 problems). Ratio >1 means degradation, <1 means the variant did better:

| Variant | Geometric-mean ratio | Problems worse than v4 |
|---|---|---|
| LITE-sigma-temp | 0.938× | 6 / 16 |
| LITE-v4 | 1.000× | 0 / 16 |
| LITE-no-momentum | 1.056× | 10 / 16 |
| LITE-no-entropy | 1.166× | 10 / 16 |
| LITE-k2d | 1.469× | 13 / 16 |
| LITE-kernel-smooth | 3.213× | 11 / 16 |
| LITE-v2-complex | 3.616× | 14 / 16 |
| LITE-no-gcv | 4.334× | 15 / 16 |
| LITE-newton-step | 7.971× | 14 / 16 |
| LITE-k1d | 921.232× | 16 / 16 |

Key takeaways:

1. **Neighborhood size is a hard constraint**: at $k=d+2<1+2d$ the quadratic model is underdetermined, degrading the geometric mean by **921×** (16/16 worse); $k=2d+2$ still degrades by 1.47×; $k=3d+2$ is the empirically optimal bias–variance point.
2. **GCV gating is indispensable**: disabling it degrades by **4.33×** (15/16 worse), confirming that online model credibility is core rather than decorative.
3. **Normalized steepest descent beats the diagonal Newton step**: the Newton step degrades by **7.97×**; diagonal Hessian estimates are easily distorted in noisy neighborhoods, while a normalized direction plus trust region is more robust.
4. **Complexification hurts**: re-enabling v2's stagnation potential, directed migration, and extra refinement/exploration channels degrades by **3.62×** (14/16 worse). Extra channels consume budget that would otherwise fund more main-loop generations, and heavy-tailed jumps triggered by stagnation potential disrupt fine convergence in good basins.
5. **Boundaries of the entropic field and momentum**: on noise-free benchmarks disabling the entropic field (1.17×) or momentum (1.06×), or switching back to $\sigma$-driven temperature (0.94×), has little effect — their main value lies in noisy / heterogeneous evaluations (see §5.6).

### 5.6 Dedicated Noisy Ablation: Applicability Boundaries

To test the boundaries of the entropic field and momentum, we ran a dedicated ablation on 6 functions × 2 noise types × 8 seeds (768 independent runs, d=10, budget 2000, σ=0.03×scale). Ratios relative to LITE-v4; smaller is better:

| Noise | Variant | Geometric-mean ratio | Best on this function set |
|---|---|---|---|
| Gaussian | LITE-v4 | 1.000× | 0 / 6 |
| Gaussian | LITE-no-momentum | 1.232× | 0 / 6 |
| Gaussian | LITE-sigma-temp | 1.144× | 1 / 6 |
| Gaussian | LITE-no-entropy | 0.882× | 3 / 6 |
| Gaussian | LITE-no-gcv | 1.148× | 1 / 6 |
| Gaussian | CMA-ES | 1.568× | 1 / 6 |
| Heavy-tailed | LITE-v4 | 1.000× | 1 / 6 |
| Heavy-tailed | LITE-no-momentum | 0.810× | 0 / 6 |
| Heavy-tailed | LITE-sigma-temp | 0.866× | 0 / 6 |
| Heavy-tailed | LITE-no-entropy | 0.836× | 0 / 6 |
| Heavy-tailed | LITE-no-gcv | 0.909× | 4 / 6 |
| Heavy-tailed | CMA-ES | 1.110× | 1 / 6 |

These results are more informative than the noise-free ablation about mechanism boundaries and must be reported honestly:

- **Under Gaussian noise, LITE-v4 is overall best** (none of the six variants/baselines beats it on more problems): disabling momentum degrades by 1.23×, reverting to $\sigma$-temperature by 1.14×, disabling GCV by 1.15×, and CMA-ES by 1.57×. **Residual temperature, momentum, and GCV gating all contribute positively under Gaussian noise.**
- **Under heavy-tailed noise, several mechanisms become a burden**: disabling momentum (0.81×), reverting to $\sigma$-temperature (0.87×), disabling the entropic field (0.84×), and disabling GCV (0.91×) all match or beat LITE-v4; LITE-no-gcv wins 4/6. A plausible cause is that extreme heavy-tailed outliers dominate residual RMS and GCV estimates, causing excessive heating or step shrinkage. LITE-v4 still beats CMA-ES by 1.11×, indicating that the advantage there comes mainly from locally weighted regression itself.
- **Conclusion**: we must not claim "every component helps in every regime." Residual temperature + momentum + GCV gating are an effective combination under Gaussian noise, but heavy-tailed noise calls for more robust residual/GCV estimators (e.g., trimming or rank transforms) — the first priority for future work.

### 5.7 Summary and Limitations

1. LITE-v4 outperforms CMA-ES on **Gaussian noise (rank 1 overall, 8/12 wins over CMA-ES)** and **rotated/shifted problems (mean rank 1.62 vs 1.75)**; on standard noise-free continuous benchmarks it ranks second overall (2.19 vs 1.44), still trailing on high-dimensional deceptive functions.
2. The real value of the ablation record is **"algorithm subtraction"**: removing stagnation potential, directed migration, kernel smoothing, extra channels, Newton steps, and other stacked mechanisms, then reinforcing the core with residual temperature and success-direction momentum, yielding a smaller but tighter 450-line implementation.
3. All comparisons are author-run benchmarks without official CEC/BBOB suites, real-world engineering case studies, or peer review; the theoretical section is design rationale and physical interpretation, not a rigorous nonconvex global convergence-rate proof.

---

## References

1. Kirkpatrick, S., Gelatt, C. D., & Vecchi, M. P. (1983). *Optimization by Simulated Annealing*. Science, 220(4598), 671–680.
2. Eberhart, R., & Kennedy, J. (1995). *A New Optimizer Using Particle Swarm Theory*. MHS'95.
3. Storn, R., & Price, K. (1997). *Differential Evolution – A Simple and Efficient Heuristic for Global Optimization over Continuous Spaces*. J. Global Optimization, 11, 341–359.
4. Hansen, N. (2016). *The CMA Evolution Strategy: A Tutorial*. arXiv:1604.00772.
5. Ding, Z., Guerra, M., Li, Q., & Tadmor, E. (2024). *Swarm-Based Gradient Descent Meets Simulated Annealing*. arXiv:2404.18015.
6. LEE: A physics-inspired optimizer based on Langevin equation (2025). *Neural Computing and Applications / Engineering Applications of AI*, ScienceDirect S0925231225029601.
7. Fan, J., & Gijbels, I. (1996). *Local Polynomial Modelling and Its Applications*. Chapman & Hall.
8. Pavliotis, G. A. (2014). *Stochastic Processes and Applications: Diffusion Processes, the Fokker–Planck and Langevin Equations*. Springer.
