# LITE: Local Information–Thermodynamic Evolution

> Language / 语言: **English** · [简体中文](README_zh.md)

**LITE** is an original **derivative-free, noise-robust** black-box global optimizer. It elevates "exploration temperature" from a global scalar (simulated annealing's schedule) or an individual scalar (mass-based annealing) to a **spatially self-consistent field** generated in real time by the population's evaluation archive, coupled with an archive-driven local quadratic surrogate, GCV (generalized cross-validation) credibility gating, and success-direction momentum.

The core implementation is a single NumPy-only file (~450 lines) with **zero external dependencies**.

## Core Mechanisms (v4-iso, final)

1. **Residual-driven self-consistent entropic temperature.** Each particle's exploration temperature is determined by the **weighted prediction residual RMS** $\hat e_i$ of its local quadratic surrogate, the local archive density $\hat\rho_i$, and $\mathrm{GCV}_i$:

   $$\theta_i=\tau_t\cdot\frac{(\hat e_i/\bar e)^{1/2}}{\sqrt{1+\hat\rho_i/\bar\rho}}\cdot\frac{1}{1+\mathrm{GCV}_i/\overline{\mathrm{GCV}}}$$

   The residual RMS captures **model misspecification** in noise-free problems and **evaluation noise** in noisy ones, unifying the semantics of the temperature field across both regimes (noise ablation: switching back to fitness standard deviation $\hat\sigma_i$ degrades performance by 1.14× under Gaussian noise, while improving it by 0.87× under heavy-tailed noise). Hard-to-fit, crowded, or low-credibility neighborhoods heat up; smooth, trustworthy ones cool down.

2. **Evaluation archive.** Deduplicates and incrementally averages near-identical evaluations at resolution $10^{-4}$, caching all historical evaluations for reuse by the local surrogates. In continuous high-dimensional spaces its role is avoiding redundant evaluations, **not** noise suppression.

3. **GCV-gated local quadratic surrogate.** Fits a weighted diagonal quadratic model on the $k\approx 3d+2$ nearest archive points (weighted least squares itself acts as a low-pass filter) and uses GCV to quantify model credibility, gating both step size and temperature. This is the primary source of noise robustness.

4. **Success-direction momentum.** Accumulates normalized momentum **only** along the deterministic descent direction of steps that improve the particle's personal best; random perturbations never contaminate the momentum direction (ablation: disabling momentum degrades by 1.06× / 1.23× on noise-free / Gaussian-noise problems, but improves by 0.81× under heavy-tailed noise).

5. **Normalized steepest descent with trust region.** Moves along the surrogate's normalized negative gradient, with step length bounded by the GCV-gated neighborhood radius; the final budget tail performs a contracting local refinement around the incumbent best.

No $d\times d$ covariance matrix estimation and no true gradients are required.

## Quick Start

```bash
pip install numpy
```

```python
import numpy as np
from lite_algorithm import LITE

def f(x):
    return float(np.sum((x - 0.3) ** 2))

res = LITE(budget=2000, seed=42).minimize(f, [(-5.0, 5.0)] * 10)
print(res["x"], res["fun"])
```

Returned dictionary:

| Key | Meaning |
|---|---|
| `x`, `fun` | Best point and objective value in terms of single-evaluation observations |
| `x_smoothed`, `fun_smoothed` | Best point and its **kernel-weighted local objective estimate**, more robust under noisy evaluations |
| `nfev` | Actual number of function evaluations (never exceeds `budget`) |
| `history`, `diagnostics` | Convergence trace and per-generation temperature / GCV / radius diagnostics |

Under noisy evaluations, prefer `fun_smoothed` to judge solution quality rather than the single lowest observation `fun`, which suffers from the winner's curse (downward noise bias). Without noise the two usually coincide.

## Experimental Results

Under a unified evaluation budget, LITE-v4 was compared against Random Search, PSO, DE, official CMA-ES (4.6.0), and simulated annealing across **3,968 independent optimization runs** (960 main / 384 rotated / 576 noise / 1,280 noise-free ablation / 768 noisy ablation). All Friedman tests give p < 1e-5.

| Scenario | Problems | LITE mean rank | CMA-ES mean rank | Best-median wins |
|---|---|---|---|---|
| Standard benchmarks (d=10/30) | 16 | **2.19** | 1.44 | CMA-ES 11 / LITE 3 / PSO 1 / SA 1 |
| Rotated + shifted | 8 | **1.62** | 1.75 | CMA-ES 5 / LITE 3 |
| Gaussian + heavy-tailed noise | 12 | **1.50** | 1.75 | **LITE 8 / CMA-ES 4** (p=1.13e-09) |

**Best-fit use case**: noisy or heavy-tailed, derivative-free black-box parameter tuning with a limited evaluation budget (simulation / FEM calibration, physical experiment condition optimization, controller and hyperparameter search). LITE also slightly outperforms CMA-ES on rotated/shifted landscapes.

**Ablation-driven "algorithm subtraction"** (geometric-mean ratio; >1 means worse than LITE-v4):

| Variant | Noise-free (16) | Gaussian (6) | Heavy-tailed (6) |
|---|---|---|---|
| `k = d+2` (too few neighbors) | 921.23× | — | — |
| Diagonal Newton step | 7.97× | — | — |
| No GCV gate | 4.33× | 1.15× | 0.91× |
| v2 complex (stagnation + migration + extra channels) | 3.62× | — | — |
| Kernel smoothing | 3.21× | — | — |
| `k = 2d+2` | 1.47× | — | — |
| No entropic temperature field | 1.17× | 0.88× | 0.84× |
| No success-direction momentum | 1.06× | 1.23× | 0.81× |
| Fitness-$\sigma$-driven temperature | 0.94× | 1.14× | 0.87× |

An honest summary: **GCV gating, neighborhood size, and the trust region are the most robust sources of gain; residual temperature and momentum help under Gaussian noise, but several mechanisms become a liability under heavy-tailed noise**; the entropic temperature field is not universally beneficial either. All ablation switches remain exposed in `LITE(...)` for reproducibility.

## Repository Layout

- `lite_algorithm.py` — core algorithm implementation
- `README_zh.md` — 简体中文版说明
- `REPORT_EN.md` — full English technical report (derivation, pseudocode, complexity, related work, statistical tests, limitations)
- `LITE_算法研究报告.md` — 完整中文技术报告
- `showcase_en.html` — English single-file interactive showcase
- `LITE_算法展示.html` — 中文单文件可视化展示页
- `lite_research_assets/` — convergence, ranking, and ablation figures + summary statistics
- `experiments/benchmark.py` — reproducible benchmark framework (requires `cma`)
- `tests/test_lite.py` — unit tests (requires `pytest`)
- `examples/demo.py` — minimal runnable demo

## Reproducing the Experiments

```bash
pip install numpy scipy cma pytest
pytest -q tests/test_lite.py
python3 examples/demo.py
python3 experiments/benchmark.py main 10     # main benchmark, 10 seeds
python3 experiments/benchmark.py hard 8      # rotated + shifted
python3 experiments/benchmark.py noise 8     # Gaussian / heavy-tailed noise
python3 experiments/benchmark.py ablation 8  # component ablation
```

## Known Limitations

- On noise-free high-dimensional ($d\ge 30$) deceptive functions (Rastrigin, Schwefel), LITE still trails CMA-ES; for smooth noiseless convex problems prefer L-BFGS/Adam or CMA-ES.
- The entropic temperature field, residual temperature, and momentum do not help in every regime (see the ablation table), particularly under heavy-tailed noise where several mechanisms hurt performance. Their applicability boundary remains to be characterized; we do not claim every component is universally beneficial.
- The archive uses linear full-table deduplication; a KD-tree is advisable for very large budgets.
- The theoretical section provides design rationale and a physical interpretation, **not** a rigorous nonconvex global convergence-rate proof.
- All benchmarks are author-run; no official CEC/BBOB suite, real-world engineering case study, or peer review has been conducted.

## License

MIT License — see [LICENSE](LICENSE).
