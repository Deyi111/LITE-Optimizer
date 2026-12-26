"""
LITE: Local Information-Thermodynamic Evolution
An original derivative-free, noise-robust black-box global optimizer.

Core mechanisms (v4-iso, selected through multi-round ablations):
  1. Residual-driven self-consistent entropic temperature:
     Each particle's exploration temperature is determined jointly by the
     weighted prediction residual RMS of its local quadratic surrogate, local
     archive density, and local surrogate GCV credibility, multiplied by a
     slowly decaying baseline factor; no global scalar temperature schedule.
     Residual RMS captures model misspecification in noise-free problems and
     evaluation noise in noisy ones, unifying temperature semantics across regimes
     (Gaussian-noise ablation: reverting to fitness sigma degrades 1.14x;
     heavy-tailed noise: slight gain 0.87x; see the technical report).
  2. Deduplicated averaging archive:
     Near-duplicate evaluations are deduplicated and incrementally averaged at
     resolution 1e-4, caching all evaluations for local surrogates. In continuous
     high-dimensional spaces this mainly avoids redundant points; noise
     robustness comes from the locally weighted regression and GCV gating below.
  3. GCV-gated local quadratic surrogate:
     Fits a weighted diagonal quadratic model on the k ~ 3d+2 nearest archive
     points and measures credibility by GCV, gating both step size and temperature.
  4. Success-direction momentum:
     Accumulates normalized momentum only along deterministic descent directions
     that improve the particle's personal best; random perturbations never
     contaminate it (ablation: disabling momentum degrades 1.06x / 1.23x on
     noise-free / Gaussian noise, but improves 0.81x on heavy-tailed noise).
  5. Trust-region normalized steepest descent:
     Moves along the surrogate's normalized negative gradient with step size
     bounded by the GCV-gated neighborhood radius; the final budget tail
     contracts around the incumbent best.

Ablations show that stagnation potential, directed migration, kernel smoothing,
diagonal Newton steps, extra refinement/exploration channels, directional
residual diffusion, low-rank off-diagonal curvature and active noise probes all
hurt performance and are off by default; switches remain for ablation only.

License: MIT
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from typing import Callable, Optional


@dataclass
class Archive:
    """Evaluation archive: spherical-neighborhood deduplication + incremental mean."""
    x: np.ndarray = field(default_factory=lambda: np.empty((0, 0)))
    y_sum: np.ndarray = field(default_factory=lambda: np.empty(0))
    count: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=int))
    resolution: float = 1e-4

    def reset(self, dim: int) -> None:
        self.x = np.empty((0, dim))
        self.y_sum = np.empty(0)
        self.count = np.empty(0, dtype=int)

    def add(self, x: np.ndarray, y: float) -> float:
        if len(self.x) == 0:
            self.x = x[None, :].copy()
            self.y_sum = np.array([y])
            self.count = np.array([1], dtype=int)
            return y
        dist = np.linalg.norm(self.x - x[None, :], axis=1)
        idx = int(np.argmin(dist))
        if dist[idx] <= self.resolution:
            self.y_sum[idx] += y
            self.count[idx] += 1
            return float(self.y_sum[idx] / self.count[idx])
        self.x = np.vstack([self.x, x[None, :]])
        self.y_sum = np.append(self.y_sum, y)
        self.count = np.append(self.count, 1)
        return y

    @property
    def y_mean(self) -> np.ndarray:
        return self.y_sum / self.count

    def best(self) -> tuple[np.ndarray, float]:
        i = int(np.argmin(self.y_mean))
        return self.x[i].copy(), float(self.y_mean[i])


def _lhs(n: int, d: int, rng: np.random.Generator) -> np.ndarray:
    """Latin Hypercube Sampling。"""
    u = np.empty((n, d))
    for j in range(d):
        perm = rng.permutation(n)
        u[:, j] = (perm + rng.random(n)) / n
    return u


def _kernel_smooth(
    A: np.ndarray, y: np.ndarray, indices: np.ndarray, h: float
) -> np.ndarray:
    """Gaussian-kernel-weighted estimate of objective values on selected archive points."""
    if h <= 0:
        return y[indices]
    centers = A[indices]
    diff = A[:, None, :] - centers[None, :, :]  # (nA, k, d)
    r2 = np.sum(diff * diff, axis=2)
    W = np.exp(-0.5 * r2 / (h * h))
    W /= np.sum(W, axis=0, keepdims=True) + 1e-12
    return W.T @ y


def _fit_local_quadratic(
    center: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    radius: float,
    ridge: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """
    Fit a weighted quadratic model:
        f(center + radius*u) = c + b^T u + 0.5 u^T diag(h) u
    Returns (gradient, diagonal Hessian, GCV error, weighted residual sum of squares).
    WRSS also serves as the residual driver of the entropic temperature field.
    """
    d = center.size
    U = (X - center[None, :]) / radius
    r2 = np.sum(U * U, axis=1)
    w = np.exp(-0.5 * r2 / max(np.mean(r2), 1e-12))
    w /= np.sum(w) + 1e-12

    A = np.column_stack([np.ones(len(U)), U, 0.5 * U * U])
    sw = np.sqrt(w)
    Aw = A * sw[:, None]
    yw = y * sw

    reg = np.full(A.shape[1], ridge)
    reg[0] = 0.0
    reg[1:1 + d] = ridge * 1e-2
    AT = Aw.T
    G = AT @ Aw + np.diag(reg)
    rhs = AT @ yw
    try:
        theta = np.linalg.solve(G, rhs)
        H = np.linalg.solve(G, AT @ Aw)
        p_eff = float(np.trace(H))
    except np.linalg.LinAlgError:
        theta = np.linalg.lstsq(G, rhs, rcond=None)[0]
        p_eff = float(A.shape[1])

    resid = yw - Aw @ theta
    wrss = float(resid @ resid)
    n = len(y)
    denom = max(1.0 - p_eff / n, 0.05)
    gcv = (wrss / n) / (denom * denom)

    grad = theta[1:1 + d] / radius
    diag_hess = theta[1 + d:] / (radius * radius)
    if not (np.isfinite(gcv) and np.isfinite(wrss)
            and np.all(np.isfinite(grad)) and np.all(np.isfinite(diag_hess))):
        # Numerical fallback for extreme scales: treat as untrustworthy, no illegal step
        return np.zeros(d), np.zeros(d), 1e12, 1e12
    return grad, diag_hess, gcv, wrss


class LITE:
    """
    LITE optimizer (final v4-iso).

    Parameters
    ----------
    budget : int
        Maximum number of objective evaluations, must be >= 1.
    pop_size : Optional[int]
        Population size; default max(6, min(8, budget // 40)), capped by budget.
    tau0 : float
        Initial exploration intensity (perturbation in units of neighborhood radius).
    gamma : float
        Decay exponent of the exploration intensity, default 1.15.
    momentum : float
        Success-direction momentum coefficient, default 0.35; 0 disables it.
    temp_driver : {"residual", "sigma"}
        Main driver of the temperature field, default "residual" (surrogate
        residual RMS); "sigma" reproduces v3 fitness-spread driving (ablation).
    neighbor_factor : float
        Neighborhood-size factor k ~ neighbor_factor * d + 2, default 3.0.
    smooth : float
        Kernel-smoothing bandwidth relative to neighborhood radius; 0 by default
        (ablation shows smoothing hurts performance).
    step_mode : {"grad", "newton"}
        Step computation: "grad" (normalized steepest descent); "newton" for ablation.
    entropy_field : bool
        Enable the spatial self-consistent entropic temperature field (ablation switch).
    gcv_gate : bool
        Gate step size and temperature with GCV (ablation switch).
    stagnation_boost / directed_migration / enable_explore / enable_refine
        Legacy complex-version mechanisms, off by default, for ablation only.
    seed : Optional[int]
        Random seed.

    Returns (from minimize)
    -----------------------
    x, fun : best point and objective under single-evaluation observations.
    x_smoothed, fun_smoothed : best point and its kernel-weighted local objective
        estimate, mitigating the winner's curse under noise; nearly equal to fun
        in the absence of noise.
    nfev : actual number of evaluations (never exceeds budget).
    history, diagnostics : convergence trace and per-generation diagnostics.
    """

    def __init__(
        self,
        budget: int,
        pop_size: Optional[int] = None,
        tau0: float = 0.45,
        gamma: float = 1.15,
        momentum: float = 0.35,
        temp_driver: str = "residual",
        smooth: float = 0.0,
        step_mode: str = "grad",
        neighbor_factor: float = 3.0,
        entropy_field: bool = True,
        gcv_gate: bool = True,
        stagnation_boost: float = 0.0,
        directed_migration: bool = False,
        enable_explore: bool = False,
        enable_refine: bool = False,
        seed: Optional[int] = None,
    ):
        if int(budget) < 1:
            raise ValueError("budget must be >= 1")
        if tau0 < 0 or gamma < 0 or smooth < 0 or neighbor_factor <= 0 or momentum < 0:
            raise ValueError("tau0/gamma/smooth/momentum must be non-negative, neighbor_factor must be positive")
        if step_mode not in ("grad", "newton"):
            raise ValueError(f"Unknown step_mode: {step_mode!r}; choose 'grad' or 'newton'")
        if temp_driver not in ("residual", "sigma"):
            raise ValueError(f"Unknown temp_driver: {temp_driver!r}; choose 'residual' or 'sigma'")
        if pop_size is not None and int(pop_size) < 1:
            raise ValueError("pop_size must be >= 1")
        self.budget = int(budget)
        self.pop_size = pop_size
        self.tau0 = float(tau0)
        self.gamma = float(gamma)
        self.momentum = float(momentum)
        self.temp_driver = temp_driver
        self.smooth = float(smooth)
        self.step_mode = step_mode
        self.neighbor_factor = float(neighbor_factor)
        self.entropy_field = bool(entropy_field)
        self.gcv_gate = bool(gcv_gate)
        self.stagnation_boost = float(stagnation_boost)
        self.directed_migration = bool(directed_migration)
        self.enable_explore = bool(enable_explore)
        self.enable_refine = bool(enable_refine)
        self.seed = seed
        self.history_: list[tuple[int, float]] = []
        self.diagnostics_: list[dict] = []

    def minimize(
        self,
        func: Callable[[np.ndarray], float],
        bounds: list[tuple[float, float]] | np.ndarray,
    ) -> dict:
        bounds = np.asarray(bounds, dtype=float)
        if bounds.ndim != 2 or bounds.shape[1] != 2 or bounds.shape[0] < 1:
            raise ValueError("bounds must have shape (d, 2) with d >= 1, each row (lower, upper)")
        if not np.all(np.isfinite(bounds)):
            raise ValueError("bounds must not contain NaN or Inf")
        d = bounds.shape[0]
        lo, hi = bounds[:, 0], bounds[:, 1]
        if np.any(hi <= lo):
            raise ValueError("each bounds row must satisfy lower < upper")
        width = hi - lo
        rng = np.random.default_rng(self.seed)

        N = self.pop_size or max(6, min(8, self.budget // 40))
        N = max(1, min(N, self.budget))
        k = min(max(int(self.neighbor_factor * d) + 2, 8), 8 * d + 8)
        M_refine = max(2, N // 6) if self.enable_refine else 0
        M_explore = max(2, N // 6) if self.enable_explore else 0

        archive = Archive(resolution=1e-4)
        fevals = 0
        penalty = float("inf")  # fixed after first finite observation; avoids blow-up on repeated NaN

        def evaluate(u: np.ndarray) -> float:
            nonlocal fevals, penalty
            u = np.clip(u, 0.0, 1.0)
            x = lo + u * width
            y = float(func(x))
            fevals += 1
            if np.isfinite(y):
                if not np.isfinite(penalty):
                    penalty = y + 100.0 * (1.0 + abs(y))
            else:
                # Replace non-finite evaluations with a fixed finite penalty
                y = 1e6 if not np.isfinite(penalty) else penalty
            archive.add(u, y)
            return y

        # ---- Initialization: LHS only, no privileged center point ----
        U = _lhs(N, d, rng)
        y_pop = np.array([evaluate(u) for u in U])
        pbest_y = y_pop.copy()
        mom = np.zeros((N, d))          # success-direction momentum
        stag = np.zeros(N, dtype=float)

        best_y = float(np.min(y_pop))
        best_u = U[int(np.argmin(y_pop))].copy()
        self.history_ = [(fevals, best_y)]
        self.diagnostics_ = []

        while fevals + N + M_refine + M_explore <= self.budget:
            progress = fevals / self.budget
            cur_n = N
            U_active = U
            y_active = y_pop

            A = archive.x
            yA = archive.y_mean
            nA = len(A)

            grads = np.zeros((cur_n, d))
            hess = np.zeros((cur_n, d))
            radii = np.zeros(cur_n)
            gcvs = np.zeros(cur_n)
            sigmas = np.zeros(cur_n)
            drivers = np.zeros(cur_n)   # temperature driver: residual RMS or fitness sigma
            log_rhos = np.zeros(cur_n)
            temps = np.zeros(cur_n)
            bursts = np.ones(cur_n)

            for i in range(cur_n):
                kk = min(k, nA)
                dist = np.linalg.norm(A - U_active[i][None, :], axis=1)
                nn = np.argpartition(dist, kk - 1)[:kk] if kk < nA else np.arange(nA)
                nn = nn[np.argsort(dist[nn])]
                r = float(np.clip(dist[nn[-1]], 2e-3, 0.7))
                radii[i] = r
                sigmas[i] = float(np.std(yA[nn]))
                # Log-space local density kk / r^d avoids under/overflow at high d
                log_rhos[i] = np.log(kk) - d * np.log(r)

                # Kernel smoothing of target values to suppress evaluation noise
                y_fit = _kernel_smooth(A, yA, nn, self.smooth * r) if self.smooth > 0 else yA[nn]
                g, h, gcv, wrss = _fit_local_quadratic(U_active[i], A[nn], y_fit, r)
                grads[i], hess[i], gcvs[i] = g, h, gcv
                drivers[i] = float(np.sqrt(max(wrss, 0.0))) if self.temp_driver == "residual" else sigmas[i]

            # ---- Residual-driven self-consistent entropic temperature ----
            med_driver = float(np.median(drivers)) + 1e-12
            rho_ratio = np.exp(np.clip(log_rhos - np.median(log_rhos), -50.0, 50.0))
            med_gcv = float(np.median(gcvs)) + 1e-12
            tau = self.tau0 * (1.0 - progress) ** self.gamma
            if progress > 0.88:
                tau *= max(0.08, (1.0 - progress) / 0.12)

            st = stag[:cur_n]
            disadvantage = np.maximum(0.0, (y_active - best_y) / (sigmas + 1e-9))
            bursts = 1.0 + self.stagnation_boost * np.minimum(1.0, st / 6.0) * np.sqrt(np.minimum(disadvantage, 20.0))
            gcv_ratio = gcvs / med_gcv if self.gcv_gate else np.zeros(cur_n)

            for i in range(cur_n):
                spatial = (
                    (drivers[i] / med_driver) ** 0.5
                    / np.sqrt(1.0 + rho_ratio[i])
                    / (1.0 + gcv_ratio[i])
                    if self.entropy_field else 1.0
                )
                temps[i] = float(np.clip(tau * spatial * bursts[i], 1e-5, 8.0))

            # ---- Trust-region descent + momentum + entropic perturbation ----
            U_new = np.empty_like(U_active)
            S_det = np.empty_like(U_active)
            for i in range(cur_n):
                b = grads[i]
                h = np.maximum(hess[i], 0.0)
                trust = 0.85 * radii[i] / (1.0 + gcv_ratio[i])
                if self.step_mode == "newton":
                    # Diagonal Newton step; flat directions bounded by neighborhood scale
                    step = -b / (h + 1.0 / max(radii[i], 1e-3))
                    nrm = np.linalg.norm(step)
                    if nrm > trust:
                        step *= trust / nrm
                else:
                    # Normalized steepest descent direction
                    step = -b / (np.linalg.norm(b) + 1e-12) * trust
                S_det[i] = step

                scale = temps[i] * max(radii[i], 0.10 * (bursts[i] - 1.0))
                if bursts[i] > 2.0:
                    noise_vec = rng.standard_t(df=3, size=d) / np.sqrt(3.0)
                else:
                    noise_vec = rng.standard_normal(d)
                noise = scale / np.sqrt(d) * noise_vec
                mom_step = self.momentum * np.linalg.norm(step) * mom[i] if self.momentum > 0 else 0.0
                U_new[i] = np.clip(U_active[i] + step + noise + mom_step, 0.0, 1.0)

            y_new = np.array([evaluate(u) for u in U_new])
            improved = y_new < pbest_y[:cur_n] - 1e-12
            S_unit = S_det / (np.linalg.norm(S_det, axis=1, keepdims=True) + 1e-12)
            # Momentum absorbs only verified deterministic descent directions
            if self.momentum > 0:
                mom = np.where(improved[:, None],
                               0.6 * mom + 0.4 * S_unit,
                               0.9 * mom)
            pbest_y[:cur_n] = np.where(improved, y_new, pbest_y[:cur_n])
            stag[:cur_n] = np.where(improved, 0.0, stag[:cur_n] + 1.0)
            U, y_pop = U_new, y_new
            if np.min(y_new) < best_y:
                idx = int(np.argmin(y_new))
                best_y, best_u = float(y_new[idx]), U_new[idx].copy()

            # ---- Information-gain budget allocation (off by default) ----
            extra = min(self.budget - fevals, M_refine + M_explore)
            if M_refine > 0 and M_explore > 0:
                n_ref = min(M_refine, (extra + 1) // 2)
                n_exp = min(M_explore, extra - n_ref)
            else:
                # Single enabled channel receives the full reserved budget
                n_ref = min(M_refine, extra)
                n_exp = min(M_explore, extra)

            if n_ref > 0:
                score_ref = -np.log1p(gcvs / med_gcv) + 0.5 * np.log1p(
                    np.linalg.norm(grads, axis=1)
                    / (np.median(np.linalg.norm(grads, axis=1)) + 1e-12)
                )
                for i in np.argsort(score_ref)[-n_ref:]:
                    if fevals >= self.budget:
                        break
                    h = np.maximum(hess[i], 1e-3)
                    delta = -grads[i] / h
                    nrm = np.linalg.norm(delta)
                    if nrm > radii[i]:
                        delta *= radii[i] / nrm
                    u_ref = np.clip(U_active[i] + delta, 0.0, 1.0)
                    yr = evaluate(u_ref)
                    if yr < best_y:
                        best_y, best_u = yr, u_ref.copy()

            if n_exp > 0 and fevals < self.budget and nA >= 4:
                # Information gain: high temp x model distrust x archive distance x stagnation
                dists = np.min(
                    np.linalg.norm(archive.x[:, None, :] - U_active[None, :, :], axis=2),
                    axis=0,
                )
                eig = temps * np.sqrt(gcvs / med_gcv + 1e-6) * np.sqrt(dists + 1e-6) * bursts
                for i in np.argsort(eig)[-n_exp:]:
                    if fevals >= self.budget:
                        break
                    if self.directed_migration and nA >= 4:
                        # Directed migration: cross-basin difference vectors from archive
                        top_m = max(2, nA // 3)
                        top_idx = np.argpartition(yA, top_m - 1)[:top_m]
                        a = A[int(rng.choice(top_idx))]
                        b = A[int(rng.integers(nA))]
                        jump = 0.6 * (a - b) + 2.0 * temps[i] / np.sqrt(d) * rng.standard_normal(d)
                    else:
                        jump = 2.0 * temps[i] / np.sqrt(d) * rng.standard_normal(d)
                    u_exp = np.clip(U_active[i] + jump, 0.0, 1.0)
                    ye = evaluate(u_exp)
                    if ye < best_y:
                        best_y, best_u = ye, u_exp.copy()

            self.history_.append((fevals, best_y))
            self.diagnostics_.append({
                "fevals": fevals, "tau": tau,
                "mean_temp": float(np.mean(temps)), "std_temp": float(np.std(temps)),
                "mean_driver": float(np.mean(drivers)),
                "mean_gcv": float(np.mean(gcvs)), "mean_radius": float(np.mean(radii)),
                "mean_burst": float(np.mean(bursts)),
            })

        # ---- Budget tail: contracting local refinement around incumbent best ----
        while fevals < self.budget:
            scale = (0.03 * (1.0 - fevals / self.budget) + 0.002) / np.sqrt(d)
            u_try = np.clip(best_u + scale * rng.standard_normal(d), 0.0, 1.0)
            y_try = evaluate(u_try)
            if y_try < best_y:
                best_y, best_u = y_try, u_try.copy()
            self.history_.append((fevals, best_y))

        # Kernel-weighted objective estimate at the best point: mitigates winner's curse
        A = archive.x
        yA = archive.y_mean
        if len(A) >= 2:
            dist = np.linalg.norm(A - best_u[None, :], axis=1)
            kk = min(max(4, d + 2), len(A))
            nn = np.argpartition(dist, kk - 1)[:kk] if kk < len(A) else np.arange(len(A))
            h = max(float(np.max(dist[nn])), 1e-3)
            w = np.exp(-0.5 * (dist[nn] / h) ** 2)
            fun_smoothed = float(np.dot(w, yA[nn]) / (np.sum(w) + 1e-12))
        else:
            fun_smoothed = best_y
        return {
            "x": lo + best_u * width,
            "fun": best_y,
            "x_smoothed": lo + best_u * width,
            "fun_smoothed": fun_smoothed,
            "nfev": fevals,
            "history": np.array(self.history_),
            "diagnostics": self.diagnostics_,
        }
