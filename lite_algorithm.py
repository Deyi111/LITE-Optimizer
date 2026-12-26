"""
LITE: Local Information-Thermodynamic Evolution
局域信息-热力学演化算法 —— 原创的无梯度、噪声鲁棒黑箱全局优化算法

核心机制 (v4-iso，经多轮消融实验筛选后的定稿配置):
  1. 残差自洽熵温场 (Residual-driven Self-consistent Entropic Temperature):
     每个粒子的探索温度由「局部二次代理的加权预测残差 RMS / 局部档案密度 /
     局部代理 GCV 可信度」三项自洽决定，再乘以全局退火因子；不使用全局标量
     温度调度。残差 RMS 同时刻画无噪时的模型失配与有噪时的评估噪声，从而
     统一两种场景下的温度场语义（高斯噪声消融: 换回适应度 sigma 驱动退化 1.14x；
     重尾噪声下则略有收益 0.87x，见技术报告）。
  2. 去重平均档案 (Deduplicated Averaging Archive):
     以分辨率 1e-4 对极近评估做去重与增量均值缓存，记录全部历史评估供
     局部代理复用。注意在连续高维空间中该机制主要防止重复点冗余，
     抗噪主力是下述局部加权回归与 GCV 门控。
  3. GCV 门控局部二次代理 (GCV-gated Local Quadratic Surrogate):
     在每个粒子附近取 k ≈ 3d+2 个近邻拟合加权对角二次模型，用广义交叉
     验证 (GCV) 度量模型可信度，并同时门控步长与温度。
  4. 成功方向动量 (Success-direction Momentum):
     仅当个体历史最优改善时，沿该步的确定性下降方向累积归一化动量；
     随机扰动不污染动量方向（消融: 关闭动量在无噪/高斯噪声下分别退化 1.06x/1.23x，
     重尾噪声下反而改善 0.81x，见技术报告）。
  5. 归一化最速下降 + 信赖域步 (Trust-region Normalized Descent):
     沿局部代理的归一化负梯度移动，步长由 GCV 门控的邻域半径限定；
     预算尾段围绕当前最优做逐步收缩的局部精修。

消融实验表明，早期版本中的停滞势、有向迁移、核平滑、牛顿步、额外精修/探索
通道、方向残差谱扩散、低秩非对角曲率与主动噪声探针均损害性能，默认关闭；
相关开关仅保留用于复现消融实验。

许可: MIT
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from typing import Callable, Optional


@dataclass
class Archive:
    """评估档案: 球形邻域去重 + 增量均值。"""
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
    """对选中的档案点用高斯核回归平滑目标值, 抑制评估噪声。"""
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
    拟合加权二次模型:
        f(center + radius*u) = c + b^T u + 0.5 u^T diag(h) u
    返回 (梯度, 对角 Hessian, GCV 误差, 加权残差平方和 WRSS)。
    WRSS 同时作为温度场的残差驱动量。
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
        # 极端目标尺度下的数值兜底: 视为不可信模型, 不产生非法步长
        return np.zeros(d), np.zeros(d), 1e12, 1e12
    return grad, diag_hess, gcv, wrss


class LITE:
    """
    LITE 优化器（v4-iso 定稿版）。

    参数
    ----
    budget : int
        目标函数最大评估次数，必须 >= 1。
    pop_size : Optional[int]
        种群大小，默认 max(6, min(8, budget // 40))，并受预算上限约束。
    tau0 : float
        初始探索强度（以邻域半径为单位的扰动系数），默认 0.45。
    gamma : float
        探索强度衰减指数，默认 1.15。
    momentum : float
        成功方向动量系数，默认 0.35；0 表示关闭（消融开关）。
    temp_driver : {"residual", "sigma"}
        温度场主驱动量，默认 "residual"（局部代理残差 RMS）；
        "sigma" 用于复现 v3 的适应度离散度驱动（消融开关）。
    neighbor_factor : float
        局部代理近邻数系数 k ≈ neighbor_factor * d + 2，默认 3.0。
    smooth : float
        核平滑带宽相对邻域半径的比例，默认 0（消融显示平滑会损害性能）。
    step_mode : {"grad", "newton"}
        下降步计算方式，默认 "grad"（归一化最速下降）；"newton" 仅用于消融。
    entropy_field : bool
        是否启用空间自洽熵温场，默认 True（消融开关）。
    gcv_gate : bool
        是否用 GCV 对步长与温度门控，默认 True（消融开关）。
    stagnation_boost / directed_migration / enable_explore / enable_refine
        早期复杂版机制，默认关闭，仅用于消融复现。
    seed : Optional[int]
        随机种子。

    返回（minimize 的返回值）
    ------------------------
    x, fun : 单次评估观测值意义下的最优解及其目标值。
    x_smoothed, fun_smoothed : 最优解位置及其近邻核加权目标值估计，
        可抑制单次评估噪声造成的"赢家诅咒"；无噪声时二者与 fun 接近。
    nfev : 实际评估次数（恒不超过 budget）。
    history, diagnostics : 收敛轨迹与每代诊断信息。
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
            raise ValueError("budget 必须 >= 1")
        if tau0 < 0 or gamma < 0 or smooth < 0 or neighbor_factor <= 0 or momentum < 0:
            raise ValueError("tau0/gamma/smooth/momentum 必须非负, neighbor_factor 必须为正")
        if step_mode not in ("grad", "newton"):
            raise ValueError(f"未知 step_mode: {step_mode!r}, 可选 'grad' 或 'newton'")
        if temp_driver not in ("residual", "sigma"):
            raise ValueError(f"未知 temp_driver: {temp_driver!r}, 可选 'residual' 或 'sigma'")
        if pop_size is not None and int(pop_size) < 1:
            raise ValueError("pop_size 必须 >= 1")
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
            raise ValueError("bounds 必须为形状 (d, 2) 的数组, d >= 1, 每行是 (lower, upper)")
        if not np.all(np.isfinite(bounds)):
            raise ValueError("bounds 不能包含 NaN 或 Inf")
        d = bounds.shape[0]
        lo, hi = bounds[:, 0], bounds[:, 1]
        if np.any(hi <= lo):
            raise ValueError("bounds 每行必须满足 lower < upper")
        width = hi - lo
        rng = np.random.default_rng(self.seed)

        N = self.pop_size or max(6, min(8, self.budget // 40))
        N = max(1, min(N, self.budget))
        k = min(max(int(self.neighbor_factor * d) + 2, 8), 8 * d + 8)
        M_refine = max(2, N // 6) if self.enable_refine else 0
        M_explore = max(2, N // 6) if self.enable_explore else 0

        archive = Archive(resolution=1e-4)
        fevals = 0
        penalty = float("inf")  # 首个有限观测确定后固定, 避免连续 NaN 导致惩罚指数放大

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
                # 非有限评估值以固定有限惩罚替代, 避免污染代理拟合与最优追踪
                y = 1e6 if not np.isfinite(penalty) else penalty
            archive.add(u, y)
            return y

        # ---- 初始化: 仅 LHS, 不引入中心点等特权先验 ----
        U = _lhs(N, d, rng)
        y_pop = np.array([evaluate(u) for u in U])
        pbest_y = y_pop.copy()
        mom = np.zeros((N, d))          # 成功方向动量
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
            drivers = np.zeros(cur_n)   # 温度主驱动量: 残差 RMS 或适应度 sigma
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
                # 在对数空间表示局部密度 kk / r^d, 避免高维时 r**d 下溢/上溢
                log_rhos[i] = np.log(kk) - d * np.log(r)

                # 核平滑目标值以抑制评估噪声
                y_fit = _kernel_smooth(A, yA, nn, self.smooth * r) if self.smooth > 0 else yA[nn]
                g, h, gcv, wrss = _fit_local_quadratic(U_active[i], A[nn], y_fit, r)
                grads[i], hess[i], gcvs[i] = g, h, gcv
                drivers[i] = float(np.sqrt(max(wrss, 0.0))) if self.temp_driver == "residual" else sigmas[i]

            # ---- 残差自洽熵温场 ----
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

            # ---- 信赖域下降步 + 成功方向动量 + 熵温扰动 ----
            U_new = np.empty_like(U_active)
            S_det = np.empty_like(U_active)
            for i in range(cur_n):
                b = grads[i]
                h = np.maximum(hess[i], 0.0)
                trust = 0.85 * radii[i] / (1.0 + gcv_ratio[i])
                if self.step_mode == "newton":
                    # 对角牛顿步; 平坦方向由邻域尺度限定
                    step = -b / (h + 1.0 / max(radii[i], 1e-3))
                    nrm = np.linalg.norm(step)
                    if nrm > trust:
                        step *= trust / nrm
                else:
                    # 归一化最速下降方向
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
            # 动量只吸收被确认有效的确定性下降方向, 不随随机扰动漂移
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

            # ---- 信息增益预算分配 (默认关闭) ----
            extra = min(self.budget - fevals, M_refine + M_explore)
            if M_refine > 0 and M_explore > 0:
                n_ref = min(M_refine, (extra + 1) // 2)
                n_exp = min(M_explore, extra - n_ref)
            else:
                # 仅启用一个通道时, 把预留预算全部交给该通道, 避免浪费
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
                # 信息增益: 高温 × 模型不确定 × 与档案距离 × 停滞势
                dists = np.min(
                    np.linalg.norm(archive.x[:, None, :] - U_active[None, :, :], axis=2),
                    axis=0,
                )
                eig = temps * np.sqrt(gcvs / med_gcv + 1e-6) * np.sqrt(dists + 1e-6) * bursts
                for i in np.argsort(eig)[-n_exp:]:
                    if fevals >= self.budget:
                        break
                    if self.directed_migration and nA >= 4:
                        # 有向迁移: 从优质档案点与随机档案点的差分向量中获取跨盆地信息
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

        # ---- 尾段预算: 围绕当前最优做逐步收缩的局部精修 ----
        while fevals < self.budget:
            scale = (0.03 * (1.0 - fevals / self.budget) + 0.002) / np.sqrt(d)
            u_try = np.clip(best_u + scale * rng.standard_normal(d), 0.0, 1.0)
            y_try = evaluate(u_try)
            if y_try < best_y:
                best_y, best_u = y_try, u_try.copy()
            self.history_.append((fevals, best_y))

        # 最优解处的近邻核加权估计: 抑制单次噪声评估造成的赢家诅咒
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
