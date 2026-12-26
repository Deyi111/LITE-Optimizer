"""LITE 最小示例：无噪与带噪声黑箱优化。"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lite_algorithm import LITE


def main():
    bounds = [(-5.0, 5.0)] * 10
    target = np.full(10, 0.3)

    # 1. 无噪声
    f = lambda x: float(np.sum((x - target) ** 2))
    res = LITE(budget=2000, seed=42).minimize(f, bounds)
    print("无噪声:")
    print(f"  fun={res['fun']:.3e}  fun_smoothed={res['fun_smoothed']:.3e}  nfev={res['nfev']}")

    # 2. 带高斯噪声（每次评估有随机扰动）
    rng = np.random.default_rng(0)
    def noisy_f(x):
        return float(np.sum((x - target) ** 2) + rng.normal(0.0, 0.05))

    res_n = LITE(budget=2000, seed=42).minimize(noisy_f, bounds)
    true_opt = float(np.sum((res_n["x_smoothed"] - target) ** 2))
    print("带高斯噪声 (sigma=0.05):")
    print(f"  单次最优观测 fun={res_n['fun']:.4f}（含噪声下凹）")
    print(f"  档案平滑解 fun_smoothed={res_n['fun_smoothed']:.4f}")
    print(f"  档案平滑解的真实目标值={true_opt:.4f}")


if __name__ == "__main__":
    main()
