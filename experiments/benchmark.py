"""LITE 基准实验框架: 统一预算、噪声评估、收敛曲线与统计检验。"""
import os, sys, json, time, warnings
import numpy as np
from multiprocessing import Pool

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
from lite_algorithm import LITE
import cma

warnings.filterwarnings("ignore")

# ---------------- 基准函数 ----------------
def _rot_matrix(d, seed):
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((d, d))
    Q, R = np.linalg.qr(A)
    return Q * np.sign(np.diag(R))

def sphere(x): return float(np.sum(x ** 2))
def ellipsoid(x):
    d = len(x); i = np.arange(d)
    return float(np.sum((1000 ** (i / (d - 1))) * x ** 2))
def rastrigin(x):
    d = len(x)
    return float(10 * d + np.sum(x ** 2 - 10 * np.cos(2 * np.pi * x)))
def ackley(x):
    d = len(x)
    return float(-20 * np.exp(-0.2 * np.sqrt(np.mean(x ** 2)))
                 - np.exp(np.mean(np.cos(2 * np.pi * x))) + 20 + np.e)
def rosenbrock(x):
    return float(np.sum(100 * (x[1:] - x[:-1] ** 2) ** 2 + (1 - x[:-1]) ** 2))
def griewank(x):
    d = len(x); i = np.arange(1, d + 1)
    return float(np.sum(x ** 2 / 4000) - np.prod(np.cos(x / np.sqrt(i))) + 1)
def schwefel(x):
    d = len(x)
    return float(418.9829 * d - np.sum(x * np.sin(np.sqrt(np.abs(x)))))
def levy(x):
    d = len(x); w = 1 + (x - 1) / 4
    return float(np.sin(np.pi * w[0]) ** 2
                 + np.sum((w[:-1] - 1) ** 2 * (1 + 10 * np.sin(np.pi * w[:-1] + 1) ** 2))
                 + (w[-1] - 1) ** 2 * (1 + np.sin(2 * np.pi * w[-1]) ** 2))

BENCHMARKS = {
    "Sphere": (sphere, -5.12, 5.12, 0.0),
    "Ellipsoid": (ellipsoid, -5.12, 5.12, 0.0),
    "Rastrigin": (rastrigin, -5.12, 5.12, 0.0),
    "Ackley": (ackley, -32.768, 32.768, 0.0),
    "Rosenbrock": (rosenbrock, -2.048, 2.048, 0.0),
    "Griewank": (griewank, -600.0, 600.0, 0.0),
    "Schwefel": (schwefel, -500.0, 500.0, 0.0),
    "Levy": (levy, -10.0, 10.0, 0.0),
}

def make_func(name, d, noise_sigma=0.0, heavy_tail=False, seed=0, rotate=False, shift=False):
    f, lo, hi, _ = BENCHMARKS[name]
    rng = np.random.default_rng(seed + 777)
    Q = _rot_matrix(d, seed + 11) if rotate else np.eye(d)
    shift_vec = rng.uniform(0.15 * lo, 0.15 * hi, d) if shift else np.zeros(d)
    scale = (hi - lo) / 2

    def true_f(x):
        y = Q @ (x - shift_vec)
        return f(y)

    def noisy_f(x):
        val = true_f(x)
        if noise_sigma > 0:
            if heavy_tail:
                eps = noise_sigma * scale * rng.standard_t(df=3) / np.sqrt(3)
            else:
                eps = noise_sigma * scale * rng.standard_normal()
            return val + eps
        return val

    return noisy_f, true_f, (np.full(d, lo, dtype=float), np.full(d, hi, dtype=float))


# ---------------- 评估包装器 ----------------
class Counter:
    def __init__(self, f, true_f, budget, checkpoints):
        self.f, self.true_f = f, true_f
        self.budget = budget
        self.checkpoints = checkpoints
        self.nfev = 0
        self.best_true = np.inf
        self.curve = []
        self._cp = 0

    def __call__(self, x):
        y = self.f(x)
        self.nfev += 1
        t = self.true_f(x)
        if t < self.best_true:
            self.best_true = t
        while self._cp < len(self.checkpoints) and self.nfev >= self.checkpoints[self._cp]:
            self.curve.append(self.best_true)
            self._cp += 1
        return y


# ---------------- 基线算法 ----------------
def run_rs(f, d, lo, hi, budget, seed):
    rng = np.random.default_rng(seed)
    best = np.inf
    for _ in range(budget):
        y = f(lo + (hi - lo) * rng.random(d))
        if y < best: best = y
    return best

def run_pso(f, d, lo, hi, budget, seed):
    rng = np.random.default_rng(seed)
    N = max(20, min(60, 4 * d))
    w0, w1, c1, c2 = 0.9, 0.4, 2.0, 2.0
    X = lo + (hi - lo) * rng.random((N, d))
    V = (hi - lo) * (rng.random((N, d)) - 0.5) * 0.2
    pbest = X.copy(); pval = np.array([f(x) for x in X])
    g = int(np.argmin(pval)); gbest = pbest[g].copy(); gval = pval[g]
    while f.nfev < budget:
        w = w0 - (w0 - w1) * f.nfev / budget
        r1 = rng.random((N, d)); r2 = rng.random((N, d))
        V = w * V + c1 * r1 * (pbest - X) + c2 * r2 * (gbest - X)
        V = np.clip(V, -0.2 * (hi - lo), 0.2 * (hi - lo))
        X = np.clip(X + V, lo, hi)
        for i in range(N):
            if f.nfev >= budget: break
            val = f(X[i])
            if val < pval[i]:
                pval[i], pbest[i] = val, X[i].copy()
                if val < gval:
                    gval, gbest = val, X[i].copy()
    return gval

def run_de(f, d, lo, hi, budget, seed):
    """标准 DE/rand/1/bin，精确控制评估次数。"""
    rng = np.random.default_rng(seed)
    N = max(20, min(80, 8 * d))
    F, CR = 0.6, 0.9
    X = lo + (hi - lo) * rng.random((N, d))
    val = np.array([f(x) for x in X])
    while f.nfev < budget:
        for i in range(N):
            if f.nfev >= budget: break
            idx = [j for j in range(N) if j != i]
            a, b, c = rng.choice(idx, 3, replace=False)
            mutant = X[a] + F * (X[b] - X[c])
            mutant = np.clip(mutant, lo, hi)
            mask = rng.random(d) < CR
            mask[rng.integers(d)] = True
            trial = np.where(mask, mutant, X[i])
            vt = f(trial)
            if vt <= val[i]:
                X[i], val[i] = trial, vt
    return float(np.min(val))

def run_cma(f, d, lo, hi, budget, seed):
    center = 0.5 * (lo + hi)
    sigma0 = float(0.25 * np.mean(hi - lo))
    es = cma.CMAEvolutionStrategy(
        center.tolist(), sigma0,
        {"seed": int(seed), "popsize": max(6, min(40, 4 + int(3 * np.log(d)))),
         "bounds": [[float(v) for v in lo], [float(v) for v in hi]], "verbose": -9, "tolfun": 1e-14}
    )
    while f.nfev + es.popsize <= budget:
        if es.stop(): break
        X = es.ask()
        vals = [f(x) for x in X]
        es.tell(X, vals)
    return es.result.fbest

def run_sa(f, d, lo, hi, budget, seed):
    rng = np.random.default_rng(seed)
    x = lo + (hi - lo) * rng.random(d)
    val = f(x); best = val
    T0 = max(1.0, abs(val) * 0.1)
    for t in range(budget):
        if f.nfev >= budget: break
        frac = (t + 1) / budget
        T = T0 * (0.001 / T0) ** frac
        scale = (hi - lo) * (0.3 * (1 - frac) + 0.005)
        y = np.clip(x + scale * rng.standard_normal(d) / np.sqrt(d), lo, hi)
        vy = f(y)
        if vy < val or rng.random() < np.exp(-(vy - val) / max(T, 1e-12)):
            x, val = y, vy
            if val < best: best = val
    return best

def run_lite(f, d, lo, hi, budget, seed, **kw):
    kw = {k: v for k, v in kw.items() if not k.startswith("__")}
    if kw.get("_no_explore"):
        kw["enable_explore"] = False
    if kw.get("_no_refine"):
        kw["enable_refine"] = False
    kw = {k: v for k, v in kw.items() if not k.startswith("_")}
    bounds = np.column_stack([lo, hi])
    res = LITE(budget=budget, seed=int(seed), **kw).minimize(f, bounds)
    return res["fun"]

ALGOS = {
    "RS": run_rs, "PSO": run_pso, "DE": run_de,
    "CMA-ES": run_cma, "SA": run_sa, "LITE": run_lite,
}

def one_task(args):
    name, d, algo, seed, budget, noise, heavy, rotate, shift, lite_kw = args
    f, true_f, (lo, hi) = make_func(name, d, noise, heavy, seed=seed, rotate=rotate, shift=shift)
    cps = np.unique(np.linspace(max(1, budget // 20), budget, 20).astype(int))
    c = Counter(f, true_f, budget, cps)
    t0 = time.time()
    try:
        ALGOS[algo](c, d, lo, hi, budget, seed, **lite_kw)
    except Exception as e:
        return {"error": f"{algo} on {name} d={d} seed={seed}: {e}"}
    return {
        "func": name, "dim": d, "algo": lite_kw.get("__variant__", algo), "seed": seed,
        "budget": budget, "noise": noise, "heavy": heavy, "rotate": rotate, "shift": shift,
        "final": float(c.best_true), "curve": c.curve, "checkpoints": cps.tolist(),
        "nfev": c.nfev, "time": time.time() - t0,
    }


def build_tasks(scenario, seeds=10, lite_kw=None):
    lite_kw = lite_kw or {}
    tasks = []
    if scenario == "main":
        # 10维 & 30维, 8个函数, 预算 2000/4000
        for d, budget in [(10, 2000), (30, 4000)]:
            for name in BENCHMARKS:
                for algo in ALGOS:
                    for seed in range(seeds):
                        tasks.append((name, d, algo, 1000 + seed, budget, 0.0, False, False, False, lite_kw))
    elif scenario == "hard":
        # 旋转+平移, d=20, 预算 4000
        for name in BENCHMARKS:
            for algo in ALGOS:
                for seed in range(seeds):
                    tasks.append((name, 20, algo, 2000 + seed, 4000, 0.0, False, True, True, lite_kw))
    elif scenario == "noise":
        # 高斯噪声 + 重尾噪声, d=10, 预算 2000
        for name in ["Sphere", "Rastrigin", "Ackley", "Rosenbrock", "Griewank", "Levy"]:
            for noise, heavy in [(0.03, False), (0.03, True)]:
                for algo in ALGOS:
                    for seed in range(seeds):
                        tasks.append((name, 10, algo, 3000 + seed, 2000, noise, heavy, False, False, lite_kw))
    elif scenario == "ablation":
        # 组件消融: 逐项关闭核心机制 + 两个被证伪的候选设计
        variants = {
            "LITE-v4": {},
            "LITE-no-momentum": {"momentum": 0.0},
            "LITE-sigma-temp": {"temp_driver": "sigma"},
            "LITE-no-entropy": {"entropy_field": False},
            "LITE-no-gcv": {"gcv_gate": False},
            "LITE-v2-complex": {"stagnation_boost": 3.0, "directed_migration": True,
                                "enable_explore": True, "enable_refine": True},
            "LITE-newton-step": {"step_mode": "newton"},
            "LITE-kernel-smooth": {"smooth": 0.3},
            "LITE-k2d": {"neighbor_factor": 2.0},
            "LITE-k1d": {"neighbor_factor": 1.0},
        }
        for name in ["Rastrigin", "Ackley", "Griewank", "Schwefel", "Rosenbrock", "Sphere", "Levy", "Ellipsoid"]:
            for d, budget in [(10, 2000), (20, 3000)]:
                for vname, kw in variants.items():
                    for seed in range(seeds):
                        tasks.append((name, d, "LITE", 4000 + seed, budget, 0.0, False, False, False, {"__variant__": vname, **kw}))
    return tasks


if __name__ == "__main__":
    scenario = sys.argv[1] if len(sys.argv) > 1 else "main"
    seeds = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    tasks = build_tasks(scenario, seeds)
    print(f"[{scenario}] tasks={len(tasks)}", flush=True)
    t0 = time.time()
    with Pool(min(os.cpu_count() or 4, 12)) as pool:
        results = pool.map(one_task, tasks, chunksize=4)
    errs = [r["error"] for r in results if "error" in r]
    if errs:
        print("ERRORS:", errs[:5])
    ok = [r for r in results if "error" not in r]
    out = os.path.join(REPO_ROOT, "results", f"res_{scenario}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as fp:
        json.dump(ok, fp)
    print(f"done {len(ok)} results in {time.time()-t0:.1f}s -> {out}", flush=True)
