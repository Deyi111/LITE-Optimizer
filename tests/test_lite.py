"""LITE 算法单元测试。"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lite_algorithm import Archive, LITE


def sphere(x):
    return float(np.sum(x ** 2))


def test_convergence_and_reproducibility():
    r1 = LITE(budget=500, seed=42).minimize(sphere, [(-5, 5)] * 5)
    r2 = LITE(budget=500, seed=42).minimize(sphere, [(-5, 5)] * 5)
    assert r1["nfev"] == 500
    assert r1["fun"] < 1e-5
    assert r1["fun"] == r2["fun"]
    assert np.array_equal(r1["x"], r2["x"])
    assert r1["fun_smoothed"] < 1e-4


@pytest.mark.parametrize("budget", [1, 2, 5, 20, 50])
def test_small_budgets_never_exceed(budget):
    r = LITE(budget=budget, seed=0).minimize(sphere, [(-5, 5)] * 3)
    assert r["nfev"] == budget
    assert np.isfinite(r["fun"])


@pytest.mark.parametrize("kw,bounds", [
    ({"budget": 0}, [(-1, 1)]),
    ({"budget": 10}, []),
    ({"budget": 10}, [(1, 1)]),
    ({"budget": 10}, [(2, -2)]),
    ({"budget": 10}, [(np.nan, 1)]),
    ({"budget": 10, "step_mode": "unknown"}, [(-1, 1)]),
    ({"budget": 10, "temp_driver": "unknown"}, [(-1, 1)]),
    ({"budget": 10, "momentum": -0.1}, [(-1, 1)]),
    ({"budget": 10, "tau0": -1}, [(-1, 1)]),
    ({"budget": 10, "pop_size": 0}, [(-1, 1)]),
])
def test_invalid_inputs_raise(kw, bounds):
    with pytest.raises(ValueError):
        LITE(**kw).minimize(sphere, bounds)


def test_non_finite_objective_is_handled():
    def noisy_nan(x):
        return float("nan") if np.sum(x ** 2) > 8 else sphere(x)

    r = LITE(budget=300, seed=1).minimize(noisy_nan, [(-5, 5)] * 5)
    assert r["nfev"] == 300
    assert np.isfinite(r["fun"]) and np.isfinite(r["fun_smoothed"])
    assert r["fun"] < 1e-2

    r2 = LITE(budget=100, seed=1).minimize(lambda x: float("inf"), [(-5, 5)] * 3)
    assert r2["nfev"] == 100 and np.isfinite(r2["fun"])


@pytest.mark.parametrize("kw", [
    {"enable_refine": True},
    {"enable_explore": True},
    {"enable_refine": True, "enable_explore": True},
    {"step_mode": "newton"},
    {"smooth": 0.3},
    {"stagnation_boost": 3.0, "directed_migration": True},
    {"entropy_field": False},
    {"gcv_gate": False},
    {"momentum": 0.0},
    {"temp_driver": "sigma"},
    {"momentum": 0.0, "temp_driver": "sigma"},
])
def test_ablation_switches_run(kw):
    r = LITE(budget=200, seed=2, **kw).minimize(
        lambda x: float(np.sum((x - 0.3) ** 2)), [(-5, 5)] * 5
    )
    assert r["nfev"] == 200
    assert np.isfinite(r["fun"]) and r["fun"] < 1.0


def test_v4_diagnostics_and_momentum():
    r = LITE(budget=300, seed=7).minimize(sphere, [(-5, 5)] * 6)
    assert r["diagnostics"] and "mean_driver" in r["diagnostics"][0]
    assert all(np.isfinite(d["mean_driver"]) for d in r["diagnostics"])
    assert r["fun_smoothed"] < 1e-2


def test_archive_deduplication_and_averaging():
    a = Archive(resolution=1e-3)
    u = np.array([0.5, 0.2])
    assert a.add(u, 2.0) == 2.0
    assert a.add(u + 1e-5, 4.0) == pytest.approx(3.0)
    assert len(a.x) == 1
    assert a.best()[1] == pytest.approx(3.0)
    assert a.add(np.array([0.9, 0.9]), 1.0) == 1.0
    assert len(a.x) == 2
    assert a.best()[1] == pytest.approx(1.0)
