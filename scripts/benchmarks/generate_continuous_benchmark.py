#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy>=1.24.0",
#   "pandas>=2.0.0",
#   "scipy>=1.10.0",
# ]
# ///
"""Deterministic generator for the continuous black-box optimization benchmark.

Runs 6 real stochastic derivative-free optimizers under an identical evaluation
budget (2,000 objective evaluations in D=10 dimensions) across 15 classic
shifted continuous benchmark functions and 30 independent runs (5,400 rows
covering ``best_fitness`` and ``runtime_ms``).

The generated CSV is already pre-packaged in ``saes.datasets.load_continuous_blackbox()``.
To regenerate it from scratch:

    uv run scripts/benchmarks/generate_continuous_benchmark.py
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize

DIM = 10
MAX_EVALS = 2000
N_RUNS = 30
BOUNDS_LO = -5.0
BOUNDS_HI = 5.0


class BudgetExhaustedError(Exception):
    """Internal signal raised when an optimizer reaches its evaluation budget."""


class BudgetedObjective:
    """Wrapper tracking exact function evaluations and best-so-far objective."""

    def __init__(self, fn: Callable[[np.ndarray], float], max_evals: int) -> None:
        self.fn = fn
        self.max_evals = max_evals
        self.evals = 0
        self.best = float("inf")

    def __call__(self, x: np.ndarray) -> float:
        if self.evals >= self.max_evals:
            raise BudgetExhaustedError
        arr = np.clip(np.asarray(x, dtype=float), BOUNDS_LO, BOUNDS_HI)
        val = float(self.fn(arr))
        self.evals += 1
        if val < self.best:
            self.best = val
        return val


def _make_shifted_functions(dim: int = DIM) -> list[tuple[str, Callable[[np.ndarray], float]]]:
    """Build 15 shifted non-origin-centered D-dimensional benchmark functions (minimum = 0)."""
    rng = np.random.default_rng(20250101)
    shifts = {idx: rng.uniform(-1.5, 1.5, size=dim) for idx in range(15)}

    def sphere(x: np.ndarray) -> float:
        z = x - shifts[0]
        return float(np.sum(z**2))

    def ellipsoid(x: np.ndarray) -> float:
        z = x - shifts[1]
        weights = 10.0 ** (4.0 * np.arange(dim) / max(dim - 1, 1))
        return float(np.sum(weights * z**2))

    def bent_cigar(x: np.ndarray) -> float:
        z = x - shifts[2]
        return float(z[0] ** 2 + 1e4 * np.sum(z[1:] ** 2))

    def discus(x: np.ndarray) -> float:
        z = x - shifts[3]
        return float(1e4 * z[0] ** 2 + np.sum(z[1:] ** 2))

    def zakharov(x: np.ndarray) -> float:
        z = x - shifts[4]
        s1 = float(np.sum(z**2))
        s2 = float(np.sum(0.5 * np.arange(1, dim + 1) * z))
        return s1 + s2**2 + s2**4

    def rosenbrock(x: np.ndarray) -> float:
        z = (x - shifts[5]) + 1.0
        return float(np.sum(100.0 * (z[1:] - z[:-1] ** 2) ** 2 + (1.0 - z[:-1]) ** 2))

    def dixon_price(x: np.ndarray) -> float:
        idx = np.arange(1, dim + 1, dtype=float)
        opt = 2.0 ** (-(2.0**idx - 2.0) / (2.0**idx))
        z = (x - shifts[6]) + opt
        term1 = (z[0] - 1.0) ** 2
        term2 = np.sum(idx[1:] * (2.0 * z[1:] ** 2 - z[:-1]) ** 2)
        return float(term1 + term2)

    def rastrigin(x: np.ndarray) -> float:
        z = x - shifts[7]
        return float(10.0 * dim + np.sum(z**2 - 10.0 * np.cos(2.0 * np.pi * z)))

    def ackley(x: np.ndarray) -> float:
        z = x - shifts[8]
        t1 = -20.0 * np.exp(-0.2 * np.sqrt(np.mean(z**2)))
        t2 = -np.exp(np.mean(np.cos(2.0 * np.pi * z)))
        return float(max(0.0, t1 + t2 + 20.0 + np.e))

    def griewank(x: np.ndarray) -> float:
        z = (x - shifts[9]) * 5.0
        s = float(np.sum(z**2) / 4000.0)
        p = float(np.prod(np.cos(z / np.sqrt(np.arange(1, dim + 1)))))
        return max(0.0, s - p + 1.0)

    def levy(x: np.ndarray) -> float:
        z = (x - shifts[10]) + 1.0
        w = 1.0 + (z - 1.0) / 4.0
        term1 = np.sin(np.pi * w[0]) ** 2
        term2 = np.sum((w[:-1] - 1.0) ** 2 * (1.0 + 10.0 * np.sin(np.pi * w[:-1] + 1.0) ** 2))
        term3 = (w[-1] - 1.0) ** 2 * (1.0 + np.sin(2.0 * np.pi * w[-1]) ** 2)
        return float(term1 + term2 + term3)

    def schwefel_222(x: np.ndarray) -> float:
        z = np.abs(x - shifts[11])
        return float(np.sum(z) + np.prod(z))

    def alpine1(x: np.ndarray) -> float:
        z = x - shifts[12]
        return float(np.sum(np.abs(z * np.sin(z) + 0.1 * z)))

    def styblinski_tang(x: np.ndarray) -> float:
        opt = -2.903534027771177
        z = (x - shifts[13]) + opt
        raw = 0.5 * float(np.sum(z**4 - 16.0 * z**2 + 5.0 * z))
        return max(0.0, raw + 39.16616570377142 * dim)

    def salomon(x: np.ndarray) -> float:
        z = x - shifts[14]
        norm = float(np.linalg.norm(z))
        return float(1.0 - np.cos(2.0 * np.pi * norm) + 0.1 * norm)

    return [
        ("Sphere", sphere),
        ("Ellipsoid", ellipsoid),
        ("BentCigar", bent_cigar),
        ("Discus", discus),
        ("Zakharov", zakharov),
        ("Rosenbrock", rosenbrock),
        ("DixonPrice", dixon_price),
        ("Rastrigin", rastrigin),
        ("Ackley", ackley),
        ("Griewank", griewank),
        ("Levy", levy),
        ("Schwefel222", schwefel_222),
        ("Alpine1", alpine1),
        ("StyblinskiTang", styblinski_tang),
        ("Salomon", salomon),
    ]


def _run_de(obj: BudgetedObjective, seed: int) -> None:
    bounds = [(BOUNDS_LO, BOUNDS_HI)] * DIM
    try:
        optimize.differential_evolution(
            obj,
            bounds=bounds,
            strategy="best1bin",
            popsize=4,
            maxiter=60,
            tol=0.0,
            polish=False,
            seed=seed,
        )
    except BudgetExhaustedError:
        pass


def _run_dual_annealing(obj: BudgetedObjective, seed: int) -> None:
    bounds = [(BOUNDS_LO, BOUNDS_HI)] * DIM
    try:
        optimize.dual_annealing(
            obj,
            bounds=bounds,
            maxfun=MAX_EVALS,
            maxiter=500,
            no_local_search=False,
            seed=seed,
        )
    except BudgetExhaustedError:
        pass


def _run_pso(obj: BudgetedObjective, seed: int) -> None:
    rng = np.random.default_rng(seed)
    n_particles = 25
    n_iters = MAX_EVALS // n_particles
    pos = rng.uniform(BOUNDS_LO, BOUNDS_HI, size=(n_particles, DIM))
    vel = rng.uniform(-1.0, 1.0, size=(n_particles, DIM))
    pbest = pos.copy()
    pbest_val = np.full(n_particles, float("inf"))
    gbest = pos[0].copy()
    gbest_val = float("inf")

    try:
        for it in range(n_iters):
            w = 0.78 - 0.38 * (it / max(n_iters - 1, 1))
            for i in range(n_particles):
                val = obj(pos[i])
                if val < pbest_val[i]:
                    pbest_val[i] = val
                    pbest[i] = pos[i].copy()
                if val < gbest_val:
                    gbest_val = val
                    gbest = pos[i].copy()
            r1 = rng.random((n_particles, DIM))
            r2 = rng.random((n_particles, DIM))
            vel = w * vel + 1.49 * r1 * (pbest - pos) + 1.49 * r2 * (gbest - pos)
            vel = np.clip(vel, -2.5, 2.5)
            pos = np.clip(pos + vel, BOUNDS_LO, BOUNDS_HI)
    except BudgetExhaustedError:
        pass


def _run_es(obj: BudgetedObjective, seed: int) -> None:
    """Isotropic self-adaptive (10+20)-Evolution Strategy."""
    rng = np.random.default_rng(seed)
    mu, lam = 10, 20
    tau = 1.0 / np.sqrt(2.0 * DIM)
    parents = rng.uniform(BOUNDS_LO, BOUNDS_HI, size=(mu, DIM))
    sigmas = np.full(mu, 1.5)
    try:
        parent_fit = np.array([obj(p) for p in parents])
        while obj.evals < MAX_EVALS:
            offspring = np.empty((lam, DIM))
            off_sigmas = np.empty(lam)
            off_fit = np.empty(lam)
            for k in range(lam):
                p_idx = int(rng.integers(0, mu))
                sigma = float(np.clip(sigmas[p_idx] * np.exp(tau * rng.normal()), 1e-5, 3.0))
                child = np.clip(parents[p_idx] + sigma * rng.normal(size=DIM), BOUNDS_LO, BOUNDS_HI)
                offspring[k] = child
                off_sigmas[k] = sigma
                off_fit[k] = obj(child)
            all_x = np.vstack([parents, offspring])
            all_s = np.concatenate([sigmas, off_sigmas])
            all_f = np.concatenate([parent_fit, off_fit])
            order = np.argsort(all_f)[:mu]
            parents = all_x[order]
            sigmas = all_s[order]
            parent_fit = all_f[order]
    except BudgetExhaustedError:
        pass


def _run_powell_restarts(obj: BudgetedObjective, seed: int) -> None:
    rng = np.random.default_rng(seed)
    bounds = [(BOUNDS_LO, BOUNDS_HI)] * DIM
    try:
        while obj.evals < MAX_EVALS:
            x0 = rng.uniform(BOUNDS_LO, BOUNDS_HI, size=DIM)
            remaining = MAX_EVALS - obj.evals
            if remaining <= 2:
                break
            optimize.minimize(
                obj,
                x0,
                method="Powell",
                bounds=bounds,
                options={"maxfev": min(remaining, 700), "ftol": 1e-8, "xtol": 1e-8},
            )
    except BudgetExhaustedError:
        pass


def _run_nelder_mead_restarts(obj: BudgetedObjective, seed: int) -> None:
    rng = np.random.default_rng(seed)
    try:
        while obj.evals < MAX_EVALS:
            x0 = rng.uniform(BOUNDS_LO, BOUNDS_HI, size=DIM)
            remaining = MAX_EVALS - obj.evals
            if remaining <= 2:
                break
            optimize.minimize(
                obj,
                x0,
                method="Nelder-Mead",
                options={"maxfev": min(remaining, 500), "xatol": 1e-6, "fatol": 1e-6},
            )
    except BudgetExhaustedError:
        pass


OPTIMIZERS: list[tuple[str, Callable[[BudgetedObjective, int], None]]] = [
    ("DE", _run_de),
    ("DualAnnealing", _run_dual_annealing),
    ("PSO", _run_pso),
    ("ES_10_20", _run_es),
    ("PowellRestarts", _run_powell_restarts),
    ("NelderMeadRestarts", _run_nelder_mead_restarts),
]


def generate_dataset(output_path: Path, n_runs: int = N_RUNS) -> pd.DataFrame:
    """Run all optimizers across all 15 continuous functions and write canonical CSV."""
    functions = _make_shifted_functions(DIM)
    rows: list[dict[str, object]] = []

    for fn_idx, (fn_name, fn) in enumerate(functions):
        for alg_idx, (alg_name, runner) in enumerate(OPTIMIZERS):
            for run_id in range(n_runs):
                seed = 100_000 + fn_idx * 1000 + alg_idx * 100 + run_id
                obj = BudgetedObjective(fn, MAX_EVALS)
                t0 = time.perf_counter()
                runner(obj, seed)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                rows.append(
                    {
                        "algorithm": alg_name,
                        "instance": fn_name,
                        "metric": "best_fitness",
                        "run_id": run_id,
                        "value": round(float(obj.best), 10),
                        "maximize": False,
                    }
                )
                rows.append(
                    {
                        "algorithm": alg_name,
                        "instance": fn_name,
                        "metric": "runtime_ms",
                        "run_id": run_id,
                        "value": round(float(elapsed_ms), 4),
                        "maximize": False,
                    }
                )

    df = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False, lineterminator="\n")
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate SAES continuous black-box benchmark CSV.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "src" / "saes" / "data" / "continuous_blackbox_benchmark.csv",
    )
    parser.add_argument("--runs", type=int, default=N_RUNS)
    args = parser.parse_args()
    t0 = time.perf_counter()
    df = generate_dataset(args.output, n_runs=args.runs)
    print(f"Generated {len(df)} rows at {args.output} in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
