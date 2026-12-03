#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy>=1.26",
#   "pandas>=2.2",
# ]
# ///
"""Deterministic provenance generator for SAES Pareto plugin bundled front collections.

Runs three canonical multi-objective evolutionary algorithms (NSGA-II, MOEA/D, SPEA2)
implemented in pure NumPy on genuine continuous decision spaces under equal evaluation
budgets across independent random seeds, saving non-dominated approximation fronts
alongside exact analytical reference fronts into ``src/saes/plugins/pareto/data/``.

Generated bundled collections:
1. ``zdt_biobjective_fronts.csv`` (2D):
   - Problems: ZDT1 (convex, D=30) and ZDT3 (5-segment disconnected, D=30)
   - Algorithms: NSGA-II, MOEA/D (Tchebycheff), SPEA2
   - Runs: 15 independent seeds per algorithm (60 population × 120 generations = 7,200 evals)
   - Reference fronts: exact 200-point analytical fronts (algorithm == "Reference")

2. ``dtlz_triobjective_fronts.csv`` (3D):
   - Problems: DTLZ2 (spherical concave, m=3, D=12) and DTLZ7 (disconnected 4-region, m=3, D=22)
   - Algorithms: NSGA-II, MOEA/D (Tchebycheff + Das-Dennis weights), SPEA2
   - Runs: 12 independent seeds per algorithm (66 population × 120 generations = 7,920 evals)
   - Reference fronts: exact analytical 3D reference fronts (algorithm == "Reference")
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "src" / "saes" / "plugins" / "pareto" / "data"


# ---------------------------------------------------------------------------
# Benchmark Problem Definitions (Exact Analytical Formulations)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MOOProblem:
    name: str
    n_var: int
    n_obj: int
    evaluate: Callable[[np.ndarray], np.ndarray]
    reference_front: Callable[[], np.ndarray]


def eval_zdt1(x: np.ndarray) -> np.ndarray:
    f1 = x[:, 0]
    g = 1.0 + 9.0 * np.mean(x[:, 1:], axis=1)
    f2 = g * (1.0 - np.sqrt(np.clip(f1 / g, 0.0, None)))
    return np.column_stack([f1, f2])


def ref_zdt1(n_points: int = 200) -> np.ndarray:
    f1 = np.linspace(0.0, 1.0, n_points)
    f2 = 1.0 - np.sqrt(f1)
    return np.column_stack([f1, f2])


def eval_zdt3(x: np.ndarray) -> np.ndarray:
    f1 = x[:, 0]
    g = 1.0 + 9.0 * np.mean(x[:, 1:], axis=1)
    ratio = np.clip(f1 / g, 0.0, None)
    f2 = g * (1.0 - np.sqrt(ratio) - ratio * np.sin(10.0 * math.pi * f1))
    return np.column_stack([f1, f2])


def ref_zdt3(n_points: int = 200) -> np.ndarray:
    f1 = np.linspace(0.0, 1.0, 4000)
    f2 = 1.0 - np.sqrt(f1) - f1 * np.sin(10.0 * math.pi * f1)
    pts = np.column_stack([f1, f2])
    nd = pts[nondominated_mask(pts)]
    nd = nd[np.argsort(nd[:, 0])]
    idx = np.linspace(0, len(nd) - 1, n_points, dtype=int)
    return nd[idx]


def eval_dtlz2(x: np.ndarray) -> np.ndarray:
    g = np.sum((x[:, 2:] - 0.5) ** 2, axis=1)
    t0 = 0.5 * math.pi * x[:, 0]
    t1 = 0.5 * math.pi * x[:, 1]
    one_p_g = 1.0 + g
    f1 = one_p_g * np.cos(t0) * np.cos(t1)
    f2 = one_p_g * np.cos(t0) * np.sin(t1)
    f3 = one_p_g * np.sin(t0)
    return np.column_stack([f1, f2, f3])


def das_dennis_3d(divisions: int) -> np.ndarray:
    pts: list[tuple[float, float, float]] = []
    for i in range(divisions + 1):
        for j in range(divisions + 1 - i):
            k = divisions - i - j
            pts.append((i / divisions, j / divisions, k / divisions))
    return np.asarray(pts, dtype=np.float64)


def ref_dtlz2(divisions: int = 19) -> np.ndarray:
    w = das_dennis_3d(divisions)
    norms = np.linalg.norm(w, axis=1, keepdims=True)
    return w / norms


def eval_dtlz7(x: np.ndarray) -> np.ndarray:
    f1 = x[:, 0]
    f2 = x[:, 1]
    g = 1.0 + 9.0 * np.mean(x[:, 2:], axis=1)
    one_p_g = 1.0 + g
    h = 3.0 - (
        (f1 / one_p_g) * (1.0 + np.sin(3.0 * math.pi * f1))
        + (f2 / one_p_g) * (1.0 + np.sin(3.0 * math.pi * f2))
    )
    f3 = one_p_g * h
    return np.column_stack([f1, f2, f3])


def ref_dtlz7(n_points: int = 220) -> np.ndarray:
    grid = np.linspace(0.0, 1.0, 90)
    g1, g2 = np.meshgrid(grid, grid)
    f1 = g1.ravel()
    f2 = g2.ravel()
    one_p_g = 2.0
    h = 3.0 - (
        (f1 / one_p_g) * (1.0 + np.sin(3.0 * math.pi * f1))
        + (f2 / one_p_g) * (1.0 + np.sin(3.0 * math.pi * f2))
    )
    f3 = one_p_g * h
    pts = np.column_stack([f1, f2, f3])
    nd = pts[nondominated_mask(pts)]
    order = np.lexsort((nd[:, 2], nd[:, 1], nd[:, 0]))
    nd = nd[order]
    if len(nd) > n_points:
        idx = np.linspace(0, len(nd) - 1, n_points, dtype=int)
        nd = nd[idx]
    return nd


# ---------------------------------------------------------------------------
# Dominance, Sorting, Variation Operators (SBX + Polynomial Mutation)
# ---------------------------------------------------------------------------


def nondominated_mask(obj: np.ndarray) -> np.ndarray:
    n = obj.shape[0]
    if n == 0:
        return np.zeros(0, dtype=bool)
    if n <= 1500:
        le = np.all(obj[:, None, :] <= obj[None, :, :], axis=2)
        lt = np.any(obj[:, None, :] < obj[None, :, :], axis=2)
        dom = le & lt
        return ~np.any(dom, axis=0)
    mask = np.ones(n, dtype=bool)
    chunk = 500
    for start in range(0, n, chunk):
        end = min(n, start + chunk)
        block = obj[start:end]
        le = np.all(obj[:, None, :] <= block[None, :, :], axis=2)
        lt = np.any(obj[:, None, :] < block[None, :, :], axis=2)
        mask[start:end] = ~np.any(le & lt, axis=0)
    return mask


def fast_nondominated_sort(obj: np.ndarray) -> tuple[list[np.ndarray], np.ndarray]:
    n = obj.shape[0]
    le = np.all(obj[:, None, :] <= obj[None, :, :], axis=2)
    lt = np.any(obj[:, None, :] < obj[None, :, :], axis=2)
    dom = le & lt

    dom_count = dom.sum(axis=0).astype(int)
    ranks = np.full(n, -1, dtype=int)
    fronts: list[np.ndarray] = []

    current = np.where(dom_count == 0)[0]
    rank = 0
    while current.size > 0:
        fronts.append(current)
        ranks[current] = rank
        dec = dom[current].sum(axis=0)
        dom_count -= dec
        dom_count[current] = -1
        current = np.where(dom_count == 0)[0]
        rank += 1
    return fronts, ranks


def crowding_distance(obj: np.ndarray, front: np.ndarray) -> np.ndarray:
    k = front.size
    if k == 0:
        return np.zeros(0, dtype=np.float64)
    if k <= 2:
        return np.full(k, np.inf, dtype=np.float64)
    dist = np.zeros(k, dtype=np.float64)
    sub = obj[front]
    for m in range(sub.shape[1]):
        order = np.argsort(sub[:, m])
        dist[order[0]] = np.inf
        dist[order[-1]] = np.inf
        span = sub[order[-1], m] - sub[order[0], m]
        if span > 1e-12:
            dist[order[1:-1]] += (sub[order[2:], m] - sub[order[:-2], m]) / span
    return dist


def sbx_crossover(
    p1: np.ndarray,
    p2: np.ndarray,
    rng: np.random.Generator,
    prob: float = 0.9,
    eta: float = 20.0,
) -> tuple[np.ndarray, np.ndarray]:
    n_pairs, _ = p1.shape
    c1 = p1.copy()
    c2 = p2.copy()
    do_cx = rng.random(n_pairs) < prob
    if not np.any(do_cx):
        return c1, c2

    x1 = np.minimum(p1[do_cx], p2[do_cx])
    x2 = np.maximum(p1[do_cx], p2[do_cx])
    diff = x2 - x1
    active = (diff > 1e-12) & (rng.random(x1.shape) <= 0.5)

    if np.any(active):
        y1 = x1[active]
        y2 = x2[active]
        d = diff[active]
        u = rng.random(y1.shape)

        beta = 1.0 + (2.0 * y1 / d)
        alpha = 2.0 - beta ** (-(eta + 1.0))
        betaq = np.where(
            u <= 1.0 / alpha,
            (u * alpha) ** (1.0 / (eta + 1.0)),
            (1.0 / np.clip(2.0 - u * alpha, 1e-12, None)) ** (1.0 / (eta + 1.0)),
        )
        ch1 = 0.5 * ((y1 + y2) - betaq * d)

        beta2 = 1.0 + (2.0 * (1.0 - y2) / d)
        alpha2 = 2.0 - beta2 ** (-(eta + 1.0))
        betaq2 = np.where(
            u <= 1.0 / alpha2,
            (u * alpha2) ** (1.0 / (eta + 1.0)),
            (1.0 / np.clip(2.0 - u * alpha2, 1e-12, None)) ** (1.0 / (eta + 1.0)),
        )
        ch2 = 0.5 * ((y1 + y2) + betaq2 * d)

        swap = rng.random(y1.shape) < 0.5
        out1 = np.clip(np.where(swap, ch2, ch1), 0.0, 1.0)
        out2 = np.clip(np.where(swap, ch1, ch2), 0.0, 1.0)

        tmp1 = c1[do_cx]
        tmp2 = c2[do_cx]
        tmp1[active] = out1
        tmp2[active] = out2
        c1[do_cx] = tmp1
        c2[do_cx] = tmp2
    return c1, c2


def polynomial_mutation(
    x: np.ndarray,
    rng: np.random.Generator,
    prob: float | None = None,
    eta: float = 20.0,
) -> np.ndarray:
    out = x.copy()
    n_var = x.shape[1]
    pm = (1.0 / n_var) if prob is None else prob
    mask = rng.random(x.shape) < pm
    if not np.any(mask):
        return out
    y = out[mask]
    delta1 = y
    delta2 = 1.0 - y
    u = rng.random(y.shape)
    mut_pow = 1.0 / (eta + 1.0)

    lo = u < 0.5
    xy_lo = 1.0 - delta1
    val_lo = 2.0 * u + (1.0 - 2.0 * u) * (xy_lo ** (eta + 1.0))
    dq_lo = (np.clip(val_lo, 0.0, None) ** mut_pow) - 1.0

    xy_hi = 1.0 - delta2
    val_hi = 2.0 * (1.0 - u) + 2.0 * (u - 0.5) * (xy_hi ** (eta + 1.0))
    dq_hi = 1.0 - (np.clip(val_hi, 0.0, None) ** mut_pow)

    dq = np.where(lo, dq_lo, dq_hi)
    out[mask] = np.clip(y + dq, 0.0, 1.0)
    return out


# ---------------------------------------------------------------------------
# Canonical MOEA Implementations
# ---------------------------------------------------------------------------


def run_nsga2(problem: MOOProblem, pop_size: int, n_gen: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    pop_x = rng.random((pop_size, problem.n_var))
    pop_f = problem.evaluate(pop_x)
    fronts, ranks = fast_nondominated_sort(pop_f)
    cd = np.zeros(pop_size, dtype=np.float64)
    for fr in fronts:
        cd[fr] = crowding_distance(pop_f, fr)

    for _ in range(n_gen):
        n_pairs = (pop_size + 1) // 2
        idx_a = rng.integers(0, pop_size, size=2 * n_pairs)
        idx_b = rng.integers(0, pop_size, size=2 * n_pairs)
        win_a = (ranks[idx_a] < ranks[idx_b]) | ((ranks[idx_a] == ranks[idx_b]) & (cd[idx_a] >= cd[idx_b]))
        parents = np.where(win_a, idx_a, idx_b)
        c1, c2 = sbx_crossover(pop_x[parents[:n_pairs]], pop_x[parents[n_pairs:]], rng, prob=0.9, eta=20.0)
        off_x = np.vstack([c1, c2])[:pop_size]
        off_x = polynomial_mutation(off_x, rng, prob=1.0 / problem.n_var, eta=20.0)
        off_f = problem.evaluate(off_x)

        comb_x = np.vstack([pop_x, off_x])
        comb_f = np.vstack([pop_f, off_f])
        fronts, _ = fast_nondominated_sort(comb_f)

        next_idx: list[int] = []
        next_ranks: list[int] = []
        next_cd: list[float] = []
        for r, fr in enumerate(fronts):
            d = crowding_distance(comb_f, fr)
            if len(next_idx) + fr.size <= pop_size:
                next_idx.extend(fr.tolist())
                next_ranks.extend([r] * fr.size)
                next_cd.extend(d.tolist())
            else:
                rem = pop_size - len(next_idx)
                order = np.argsort(-d)[:rem]
                next_idx.extend(fr[order].tolist())
                next_ranks.extend([r] * rem)
                next_cd.extend(d[order].tolist())
                break
        pop_x = comb_x[next_idx]
        pop_f = comb_f[next_idx]
        ranks = np.asarray(next_ranks, dtype=int)
        cd = np.asarray(next_cd, dtype=np.float64)

    return pop_f[nondominated_mask(pop_f)]


def run_spea2(problem: MOOProblem, pop_size: int, n_gen: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    pop_x = rng.random((pop_size, problem.n_var))
    pop_f = problem.evaluate(pop_x)
    arch_x = pop_x.copy()
    arch_f = pop_f.copy()
    k_nn = max(1, int(math.sqrt(2 * pop_size)))

    def spea2_fitness(union_f: np.ndarray) -> np.ndarray:
        n = union_f.shape[0]
        le = np.all(union_f[:, None, :] <= union_f[None, :, :], axis=2)
        lt = np.any(union_f[:, None, :] < union_f[None, :, :], axis=2)
        dom = le & lt
        strength = dom.sum(axis=1)
        raw = dom.T @ strength

        lo = union_f.min(axis=0)
        span = np.where(union_f.max(axis=0) - lo > 1e-12, union_f.max(axis=0) - lo, 1.0)
        norm_f = (union_f - lo) / span
        diff = norm_f[:, None, :] - norm_f[None, :, :]
        dists = np.sqrt(np.sum(diff * diff, axis=2))
        dists_sorted = np.sort(dists, axis=1)
        sigma_k = dists_sorted[:, min(k_nn, n - 1)]
        density = 1.0 / (sigma_k + 2.0)
        return raw + density

    def truncate_archive(cand_x: np.ndarray, cand_f: np.ndarray, target: int) -> tuple[np.ndarray, np.ndarray]:
        lo = cand_f.min(axis=0)
        span = np.where(cand_f.max(axis=0) - lo > 1e-12, cand_f.max(axis=0) - lo, 1.0)
        norm_f = (cand_f - lo) / span
        diff = norm_f[:, None, :] - norm_f[None, :, :]
        dists = np.sqrt(np.sum(diff * diff, axis=2))
        np.fill_diagonal(dists, np.inf)

        alive = np.ones(cand_f.shape[0], dtype=bool)
        n_alive = cand_f.shape[0]
        while n_alive > target:
            active_idx = np.where(alive)[0]
            sub_d = dists[np.ix_(active_idx, active_idx)]
            nearest = np.min(sub_d, axis=1)
            remove_local = int(np.argmin(nearest))
            alive[active_idx[remove_local]] = False
            n_alive -= 1
        return cand_x[alive], cand_f[alive]

    arch_fit = spea2_fitness(arch_f)

    for _ in range(n_gen):
        n_pairs = (pop_size + 1) // 2
        idx_a = rng.integers(0, pop_size, size=2 * n_pairs)
        idx_b = rng.integers(0, pop_size, size=2 * n_pairs)
        parents = np.where(arch_fit[idx_a] <= arch_fit[idx_b], idx_a, idx_b)
        c1, c2 = sbx_crossover(arch_x[parents[:n_pairs]], arch_x[parents[n_pairs:]], rng, prob=0.9, eta=20.0)
        off_x = np.vstack([c1, c2])[:pop_size]
        off_x = polynomial_mutation(off_x, rng, prob=1.0 / problem.n_var, eta=20.0)
        off_f = problem.evaluate(off_x)

        union_x = np.vstack([arch_x, off_x])
        union_f = np.vstack([arch_f, off_f])
        fit = spea2_fitness(union_f)

        nd_idx = np.where(fit < 1.0)[0]
        if nd_idx.size == pop_size:
            arch_x, arch_f, arch_fit = union_x[nd_idx], union_f[nd_idx], fit[nd_idx]
        elif nd_idx.size < pop_size:
            order = np.argsort(fit)[:pop_size]
            arch_x, arch_f, arch_fit = union_x[order], union_f[order], fit[order]
        else:
            arch_x, arch_f = truncate_archive(union_x[nd_idx], union_f[nd_idx], pop_size)
            arch_fit = spea2_fitness(arch_f)

    return arch_f[nondominated_mask(arch_f)]


def run_moead(problem: MOOProblem, pop_size: int, n_gen: int, seed: int) -> np.ndarray:
    """MOEA/D (Zhang & Li, 2007) with Tchebycheff decomposition and SBX + polynomial mutation."""
    rng = np.random.default_rng(seed)
    if problem.n_obj == 2:
        w1 = np.linspace(0.0, 1.0, pop_size)
        weights = np.column_stack([w1, 1.0 - w1])
    else:
        divisions = 10
        weights = das_dennis_3d(divisions)
        if weights.shape[0] != pop_size:
            raise ValueError(f"Expected pop_size={weights.shape[0]} for 3D MOEA/D, got {pop_size}")

    weights_safe = np.maximum(weights, 1e-4)
    n_neighbors = min(15, pop_size)
    diff_w = weights[:, None, :] - weights[None, :, :]
    dist_w = np.sqrt(np.sum(diff_w * diff_w, axis=2))
    neighbors = np.argsort(dist_w, axis=1)[:, :n_neighbors]

    pop_x = rng.random((pop_size, problem.n_var))
    pop_f = problem.evaluate(pop_x)
    z = pop_f.min(axis=0)

    delta = 0.9
    nr = 2

    for _ in range(n_gen):
        order = rng.permutation(pop_size)
        for i in order:
            pool = neighbors[i] if rng.random() < delta else np.arange(pop_size)
            picks = rng.choice(pool, size=2, replace=False)
            c1, c2 = sbx_crossover(
                pop_x[picks[0] : picks[0] + 1],
                pop_x[picks[1] : picks[1] + 1],
                rng,
                prob=0.9,
                eta=20.0,
            )
            child = c1[0] if rng.random() < 0.5 else c2[0]
            child = polynomial_mutation(child[None, :], rng, prob=1.0 / problem.n_var, eta=20.0)[0]

            f_child = problem.evaluate(child[None, :])[0]
            z = np.minimum(z, f_child)

            replaced = 0
            for j in rng.permutation(pool):
                g_old = float(np.max(weights_safe[j] * np.abs(pop_f[j] - z)))
                g_new = float(np.max(weights_safe[j] * np.abs(f_child - z)))
                if g_new <= g_old:
                    pop_x[j] = child
                    pop_f[j] = f_child
                    replaced += 1
                    if replaced >= nr:
                        break

    return pop_f[nondominated_mask(pop_f)]


# ---------------------------------------------------------------------------
# Runner & CSV Serializer
# ---------------------------------------------------------------------------


def generate_collection_csv(
    problems: list[MOOProblem],
    pop_size: int,
    n_gen: int,
    n_runs: int,
    base_seed: int,
    out_path: Path,
) -> pd.DataFrame:
    algos: list[tuple[str, Callable[[MOOProblem, int, int, int], np.ndarray]]] = [
        ("MOEA/D", run_moead),
        ("NSGA-II", run_nsga2),
        ("SPEA2", run_spea2),
    ]
    n_obj = problems[0].n_obj
    obj_cols = [f"f{k + 1}" for k in range(n_obj)]

    rows: list[dict[str, object]] = []
    for p_idx, prob in enumerate(problems):
        ref = prob.reference_front()
        for pt in ref:
            rec: dict[str, object] = {"algorithm": "Reference", "instance": prob.name, "run_id": 0}
            for k, col in enumerate(obj_cols):
                rec[col] = round(float(pt[k]), 6)
            rows.append(rec)

        for a_idx, (alg_name, runner) in enumerate(algos):
            sizes: list[int] = []
            for run_id in range(n_runs):
                seed = base_seed + 10000 * p_idx + 1000 * a_idx + run_id
                nd_front = runner(prob, pop_size, n_gen, seed)
                rounded = np.round(nd_front, 6)
                _, uniq_idx = np.unique(rounded, axis=0, return_index=True)
                uniq = rounded[np.sort(uniq_idx)]
                uniq = uniq[np.argsort(uniq[:, 0])]
                sizes.append(len(uniq))
                for pt in uniq:
                    rec = {"algorithm": alg_name, "instance": prob.name, "run_id": run_id}
                    for k, col in enumerate(obj_cols):
                        rec[col] = float(pt[k])
                    rows.append(rec)
            print(
                f"  [{prob.name}] {alg_name:8s}: {n_runs} runs | "
                f"mean ND points = {np.mean(sizes):.1f} (min={min(sizes)}, max={max(sizes)})"
            )

    df = pd.DataFrame(rows, columns=["algorithm", "instance", "run_id", *obj_cols])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"Wrote {out_path.name}: {len(df)} rows ({out_path.stat().st_size / 1024:.1f} KB)\n")
    return df


def main() -> None:
    print("Generating 2D ZDT bi-objective Pareto fronts (NSGA-II, MOEA/D, SPEA2)...")
    zdt_problems = [
        MOOProblem("ZDT1", n_var=30, n_obj=2, evaluate=eval_zdt1, reference_front=ref_zdt1),
        MOOProblem("ZDT3", n_var=30, n_obj=2, evaluate=eval_zdt3, reference_front=ref_zdt3),
    ]
    generate_collection_csv(
        problems=zdt_problems,
        pop_size=60,
        n_gen=120,
        n_runs=15,
        base_seed=202601,
        out_path=DATA_DIR / "zdt_biobjective_fronts.csv",
    )

    print("Generating 3D DTLZ tri-objective Pareto fronts (NSGA-II, MOEA/D, SPEA2)...")
    dtlz_problems = [
        MOOProblem("DTLZ2", n_var=12, n_obj=3, evaluate=eval_dtlz2, reference_front=ref_dtlz2),
        MOOProblem("DTLZ7", n_var=22, n_obj=3, evaluate=eval_dtlz7, reference_front=ref_dtlz7),
    ]
    generate_collection_csv(
        problems=dtlz_problems,
        pop_size=66,
        n_gen=120,
        n_runs=12,
        base_seed=202651,
        out_path=DATA_DIR / "dtlz_triobjective_fronts.csv",
    )


if __name__ == "__main__":
    main()
