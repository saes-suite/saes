#!/usr/bin/env python3
"""Deterministic continuous black-box optimization case study for SAES.

Demonstrates heteroscedastic and non-parametric cell-level post-hoc testing
(Games-Howell, Dunn, Conover-Iman, Brunner-Munzel), exact matrix multiplicity
corrections (Shaffer & Bergmann-Hommel), blocked multi-instance rankings
(Friedman, Aligned-Ranks, Quade), Bayesian Plackett-Luce & Sign/Signed-Rank
ROPE analysis, and Dolan-More quality-vs-runtime profiles across 6 stochastic
optimizers and 15 shifted 10D benchmark functions (5,400 rows).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

os.environ.setdefault("MPLBACKEND", "Agg")

import saes


def run_case_study(output_dir: Path) -> dict[str, object]:
    """Execute the deterministic continuous black-box optimization workflow."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load & validate bundled continuous black-box dataset (5,400 rows)
    ds = saes.datasets.load_continuous_blackbox()
    validation = saes.validate(ds)
    if not validation.is_valid:
        raise RuntimeError(f"Bundled continuous_blackbox_benchmark failed validation: {validation.errors}")

    # 2. Multi-metric exploration & assumption diagnostics on Rastrigin
    exploration = saes.explore(ds, metrics=["best_fitness", "runtime_ms"], alpha=0.05)
    cell_ras = ds.get_cell("Rastrigin", "best_fitness")
    groups_ras = {
        str(alg): grp["value"].to_numpy(dtype=float)
        for alg, grp in cell_ras.groupby("algorithm")
    }
    shapiro_res = saes.statistics.shapiro(groups_ras, alpha=0.05)
    lilliefors_res = saes.statistics.lilliefors(groups_ras, alpha=0.05)
    anderson_res = saes.statistics.anderson(groups_ras, alpha=0.05)
    levene_res = saes.statistics.levene(groups_ras, alpha=0.05)

    # 3. Heteroscedastic & non-parametric cell-level tests + post-hoc suite
    welch_anova = saes.statistics.anova_welch(groups_ras, alpha=0.05)
    kruskal = saes.statistics.kruskal(groups_ras, alpha=0.05)
    gh = saes.statistics.games_howell(groups_ras, alpha=0.05)
    dunn = saes.statistics.dunn(groups_ras, alpha=0.05, p_adjust="holm")
    conover = saes.statistics.conover_iman(groups_ras, alpha=0.05, p_adjust="holm")
    bm = saes.statistics.brunner_munzel(
        {"DualAnnealing": groups_ras["DualAnnealing"], "PSO": groups_ras["PSO"]},
        alpha=0.05,
    )

    # 4. Exact Shaffer & Bergmann-Hommel matrix multiplicity corrections
    algos = sorted(groups_ras.keys())
    k = len(algos)
    raw_p_matrix = np.ones((k, k), dtype=float)
    for i in range(k):
        for j in range(i + 1, k):
            mw = saes.statistics.mann_whitney({algos[i]: groups_ras[algos[i]], algos[j]: groups_ras[algos[j]]})
            raw_p_matrix[i, j] = raw_p_matrix[j, i] = mw.p_value
    p_shaffer = saes.statistics.adjust_pvalues_shaffer(raw_p_matrix)
    p_bh, bh_warnings = saes.statistics.adjust_pvalues_bergmann_hommel(raw_p_matrix)

    # 5. Blocked multi-instance rankings & exact Bayesian models (N=15 functions)
    cd = saes.statistics.friedman_nemenyi(ds, metric="best_fitness", alpha=0.05)
    aligned = saes.statistics.friedman_aligned_ranks(ds, metric="best_fitness", alpha=0.05)
    quade = saes.statistics.quade(ds, metric="best_fitness", alpha=0.05)
    pl = saes.statistics.bayesian_plackett_luce(ds, metric="best_fitness", num_samples=400, seed=42)
    b_sign = saes.statistics.bayesian_sign(
        ds,
        metric="best_fitness",
        algo_a="DualAnnealing",
        algo_b="PowellRestarts",
        rope_percent=1.0,
    )
    b_srank = saes.statistics.bayesian_signed_rank(
        ds,
        metric="best_fitness",
        algo_a="DualAnnealing",
        algo_b="PowellRestarts",
        rope_percent=1.0,
    )

    # 6. Dolan-More performance profiles: quality (best_fitness) vs cost (runtime_ms)
    prof_fit = saes.profiles(ds, metric="best_fitness", alpha=0.05, paired=False, posthoc_correction="holm")
    prof_time = saes.profiles(ds, metric="runtime_ms", alpha=0.05, paired=False, posthoc_correction="holm")

    # 7. Export pairwise matrix LaTeX, omnibus_posthoc Markdown, and vector SVG figures
    pw_table = saes.generate_table(
        ds,
        metric="best_fitness",
        table_type="pairwise_matrix",
        posthoc_correction="holm",
        paired=False,
    )
    (output_dir / "pairwise_continuous.tex").write_bytes(saes.export_table(pw_table, export_format="latex"))

    omni_table = saes.generate_table(
        ds,
        metric="best_fitness",
        table_type="omnibus_posthoc",
        posthoc_correction="holm",
        paired=False,
    )
    (output_dir / "omnibus_continuous.md").write_bytes(saes.export_table(omni_table, export_format="markdown"))

    for plot_type, filename, kwargs in [
        ("critical-distance", "continuous_cd_fitness.svg", {"metric": "best_fitness", "alpha": 0.05}),
        ("boxplot", "continuous_boxplot_rastrigin.svg", {"metric": "best_fitness", "instance": "Rastrigin"}),
    ]:
        svg_bytes, _, _ = saes.export_plot(ds, plot_type=plot_type, export_format="svg", **kwargs)
        (output_dir / filename).write_bytes(svg_bytes)

    summary: dict[str, object] = {
        "dataset": "continuous_blackbox_benchmark",
        "rows": len(ds.df),
        "algorithms": ds.algorithms,
        "instances": len(ds.instances),
        "metrics": ds.metrics,
        "top_recommendation": exploration.recommendations[0].test_name,
        "rastrigin_shapiro_passed": sum(1 for a in shapiro_res if a.passed),
        "rastrigin_lilliefors_passed": sum(1 for a in lilliefors_res if a.passed),
        "rastrigin_anderson_passed": sum(1 for a in anderson_res if a.passed),
        "rastrigin_levene_p": levene_res.p_value,
        "rastrigin_welch_anova_p": welch_anova.p_value,
        "rastrigin_kruskal_p": kruskal.p_value,
        "rastrigin_games_howell_sig": sum(1 for c in gh.comparisons if c.is_significant),
        "rastrigin_dunn_sig": sum(1 for c in dunn.comparisons if c.is_significant),
        "rastrigin_conover_sig": sum(1 for c in conover.comparisons if c.is_significant),
        "rastrigin_brunner_munzel_p": bm.p_value,
        "shaffer_sig_pairs": int(np.sum(p_shaffer[np.triu_indices(k, 1)] < 0.05)),
        "bergmann_hommel_sig_pairs": int(np.sum(p_bh[np.triu_indices(k, 1)] < 0.05)),
        "bergmann_hommel_warnings": bh_warnings,
        "friedman_p_value": cd.friedman_p_value,
        "friedman_cd": cd.cd,
        "aligned_ranks_p_value": aligned.p_value,
        "quade_p_value": quade.p_value,
        "plackett_luce_leader": pl.items[0].algorithm,
        "plackett_luce_prob_best": pl.items[0].prob_best,
        "bayesian_sign_p_rope": b_sign.p_rope,
        "bayesian_signed_rank_p_rope": b_srank.p_rope,
        "copeland_fitness_leader": prof_fit.meta_rankings[0].algorithm,
        "copeland_runtime_leader": prof_time.meta_rankings[0].algorithm,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SAES continuous black-box optimization case study.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("examples_output/continuous"),
        help="Directory where generated tables, plots, and JSON summary will be saved.",
    )
    args = parser.parse_args()
    summary = run_case_study(args.output_dir)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
