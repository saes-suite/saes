#!/usr/bin/env python3
"""Deterministic multi-dataset ML cross-validation, Bayesian & TOST case study.

Evaluates 6 real scikit-learn classifiers across 15 real UCI/OpenML/NASA
classification datasets using paired 3x10-fold stratified cross-validation
(8,100 rows, rho = 1/9). Demonstrates explicit fold pairing (paired=True),
blocked multi-dataset omnibus testing (Friedman, Aligned-Ranks, Quade),
Bayesian Plackett-Luce ranking, Nadeau-Bengio Bayesian Correlated t-test,
power/MDES sensitivity auditing, Schuirmann TOST equivalence (both equivalent
and non-equivalent pairs), Dunnett post-hoc vs control, paired effect-size
forest, and LaTeX/SVG publication exports.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import saes


def run_case_study(output_dir: Path) -> dict[str, object]:
    """Execute the deterministic multi-dataset ML cross-validation workflow."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load & validate bundled multi-dataset ML CV benchmark (8,100 rows)
    ds = saes.datasets.load_ml_multidataset()
    validation = saes.validate(ds)
    if not validation.is_valid:
        raise RuntimeError(f"Bundled ml_multidataset_cv dataset failed validation: {validation.errors}")

    # 2. Paired cell-level analysis across matched 3x10-fold CV splits
    report = saes.analyze(ds, alpha=0.05, generate_plots=False, paired=True)

    # 3. Blocked multi-dataset rankings across N=15 real classification datasets
    cd = saes.statistics.friedman_nemenyi(ds, metric="accuracy", alpha=0.05)
    aligned = saes.statistics.friedman_aligned_ranks(ds, metric="accuracy", alpha=0.05)
    quade = saes.statistics.quade(ds, metric="accuracy", alpha=0.05)
    pl = saes.statistics.bayesian_plackett_luce(ds, metric="accuracy", num_samples=400, seed=42)

    # 4. Pair A (KC1_Defects): closely matched tree ensembles -> TOST equivalence + ROPE
    cell_kc1 = ds.get_cell("KC1_Defects", "accuracy")
    piv_kc1 = cell_kc1.pivot(index="run_id", columns="algorithm", values="value").dropna()
    et_kc1 = piv_kc1["ExtraTrees"].to_numpy(dtype=float)
    rf_kc1 = piv_kc1["RandomForest"].to_numpy(dtype=float)

    bct_eq = saes.statistics.bayesian_correlated_ttest(
        et_kc1,
        rf_kc1,
        algo_a="ExtraTrees",
        algo_b="RandomForest",
        rope=0.01,
        rho=1.0 / 9.0,
        maximize=True,
    )
    tost_eq = saes.tost(
        et_kc1,
        rf_kc1,
        low_eqbound=0.02,
        alpha=0.05,
        paired=True,
        group_1="ExtraTrees",
        group_2="RandomForest",
    )

    # 5. Pair B (Ionosphere): strongly separated classifiers -> decisive posterior & non-equivalence
    cell_ion = ds.get_cell("Ionosphere", "accuracy")
    piv_ion = cell_ion.pivot(index="run_id", columns="algorithm", values="value").dropna()
    svc_ion = piv_ion["SVC_RBF"].to_numpy(dtype=float)
    knn_ion = piv_ion["KNN"].to_numpy(dtype=float)

    bct_sep = saes.statistics.bayesian_correlated_ttest(
        svc_ion,
        knn_ion,
        algo_a="SVC_RBF",
        algo_b="KNN",
        rope=0.01,
        rho=1.0 / 9.0,
        maximize=True,
    )
    tost_sep = saes.tost(
        svc_ion,
        knn_ion,
        low_eqbound=0.02,
        alpha=0.05,
        paired=True,
        group_1="SVC_RBF",
        group_2="KNN",
    )

    # 6. Power planning, MDES sensitivity audit, Dunnett vs control & paired effect-size forest
    pwr = saes.power(ds, metric="accuracy", alpha=0.05, target_power=0.80, paired=True)
    mdes = saes.compute_minimum_detectable_effect(n=len(piv_ion), target_power=0.80, alpha=0.05, paired=True)
    groups_ion = {str(col): piv_ion[col].to_numpy(dtype=float) for col in piv_ion.columns}
    dunnett = saes.statistics.dunnett(groups_ion, control="SVC_RBF", alpha=0.05)
    forest = saes.statistics.effect_size_forest(
        ds,
        metric="accuracy",
        instance="Ionosphere",
        reference_algorithm="SVC_RBF",
        paired=True,
    )

    # 7. Export publication LaTeX table & vector SVG plots
    table = saes.generate_table(ds, metric="accuracy", posthoc_correction="holm", paired=True)
    (output_dir / "table_ml_accuracy.tex").write_bytes(saes.export_table(table, export_format="latex"))

    for plot_type, filename, kwargs in [
        ("critical-distance", "ml_cd_accuracy.svg", {"metric": "accuracy", "alpha": 0.05}),
        ("plackett-luce", "ml_plackett_luce_accuracy.svg", {"metric": "accuracy", "num_samples": 400}),
    ]:
        svg_bytes, _, _ = saes.export_plot(ds, plot_type=plot_type, export_format="svg", **kwargs)
        (output_dir / filename).write_bytes(svg_bytes)

    summary: dict[str, object] = {
        "dataset": "ml_multidataset_cv",
        "rows": len(ds.df),
        "algorithms": ds.algorithms,
        "n_instances": len(ds.instances),
        "instances": ds.instances,
        "metrics": ds.metrics,
        "cell_analyses": len(report.cell_analyses),
        "friedman_p_value": cd.friedman_p_value,
        "aligned_ranks_p_value": aligned.p_value,
        "quade_p_value": quade.p_value,
        "plackett_luce_leader": pl.items[0].algorithm,
        "plackett_luce_prob_best": pl.items[0].prob_best,
        "eq_pair_bct_p_rope": bct_eq.p_rope,
        "tost_equivalent_pair_established": tost_eq.is_equivalent,
        "tost_equivalent_pair_p_value": tost_eq.p_value,
        "sep_pair_bct_p_left": bct_sep.p_left,
        "tost_separated_pair_established": tost_sep.is_equivalent,
        "tost_separated_pair_p_value": tost_sep.p_value,
        "power_recommendations": len(pwr.sample_size_recommendations),
        "mdes_paired_d_z": mdes,
        "dunnett_comparisons": len(dunnett.comparisons),
        "forest_reference": forest.reference_algorithm,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SAES multi-dataset ML cross-validation case study.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("examples_output/ml"),
        help="Directory where generated tables, plots, and JSON summary will be saved.",
    )
    args = parser.parse_args()
    summary = run_case_study(args.output_dir)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
