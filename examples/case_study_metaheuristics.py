#!/usr/bin/env python3
"""Deterministic end-to-end metaheuristics & Pareto/EAF case study for SAES.

Reproduces frequentist blocked omnibus rankings, exact Bayesian inference,
effect-size forest intervals, Dolan-More performance profiles, multi-objective
Pareto EAF/KS-EAF analysis, LaTeX tables, vector SVG plots, and FAIR
reproducibility artifacts in headless mode.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import saes
from saes.plugins import pareto


def run_case_study(output_dir: Path) -> dict[str, object]:
    """Execute the deterministic metaheuristics and Pareto/EAF benchmark workflow."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load & validate bundled multi-objective benchmark dataset (14,700 rows)
    ds = saes.datasets.load_metaheuristics()
    validation = saes.validate(ds)
    if not validation.is_valid:
        raise RuntimeError(f"Bundled metaheuristics_benchmark dataset failed validation: {validation.errors}")

    # 2. Explore distributions and dataset-aware test recommendations
    exploration = saes.explore(ds, metrics=["HV"], alpha=0.05)

    # 3. Cell-level automated statistical analysis (independent runs: paired=False)
    report = saes.analyze(ds, alpha=0.05, generate_plots=False, paired=False)

    # 4. Blocked multi-instance omnibus tests (Demšar 2006; García et al. 2010)
    cd = saes.statistics.friedman_nemenyi(ds, metric="HV", alpha=0.05)
    aligned = saes.statistics.friedman_aligned_ranks(ds, metric="HV", alpha=0.05)
    quade = saes.statistics.quade(ds, metric="HV", alpha=0.05)
    rm = saes.statistics.rm_anova(ds, metric="HV", alpha=0.05, greenhouse_geisser=True)

    # 5. Exact Bayesian multi-algorithm & pairwise ROPE inference
    pl = saes.statistics.bayesian_plackett_luce(ds, metric="HV", num_samples=400, seed=42)
    bayes = saes.statistics.bayesian_signed_rank(
        ds,
        metric="HV",
        rope=0.01,
        algo_a="NSGAII",
        algo_b="SMPSO",
    )

    # 6. Standardized effect-size forest (exact noncentral-t 95% CIs) & Dolan-More profiles
    forest = saes.statistics.effect_size_forest(ds, metric="HV", instance="DTLZ2", paired=False)
    profiles = saes.profiles(ds, metric="HV", alpha=0.05, paired=False, posthoc_correction="holm")

    # 7. Export publication LaTeX table & vector SVG plots
    table = saes.generate_table(ds, metric="HV", posthoc_correction="holm", paired=False)
    latex_bytes = saes.export_table(table, export_format="latex")
    (output_dir / "table_hv.tex").write_bytes(latex_bytes)

    plot_specs = [
        ("critical-distance", "critical_distance_hv.svg", {"metric": "HV", "alpha": 0.05}),
        ("plackett-luce", "plackett_luce_hv.svg", {"metric": "HV", "num_samples": 400}),
        ("effect-size-forest", "effect_size_forest_dtlz2.svg", {"metric": "HV", "instance": "DTLZ2", "paired": False}),
    ]
    for plot_type, filename, kwargs in plot_specs:
        svg_bytes, _, _ = saes.export_plot(ds, plot_type=plot_type, export_format="svg", **kwargs)
        (output_dir / filename).write_bytes(svg_bytes)

    # 8. Secondary 20-instance ZCAT MOO benchmark (12,000 rows, strong sphericity violation)
    ds_zcat = saes.datasets.load_zcat_benchmark()
    if not saes.validate(ds_zcat).is_valid:
        raise RuntimeError("Bundled zcat_moo_benchmark dataset failed validation.")
    zcat_cd = saes.statistics.friedman_nemenyi(ds_zcat, metric="HV", alpha=0.05)
    zcat_rm = saes.statistics.rm_anova(ds_zcat, metric="HV", alpha=0.05, greenhouse_geisser=True)
    zcat_svg, _, _ = saes.export_plot(
        ds_zcat,
        plot_type="critical-distance",
        metric="HV",
        alpha=0.05,
        export_format="svg",
    )
    (output_dir / "zcat_critical_distance_hv.svg").write_bytes(zcat_svg)

    # 9. Built-in Pareto & EAF plugin -> bridge into canonical SAES Dataset
    collection = pareto.create_demo_collection(seed=42)
    eaf_diff = pareto.eaf_difference(
        collection,
        instance="ZDT1",
        algo_a="NSGA-II",
        algo_b="MOEA/D",
        n_permutations=100,
        seed=42,
    )
    coverage = pareto.coverage(collection, instance="ZDT1")
    eaf_svg, _, _ = pareto.export_plot(
        collection,
        instance="ZDT1",
        mode="eaf-diff",
        algo_a="NSGA-II",
        algo_b="MOEA/D",
        export_format="svg",
    )
    (output_dir / "pareto_eaf_diff_zdt1.svg").write_bytes(eaf_svg)

    indicators_ds = collection.to_indicators_dataset(indicators=["HV", "IGD+", "EPS"])
    pareto_cd = saes.statistics.friedman_nemenyi(indicators_ds, metric="IGD+", alpha=0.05)

    # 10. FAIR reproducibility pack (Python script, Jupyter notebook, SHA-256 manifest)
    repro = saes.reproducibility(ds, metric="HV", alpha=0.05, filename="metaheuristics_benchmark.csv")
    (output_dir / "repro_script.py").write_text(repro.python_script, encoding="utf-8")
    (output_dir / "repro_notebook.ipynb").write_text(repro.jupyter_notebook_json, encoding="utf-8")
    (output_dir / "environment_manifest.json").write_text(
        repro.manifest.model_dump_json(indent=2),
        encoding="utf-8",
    )

    summary: dict[str, object] = {
        "dataset": "metaheuristics_benchmark",
        "rows": len(ds.df),
        "algorithms": ds.algorithms,
        "instances": len(ds.instances),
        "metrics": ds.metrics,
        "top_recommendation": exploration.recommendations[0].test_name,
        "cell_analyses": len(report.cell_analyses),
        "friedman_p_value": cd.friedman_p_value,
        "friedman_cd": cd.cd,
        "aligned_ranks_p_value": aligned.p_value,
        "quade_p_value": quade.p_value,
        "rm_anova_p_value": rm.p_value,
        "plackett_luce_leader": pl.items[0].algorithm,
        "plackett_luce_prob_best": pl.items[0].prob_best,
        "bayesian_signed_rank_rope": bayes.rope_absolute,
        "bayesian_signed_rank_p_rope": bayes.p_rope,
        "forest_reference": forest.reference_algorithm,
        "copeland_leader": profiles.meta_rankings[0].algorithm,
        "pareto_eaf_ks_statistic": eaf_diff.ks_statistic,
        "pareto_eaf_p_value": eaf_diff.p_value,
        "pareto_coverage_pairs": len(coverage.coverage_matrix),
        "pareto_extracted_igd_plus_friedman_p": pareto_cd.friedman_p_value,
        "zcat_rows": len(ds_zcat.df),
        "zcat_instances": len(ds_zcat.instances),
        "zcat_friedman_p_value": zcat_cd.friedman_p_value,
        "zcat_rm_anova_p_value": zcat_rm.p_value,
        "zcat_rm_anova_gg_epsilon": zcat_rm.sphericity_epsilon,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SAES metaheuristics & Pareto/EAF case study.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("examples_output/metaheuristics"),
        help="Directory where generated tables, plots, and FAIR artifacts will be saved.",
    )
    args = parser.parse_args()
    summary = run_case_study(args.output_dir)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
