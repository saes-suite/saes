#!/usr/bin/env python3
"""Deterministic generator for all empirical figures and numerical summaries
reported in the SAES SoftwareX manuscript.

Requires only ``saes[viz]`` (no external data downloads).
All plots are produced directly by SAES / ``saes.plugins.pareto`` plotters,
with redundant internal titles removed (metadata lives in LaTeX captions) and
regular-weight sans-serif font sizes calibrated so rendered text optically
matches the 8-9 pt Times typography of the two-column SoftwareX manuscript.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PathCollection

import saes
from saes.plugins import pareto
from saes.plugins.pareto.plots import plot_fronts
from saes.visualization.bayesianplot import BayesianRankPlotGenerator
from saes.visualization.cdplot import CriticalDistancePlotGenerator
from saes.visualization.forest_plot import EffectSizeForestPlotGenerator
from saes.visualization.plackett_luce_plot import PlackettLucePlotGenerator

FIG_DIR = Path(os.environ.get("SAES_FIG_DIR", Path(__file__).resolve().parent / "figures"))
FIG_DIR.mkdir(parents=True, exist_ok=True)


def _save_pdf(fig: plt.Figure, out_path: Path, pad_inches: float = 0.03) -> None:
    fig.savefig(out_path, format="pdf", bbox_inches="tight", pad_inches=pad_inches, facecolor="white")
    plt.close(fig)


def _generate_moo_cd(ds_moo: saes.Dataset, out_path: Path) -> None:
    """Critical Distance diagram without title; ~7.0 pt regular sans (~8.5 pt Times) at 0.48\\textwidth."""
    fig = CriticalDistancePlotGenerator().plot(
        ds_moo.df, metric="HV", alpha=0.05, title="", figsize=(5.5, 2.75)
    )
    ax = fig.axes[0]
    ax.set_title("")
    for txt in ax.texts:
        s = txt.get_text()
        if s.startswith("CD ="):
            txt.set_fontsize(10.0)
            txt.set_fontweight("normal")
        elif "Better" in s or s.isdigit():
            txt.set_fontsize(9.8)
            txt.set_fontweight("normal")
        else:
            txt.set_fontsize(10.2)
            txt.set_fontweight("normal")
    ax.set_xlim(-2.2, 9.4)
    ymin, _ = ax.get_ylim()
    ax.set_ylim(ymin - 0.02, 0.39)
    fig.tight_layout(pad=0.2)
    _save_pdf(fig, out_path)


def _generate_moo_pl(ds_moo: saes.Dataset, out_path: Path) -> None:
    """Bayesian Plackett-Luce dual panel without suptitle; ~6.8-7.2 pt sans (~8.5 pt Times) at 0.48\\textwidth."""
    fig = PlackettLucePlotGenerator().plot(
        ds_moo.df, metric="HV", num_samples=400, figsize=(5.5, 2.75)
    )
    if fig._suptitle is not None:  # noqa: SLF001
        fig._suptitle.set_text("")  # noqa: SLF001
    ax1, ax2 = fig.axes[0], fig.axes[1]

    ax1.set_xlim(0.0, 0.45)
    ax1.set_xticks([0.0, 0.1, 0.2, 0.3, 0.4])
    ax1.set_xlabel("Posterior mean worth E[w]", fontsize=10.2, fontweight="normal")
    ax2.set_xlabel("Expected rank (95% CrI)", fontsize=10.2, fontweight="normal")
    ax2.set_xticks([1, 2, 3, 4, 5, 6, 7])

    ax1.tick_params(axis="x", labelsize=9.8)
    ax1.tick_params(axis="y", labelsize=10.0)
    ax2.tick_params(axis="x", labelsize=9.8)
    for lbl in ax1.get_yticklabels():
        lbl.set_fontweight("normal")
    for txt in ax1.texts:
        txt.set_fontsize(9.5)
        txt.set_fontweight("normal")

    fig.tight_layout(pad=0.35, w_pad=0.8)
    _save_pdf(fig, out_path)


def _generate_moo_forest(ds_moo: saes.Dataset, out_path: Path) -> None:
    """Effect-size forest plot without title; ~6.8-7.2 pt sans (~8.5 pt Times) at 0.48\\textwidth."""
    fig = EffectSizeForestPlotGenerator().plot(
        ds_moo.df, metric="HV", instance="DTLZ2", paired=False, figsize=(5.5, 2.75)
    )
    ax = fig.axes[0]
    ax.set_title("")

    short_labels = [lbl.get_text().split(" vs ")[0] for lbl in ax.get_yticklabels()]
    ax.set_yticklabels(short_labels, fontsize=10.0, fontweight="normal")
    ax.set_xlabel("Hedges' g (95% exact noncentral-t CI)", fontsize=10.5, fontweight="normal")
    ax.tick_params(axis="x", labelsize=9.8)
    fig.tight_layout(pad=0.35)
    _save_pdf(fig, out_path)


def _generate_pareto_eaf_diff(collection: pareto.FrontCollection, out_path: Path) -> None:
    """Exact 2D Delta-EAF comparison without suptitle; ~6.8-7.2 pt sans (~8.5 pt Times) at 0.48\\textwidth."""
    fig = plot_fronts(
        collection,
        instance="ZDT1",
        mode="eaf-diff",
        algo_a="NSGA-II",
        algo_b="MOEA/D",
        n_permutations=300,
        seed=42,
        interactive=False,
        title_mode="none",
        font_size=11,
    )
    fig.set_size_inches(5.5, 2.85)
    ax1, ax2 = fig.axes[0], fig.axes[1]
    for ax in (ax1, ax2):
        ax.title.set_fontsize(10.0)
        ax.title.set_fontweight("normal")
        ax.xaxis.label.set_fontsize(10.2)
        ax.xaxis.label.set_fontweight("normal")
        ax.yaxis.label.set_fontsize(10.2)
        ax.yaxis.label.set_fontweight("normal")
        ax.tick_params(labelsize=9.4)
        ax.set_xticks([0.0, 0.5, 1.0])
        ax.set_yticks([0.0, 0.5, 1.0])
    for cb_ax in fig.axes[2:]:
        cb_ax.yaxis.label.set_fontsize(9.6)
        cb_ax.yaxis.label.set_fontweight("normal")
        cb_ax.tick_params(labelsize=9.0)
        cb_ax.set_yticks([0.0, 0.5, 1.0])
    for leg in fig.legends:
        for txt in leg.get_texts():
            txt.set_fontsize(8.4)
        leg.set_bbox_to_anchor((0.5, 1.01))
        leg._loc = 9  # upper center  # noqa: SLF001
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.84), w_pad=0.7)
    fig.savefig(
        out_path,
        format="pdf",
        bbox_inches="tight",
        bbox_extra_artists=list(fig.legends),
        pad_inches=0.05,
        facecolor="white",
    )
    plt.close(fig)


def _generate_pareto_zdt3_attainment(collection: pareto.FrontCollection, out_path: Path) -> None:
    """2D EAF attainment bands (25-50-75%) on ZDT3 without title; optically matched to 8.5 pt Times."""
    fig = plot_fronts(
        collection,
        instance="ZDT3",
        mode="attainment",
        show_reference=True,
        show_extreme_bounds=False,
        palette="colorblind",
        interactive=False,
        title_mode="none",
        legend_placement="top",
        font_size=11,
    )
    fig.set_size_inches(5.4, 2.85)
    ax = fig.axes[0]
    ax.set_title("")
    ax.xaxis.label.set_fontsize(10.0)
    ax.xaxis.label.set_fontweight("normal")
    ax.yaxis.label.set_fontsize(10.0)
    ax.yaxis.label.set_fontweight("normal")
    ax.tick_params(labelsize=9.2)
    extra: list[object] = list(fig.legends)
    leg = ax.get_legend()
    if leg is not None:
        leg.set_bbox_to_anchor((0.5, 1.02))
        leg._loc = 8  # lower center above axes  # noqa: SLF001
        for txt in leg.get_texts():
            txt.set_fontsize(9.0)
            txt.set_fontweight("normal")
        extra.append(leg)
    for fl in fig.legends:
        for txt in fl.get_texts():
            txt.set_fontsize(9.0)
            txt.set_fontweight("normal")
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.90), pad=0.25)
    fig.savefig(
        out_path,
        format="pdf",
        bbox_inches="tight",
        bbox_extra_artists=extra,
        pad_inches=0.06,
        facecolor="white",
    )
    plt.close(fig)


def _generate_pareto_dtlz2_3d(collection: pareto.FrontCollection, out_path: Path) -> None:
    """3D Pareto approximation fronts on DTLZ2 (median run per MOEA vs exact reference); matched to 8.5 pt Times."""
    cov = pareto.coverage(collection, instance="DTLZ2")
    median_by_alg = {rep.algorithm: rep.median_run_id for rep in cov.representative_runs}
    median_fronts = tuple(
        f for f in collection.fronts if f.instance == "DTLZ2" and f.run_id == median_by_alg.get(f.algorithm)
    )
    sub_col = pareto.FrontCollection(
        name=collection.name,
        fronts=median_fronts,
        reference_fronts={"DTLZ2": collection.reference_fronts["DTLZ2"]},
    )
    fig = plot_fronts(
        sub_col,
        instance="DTLZ2",
        mode="3d",
        show_reference=True,
        run_opacity=0.82,
        palette="colorblind",
        interactive=False,
        title_mode="none",
        legend_placement="top",
        font_size=11,
    )
    fig.set_size_inches(5.2, 2.85)
    ax = fig.axes[0]
    ax.set_title("")
    ax.view_init(elev=22, azim=42)
    ax.xaxis.label.set_fontsize(9.8)
    ax.xaxis.label.set_fontweight("normal")
    ax.yaxis.label.set_fontsize(9.8)
    ax.yaxis.label.set_fontweight("normal")
    ax.zaxis.label.set_fontsize(9.8)
    ax.zaxis.label.set_fontweight("normal")
    ax.tick_params(axis="x", labelsize=8.8, pad=1)
    ax.tick_params(axis="y", labelsize=8.8, pad=1)
    ax.tick_params(axis="z", labelsize=8.8, pad=2)
    ax.set_xticks([0.0, 0.5, 1.0])
    ax.set_yticks([0.0, 0.5, 1.0])
    ax.set_zticks([0.0, 0.5, 1.0])
    extra: list[object] = list(fig.legends)
    leg = ax.get_legend()
    if leg is not None:
        leg.set_bbox_to_anchor((0.5, 0.96))
        leg._loc = 8  # lower center above axes  # noqa: SLF001
        for txt in leg.get_texts():
            txt.set_fontsize(9.0)
            txt.set_fontweight("normal")
        extra.append(leg)
    for fl in fig.legends:
        for txt in fl.get_texts():
            txt.set_fontsize(9.0)
            txt.set_fontweight("normal")
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95), pad=0.1)
    fig.savefig(
        out_path,
        format="pdf",
        bbox_inches="tight",
        bbox_extra_artists=extra,
        pad_inches=0.06,
        facecolor="white",
    )
    plt.close(fig)


def _generate_bayes_simplex(
    ds: saes.Dataset,
    metric: str,
    algo_a: str,
    algo_b: str,
    out_path: Path,
    rope: float = 0.01,
) -> None:
    """Clean Bayesian Signed-Rank simplex without title; ~7.0 pt regular sans (~8.5 pt Times) at 0.38\\textwidth."""
    fig = BayesianRankPlotGenerator().plot(
        ds.df,
        metric=metric,
        algo_a=algo_a,
        algo_b=algo_b,
        rope=rope,
        title="",
        figsize=(3.7, 3.05),
    )
    ax = fig.axes[0]
    ax.set_title("")

    for coll in ax.collections:
        if isinstance(coll, PathCollection):
            coll.set_sizes([18.0])

    # Regular-weight 8.6 pt sans -> ~6.9 pt rendered at 0.38\textwidth (~8.5 pt Times optical size)
    for txt in ax.texts:
        txt.set_fontsize(8.8)
        txt.set_fontweight("normal")
        txt.set_color("#1e293b")
        x, y = txt.get_position()
        raw = txt.get_text()
        if y > 0.5:
            txt.set_position((0.5, y))
            txt.set_ha("center")
        else:
            if " = " in raw:
                lhs, rhs = raw.split(" = ", 1)
                txt.set_text(f"{lhs}\n= {rhs}")
            txt.set_va("top")
            txt.set_ha("center")
            txt.set_linespacing(1.15)
            txt.set_position((0.0 if x < 0.5 else 1.0, -0.04))

    ax.set_xlim(-0.24, 1.24)
    ax.set_ylim(-0.18, 0.97)
    fig.tight_layout(pad=0.15)
    _save_pdf(fig, out_path, pad_inches=0.04)


def _plot_dolan_more_side_by_side(ds_cont: saes.Dataset, out_path: Path) -> dict[str, object]:
    """Render side-by-side Dolan-More profiles optically matched to 8.5-9 pt Times at 0.96\\textwidth."""
    known_optima = {inst: 0.0 for inst in ds_cont.instances}
    prof_fit = saes.profiles(
        ds_cont,
        metric="best_fitness",
        alpha=0.05,
        max_tau=10.0,
        paired=False,
        posthoc_correction="holm",
        epsilon=1e-8,
        reference_optima=known_optima,
    )
    prof_time = saes.profiles(
        ds_cont,
        metric="runtime_ms",
        alpha=0.05,
        max_tau=10.0,
        paired=False,
        posthoc_correction="holm",
        epsilon=1e-8,
    )

    palette = {
        "DualAnnealing": "#0072B2",
        "DE": "#009E73",
        "PSO": "#D55E00",
        "ES_10_20": "#CC79A7",
        "PowellRestarts": "#E69F00",
        "NelderMeadRestarts": "#56B4E9",
    }
    linestyles = {
        "DualAnnealing": "-",
        "DE": "--",
        "PSO": "-.",
        "ES_10_20": ":",
        "PowellRestarts": (0, (3, 1, 1, 1)),
        "NelderMeadRestarts": (0, (5, 2)),
    }
    display_names = {
        "DualAnnealing": "DualAnnealing",
        "DE": "DE",
        "PSO": "PSO",
        "ES_10_20": "ES (10,20)",
        "PowellRestarts": "PowellRestarts",
        "NelderMeadRestarts": "NelderMead",
    }

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.85,
    })

    fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.75), sharey=True)
    panels = [
        (axes[0], prof_fit, "Solution quality (best_fitness)", True),
        (axes[1], prof_time, "Computational cost (runtime_ms)", False),
    ]

    for ax, prof, title, is_left in panels:
        for curve in prof.curves:
            alg = curve.algorithm
            ax.step(
                curve.tau_values,
                curve.rho_values,
                where="post",
                label=display_names.get(alg, alg),
                color=palette.get(alg, "#334155"),
                linestyle=linestyles.get(alg, "-"),
                linewidth=1.8,
            )
        ax.set_xscale("log")
        ax.set_ylim(-0.02, 1.04)
        ax.set_xlabel(r"Performance ratio $\tau$ (log scale)", fontsize=8.0, fontweight="normal")
        ax.set_title(title, fontsize=8.2, fontweight="normal", pad=5)
        ax.tick_params(axis="both", labelsize=7.4)
        ax.grid(True, which="major", linestyle="--", alpha=0.45, color="#94a3b8")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if is_left:
            ax.set_ylabel(r"Instances solved $\rho_s(\tau)$", fontsize=8.0, fontweight="normal")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=6,
        frameon=False,
        fontsize=7.6,
        bbox_to_anchor=(0.5, -0.02),
        handlelength=2.0,
        columnspacing=1.1,
    )
    fig.tight_layout(rect=(0.0, 0.09, 1.0, 1.0), w_pad=1.0)
    _save_pdf(fig, out_path)

    return {
        "fitness_epsilon": prof_fit.epsilon,
        "fitness_max_tau": prof_fit.max_tau,
        "fitness_meta_rankings": [
            {
                "algorithm": m.algorithm,
                "copeland": m.copeland_score,
                "efficiency": m.efficiency,
                "robustness": m.robustness,
            }
            for m in prof_fit.meta_rankings
        ],
        "runtime_max_tau": prof_time.max_tau,
        "runtime_meta_rankings": [
            {
                "algorithm": m.algorithm,
                "copeland": m.copeland_score,
                "efficiency": m.efficiency,
                "robustness": m.robustness,
            }
            for m in prof_time.meta_rankings
        ],
    }


def main() -> None:
    ds_moo = saes.datasets.load_metaheuristics()
    assert saes.validate(ds_moo).is_valid

    moo_cd = saes.statistics.friedman_nemenyi(ds_moo, metric="HV", alpha=0.05)
    moo_aligned = saes.statistics.friedman_aligned_ranks(ds_moo, metric="HV", alpha=0.05)
    moo_quade = saes.statistics.quade(ds_moo, metric="HV", alpha=0.05)
    moo_rm = saes.statistics.rm_anova(ds_moo, metric="HV", alpha=0.05, greenhouse_geisser=True)
    moo_pl = saes.statistics.bayesian_plackett_luce(ds_moo, metric="HV", num_samples=400, seed=42)
    moo_bsr = saes.statistics.bayesian_signed_rank(
        ds_moo, metric="HV", rope=0.01, algo_a="NSGAII", algo_b="SMPSO"
    )
    moo_forest = saes.statistics.effect_size_forest(ds_moo, metric="HV", instance="DTLZ2", paired=False)

    _generate_moo_cd(ds_moo, FIG_DIR / "moo_cd.pdf")
    _generate_moo_pl(ds_moo, FIG_DIR / "moo_pl.pdf")
    _generate_moo_forest(ds_moo, FIG_DIR / "moo_forest.pdf")
    _generate_bayes_simplex(ds_moo, "HV", "NSGAII", "SMPSO", FIG_DIR / "moo_bayes_simplex.pdf", rope=0.01)

    ds_zcat = saes.datasets.load_zcat_benchmark()
    zcat_cd = saes.statistics.friedman_nemenyi(ds_zcat, metric="HV", alpha=0.05)
    zcat_rm = saes.statistics.rm_anova(ds_zcat, metric="HV", alpha=0.05, greenhouse_geisser=True)

    zdt_col = pareto.load_zdt_fronts()
    dtlz_col = pareto.load_dtlz_fronts()
    eaf_diff = pareto.eaf_difference(
        zdt_col,
        instance="ZDT1",
        algo_a="NSGA-II",
        algo_b="MOEA/D",
        n_permutations=300,
        seed=42,
    )
    eaf_diff_zdt3 = pareto.eaf_difference(
        zdt_col,
        instance="ZDT3",
        algo_a="SPEA2",
        algo_b="MOEA/D",
        n_permutations=300,
        seed=42,
    )
    cov_zdt1 = pareto.coverage(zdt_col, instance="ZDT1")
    cov_dtlz2 = pareto.coverage(dtlz_col, instance="DTLZ2")
    _generate_pareto_eaf_diff(zdt_col, FIG_DIR / "pareto_eaf_diff.pdf")
    _generate_pareto_zdt3_attainment(zdt_col, FIG_DIR / "pareto_zdt3_attainment.pdf")
    _generate_pareto_dtlz2_3d(dtlz_col, FIG_DIR / "pareto_dtlz2_3d.pdf")
    zdt_ind_ds = zdt_col.to_indicators_dataset(indicators=["HV", "IGD+", "EPS"])
    dtlz_ind_ds = dtlz_col.to_indicators_dataset(indicators=["HV", "IGD+", "EPS"])

    ds_ml = saes.datasets.load_ml_multidataset()
    ml_cd = saes.statistics.friedman_nemenyi(ds_ml, metric="accuracy", alpha=0.05)
    ml_aligned = saes.statistics.friedman_aligned_ranks(ds_ml, metric="accuracy", alpha=0.05)
    ml_quade = saes.statistics.quade(ds_ml, metric="accuracy", alpha=0.05)
    ml_pl = saes.statistics.bayesian_plackett_luce(ds_ml, metric="accuracy", num_samples=400, seed=42)
    ml_bsr = saes.statistics.bayesian_signed_rank(
        ds_ml, metric="accuracy", rope=0.01, algo_a="ExtraTrees", algo_b="RandomForest"
    )
    _generate_bayes_simplex(
        ds_ml, "accuracy", "ExtraTrees", "RandomForest", FIG_DIR / "ml_bayes_simplex.pdf", rope=0.01
    )

    cell_kc1 = (
        ds_ml.get_cell("KC1_Defects", "accuracy")
        .pivot(index="run_id", columns="algorithm", values="value")
        .dropna()
    )
    # Repeated 10-fold CV: rho = n_test / (n_train + n_test) = 1/10 so rho / (1 - rho) = 1/9
    cv_rho = 1.0 / 10.0
    eq_margin = 0.01  # Unified +/- 0.01 (1 percentage point) practical equivalence margin
    bct_eq = saes.statistics.bayesian_correlated_ttest(
        cell_kc1["ExtraTrees"].to_numpy(dtype=float),
        cell_kc1["RandomForest"].to_numpy(dtype=float),
        algo_a="ExtraTrees",
        algo_b="RandomForest",
        rope=eq_margin,
        rho=cv_rho,
        maximize=True,
    )
    tost_eq = saes.tost(
        cell_kc1["ExtraTrees"].to_numpy(dtype=float),
        cell_kc1["RandomForest"].to_numpy(dtype=float),
        low_eqbound=eq_margin,
        alpha=0.05,
        paired=True,
        rho=cv_rho,
        group_1="ExtraTrees",
        group_2="RandomForest",
    )

    cell_ion = (
        ds_ml.get_cell("Ionosphere", "accuracy")
        .pivot(index="run_id", columns="algorithm", values="value")
        .dropna()
    )
    bct_sep = saes.statistics.bayesian_correlated_ttest(
        cell_ion["SVC_RBF"].to_numpy(dtype=float),
        cell_ion["KNN"].to_numpy(dtype=float),
        algo_a="SVC_RBF",
        algo_b="KNN",
        rope=eq_margin,
        rho=cv_rho,
        maximize=True,
    )
    tost_sep = saes.tost(
        cell_ion["SVC_RBF"].to_numpy(dtype=float),
        cell_ion["KNN"].to_numpy(dtype=float),
        low_eqbound=eq_margin,
        alpha=0.05,
        paired=True,
        rho=cv_rho,
        group_1="SVC_RBF",
        group_2="KNN",
    )
    mdes_paired = saes.compute_minimum_detectable_effect(n=len(cell_ion), target_power=0.80, alpha=0.05, paired=True)

    ds_cont = saes.datasets.load_continuous_blackbox()
    cont_profiles = _plot_dolan_more_side_by_side(ds_cont, FIG_DIR / "continuous_dolan_more.pdf")
    cont_cd = saes.statistics.friedman_nemenyi(ds_cont, metric="best_fitness", alpha=0.05)
    cont_quade = saes.statistics.quade(ds_cont, metric="best_fitness", alpha=0.05)
    cont_pl = saes.statistics.bayesian_plackett_luce(ds_cont, metric="best_fitness", num_samples=400, seed=42)

    cell_ras = ds_cont.get_cell("Rastrigin", "best_fitness")
    groups_ras = {str(alg): grp["value"].to_numpy(dtype=float) for alg, grp in cell_ras.groupby("algorithm")}
    ras_levene = saes.statistics.levene(groups_ras, alpha=0.05)
    ras_shapiro = saes.statistics.shapiro(groups_ras, alpha=0.05)
    ras_welch = saes.statistics.anova_welch(groups_ras, alpha=0.05)
    ras_kw = saes.statistics.kruskal(groups_ras, alpha=0.05)
    ras_gh = saes.statistics.games_howell(groups_ras, alpha=0.05)
    ras_dunn = saes.statistics.dunn(groups_ras, alpha=0.05, p_adjust="holm")
    ras_conover = saes.statistics.conover_iman(groups_ras, alpha=0.05, p_adjust="holm")

    algos = sorted(groups_ras.keys())
    k = len(algos)
    raw_p = np.ones((k, k), dtype=float)
    for i in range(k):
        for j in range(i + 1, k):
            mw = saes.statistics.mann_whitney({algos[i]: groups_ras[algos[i]], algos[j]: groups_ras[algos[j]]})
            raw_p[i, j] = raw_p[j, i] = mw.p_value
    p_shaffer = saes.statistics.adjust_pvalues_shaffer(raw_p)
    p_bh, _ = saes.statistics.adjust_pvalues_bergmann_hommel(raw_p)

    dtlz2_hv = ds_moo.get_cell("DTLZ2", "HV").groupby("algorithm")["value"].mean().to_dict()
    cov_zdt3 = pareto.coverage(zdt_col, instance="ZDT3")

    summary = {
        "saes_version": saes.__version__,
        "moo_friedman_stat": moo_cd.friedman_stat,
        "moo_friedman_p": moo_cd.friedman_p_value,
        "moo_iman_davenport_stat": moo_cd.iman_davenport_f,
        "moo_iman_davenport_p": moo_cd.iman_davenport_p_value,
        "moo_cd": moo_cd.cd,
        "moo_ranks": [r.model_dump() for r in moo_cd.ranks],
        "moo_aligned_p": moo_aligned.p_value,
        "moo_quade_p": moo_quade.p_value,
        "moo_rm_p": moo_rm.p_value,
        "moo_rm_gg_eps": moo_rm.sphericity_epsilon,
        "moo_pl": [it.model_dump() for it in moo_pl.items[:3]],
        "moo_bsr_right": moo_bsr.p_right,
        "moo_forest_ref": moo_forest.reference_algorithm,
        "moo_dtlz2_means": dtlz2_hv,
        "moo_forest_items": [
            it.model_dump()
            for it in moo_forest.items
            if it.algorithm in {"SMPSO", "NSGAII"}
        ],
        "zcat_friedman_p": zcat_cd.friedman_p_value,
        "zcat_rm_p": zcat_rm.p_value,
        "zcat_rm_gg_eps": zcat_rm.sphericity_epsilon,
        "pareto_eaf_zdt1_ks": eaf_diff.ks_statistic,
        "pareto_eaf_zdt1_p": eaf_diff.p_value,
        "pareto_eaf_zdt1_max_a": eaf_diff.max_advantage_a,
        "pareto_eaf_zdt1_max_b": eaf_diff.max_advantage_b,
        "pareto_eaf_zdt3_ks": eaf_diff_zdt3.ks_statistic,
        "pareto_eaf_zdt3_p": eaf_diff_zdt3.p_value,
        "pareto_zdt1_reps": [
            {"algorithm": r.algorithm, "mean_hv": r.mean_hv, "mean_igd_plus": r.mean_igd_plus}
            for r in cov_zdt1.representative_runs
        ],
        "pareto_zdt1_cov": [
            {"a": c.algo_a, "b": c.algo_b, "mean": c.mean}
            for c in cov_zdt1.coverage_matrix
            if {c.algo_a, c.algo_b} == {"NSGA-II", "MOEA/D"}
        ],
        "pareto_zdt3_reps": [
            {"algorithm": r.algorithm, "mean_hv": r.mean_hv, "mean_igd_plus": r.mean_igd_plus}
            for r in cov_zdt3.representative_runs
        ],
        "pareto_dtlz2_reps": [
            {"algorithm": r.algorithm, "mean_hv": r.mean_hv, "mean_igd_plus": r.mean_igd_plus}
            for r in cov_dtlz2.representative_runs
        ],
        "pareto_zdt_rows": len(zdt_ind_ds.df),
        "pareto_dtlz_rows": len(dtlz_ind_ds.df),
        "ml_friedman_stat": ml_cd.friedman_stat,
        "ml_friedman_p": ml_cd.friedman_p_value,
        "ml_cd": ml_cd.cd,
        "ml_aligned_p": ml_aligned.p_value,
        "ml_quade_p": ml_quade.p_value,
        "ml_pl_top": ml_pl.items[0].model_dump(),
        "ml_bsr_rope": ml_bsr.p_rope,
        "ml_cv_rho": cv_rho,
        "ml_eq_margin": eq_margin,
        "ml_bct_eq_rope": bct_eq.p_rope,
        "ml_tost_eq_p": tost_eq.p_value,
        "ml_tost_eq_ci": [tost_eq.ci_lower, tost_eq.ci_upper],
        "ml_bct_sep_left": bct_sep.p_left,
        "ml_tost_sep_p": tost_sep.p_value,
        "mdes_dz": mdes_paired,
        "cont_friedman_stat": cont_cd.friedman_stat,
        "cont_friedman_p": cont_cd.friedman_p_value,
        "cont_quade_p": cont_quade.p_value,
        "cont_pl_top": cont_pl.items[0].model_dump(),
        "rastrigin_shapiro_passed": sum(1 for a in ras_shapiro if a.passed),
        "rastrigin_levene_p": ras_levene.p_value,
        "rastrigin_welch_p": ras_welch.p_value,
        "rastrigin_kw_p": ras_kw.p_value,
        "rastrigin_gh_sig": sum(1 for c in ras_gh.comparisons if c.is_significant),
        "rastrigin_dunn_sig": sum(1 for c in ras_dunn.comparisons if c.is_significant),
        "rastrigin_conover_sig": sum(1 for c in ras_conover.comparisons if c.is_significant),
        "shaffer_sig": int(np.sum(p_shaffer[np.triu_indices(k, 1)] < 0.05)),
        "bh_sig": int(np.sum(p_bh[np.triu_indices(k, 1)] < 0.05)),
        "profiles": cont_profiles,
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
