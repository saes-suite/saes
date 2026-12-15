"""Mathematical verification tests for dominance filtering, set coverage, and quality indicators."""

from __future__ import annotations

import numpy as np
import pytest

import saes
from saes.plugins import pareto as saes_pareto
from saes.plugins.pareto.dominance import (
    compute_coverage_and_representatives,
    compute_set_coverage,
    filter_nondominated_array,
)
from saes.plugins.pareto.indicators import (
    compute_additive_epsilon,
    compute_gd,
    compute_hypervolume,
    compute_igd,
    compute_igd_plus,
    compute_spacing,
)


def test_nondominated_filtering_2d_and_3d() -> None:
    pts_2d = np.array(
        [
            [1.0, 4.0],
            [2.0, 2.0],
            [3.0, 3.0],  # dominated by (2, 2)
            [4.0, 1.0],
            [2.0, 2.0],  # duplicate
            [5.0, 5.0],  # dominated
        ]
    )
    nd, _ = filter_nondominated_array(pts_2d)
    assert nd.shape == (3, 2)
    expected = {(1.0, 4.0), (2.0, 2.0), (4.0, 1.0)}
    assert {tuple(row) for row in nd} == expected

    # Maximization on both objectives: (5, 5) dominates everything
    nd_max, _ = filter_nondominated_array(pts_2d, minimize=(False, False))
    assert nd_max.shape == (1, 2)
    assert tuple(nd_max[0]) == (5.0, 5.0)

    # 3D exact filtering
    pts_3d = np.array(
        [
            [1.0, 2.0, 3.0],
            [2.0, 1.0, 3.0],
            [2.0, 2.0, 2.0],
            [2.5, 2.5, 3.5],  # dominated by (1,2,3), (2,1,3), (2,2,2)
            [3.0, 3.0, 3.0],  # dominated
        ]
    )
    nd3, _ = filter_nondominated_array(pts_3d)
    assert nd3.shape == (3, 3)


def test_exact_2d_and_3d_hypervolume() -> None:
    # 2D analytic case: points (1, 3) and (2, 1) with ref (4, 4)
    # Region = [1, 4]x[3, 4] (= 3*1 = 3) + [2, 4]x[1, 3] (= 2*2 = 4) => total = 7.0
    pts_2d = np.array([[1.0, 3.0], [2.0, 1.0], [3.0, 3.5]])  # (3, 3.5) is dominated
    hv_2d = compute_hypervolume(pts_2d, np.array([4.0, 4.0]))
    assert hv_2d == pytest.approx(7.0, rel=1e-12)

    # 3D analytic case: single box [1, 3] x [2, 5] x [0, 4] => volume = 2 * 3 * 4 = 24.0
    pts_3d_single = np.array([[1.0, 2.0, 0.0]])
    assert compute_hypervolume(pts_3d_single, np.array([3.0, 5.0, 4.0])) == pytest.approx(24.0, rel=1e-12)

    # 3D union of two boxes against ref (2, 2, 2):
    # A=(0, 1, 0) -> vol 2*1*2 = 4; B=(1, 0, 0) -> vol 1*2*2 = 4; intersection [1,2]x[1,2]x[0,2] = 2 => union = 6.0
    pts_3d_two = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
    assert compute_hypervolume(pts_3d_two, np.array([2.0, 2.0, 2.0])) == pytest.approx(6.0, rel=1e-12)


def test_igd_igd_plus_gd_epsilon_spacing_and_coverage() -> None:
    ref = np.array([[0.0, 1.0], [0.5, 0.5], [1.0, 0.0]])
    shifted = ref + 0.2

    assert compute_igd(ref, ref) == pytest.approx(0.0)
    assert compute_igd_plus(ref, ref) == pytest.approx(0.0)
    assert compute_gd(ref, ref) == pytest.approx(0.0)
    assert compute_additive_epsilon(ref, ref) == pytest.approx(0.0)

    # Shifting every point by (+0.2, +0.2): additive epsilon == 0.2, IGD+ == sqrt(0.08)
    assert compute_additive_epsilon(shifted, ref) == pytest.approx(0.2, rel=1e-12)
    assert compute_igd_plus(shifted, ref) == pytest.approx(np.sqrt(0.08), rel=1e-12)
    assert compute_igd(shifted, ref) > 0.0
    assert compute_spacing(ref) == pytest.approx(0.0, abs=1e-12)

    # Set coverage: ref completely dominates shifted, shifted covers 0% of ref
    assert compute_set_coverage(ref, shifted) == pytest.approx(1.0)
    assert compute_set_coverage(shifted, ref) == pytest.approx(0.0)


def test_to_indicators_dataset_produces_valid_saes_dataset() -> None:
    coll = saes_pareto.create_demo_collection(n_runs=6, seed=7)
    ds = coll.to_indicators_dataset(indicators=["HV", "IGD+", "IGD", "EPS", "Spacing"])

    val_report = saes.validate(ds)
    assert val_report.is_valid, f"Generated SAES Dataset failed validation: {val_report.errors}"
    assert set(ds.algorithms) == {"NSGA-II", "MOEA/D", "SPEA2", "SMPSO"}
    assert set(ds.instances) == {"ZDT1", "ZDT2", "ZDT3", "DTLZ2"}
    assert set(ds.metrics) == {"HV", "IGD+", "IGD", "EPS", "Spacing"}

    # Confirm seamless end-to-end execution with SAES statistical tests
    cd = saes.statistics.friedman_nemenyi(ds, metric="IGD+")
    assert len(cd.ranks) == 4

    cov_rep = compute_coverage_and_representatives(coll, instance="ZDT1")
    assert len(cov_rep.representative_runs) == 4
    assert len(cov_rep.coverage_matrix) == 16

    # Verify mean_hv and mean_igd_plus in coverage match to_indicators_dataset() exactly
    for rep in cov_rep.representative_runs:
        hv_ds = ds.df[
            (ds.df["instance"] == "ZDT1") & (ds.df["algorithm"] == rep.algorithm) & (ds.df["metric"] == "HV")
        ]["value"].mean()
        igdp_ds = ds.df[
            (ds.df["instance"] == "ZDT1") & (ds.df["algorithm"] == rep.algorithm) & (ds.df["metric"] == "IGD+")
        ]["value"].mean()
        assert rep.mean_hv is not None
        assert rep.mean_hv == pytest.approx(float(hv_ds), rel=1e-6, abs=1e-6)
        assert rep.mean_igd_plus == pytest.approx(float(igdp_ds), rel=1e-6, abs=1e-6)


def test_indicator_normalization_by_reference_front_and_unnormalized_option() -> None:
    """Default normalize=True uses reference-front bounds (jMetal); normalize=False uses raw objective space."""
    ref = np.array([[0.0, 100.0], [5.0, 50.0], [10.0, 0.0]])
    # Algorithm A shifted by (+1, +10) = (+0.1, +0.1) in reference-normalized [0, 1]^2 space
    algo_a = ref + np.array([1.0, 10.0])
    # Distant outlier algorithm B should NOT alter Algorithm A's normalized score
    algo_b = ref + np.array([50.0, 500.0])

    coll_single = saes_pareto.FrontCollection.from_arrays(
        {"AlgoA": [algo_a]},
        instance="Scaled",
        reference_front=ref,
    )
    coll_with_outlier = saes_pareto.FrontCollection.from_arrays(
        {"AlgoA": [algo_a], "OutlierB": [algo_b]},
        instance="Scaled",
        reference_front=ref,
    )

    ds_norm_single = coll_single.to_indicators_dataset(indicators=["IGD+", "EPS", "HV"], normalize=True)
    ds_norm_both = coll_with_outlier.to_indicators_dataset(indicators=["IGD+", "EPS", "HV"], normalize=True)

    for metric in ("IGD+", "EPS", "HV"):
        v_single = float(
            ds_norm_single.df[(ds_norm_single.df["algorithm"] == "AlgoA") & (ds_norm_single.df["metric"] == metric)][
                "value"
            ].iloc[0]
        )
        v_both = float(
            ds_norm_both.df[(ds_norm_both.df["algorithm"] == "AlgoA") & (ds_norm_both.df["metric"] == metric)][
                "value"
            ].iloc[0]
        )
        assert v_single == pytest.approx(v_both, rel=1e-12)

    # In reference-normalized space, shift (+1, +10) / (10, 100) = (+0.1, +0.1) => EPS = 0.1, IGD+ = sqrt(0.02)
    eps_norm = float(ds_norm_single.df[ds_norm_single.df["metric"] == "EPS"]["value"].iloc[0])
    igdp_norm = float(ds_norm_single.df[ds_norm_single.df["metric"] == "IGD+"]["value"].iloc[0])
    assert eps_norm == pytest.approx(0.1, rel=1e-12)
    assert igdp_norm == pytest.approx(np.sqrt(0.02), rel=1e-12)

    # Unnormalized (normalize=False): matches raw compute_igd_plus / compute_additive_epsilon directly
    ds_raw = coll_single.to_indicators_dataset(indicators=["IGD+", "EPS", "HV"], normalize=False)
    eps_raw = float(ds_raw.df[ds_raw.df["metric"] == "EPS"]["value"].iloc[0])
    igdp_raw = float(ds_raw.df[ds_raw.df["metric"] == "IGD+"]["value"].iloc[0])
    assert eps_raw == pytest.approx(compute_additive_epsilon(algo_a, ref), rel=1e-12)
    assert igdp_raw == pytest.approx(compute_igd_plus(algo_a, ref), rel=1e-12)
    assert igdp_raw != pytest.approx(igdp_norm, rel=1e-2)

    # Coverage representative scores also respect normalize=False
    cov_raw = compute_coverage_and_representatives(coll_single, instance="Scaled", normalize=False)
    assert cov_raw.representative_runs[0].mean_igd_plus == pytest.approx(igdp_raw, rel=1e-6)
