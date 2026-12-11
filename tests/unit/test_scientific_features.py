"""Unit and integration tests for new scientific tabs: Profiles, Power, Publication, and Reproducibility."""

import io
import json

import numpy as np
import pandas as pd
import pytest

import saes


@pytest.fixture
def sample_multi_instance_dataset() -> saes.Dataset:
    csv_data = """algorithm,instance,metric,run_id,value,maximize
NSGAII,ZDT1,HV,0,0.662,True
NSGAII,ZDT1,HV,1,0.661,True
NSGAII,ZDT1,HV,2,0.663,True
MOEAD,ZDT1,HV,0,0.668,True
MOEAD,ZDT1,HV,1,0.667,True
MOEAD,ZDT1,HV,2,0.669,True
SPEA2,ZDT1,HV,0,0.650,True
SPEA2,ZDT1,HV,1,0.651,True
SPEA2,ZDT1,HV,2,0.649,True
NSGAII,ZDT2,HV,0,0.440,True
NSGAII,ZDT2,HV,1,0.442,True
NSGAII,ZDT2,HV,2,0.441,True
MOEAD,ZDT2,HV,0,0.430,True
MOEAD,ZDT2,HV,1,0.432,True
MOEAD,ZDT2,HV,2,0.431,True
SPEA2,ZDT2,HV,0,0.450,True
SPEA2,ZDT2,HV,1,0.452,True
SPEA2,ZDT2,HV,2,0.451,True
"""
    return saes.load(io.StringIO(csv_data))


def test_performance_profiles_computation(sample_multi_instance_dataset: saes.Dataset) -> None:
    res = saes.compute_performance_profiles(sample_multi_instance_dataset, metric="HV", alpha=0.05)

    assert res.metric == "HV"
    assert res.maximize is True
    assert len(res.curves) == 3
    assert len(res.wtl_matrix) == 3
    assert len(res.meta_rankings) == 3

    # Check curve properties
    for curve in res.curves:
        assert len(curve.tau_values) > 0
        assert len(curve.rho_values) == len(curve.tau_values)
        assert 0.0 <= curve.efficiency <= 1.0
        assert 0.0 <= curve.robustness <= 1.0
        assert curve.robustness >= curve.efficiency

    # Check WTL matrix diagonal is neutral
    for i, row in enumerate(res.wtl_matrix):
        assert row[i].wins == 0
        assert row[i].losses == 0

    # Check meta-rankings ordering
    assert res.meta_rankings[0].rank == 1
    assert res.meta_rankings[-1].rank == 3


def test_statistical_power_and_sample_size_estimation(sample_multi_instance_dataset: saes.Dataset) -> None:
    # 1. Exact power computation
    power_high = saes.stats.power.calculate_statistical_power(n=30, effect_size=0.8, alpha=0.05)
    assert power_high > 0.85

    power_low = saes.stats.power.calculate_statistical_power(n=5, effect_size=0.2, alpha=0.05)
    assert power_low < 0.20

    # 2. A priori sample size recommendation
    rec = saes.stats.power.estimate_required_sample_size(target_power=0.80, effect_size=0.50, alpha=0.05)
    assert rec.recommended_n_independent > 20
    assert rec.recommended_n_paired < rec.recommended_n_independent
    assert rec.recommended_n_nonparametric >= rec.recommended_n_independent

    # 3. Full power analysis over dataset
    power_res = saes.power(sample_multi_instance_dataset, metric="HV", alpha=0.05)
    assert len(power_res.sample_size_recommendations) >= 3
    assert len(power_res.power_curves) >= 3
    assert len(power_res.post_hoc_audit) > 0
    assert power_res.overall_power_health in ("Optimal", "Adequate", "Underpowered")


def test_reproducibility_artifacts_generation(sample_multi_instance_dataset: saes.Dataset) -> None:
    repro = saes.reproducibility(
        sample_multi_instance_dataset,
        metric="HV",
        alpha=0.05,
        filename="benchmark.csv",
    )

    assert "import saes" in repro.python_script
    assert "saes.compute_performance_profiles" in repro.python_script
    assert "saes.analyze_statistical_power" in repro.python_script

    # Validate notebook is parseable JSON and follows nbformat 4
    nb_dict = json.loads(repro.jupyter_notebook_json)
    assert nb_dict["nbformat"] == 4
    assert len(nb_dict["cells"]) >= 6

    # Validate manifest
    assert repro.manifest.row_count == 18
    assert len(repro.manifest.dataset_checksum_sha256) == 64


def test_performance_profiles_continuous_at_zero_and_reference_optima() -> None:
    """Near-zero and exact-zero minima must be treated continuously without a +1 jump."""
    rows = [
        # Sphere: best is exact 0.0; PSO is 1e-6 -> ratio = 1e-6 / 1e-8 = 100
        {"algorithm": "Best", "instance": "Sphere", "metric": "err", "run_id": 1, "value": 0.0, "maximize": False},
        {"algorithm": "PSO", "instance": "Sphere", "metric": "err", "run_id": 1, "value": 1e-6, "maximize": False},
        # Rosenbrock: best is 1e-10 (<= epsilon=1e-8); PSO is 1e-6 -> identical ratio = 100
        {
            "algorithm": "Best",
            "instance": "Rosenbrock",
            "metric": "err",
            "run_id": 1,
            "value": 1e-10,
            "maximize": False,
        },
        {"algorithm": "PSO", "instance": "Rosenbrock", "metric": "err", "run_id": 1, "value": 1e-6, "maximize": False},
    ]
    ds = saes.Dataset(df=pd.DataFrame(rows))
    res = saes.compute_performance_profiles(ds, metric="err", epsilon=1e-8, max_tau=200.0)
    pso_curve = next(c for c in res.curves if c.algorithm == "PSO")
    best_curve = next(c for c in res.curves if c.algorithm == "Best")

    assert best_curve.efficiency == pytest.approx(1.0)
    # PSO must NOT get efficiency == 0.5 from an artificial +1 shift on Sphere
    assert pso_curve.efficiency == pytest.approx(0.0)
    assert pso_curve.robustness == pytest.approx(1.0)
    assert res.epsilon == pytest.approx(1e-8)
    assert res.max_tau == pytest.approx(200.0)

    # Known reference optima support
    res_opt = saes.compute_performance_profiles(
        ds,
        metric="err",
        epsilon=1e-8,
        reference_optima={"Sphere": 0.0, "Rosenbrock": 0.0},
        max_tau=200.0,
    )
    pso_opt = next(c for c in res_opt.curves if c.algorithm == "PSO")
    assert pso_opt.efficiency == pytest.approx(0.0)
    assert pso_opt.robustness == pytest.approx(1.0)


def test_correlated_paired_tost_nadeau_bengio() -> None:
    """Correlated paired TOST with rho=1/10 inflates SE via Nadeau-Bengio correction."""
    rng = np.random.default_rng(7)
    x1 = 0.85 + rng.normal(0.0, 0.004, size=30)
    x2 = x1 + rng.normal(0.001, 0.003, size=30)

    uncorr = saes.tost(x1, x2, low_eqbound=0.01, paired=True, rho=0.0)
    corr = saes.tost(x1, x2, low_eqbound=0.01, paired=True, rho=1.0 / 10.0)

    assert uncorr.rho == pytest.approx(0.0)
    assert corr.rho == pytest.approx(0.1)
    assert "Correlated" in corr.test_name
    assert corr.p_value > uncorr.p_value
    assert (corr.ci_upper - corr.ci_lower) > (uncorr.ci_upper - uncorr.ci_lower)

    with pytest.raises(saes.StatisticalAnalysisError):
        saes.tost(x1, x2, low_eqbound=0.01, paired=False, rho=0.1)
