"""Unit tests for bundled SAES datasets, CSV inspection/repair APIs, and forest plotter."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import saes
from saes.domain.exceptions import InputError, VisualizationError
from saes.server.app import app
from saes.visualization.forest_plot import EffectSizeForestPlotGenerator

client = TestClient(app)


def test_bundled_datasets_load_and_validate() -> None:
    expected = [
        "continuous_blackbox_benchmark",
        "continuous_optimization_fitness",
        "continuous_optimization_low_scale",
        "continuous_optimization_scores",
        "metaheuristics_benchmark",
        "ml_classification_cv",
        "ml_multidataset_cv",
        "moo_pareto_indicators",
        "zcat_moo_benchmark",
    ]
    names = saes.datasets.list_datasets()
    assert names == expected

    described = saes.datasets.describe_datasets()
    assert len(described) == 9
    assert {item["filename"] for item in described} == {f"{n}.csv" for n in expected}

    # Alias resolution
    assert saes.datasets.dataset_path("metaheuristics").name == "metaheuristics_benchmark.csv"
    assert saes.datasets.dataset_path("swarmintelligence").name == "metaheuristics_benchmark.csv"
    assert saes.datasets.dataset_path("zcat").name == "zcat_moo_benchmark.csv"
    assert saes.datasets.dataset_path("ml_multidataset").name == "ml_multidataset_cv.csv"
    assert saes.datasets.dataset_path("blackbox").name == "continuous_blackbox_benchmark.csv"
    assert saes.datasets.dataset_path("moo").name == "moo_pareto_indicators.csv"
    assert saes.datasets.dataset_path("ml").name == "ml_classification_cv.csv"
    assert saes.datasets.dataset_path("example_metaheuristics").name == "continuous_optimization_fitness.csv"
    assert saes.datasets.dataset_path("sample_benchmark").name == "continuous_optimization_scores.csv"
    assert saes.datasets.dataset_path("prueba-ml").name == "continuous_optimization_low_scale.csv"

    # Every bundled dataset loads and passes strict validation
    expected_rows = {
        "metaheuristics_benchmark": 14700,
        "zcat_moo_benchmark": 12000,
        "ml_multidataset_cv": 8100,
        "continuous_blackbox_benchmark": 5400,
        "moo_pareto_indicators": 960,
        "ml_classification_cv": 480,
        "continuous_optimization_fitness": 120,
        "continuous_optimization_scores": 90,
        "continuous_optimization_low_scale": 90,
    }
    for ds_name, n_rows in expected_rows.items():
        ds = saes.datasets.load_dataset(ds_name)
        assert len(ds.df) == n_rows
        assert saes.validate(ds).is_valid

    # Convenience loaders
    assert len(saes.datasets.load_metaheuristics().df) == 14700
    assert len(saes.datasets.load_swarmintelligence().df) == 14700
    assert len(saes.datasets.load_zcat_benchmark().df) == 12000
    assert len(saes.datasets.load_ml_multidataset().df) == 8100
    assert len(saes.datasets.load_continuous_blackbox().df) == 5400
    assert len(saes.datasets.load_moo_indicators().df) == 960
    assert len(saes.datasets.load_ml_benchmark().df) == 480
    assert "Iris Species (UCI)" in saes.datasets.load_ml_benchmark().instances
    assert len(saes.datasets.load_continuous_optimization().df) == 120
    assert len(saes.datasets.load_optimization_scores().df) == 90
    assert len(saes.datasets.load_optimization_low_scale().df) == 90

    with pytest.raises(InputError, match="Unknown bundled dataset"):
        saes.datasets.dataset_path("nonexistent_dataset")


def test_inspect_and_repair_csv_programmatic() -> None:
    # 1. Empty CSV
    empty = saes.inspect_csv("   ")
    assert not empty.is_valid
    assert len(empty.missing_columns) == 6
    assert "INVALID" in empty.summary()

    # 2. Renamed headers (synonym suggestion) + corrupt rows
    messy_csv = "\n".join(
        [
            "solver,problem,indicator,seed,score,direction",
            "NSGAII,ZDT1,HV,0,0.65,True",
            "NSGAII,ZDT1,HV,1,0.66,True",
            "MOEAD,ZDT1,HV,0,0.68,True",
            "MOEAD,ZDT1,HV,-1,NaN,maybe",
            "null,ZDT1,HV,2,,",
        ]
    )
    insp = saes.inspect_csv(messy_csv)
    assert not insp.is_valid
    assert set(insp.missing_columns) == {"algorithm", "instance", "metric", "run_id", "value", "maximize"}
    assert insp.suggested_mapping == {
        "algorithm": "solver",
        "instance": "problem",
        "metric": "indicator",
        "run_id": "seed",
        "value": "score",
        "maximize": "direction",
    }

    # 3. Remap headers -> now row-level issues are detected
    remapped = saes.repair_csv(messy_csv, column_mapping=insp.suggested_mapping)
    assert not remapped.is_valid
    assert remapped.applied_mapping == insp.suggested_mapping

    insp2 = saes.inspect_csv(remapped.repaired_csv)
    assert insp2.missing_columns == []
    assert insp2.problematic_rows == 2
    assert insp2.problematic_row_indices == [4, 5]
    issue_types = {i.issue_type for i in insp2.issues}
    assert {"INVALID_INTEGER", "NAN_VALUE", "INVALID_BOOLEAN", "INVALID_TYPE", "EMPTY_CELL"}.issubset(issue_types)

    # 4. Repair row 4 via cell_edits and drop row 5 via drop_invalid_rows
    repaired = saes.repair_csv(
        remapped.repaired_csv,
        cell_edits={4: {"run_id": "1", "value": "0.69", "maximize": "True"}},
        drop_invalid_rows=True,
    )
    assert repaired.is_valid
    assert repaired.edited_cells == 3
    assert repaired.dropped_rows == 1
    assert repaired.remaining_issues == 0
    assert "VALID" in repaired.summary()

    # 5. Repair on empty input returns invalid
    rep_empty = saes.repair_csv("")
    assert not rep_empty.is_valid

    # 6. Explicit drop_row_indices
    rep_drop = saes.repair_csv(remapped.repaired_csv, drop_row_indices=[4, 5])
    assert rep_drop.is_valid
    assert rep_drop.dropped_rows == 2


def test_bundled_inspect_and_repair_rest_endpoints() -> None:
    res_bundled = client.get("/api/v1/datasets/bundled")
    assert res_bundled.status_code == 200
    body = res_bundled.json()
    assert len(body) == 9
    assert {item["name"] for item in body} == {
        "continuous_blackbox_benchmark",
        "continuous_optimization_fitness",
        "continuous_optimization_low_scale",
        "continuous_optimization_scores",
        "metaheuristics_benchmark",
        "ml_classification_cv",
        "ml_multidataset_cv",
        "moo_pareto_indicators",
        "zcat_moo_benchmark",
    }

    raw_csv = "\n".join(
        [
            "algorithm,instance,metric,run_id,value,maximize",
            "A,P1,M1,0,1.0,True",
            "A,P1,M1,1,bad,True",
            "B,P1,M1,0,2.0,True",
            "B,P1,M1,1,2.2,True",
        ]
    )
    res_insp = client.post("/api/v1/datasets/inspect", json={"content": raw_csv})
    assert res_insp.status_code == 200
    insp_data = res_insp.json()
    assert insp_data["is_valid"] is False
    assert insp_data["problematic_row_indices"] == [2]

    res_rep = client.post(
        "/api/v1/datasets/repair",
        json={
            "content": raw_csv,
            "cell_edits": {"2": {"value": "1.1"}},
        },
    )
    assert res_rep.status_code == 200
    rep_data = res_rep.json()
    assert rep_data["is_valid"] is True
    assert rep_data["edited_cells"] == 1


def test_forest_plot_generator_all_metrics_and_interactive() -> None:
    ds = saes.datasets.load_ml_benchmark()
    gen = EffectSizeForestPlotGenerator()
    assert "Forest" in gen.name
    assert "noncentral" in gen.description.lower()

    for effect_metric in ("hedges_g", "cohens_d", "a12", "cliffs_delta"):
        fig = gen.plot(
            ds.df,
            metric="accuracy",
            instance="Iris (Fisher, 1936)",
            effect_metric=effect_metric,
            paired=True,
        )
        assert fig is not None
        plt.close(fig)

        fig_int = gen.plot_interactive(
            ds.df,
            metric="accuracy",
            instance="Iris (Fisher, 1936)",
            effect_metric=effect_metric,
            paired=True,
        )
        assert len(fig_int.data) == 1

    with pytest.raises(VisualizationError):
        gen.plot(pd.DataFrame({"foo": [1, 2]}))


def test_plackett_luce_plot_handles_concentrated_discrete_ranks() -> None:
    ds_zcat = saes.datasets.load_zcat_benchmark()
    svg_bytes, media_type, ext = saes.export_plot(
        ds_zcat,
        plot_type="plackett-luce",
        metric="HV",
        num_samples=400,
        export_format="svg",
    )
    assert media_type == "image/svg+xml"
    assert ext == "svg"
    assert len(svg_bytes) > 500
    fig_int = saes.plot(ds_zcat, plot_type="plackett-luce", metric="HV", num_samples=400, interactive=True)
    assert len(fig_int.data) == 2
