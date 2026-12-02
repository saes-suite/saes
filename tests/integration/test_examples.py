"""Integration tests verifying executable case studies and Jupyter walkthrough notebook."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType

EXAMPLES_DIR = Path(__file__).resolve().parents[2] / "examples"


def _load_module(script_name: str) -> ModuleType:
    path = EXAMPLES_DIR / script_name
    spec = importlib.util.spec_from_file_location(script_name.removesuffix(".py"), path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_case_study_metaheuristics_reproducible(tmp_path: Path) -> None:
    mod = _load_module("case_study_metaheuristics.py")
    summary = mod.run_case_study(tmp_path)

    assert summary["rows"] == 14700
    assert summary["instances"] == 12
    assert summary["zcat_rows"] == 12000
    assert summary["zcat_instances"] == 20
    assert summary["cell_analyses"] > 0
    assert (tmp_path / "table_hv.tex").stat().st_size > 0
    assert (tmp_path / "critical_distance_hv.svg").stat().st_size > 0
    assert (tmp_path / "plackett_luce_hv.svg").stat().st_size > 0
    assert (tmp_path / "effect_size_forest_dtlz2.svg").stat().st_size > 0
    assert (tmp_path / "zcat_critical_distance_hv.svg").stat().st_size > 0
    assert (tmp_path / "pareto_eaf_diff_zdt1.svg").stat().st_size > 0
    assert (tmp_path / "repro_script.py").stat().st_size > 0
    assert (tmp_path / "repro_notebook.ipynb").stat().st_size > 0
    assert (tmp_path / "environment_manifest.json").stat().st_size > 0


def test_case_study_continuous_reproducible(tmp_path: Path) -> None:
    mod = _load_module("case_study_continuous.py")
    summary = mod.run_case_study(tmp_path)

    assert summary["rows"] == 5400
    assert summary["instances"] == 15
    assert summary["shaffer_sig_pairs"] == 14
    assert summary["bergmann_hommel_sig_pairs"] == 14
    assert (tmp_path / "pairwise_continuous.tex").stat().st_size > 0
    assert (tmp_path / "omnibus_continuous.md").stat().st_size > 0
    assert (tmp_path / "continuous_cd_fitness.svg").stat().st_size > 0
    assert (tmp_path / "continuous_boxplot_rastrigin.svg").stat().st_size > 0
    assert (tmp_path / "summary.json").stat().st_size > 0


def test_case_study_ml_reproducible(tmp_path: Path) -> None:
    mod = _load_module("case_study_ml.py")
    summary = mod.run_case_study(tmp_path)

    assert summary["rows"] == 8100
    assert summary["n_instances"] == 15
    assert summary["dunnett_comparisons"] == 5
    assert summary["tost_equivalent_pair_established"] is True
    assert summary["tost_separated_pair_established"] is False
    assert (tmp_path / "table_ml_accuracy.tex").stat().st_size > 0
    assert (tmp_path / "ml_cd_accuracy.svg").stat().st_size > 0
    assert (tmp_path / "ml_plackett_luce_accuracy.svg").stat().st_size > 0
    assert (tmp_path / "summary.json").stat().st_size > 0


def test_walkthrough_notebook_executes_cleanly() -> None:
    nb_path = EXAMPLES_DIR / "saes_walkthrough.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    assert len(code_cells) >= 9

    namespace: dict[str, object] = {}
    for cell in code_cells:
        source = "".join(cell["source"])
        exec(compile(source, str(nb_path), "exec"), namespace)
