"""Bundled benchmark datasets shipped directly inside the ``saes`` package.

All curated CSV datasets live under ``saes.data`` (automatically packaged in
PyPI wheels and editable installs) so quickstarts, tutorials, tests, and paper
reproduction scripts work out of the box after ``pip install saes``.
"""

from __future__ import annotations

from importlib import resources
from pathlib import Path

from saes.api import load
from saes.domain.exceptions import InputError
from saes.domain.models import Dataset

BUNDLED_DATASETS: dict[str, dict[str, str]] = {
    "metaheuristics_benchmark": {
        "filename": "metaheuristics_benchmark.csv",
        "description": (
            "7 multi-objective particle swarm & evolutionary optimizers "
            "x 12 DTLZ/ZDT instances x 7 quality indicators x 25 independent runs (14,700 rows)."
        ),
    },
    "zcat_moo_benchmark": {
        "filename": "zcat_moo_benchmark.csv",
        "description": (
            "5 multi-objective evolutionary algorithms (MOEAD, MOEADDE, NSGAII, NSGAIIDE, SMPSO) "
            "x 20 ZCAT benchmark problems (ZCAT1-ZCAT20) x 4 indicators (EP, HV, IGD+, NHV) "
            "x 30 independent runs (12,000 rows)."
        ),
    },
    "ml_multidataset_cv": {
        "filename": "ml_multidataset_cv.csv",
        "description": (
            "6 real scikit-learn classifiers (ExtraTrees, HistGradientBoosting, KNN, "
            "LogisticRegression, RandomForest, SVC_RBF) x 15 real UCI/OpenML/NASA classification datasets "
            "x 3 metrics (accuracy, f1_macro, log_loss) x 30 paired 3x10-fold CV splits (8,100 rows)."
        ),
    },
    "continuous_blackbox_benchmark": {
        "filename": "continuous_blackbox_benchmark.csv",
        "description": (
            "6 derivative-free stochastic optimizers (DE, DualAnnealing, ES_10_20, "
            "NelderMeadRestarts, PSO, PowellRestarts) under an equal 2,000-evaluation budget "
            "x 15 shifted 10D continuous functions x 2 metrics (best_fitness, runtime_ms) "
            "x 30 independent runs (5,400 rows)."
        ),
    },
    "moo_pareto_indicators": {
        "filename": "moo_pareto_indicators.csv",
        "description": (
            "4 multi-objective evolutionary algorithms (MOEA/D, NSGA-II, SMPSO, SPEA2) "
            "x 4 ZDT/DTLZ instances x 5 Pareto quality indicators (EPS, HV, IGD, IGD+, Spacing) x 12 runs (960 rows)."
        ),
    },
    "ml_classification_cv": {
        "filename": "ml_classification_cv.csv",
        "description": (
            "4 machine learning classifiers (KNN, MLP, RandomForest, SVM) "
            "x 3 Iris benchmark variants x 2 metrics (accuracy, loss) x 20 CV folds (480 rows)."
        ),
    },
    "continuous_optimization_fitness": {
        "filename": "continuous_optimization_fitness.csv",
        "description": (
            "3 single-objective metaheuristics (DE, GA, PSO) "
            "x 4 continuous benchmark functions (Ackley, Rastrigin, Rosenbrock, Sphere) "
            "minimizing Fitness across 10 runs (120 rows)."
        ),
    },
    "continuous_optimization_scores": {
        "filename": "continuous_optimization_scores.csv",
        "description": (
            "3 metaheuristics (DE, GA, PSO) x 3 continuous functions (Rastrigin, Rosenbrock, Sphere) "
            "maximizing percentage-scale Score across 10 runs (90 rows)."
        ),
    },
    "continuous_optimization_low_scale": {
        "filename": "continuous_optimization_low_scale.csv",
        "description": (
            "3 metaheuristics (DE, GA, PSO) x 3 continuous functions (Rastrigin, Rosenbrock, Sphere) "
            "maximizing small-scale Score across 10 runs (90 rows)."
        ),
    },
}

_ALIASES: dict[str, str] = {
    "metaheuristics_benchmark": "metaheuristics_benchmark",
    "metaheuristics_benchmark.csv": "metaheuristics_benchmark",
    "metaheuristics": "metaheuristics_benchmark",
    "swarmintelligence": "metaheuristics_benchmark",
    "swarmintelligence.csv": "metaheuristics_benchmark",
    "zcat_moo_benchmark": "zcat_moo_benchmark",
    "zcat_moo_benchmark.csv": "zcat_moo_benchmark",
    "zcat": "zcat_moo_benchmark",
    "zcat_study": "zcat_moo_benchmark",
    "ml_multidataset_cv": "ml_multidataset_cv",
    "ml_multidataset_cv.csv": "ml_multidataset_cv",
    "ml_multidataset": "ml_multidataset_cv",
    "ml_cv": "ml_multidataset_cv",
    "continuous_blackbox_benchmark": "continuous_blackbox_benchmark",
    "continuous_blackbox_benchmark.csv": "continuous_blackbox_benchmark",
    "continuous_blackbox": "continuous_blackbox_benchmark",
    "blackbox": "continuous_blackbox_benchmark",
    "moo_pareto_indicators": "moo_pareto_indicators",
    "moo_pareto_indicators.csv": "moo_pareto_indicators",
    "moo": "moo_pareto_indicators",
    "demo_moo_suite_indicators": "moo_pareto_indicators",
    "demo_moo_suite_indicators.csv": "moo_pareto_indicators",
    "ml_classification_cv": "ml_classification_cv",
    "ml_classification_cv.csv": "ml_classification_cv",
    "ml_data": "ml_classification_cv",
    "ml_data.csv": "ml_classification_cv",
    "ml": "ml_classification_cv",
    "ml_benchmark": "ml_classification_cv",
    "continuous_optimization_fitness": "continuous_optimization_fitness",
    "continuous_optimization_fitness.csv": "continuous_optimization_fitness",
    "continuous_fitness": "continuous_optimization_fitness",
    "example_metaheuristics": "continuous_optimization_fitness",
    "example_metaheuristics.csv": "continuous_optimization_fitness",
    "continuous_optimization_scores": "continuous_optimization_scores",
    "continuous_optimization_scores.csv": "continuous_optimization_scores",
    "continuous_scores": "continuous_optimization_scores",
    "sample_benchmark": "continuous_optimization_scores",
    "sample_benchmark.csv": "continuous_optimization_scores",
    "continuous_optimization_low_scale": "continuous_optimization_low_scale",
    "continuous_optimization_low_scale.csv": "continuous_optimization_low_scale",
    "low_scale": "continuous_optimization_low_scale",
    "prueba-ml": "continuous_optimization_low_scale",
    "prueba-ml.csv": "continuous_optimization_low_scale",
}


def list_datasets() -> list[str]:
    """Return sorted canonical names of all bundled SAES benchmark datasets."""
    return sorted(BUNDLED_DATASETS.keys())


def describe_datasets() -> list[dict[str, str]]:
    """Return metadata records (name, filename, description) for all bundled datasets."""
    return [
        {
            "name": name,
            "filename": info["filename"],
            "description": info["description"],
        }
        for name, info in sorted(BUNDLED_DATASETS.items())
    ]


def dataset_path(name: str) -> Path:
    """Resolve the filesystem path of a bundled benchmark CSV dataset.

    Args:
        name: Canonical dataset name or alias (see :func:`list_datasets`).

    Returns:
        Absolute :class:`pathlib.Path` to the packaged CSV file.

    Raises:
        InputError: If ``name`` does not match any bundled dataset.
    """
    key = _ALIASES.get(name.strip().lower())
    if key is None:
        available = ", ".join(list_datasets())
        raise InputError(f"Unknown bundled dataset '{name}'. Available datasets: {available}")

    filename = BUNDLED_DATASETS[key]["filename"]
    resource = resources.files("saes.data").joinpath(filename)
    path = Path(str(resource))
    if not path.is_file():
        raise InputError(f"Bundled dataset file '{filename}' not found in package data at '{path}'.")
    return path


def load_dataset(name: str) -> Dataset:
    """Load a bundled benchmark dataset by canonical name or alias."""
    return load(dataset_path(name))


def load_metaheuristics() -> Dataset:
    """Load the 7-optimizer x 12-instance multi-objective metaheuristics benchmark (14,700 rows)."""
    return load_dataset("metaheuristics_benchmark")


def load_swarmintelligence() -> Dataset:
    """Backward-compatible alias for :func:`load_metaheuristics`."""
    return load_metaheuristics()


def load_zcat_benchmark() -> Dataset:
    """Load the 5-MOEA x 20-ZCAT multi-objective benchmark (12,000 rows)."""
    return load_dataset("zcat_moo_benchmark")


def load_ml_multidataset() -> Dataset:
    """Load the 6-classifier x 15-dataset paired 3x10-fold ML CV benchmark (8,100 rows)."""
    return load_dataset("ml_multidataset_cv")


def load_continuous_blackbox() -> Dataset:
    """Load the 6-optimizer x 15-function 10D continuous black-box benchmark (5,400 rows)."""
    return load_dataset("continuous_blackbox_benchmark")


def load_moo_indicators() -> Dataset:
    """Load the 4-MOEA Pareto quality indicators benchmark (960 rows)."""
    return load_dataset("moo_pareto_indicators")


def load_ml_benchmark() -> Dataset:
    """Load the 4-classifier machine learning cross-validation benchmark (480 rows)."""
    return load_dataset("ml_classification_cv")


def load_continuous_optimization() -> Dataset:
    """Load the 3-optimizer continuous fitness minimization benchmark (120 rows)."""
    return load_dataset("continuous_optimization_fitness")


def load_optimization_scores() -> Dataset:
    """Load the 3-optimizer continuous percentage-scale score benchmark (90 rows)."""
    return load_dataset("continuous_optimization_scores")


def load_optimization_low_scale() -> Dataset:
    """Load the 3-optimizer continuous small-scale score benchmark (90 rows)."""
    return load_dataset("continuous_optimization_low_scale")


__all__ = [
    "BUNDLED_DATASETS",
    "dataset_path",
    "describe_datasets",
    "list_datasets",
    "load_continuous_blackbox",
    "load_continuous_optimization",
    "load_dataset",
    "load_metaheuristics",
    "load_ml_benchmark",
    "load_ml_multidataset",
    "load_moo_indicators",
    "load_optimization_low_scale",
    "load_optimization_scores",
    "load_swarmintelligence",
    "load_zcat_benchmark",
]
