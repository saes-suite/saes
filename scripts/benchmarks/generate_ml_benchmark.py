#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy==2.5.5",
#   "pandas==3.1.2",
#   "scikit-learn==1.9.1",
#   "scipy==1.18.1",
# ]
# ///
"""Deterministic generator for the multi-dataset ML cross-validation benchmark.

Evaluates 6 real scikit-learn classifiers across 15 real classification
datasets (4 scikit-learn built-ins + 11 OpenML/UCI & NASA PROMISE datasets)
using identical paired 3x10-fold stratified cross-validation splits (30 matched
folds per dataset, theoretical test/train correlation rho = 1/9), recording
``accuracy`` (maximize), ``f1_macro`` (maximize), and ``log_loss`` (minimize)
for 8,100 rows total.

The generated CSV is already pre-packaged in ``saes.datasets.load_ml_multidataset()``.
``scikit-learn`` is intentionally NOT a dependency of ``saes``. To regenerate
the CSV in an isolated PEP 723 environment without modifying ``saes``:

    uv run scripts/benchmarks/generate_ml_benchmark.py
"""

from __future__ import annotations

import argparse
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

N_SPLITS = 10
N_REPEATS = 3
RANDOM_STATE = 42

OPENML_DATASETS: list[tuple[str, int]] = [
    ("PimaDiabetes", 37),
    ("Sonar", 40),
    ("Glass", 41),
    ("Vehicle", 54),
    ("Ionosphere", 59),
    ("BalanceScale", 11),
    ("BloodTransfusion", 1464),
    ("BanknoteAuth", 1462),
    ("QSAR_Biodeg", 1494),
    ("CreditGerman", 31),
    ("KC1_Defects", 1067),
]


def _load_all_datasets(data_home: str | None = None) -> list[tuple[str, pd.DataFrame, np.ndarray]]:
    """Load 4 scikit-learn built-in datasets and 11 OpenML classification benchmarks."""
    from sklearn.datasets import (
        fetch_openml,
        load_breast_cancer,
        load_digits,
        load_iris,
        load_wine,
    )
    from sklearn.preprocessing import LabelEncoder

    loaded: list[tuple[str, pd.DataFrame, np.ndarray]] = []

    builtins = [
        ("Iris", load_iris(as_frame=True)),
        ("Wine", load_wine(as_frame=True)),
        ("BreastCancer", load_breast_cancer(as_frame=True)),
        ("Digits", load_digits(as_frame=True)),
    ]
    for name, bunch in builtins:
        x_df = bunch.data.copy()
        y_arr = LabelEncoder().fit_transform(np.asarray(bunch.target))
        loaded.append((name, x_df, y_arr))

    for name, data_id in OPENML_DATASETS:
        bunch = fetch_openml(data_id=data_id, as_frame=True, parser="liac-arff", data_home=data_home)
        x_df = bunch.data.copy()
        y_arr = LabelEncoder().fit_transform(np.asarray(bunch.target).astype(str))
        loaded.append((name, x_df, y_arr))

    return loaded


def _build_preprocessor(x_df: pd.DataFrame) -> Any:
    """Create a leakage-free ColumnTransformer handling numeric and categorical features."""
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    num_cols = x_df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in x_df.columns if c not in num_cols]

    transformers: list[tuple[str, Any, list[str]]] = []
    if num_cols:
        num_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("num", num_pipe, num_cols))
    if cat_cols:
        cat_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("cat", cat_pipe, cat_cols))

    return ColumnTransformer(transformers=transformers, remainder="drop")


def _build_classifiers() -> list[tuple[str, Any]]:
    """Instantiate 6 diverse classifiers covering linear, kernel, kNN, and tree ensembles."""
    from sklearn.ensemble import (
        ExtraTreesClassifier,
        HistGradientBoostingClassifier,
        RandomForestClassifier,
    )
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.svm import SVC

    return [
        ("LogisticRegression", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        ("SVC_RBF", SVC(kernel="rbf", probability=True, random_state=RANDOM_STATE)),
        ("KNN", KNeighborsClassifier(n_neighbors=7)),
        ("RandomForest", RandomForestClassifier(n_estimators=100, max_depth=12, random_state=RANDOM_STATE)),
        ("ExtraTrees", ExtraTreesClassifier(n_estimators=100, max_depth=12, random_state=RANDOM_STATE)),
        (
            "HistGradientBoosting",
            HistGradientBoostingClassifier(max_iter=100, max_depth=6, random_state=RANDOM_STATE),
        ),
    ]


def _ensure_sklearn_available() -> None:
    """Fail with a clear message if executed outside an isolated scikit-learn environment."""
    try:
        import sklearn  # noqa: F401
    except ImportError as exc:
        raise SystemExit(
            "scikit-learn is intentionally NOT a dependency of `saes`.\n"
            "The pre-generated dataset is already bundled in `saes.datasets.load_ml_multidataset()`.\n"
            "To regenerate it in an isolated PEP 723 environment, run:\n"
            "    uv run scripts/benchmarks/generate_ml_benchmark.py"
        ) from exc


def generate_dataset(output_path: Path, data_home: str | None = None) -> pd.DataFrame:
    """Run paired 3x10-fold stratified CV across all 15 datasets and write canonical CSV."""
    _ensure_sklearn_available()
    from sklearn.base import clone
    from sklearn.metrics import accuracy_score, f1_score, log_loss
    from sklearn.model_selection import RepeatedStratifiedKFold
    from sklearn.pipeline import Pipeline

    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)
    datasets = _load_all_datasets(data_home=data_home)
    classifiers = _build_classifiers()
    cv = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=RANDOM_STATE)

    rows: list[dict[str, object]] = []

    for ds_name, x_df, y_arr in datasets:
        t_ds = time.perf_counter()
        labels = np.unique(y_arr)
        splits = list(cv.split(x_df, y_arr))
        base_prep = _build_preprocessor(x_df)

        for clf_name, base_clf in classifiers:
            for fold_idx, (train_idx, test_idx) in enumerate(splits):
                pipe = Pipeline([("prep", clone(base_prep)), ("clf", clone(base_clf))])
                x_train, x_test = x_df.iloc[train_idx], x_df.iloc[test_idx]
                y_train, y_test = y_arr[train_idx], y_arr[test_idx]

                pipe.fit(x_train, y_train)
                y_pred = pipe.predict(x_test)
                y_prob = pipe.predict_proba(x_test)

                acc = float(accuracy_score(y_test, y_pred))
                f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
                ll = float(log_loss(y_test, y_prob, labels=labels))

                rows.append(
                    {
                        "algorithm": clf_name,
                        "instance": ds_name,
                        "metric": "accuracy",
                        "run_id": fold_idx,
                        "value": round(acc, 6),
                        "maximize": True,
                    }
                )
                rows.append(
                    {
                        "algorithm": clf_name,
                        "instance": ds_name,
                        "metric": "f1_macro",
                        "run_id": fold_idx,
                        "value": round(f1, 6),
                        "maximize": True,
                    }
                )
                rows.append(
                    {
                        "algorithm": clf_name,
                        "instance": ds_name,
                        "metric": "log_loss",
                        "run_id": fold_idx,
                        "value": round(ll, 6),
                        "maximize": False,
                    }
                )
        print(
            f"Completed {ds_name:18s} (n={len(y_arr):4d}, d={x_df.shape[1]:2d}, "
            f"k={len(labels):2d}) in {time.perf_counter() - t_ds:.2f}s",
            flush=True,
        )

    df = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False, lineterminator="\n")
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate SAES multi-dataset ML CV benchmark CSV.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "src" / "saes" / "data" / "ml_multidataset_cv.csv",
    )
    parser.add_argument(
        "--data-home",
        type=str,
        default="/tmp/saes-openml-cache",
        help="Temporary cache directory for OpenML downloads.",
    )
    args = parser.parse_args()
    t0 = time.perf_counter()
    df = generate_dataset(args.output, data_home=args.data_home)
    print(f"Generated {len(df)} rows at {args.output} in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
