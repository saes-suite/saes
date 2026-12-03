"""Bundled real multi-objective Pareto front collections shipped with ``saes.plugins.pareto``.

All curated front CSV datasets live under ``saes.plugins.pareto.data`` (automatically
packaged in PyPI wheels and editable installs) and contain genuine evolutionary
multi-objective optimization runs (NSGA-II, MOEA/D, SPEA2) paired with exact analytical
reference Pareto fronts (``algorithm == "Reference"``).
"""

from __future__ import annotations

from importlib import resources
from pathlib import Path
from typing import TypedDict

from saes.domain.exceptions import InputError
from saes.plugins.pareto.io import load_csv
from saes.plugins.pareto.models import FrontCollection


class BundledCollectionMeta(TypedDict):
    """Metadata describing a bundled Pareto front collection."""

    filename: str
    title: str
    description: str
    n_objectives: int
    instances: list[str]
    algorithms: list[str]
    n_runs: int


class BundledCollectionRecord(BundledCollectionMeta):
    """Metadata record including the canonical collection name."""

    name: str


BUNDLED_COLLECTIONS: dict[str, BundledCollectionMeta] = {
    "zdt_biobjective_fronts": {
        "filename": "zdt_biobjective_fronts.csv",
        "title": "ZDT Bi-Objective Fronts (2D)",
        "description": (
            "Real evolutionary approximation fronts from MOEA/D, NSGA-II, and SPEA2 "
            "(SBX + polynomial mutation, 7,200 evaluations/run, 15 independent runs) on "
            "ZDT1 (convex, 30D) and ZDT3 (5-segment disconnected, 30D) with exact 200-point "
            "analytical reference fronts."
        ),
        "n_objectives": 2,
        "instances": ["ZDT1", "ZDT3"],
        "algorithms": ["MOEA/D", "NSGA-II", "SPEA2"],
        "n_runs": 15,
    },
    "dtlz_triobjective_fronts": {
        "filename": "dtlz_triobjective_fronts.csv",
        "title": "DTLZ Tri-Objective Fronts (3D)",
        "description": (
            "Real evolutionary approximation fronts from MOEA/D, NSGA-II, and SPEA2 "
            "(SBX + polynomial mutation, 7,920 evaluations/run, 12 independent runs) on "
            "DTLZ2 (concave unit-sphere octant, 12D) and DTLZ7 (4-region disconnected 3D front, 22D) "
            "with exact analytical 3D reference fronts."
        ),
        "n_objectives": 3,
        "instances": ["DTLZ2", "DTLZ7"],
        "algorithms": ["MOEA/D", "NSGA-II", "SPEA2"],
        "n_runs": 12,
    },
}

_ALIASES: dict[str, str] = {
    "zdt_biobjective_fronts": "zdt_biobjective_fronts",
    "zdt_biobjective_fronts.csv": "zdt_biobjective_fronts",
    "zdt_biobjective": "zdt_biobjective_fronts",
    "zdt_fronts": "zdt_biobjective_fronts",
    "zdt": "zdt_biobjective_fronts",
    "dtlz_triobjective_fronts": "dtlz_triobjective_fronts",
    "dtlz_triobjective_fronts.csv": "dtlz_triobjective_fronts",
    "dtlz_triobjective": "dtlz_triobjective_fronts",
    "dtlz_fronts": "dtlz_triobjective_fronts",
    "dtlz": "dtlz_triobjective_fronts",
}


def list_bundled_collections() -> list[str]:
    """Return sorted canonical names of all bundled Pareto front collections."""
    return sorted(BUNDLED_COLLECTIONS.keys())


def describe_bundled_collections() -> list[BundledCollectionRecord]:
    """Return metadata records for all bundled Pareto front collections."""
    return [
        BundledCollectionRecord(
            name=name,
            filename=info["filename"],
            title=info["title"],
            description=info["description"],
            n_objectives=info["n_objectives"],
            instances=list(info["instances"]),
            algorithms=list(info["algorithms"]),
            n_runs=info["n_runs"],
        )
        for name, info in sorted(BUNDLED_COLLECTIONS.items())
    ]


def bundled_collection_path(name: str) -> Path:
    """Resolve the filesystem path of a bundled Pareto front CSV collection.

    Args:
        name: Canonical collection name or alias (see :func:`list_bundled_collections`).

    Returns:
        Absolute :class:`pathlib.Path` to the packaged CSV file.

    Raises:
        InputError: If ``name`` does not match any bundled Pareto collection.
    """
    key = _ALIASES.get(name.strip().lower())
    if key is None:
        available = ", ".join(list_bundled_collections())
        raise InputError(f"Unknown bundled Pareto collection '{name}'. Available collections: {available}")

    filename = BUNDLED_COLLECTIONS[key]["filename"]
    resource = resources.files("saes.plugins.pareto.data").joinpath(filename)
    path = Path(str(resource))
    if not path.is_file():
        raise InputError(f"Bundled Pareto dataset file '{filename}' not found in package data at '{path}'.")
    return path


def load_bundled_collection(name: str, *, collection_name: str | None = None) -> FrontCollection:
    """Load a bundled Pareto front collection by canonical name or alias."""
    key = _ALIASES.get(name.strip().lower())
    path = bundled_collection_path(name)
    resolved_name = collection_name.strip() if collection_name and collection_name.strip() else (key or path.stem)
    return load_csv(path, name=resolved_name)


def load_zdt_fronts() -> FrontCollection:
    """Load the bundled 2D ZDT1/ZDT3 multi-objective Pareto front benchmark (3 MOEAs × 15 runs)."""
    return load_bundled_collection("zdt_biobjective_fronts")


def load_dtlz_fronts() -> FrontCollection:
    """Load the bundled 3D DTLZ2/DTLZ7 multi-objective Pareto front benchmark (3 MOEAs × 12 runs)."""
    return load_bundled_collection("dtlz_triobjective_fronts")


__all__ = [
    "BUNDLED_COLLECTIONS",
    "BundledCollectionMeta",
    "BundledCollectionRecord",
    "bundled_collection_path",
    "describe_bundled_collections",
    "list_bundled_collections",
    "load_bundled_collection",
    "load_dtlz_fronts",
    "load_zdt_fronts",
]
