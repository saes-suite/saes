"""Application pipeline orchestrating dataset loading, validation, analysis, and plotting."""

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from saes.domain.models import Dataset, StatisticalResult, ValidationReport
from saes.io.csv_reader import CSVReader
from saes.io.parquet_reader import ParquetReader
from saes.stats.base import StatisticalTest
from saes.stats.decision import TestDecisionEngine
from saes.validation.validator import DatasetValidator

_PARQUET_MAGIC = b"PAR1"
_PARQUET_SUFFIXES = {".parquet", ".pq"}


def _is_parquet_source(source: Any) -> bool:
    """Detect whether an input path or seekable binary buffer is an Apache Parquet source."""
    if isinstance(source, (str, os.PathLike)):
        path = Path(source)
        if path.suffix.lower() in _PARQUET_SUFFIXES:
            return True
        if path.suffix.lower() not in {".csv", ".tsv", ".txt"} and path.is_file():
            try:
                with path.open("rb") as handle:
                    return handle.read(4) == _PARQUET_MAGIC
            except OSError:
                return False
        return False

    if hasattr(source, "read") and hasattr(source, "seek") and hasattr(source, "tell"):
        try:
            pos = source.tell()
            header = source.read(4)
            source.seek(pos)
            return isinstance(header, (bytes, bytearray)) and bytes(header) == _PARQUET_MAGIC
        except Exception:
            return False

    return False


@dataclass
class CellAnalysis:
    """Analysis summary for a single (instance, metric) experimental context."""

    instance: str
    metric: str
    result: StatisticalResult
    figure: Any | None = None


@dataclass
class AnalysisReport:
    """Full analysis report across all experimental cells in a dataset."""

    cell_analyses: list[CellAnalysis] = field(default_factory=list)

    @property
    def cells_count(self) -> int:
        """Return total number of evaluated experimental cells."""
        return len(self.cell_analyses)

    def get(self, instance: str, metric: str) -> CellAnalysis | None:
        """Fetch cell analysis by instance and metric name."""
        for ca in self.cell_analyses:
            if ca.instance == instance and ca.metric == metric:
                return ca
        return None

    def to_dataframe(self) -> pd.DataFrame:
        """Convert all statistical results into a flat pandas summary DataFrame."""
        rows: list[dict[str, Any]] = []
        for ca in self.cell_analyses:
            res = ca.result
            row = {
                "instance": ca.instance,
                "metric": ca.metric,
                "test_name": res.test_name,
                "statistic": res.statistic,
                "p_value": res.p_value,
                "degrees_of_freedom": str(res.degrees_of_freedom),
                "is_significant": res.is_significant,
                "effect_size_name": res.effect_size.name if res.effect_size else "",
                "effect_size_value": res.effect_size.value if res.effect_size else None,
                "effect_size_magnitude": res.effect_size.magnitude if res.effect_size else "",
                "warnings_count": len(res.warnings),
            }
            rows.append(row)
        return pd.DataFrame(rows)


class AnalysisPipeline:
    """High-level orchestration service for SAES statistical workflow."""

    def __init__(self, alpha: float = 0.05, plotter: Any | None = None, paired: bool = False) -> None:
        self.alpha = alpha
        self.paired = paired
        self.validator = DatasetValidator()
        self.decision_engine = TestDecisionEngine(alpha=alpha, paired=paired)
        self._plotter = plotter

    def load_csv(self, source: Any) -> Dataset:
        """Load CSV data source into a Dataset entity.

        Args:
            source: Path string, Path object, or file buffer.

        Returns:
            Dataset object.
        """
        reader = CSVReader()
        df = reader.read(source)
        return Dataset(df=df)

    def load_parquet(self, source: Any) -> Dataset:
        """Load Apache Parquet data source into a Dataset entity.

        Args:
            source: Path string, Path object, or binary file buffer.

        Returns:
            Dataset object.
        """
        reader = ParquetReader()
        df = reader.read(source)
        return Dataset(df=df)

    def load(self, source: Any) -> Dataset:
        """Load a CSV or Parquet data source into a Dataset entity with auto-detection.

        Detects Parquet inputs via file extension (``.parquet`` / ``.pq``) or the
        ``b"PAR1"`` magic header on binary buffers; otherwise falls back to CSV.

        Args:
            source: Path string, Path object, or file-like buffer.

        Returns:
            Dataset object.
        """
        if _is_parquet_source(source):
            return self.load_parquet(source)
        return self.load_csv(source)

    def validate(self, dataset: Dataset) -> ValidationReport:
        """Validate dataset schema and structure."""
        return self.validator.validate(dataset.df)

    def analyze(
        self,
        dataset: Dataset,
        generate_plots: bool = True,
        force_test: StatisticalTest | None = None,
        paired: bool | None = None,
    ) -> AnalysisReport:
        """Execute automated statistical analysis across all cells in dataset.

        Args:
            dataset: Validated SAES dataset.
            generate_plots: Whether to generate boxplots for each cell.
            force_test: Optional explicit StatisticalTest to override decision engine.
            paired: Optional override indicating whether per-instance observations are
                explicitly statistically paired (e.g., identical CV folds or CRN).
                Defaults to `self.paired` (False).

        Returns:
            AnalysisReport containing results for all (instance, metric) cells.
        """
        self.validator.validate_or_raise(dataset.df)
        use_paired = self.paired if paired is None else paired

        report = AnalysisReport()
        grouped = dataset.df.groupby(["instance", "metric"])

        for (inst, met), cell_df in grouped:
            result = self.decision_engine.analyze_cell(cell_df, force_test=force_test, paired=use_paired)

            fig: Any | None = None
            if generate_plots:
                if self._plotter is None:
                    from saes.visualization.boxplot import BoxplotGenerator

                    self._plotter = BoxplotGenerator()
                fig = self._plotter.plot(cell_df, instance=str(inst), metric=str(met))

            report.cell_analyses.append(
                CellAnalysis(
                    instance=str(inst),
                    metric=str(met),
                    result=result,
                    figure=fig,
                )
            )

        return report
