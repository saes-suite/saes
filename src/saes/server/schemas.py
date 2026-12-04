"""Pydantic request and response schemas for SAES REST API."""

from typing import Any, Literal

from pydantic import BaseModel, Field

from saes._version import __version__
from saes.domain.models import (
    AssumptionResult,
    BayesianCorrelatedTResult,
    BayesianPlackettLuceResult,
    BayesianRankResult,
    BlockedOmnibusResult,
    CriticalDistanceResult,
    CSVInspectionResult,
    CSVRepairResult,
    DataExplorationResult,
    EffectSizeForestResult,
    PerformanceProfilesResult,
    PostHocResult,
    PowerAnalysisResult,
    ReproducibilityResult,
    StatisticalTableResult,
    TOSTResult,
    ValidationIssue,
)
from saes.plugins.registry import PluginManifest


class HealthResponse(BaseModel):
    """Health check response."""

    status: str = "ok"
    version: str = Field(default_factory=lambda: __version__)
    service: str = "saes-api"
    multiuser_mode: bool = False
    max_upload_mb: float | None = None
    max_datasets_per_session: int | None = None


class ValidationResponse(BaseModel):
    """Validation response report."""

    is_valid: bool
    error_count: int
    warning_count: int
    issues: list[ValidationIssue]


class CellAnalysisSchema(BaseModel):
    """Statistical summary for an experimental cell."""

    instance: str
    metric: str
    test_name: str
    statistic: float
    p_value: float
    degrees_of_freedom: Any
    is_significant: bool
    effect_size_name: str | None = None
    effect_size_value: float | None = None
    effect_size_ci_lower: float | None = None
    effect_size_ci_upper: float | None = None
    effect_size_magnitude: str | None = None
    assumptions: list[AssumptionResult] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    interpretation: str = ""
    group_summaries: dict[str, dict[str, float]] = Field(default_factory=dict)


class AnalysisResponse(BaseModel):
    """Analysis report response."""

    cells_count: int
    results: list[CellAnalysisSchema]


class DatasetItemSchema(BaseModel):
    """Metadata schema for a saved benchmark dataset."""

    name: str
    filename: str
    path: str
    size_bytes: int
    row_count: int | None = None
    modified_at: float | None = None
    readonly: bool = False
    source: Literal["user", "builtin"] = "user"


class DatasetDetailSchema(BaseModel):
    """Detailed response for a dataset including its CSV contents."""

    name: str
    filename: str
    path: str
    size_bytes: int
    row_count: int
    content: str
    readonly: bool = False
    source: Literal["user", "builtin"] = "user"


class DatasetUpdateSchema(BaseModel):
    """Payload for updating or saving CSV dataset content."""

    content: str


class BundledDatasetSchema(BaseModel):
    """Metadata schema for a curated benchmark dataset shipped with SAES."""

    name: str
    filename: str
    description: str


class CSVInspectRequest(BaseModel):
    """Request payload for backend CSV schema and row-level inspection."""

    content: str


class CSVRepairRequest(BaseModel):
    """Request payload for backend CSV remapping, cell editing, and invalid-row cleanup."""

    content: str
    column_mapping: dict[str, str] | None = None
    cell_edits: dict[int, dict[str, str]] | None = None
    drop_row_indices: list[int] | None = None
    drop_invalid_rows: bool = False


CSVInspectionResponse = CSVInspectionResult
CSVRepairResponse = CSVRepairResult


class RankingAnalysisResponse(BaseModel):
    """Combined blocked-omnibus and Bayesian ranking response (Friedman, Aligned, Quade, RM-ANOVA, Bayes, PL)."""

    critical_distance: CriticalDistanceResult
    bayesian_ranking: BayesianRankResult
    bayesian_sign: BayesianRankResult | None = None
    bayesian_signed_rank: BayesianRankResult | None = None
    bayesian_plackett_luce: BayesianPlackettLuceResult | None = None
    friedman_aligned: BlockedOmnibusResult | None = None
    quade: BlockedOmnibusResult | None = None
    rm_anova: BlockedOmnibusResult | None = None


StatisticalTableResponse = StatisticalTableResult
DataExplorationResponse = DataExplorationResult
PerformanceProfilesResponse = PerformanceProfilesResult
PowerAnalysisResponse = PowerAnalysisResult
ReproducibilityResponse = ReproducibilityResult
PostHocResponse = PostHocResult
TOSTResponse = TOSTResult
BayesianCorrelatedTResponse = BayesianCorrelatedTResult
EffectSizeForestResponse = EffectSizeForestResult


class PluginRegistryResponse(BaseModel):
    """Discovery payload listing installed SAES plugins and registered extension keys."""

    plugins: list[PluginManifest] = Field(default_factory=list)
    registered_tests: list[str] = Field(default_factory=list)
    registered_renderers: list[str] = Field(default_factory=list)
    registered_plotters: list[str] = Field(default_factory=list)
