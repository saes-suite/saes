import io
import re
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, File, Form, HTTPException, Query, Response, UploadFile

import saes
from saes.server.cache import cached_file_result, get_cached_dataset
from saes.server.helpers import (
    build_cell_analysis_schemas,
    run_bayesian_correlated_t_for_dataset,
    run_posthoc_for_dataset,
    run_ranking_bundle,
    run_tost_for_dataset,
)
from saes.server.schemas import (
    AnalysisResponse,
    BayesianCorrelatedTResponse,
    BundledDatasetSchema,
    CSVInspectionResponse,
    CSVInspectRequest,
    CSVRepairRequest,
    CSVRepairResponse,
    DataExplorationResponse,
    DatasetDetailSchema,
    DatasetItemSchema,
    DatasetUpdateSchema,
    EffectSizeForestResponse,
    PerformanceProfilesResponse,
    PostHocResponse,
    PowerAnalysisResponse,
    RankingAnalysisResponse,
    ReproducibilityResponse,
    StatisticalTableResponse,
    TOSTResponse,
    ValidationResponse,
)
from saes.server.storage import (
    DatasetRecord,
    get_workspace,
    is_parquet_path,
    read_upload_bytes,
)
from saes.stats.explorer import export_exploration_table
from saes.stats.tables import export_statistical_table
from saes.validation.validator import DatasetValidator

router = APIRouter(prefix="/api/v1/datasets", tags=["Datasets"])

_SAFE_HEADER_RE = re.compile(r"[^a-zA-Z0-9._-]+")


def _safe_download_name(name: str) -> str:
    return _SAFE_HEADER_RE.sub("_", name).strip("._") or "saes_export"


def _record_to_item(rec: DatasetRecord) -> DatasetItemSchema:
    return DatasetItemSchema(
        name=rec.name,
        filename=rec.filename,
        path=rec.path,
        size_bytes=rec.size_bytes,
        row_count=rec.row_count,
        modified_at=rec.modified_at,
        readonly=rec.readonly,
        source=rec.source,
    )


def _resolve_readable_dataset(filename: str) -> Path:
    file_path, _readonly = get_workspace().resolve_read(filename)
    return file_path


@router.get("", response_model=list[DatasetItemSchema])
def list_datasets() -> list[DatasetItemSchema]:
    """List all saved benchmark datasets in the active workspace (plus read-only built-ins when enabled)."""
    return [_record_to_item(rec) for rec in get_workspace().list_datasets()]


@router.get("/bundled", response_model=list[BundledDatasetSchema])
def list_bundled_datasets() -> list[BundledDatasetSchema]:
    """List curated benchmark datasets packaged directly inside ``saes``."""
    return [BundledDatasetSchema(**item) for item in saes.datasets.describe_datasets()]


@router.post("/inspect", response_model=CSVInspectionResponse)
def inspect_dataset_csv(payload: CSVInspectRequest) -> CSVInspectionResponse:
    """Inspect raw CSV text for schema completeness, column mapping, and row-level issues."""
    get_workspace().check_payload_size(len(payload.content.encode("utf-8")))
    return saes.inspect_csv(payload.content)


@router.post("/repair", response_model=CSVRepairResponse)
def repair_dataset_csv(payload: CSVRepairRequest) -> CSVRepairResponse:
    """Apply column remapping, cell edits, and/or invalid-row cleanup to raw CSV text."""
    get_workspace().check_payload_size(len(payload.content.encode("utf-8")))
    return saes.repair_csv(
        payload.content,
        column_mapping=payload.column_mapping,
        cell_edits=payload.cell_edits,
        drop_row_indices=payload.drop_row_indices,
        drop_invalid_rows=payload.drop_invalid_rows,
    )


@router.post("/upload", response_model=DatasetItemSchema)
async def upload_dataset(file: Annotated[UploadFile, File(...)]) -> DatasetItemSchema:
    """Upload, validate, and save a CSV or Parquet dataset file into the active workspace."""
    ws = get_workspace()
    raw_filename = file.filename or "uploaded_benchmark.csv"
    content = await read_upload_bytes(file, max_bytes=ws.max_upload_bytes)
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    # Strict structural and schema validation before accepting upload
    try:
        dataset = saes.load(io.BytesIO(content))
        report = DatasetValidator().validate(dataset.df)
        missing_col_errors = [e for e in report.errors if e.issue_type == "MissingColumns"]
        if missing_col_errors:
            error_msgs = "; ".join(e.message for e in missing_col_errors)
            raise HTTPException(
                status_code=422,
                detail=f"Dataset validation failed: {error_msgs}",
            )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to parse dataset: {e!s}") from e

    target_path = ws.write_bytes(raw_filename, content)
    return _record_to_item(ws.build_record(target_path, readonly=False, source="user"))


@router.put("/{filename}", response_model=DatasetDetailSchema)
def update_dataset(filename: str, payload: DatasetUpdateSchema) -> DatasetDetailSchema:
    """Save or update CSV dataset content directly in the active workspace."""
    ws = get_workspace()
    try:
        file_path = ws.write_text(filename, payload.content)
        rec = ws.build_record(file_path, readonly=False, source="user")
        return DatasetDetailSchema(
            name=rec.name,
            filename=rec.filename,
            path=rec.path,
            size_bytes=rec.size_bytes,
            row_count=rec.row_count,
            content=payload.content,
            readonly=False,
            source="user",
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error saving dataset: {e!s}") from e


@router.get("/{filename}", response_model=DatasetDetailSchema)
def get_dataset(filename: str) -> DatasetDetailSchema:
    """Retrieve full content and metadata for a dataset in the active workspace."""
    ws = get_workspace()
    file_path, readonly = ws.resolve_read(filename)
    try:
        if is_parquet_path(file_path):
            dataset = get_cached_dataset(file_path)
            content = dataset.df.to_csv(index=False)
        else:
            content = file_path.read_text(encoding="utf-8", errors="replace")
        rec = ws.build_record(
            file_path,
            readonly=readonly,
            source="builtin" if readonly else "user",
        )
        return DatasetDetailSchema(
            name=rec.name,
            filename=rec.filename,
            path=rec.path,
            size_bytes=rec.size_bytes,
            row_count=rec.row_count,
            content=content,
            readonly=rec.readonly,
            source=rec.source,
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error reading dataset: {e!s}") from e


@router.post("/{filename}/validate", response_model=ValidationResponse)
def validate_dataset_from_path(filename: str) -> ValidationResponse:
    """Validate a saved benchmark dataset by loading directly from the active workspace."""
    file_path = _resolve_readable_dataset(filename)

    try:
        def _compute() -> ValidationResponse:
            dataset = get_cached_dataset(file_path)
            report = saes.validate(dataset)
            return ValidationResponse(
                is_valid=report.is_valid,
                error_count=len(report.errors),
                warning_count=len(report.warnings),
                issues=report.issues,
            )

        return cached_file_result(file_path, "validate", {}, _compute)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Dataset validation error: {e!s}") from e


@router.post("/{filename}/analyze", response_model=AnalysisResponse)
def analyze_dataset_from_path(
    filename: str,
    alpha: Annotated[float, Form()] = 0.05,
    paired: Annotated[bool, Form()] = False,
) -> AnalysisResponse:
    """Execute statistical analysis on a saved dataset by loading directly from the active workspace."""
    file_path = _resolve_readable_dataset(filename)

    try:
        def _compute() -> AnalysisResponse:
            dataset = get_cached_dataset(file_path)
            results = build_cell_analysis_schemas(dataset, alpha=alpha, paired=paired)
            return AnalysisResponse(cells_count=len(results), results=results)

        return cached_file_result(
            file_path,
            "analyze",
            {"alpha": alpha, "paired": paired},
            _compute,
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Statistical analysis error: {e!s}") from e


@router.post("/{filename}/ranking", response_model=RankingAnalysisResponse)
def ranking_dataset_from_path(
    filename: str,
    metric: Annotated[str, Form()],
    alpha: Annotated[float, Form()] = 0.05,
    scope: Annotated[str, Form()] = "all-instances",
    instance: Annotated[str | None, Form()] = None,
    rope_percent: Annotated[float, Form()] = 1.0,
    rope: Annotated[float | None, Form()] = None,
    prior_strength: Annotated[float, Form()] = 1.0,
    algo_a: Annotated[str | None, Form()] = None,
    algo_b: Annotated[str | None, Form()] = None,
    bayesian_method: Annotated[str, Form()] = "signed-rank",
) -> RankingAnalysisResponse:
    """Compute Friedman, Aligned-Ranks, Quade, RM-ANOVA, Bayesian Simplex ROPE, and Plackett-Luce tests."""
    file_path = _resolve_readable_dataset(filename)

    try:
        return cached_file_result(
            file_path,
            "ranking",
            {
                "metric": metric,
                "alpha": alpha,
                "scope": scope,
                "instance": instance,
                "rope_percent": rope_percent,
                "rope": rope,
                "prior_strength": prior_strength,
                "algo_a": algo_a,
                "algo_b": algo_b,
                "bayesian_method": bayesian_method,
            },
            lambda: run_ranking_bundle(
                dataset=get_cached_dataset(file_path),
                metric=metric,
                alpha=alpha,
                scope=scope,
                instance=instance,
                rope_percent=rope_percent,
                rope=rope,
                prior_strength=prior_strength,
                algo_a=algo_a,
                algo_b=algo_b,
                bayesian_method=bayesian_method,
            ),
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Ranking analysis error: {e!s}") from e


def _parse_csv_list(raw: str | None) -> list[str] | None:
    if not raw or not raw.strip():
        return None
    items = [x.strip() for x in raw.split(",") if x.strip()]
    return items if items else None


@router.get("/{filename}/tables", response_model=StatisticalTableResponse)
def get_dataset_table(
    filename: str,
    response: Response,
    metric: Annotated[str | None, Query()] = None,
    table_type: Annotated[str, Query()] = "instance_algorithm",
    test_type: Annotated[str, Query()] = "auto",
    posthoc_correction: Annotated[str, Query()] = "holm",
    summary_stat: Annotated[str, Query()] = "auto",
    reference_algorithm: Annotated[str | None, Query()] = None,
    scope: Annotated[str, Query()] = "all-instances",
    selected_instance: Annotated[str | None, Query()] = None,
    algorithms_filter: Annotated[str | None, Query()] = None,
    instances_filter: Annotated[str | None, Query()] = None,
    alpha: Annotated[float, Query()] = 0.05,
    precision: Annotated[int, Query()] = 4,
    paired: Annotated[bool, Query()] = False,
) -> StatisticalTableResponse:
    """Generate a statistical benchmark table via HTTP GET."""
    file_path = _resolve_readable_dataset(filename)

    try:
        alg_filter = _parse_csv_list(algorithms_filter)
        inst_filter = _parse_csv_list(instances_filter)
        response.headers["Cache-Control"] = "private, no-store"
        return cached_file_result(
            file_path,
            "tables",
            {
                "metric": metric,
                "table_type": table_type,
                "test_type": test_type,
                "posthoc_correction": posthoc_correction,
                "summary_stat": summary_stat,
                "reference_algorithm": reference_algorithm,
                "scope": scope,
                "selected_instance": selected_instance,
                "algorithms_filter": alg_filter,
                "instances_filter": inst_filter,
                "alpha": alpha,
                "precision": precision,
                "latex_document_mode": "standalone",
                "latex_notation": "scientific",
                "paired": paired,
            },
            lambda: saes.generate_table(
                dataset=get_cached_dataset(file_path),
                metric=metric,
                table_type=table_type,
                test_type=test_type,
                posthoc_correction=posthoc_correction,
                summary_stat=summary_stat,
                reference_algorithm=reference_algorithm,
                scope=scope,
                selected_instance=selected_instance,
                algorithms_filter=alg_filter,
                instances_filter=inst_filter,
                alpha=alpha,
                precision=precision,
                paired=paired,
            ),
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Table generation error: {e!s}") from e


@router.post("/{filename}/tables", response_model=StatisticalTableResponse)
def generate_dataset_table(
    filename: str,
    metric: Annotated[str | None, Form()] = None,
    table_type: Annotated[str, Form()] = "instance_algorithm",
    test_type: Annotated[str, Form()] = "auto",
    posthoc_correction: Annotated[str, Form()] = "holm",
    summary_stat: Annotated[str, Form()] = "auto",
    reference_algorithm: Annotated[str | None, Form()] = None,
    scope: Annotated[str, Form()] = "all-instances",
    selected_instance: Annotated[str | None, Form()] = None,
    algorithms_filter: Annotated[str | None, Form()] = None,
    instances_filter: Annotated[str | None, Form()] = None,
    alpha: Annotated[float, Form()] = 0.05,
    precision: Annotated[int, Form()] = 4,
    latex_document_mode: Annotated[str, Form()] = "standalone",
    latex_notation: Annotated[str, Form()] = "scientific",
    paired: Annotated[bool, Form()] = False,
) -> StatisticalTableResponse:
    """Generate a statistical benchmark table (ANOVA, Friedman, Wilcoxon, Pairwise) for a saved dataset."""
    file_path = _resolve_readable_dataset(filename)

    try:
        alg_filter = _parse_csv_list(algorithms_filter)
        inst_filter = _parse_csv_list(instances_filter)
        return cached_file_result(
            file_path,
            "tables",
            {
                "metric": metric,
                "table_type": table_type,
                "test_type": test_type,
                "posthoc_correction": posthoc_correction,
                "summary_stat": summary_stat,
                "reference_algorithm": reference_algorithm,
                "scope": scope,
                "selected_instance": selected_instance,
                "algorithms_filter": alg_filter,
                "instances_filter": inst_filter,
                "alpha": alpha,
                "precision": precision,
                "latex_document_mode": latex_document_mode,
                "latex_notation": latex_notation,
                "paired": paired,
            },
            lambda: saes.generate_table(
                dataset=get_cached_dataset(file_path),
                metric=metric,
                table_type=table_type,
                test_type=test_type,
                posthoc_correction=posthoc_correction,
                summary_stat=summary_stat,
                reference_algorithm=reference_algorithm,
                scope=scope,
                selected_instance=selected_instance,
                algorithms_filter=alg_filter,
                instances_filter=inst_filter,
                alpha=alpha,
                precision=precision,
                latex_document_mode=latex_document_mode,
                latex_notation=latex_notation,
                paired=paired,
            ),
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Table generation error: {e!s}") from e


@router.get("/{filename}/tables/export")
def export_dataset_table_get(
    filename: str,
    export_format: Annotated[str, Query()] = "latex",
    metric: Annotated[str | None, Query()] = None,
    table_type: Annotated[str, Query()] = "instance_algorithm",
    test_type: Annotated[str, Query()] = "auto",
    posthoc_correction: Annotated[str, Query()] = "holm",
    summary_stat: Annotated[str, Query()] = "auto",
    reference_algorithm: Annotated[str | None, Query()] = None,
    scope: Annotated[str, Query()] = "all-instances",
    selected_instance: Annotated[str | None, Query()] = None,
    algorithms_filter: Annotated[str | None, Query()] = None,
    instances_filter: Annotated[str | None, Query()] = None,
    alpha: Annotated[float, Query()] = 0.05,
    precision: Annotated[int, Query()] = 4,
    latex_document_mode: Annotated[str, Query()] = "standalone",
    latex_notation: Annotated[str, Query()] = "scientific",
    paired: Annotated[bool, Query()] = False,
    pdf_title: Annotated[str | None, Query()] = None,
    pdf_caption: Annotated[str | None, Query()] = None,
    pdf_theme: Annotated[str, Query()] = "slate",
    pdf_orientation: Annotated[str, Query()] = "landscape",
    pdf_font_size: Annotated[float, Query()] = 8.5,
    pdf_highlight_best: Annotated[bool, Query()] = True,
    pdf_show_zebra: Annotated[bool, Query()] = True,
    pdf_grid_style: Annotated[str, Query()] = "full",
) -> Response:
    """Export a statistical benchmark table via HTTP GET."""
    return export_dataset_table(
        filename=filename,
        export_format=export_format,
        metric=metric,
        table_type=table_type,
        test_type=test_type,
        posthoc_correction=posthoc_correction,
        summary_stat=summary_stat,
        reference_algorithm=reference_algorithm,
        scope=scope,
        selected_instance=selected_instance,
        algorithms_filter=algorithms_filter,
        instances_filter=instances_filter,
        alpha=alpha,
        precision=precision,
        latex_document_mode=latex_document_mode,
        latex_notation=latex_notation,
        paired=paired,
        pdf_title=pdf_title,
        pdf_caption=pdf_caption,
        pdf_theme=pdf_theme,
        pdf_orientation=pdf_orientation,
        pdf_font_size=pdf_font_size,
        pdf_highlight_best=pdf_highlight_best,
        pdf_show_zebra=pdf_show_zebra,
        pdf_grid_style=pdf_grid_style,
    )


@router.post("/{filename}/tables/export")
def export_dataset_table(
    filename: str,
    export_format: Annotated[str, Form()] = "latex",
    metric: Annotated[str | None, Form()] = None,
    table_type: Annotated[str, Form()] = "instance_algorithm",
    test_type: Annotated[str, Form()] = "auto",
    posthoc_correction: Annotated[str, Form()] = "holm",
    summary_stat: Annotated[str, Form()] = "auto",
    reference_algorithm: Annotated[str | None, Form()] = None,
    scope: Annotated[str, Form()] = "all-instances",
    selected_instance: Annotated[str | None, Form()] = None,
    algorithms_filter: Annotated[str | None, Form()] = None,
    instances_filter: Annotated[str | None, Form()] = None,
    alpha: Annotated[float, Form()] = 0.05,
    precision: Annotated[int, Form()] = 4,
    latex_document_mode: Annotated[str, Form()] = "standalone",
    latex_notation: Annotated[str, Form()] = "scientific",
    paired: Annotated[bool, Form()] = False,
    pdf_title: Annotated[str | None, Form()] = None,
    pdf_caption: Annotated[str | None, Form()] = None,
    pdf_theme: Annotated[str, Form()] = "slate",
    pdf_orientation: Annotated[str, Form()] = "landscape",
    pdf_font_size: Annotated[float, Form()] = 8.5,
    pdf_highlight_best: Annotated[bool, Form()] = True,
    pdf_show_zebra: Annotated[bool, Form()] = True,
    pdf_grid_style: Annotated[str, Form()] = "full",
) -> Response:
    """Generate and export a statistical benchmark table for a saved dataset in PDF, DOCX, LaTeX, CSV, MD, or HTML."""
    file_path = _resolve_readable_dataset(filename)

    try:
        alg_filter = _parse_csv_list(algorithms_filter)
        inst_filter = _parse_csv_list(instances_filter)
        table_res = cached_file_result(
            file_path,
            "tables",
            {
                "metric": metric,
                "table_type": table_type,
                "test_type": test_type,
                "posthoc_correction": posthoc_correction,
                "summary_stat": summary_stat,
                "reference_algorithm": reference_algorithm,
                "scope": scope,
                "selected_instance": selected_instance,
                "algorithms_filter": alg_filter,
                "instances_filter": inst_filter,
                "alpha": alpha,
                "precision": precision,
                "latex_document_mode": latex_document_mode,
                "latex_notation": latex_notation,
                "paired": paired,
            },
            lambda: saes.generate_table(
                dataset=get_cached_dataset(file_path),
                metric=metric,
                table_type=table_type,
                test_type=test_type,
                posthoc_correction=posthoc_correction,
                summary_stat=summary_stat,
                reference_algorithm=reference_algorithm,
                scope=scope,
                selected_instance=selected_instance,
                algorithms_filter=alg_filter,
                instances_filter=inst_filter,
                alpha=alpha,
                precision=precision,
                latex_document_mode=latex_document_mode,
                latex_notation=latex_notation,
                paired=paired,
            ),
        )
        file_bytes, media_type, ext = export_statistical_table(
            table_res,
            export_format=export_format,
            document_mode=latex_document_mode,
            notation=latex_notation,
            title=pdf_title,
            caption=pdf_caption,
            pdf_theme=pdf_theme,
            pdf_orientation=pdf_orientation,
            pdf_font_size=pdf_font_size,
            pdf_highlight_best=pdf_highlight_best,
            pdf_show_zebra=pdf_show_zebra,
            pdf_grid_style=pdf_grid_style,
        )
        out_name = _safe_download_name(f"saes_table_{table_res.metric}_{table_res.table_type}.{ext}")
        return Response(
            content=file_bytes,
            media_type=media_type,
            headers={
                "Content-Disposition": f'attachment; filename="{out_name}"',
                "Cache-Control": "private, no-store",
            },
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Table export error: {e!s}") from e


@router.post("/{filename}/plots/export")
def export_dataset_plot(
    filename: str,
    plot_type: Annotated[str, Form()] = "boxplot",
    metric: Annotated[str | None, Form()] = None,
    instance: Annotated[str | None, Form()] = None,
    export_format: Annotated[str, Form()] = "png",
    scope: Annotated[str, Form()] = "all-instances",
    alpha: Annotated[float, Form()] = 0.05,
    rope_percent: Annotated[float, Form()] = 1.0,
    rope: Annotated[float | None, Form()] = None,
    prior_strength: Annotated[float, Form()] = 1.0,
    palette: Annotated[str | None, Form()] = None,
    dpi: Annotated[int, Form()] = 300,
) -> Response:
    """Generate and export a statistical plot or diagram for a saved dataset in PNG, SVG, or PDF."""
    file_path = _resolve_readable_dataset(filename)

    try:
        dataset = get_cached_dataset(file_path)
        kwargs: dict[str, object] = {
            "alpha": alpha,
            "scope": scope,
            "rope_percent": rope_percent,
            "prior_strength": prior_strength,
        }
        if rope is not None:
            kwargs["rope"] = rope
        if palette:
            kwargs["palette"] = palette
        file_bytes, media_type, ext = saes.export_plot(
            dataset=dataset,
            plot_type=plot_type,
            metric=metric,
            instance=instance,
            export_format=export_format,
            dpi=dpi,
            **kwargs,
        )
        safe_metric = metric or (dataset.metrics[0] if dataset.metrics else "metric")
        out_name = _safe_download_name(f"saes_{plot_type}_{safe_metric}.{ext}")
        return Response(
            content=file_bytes,
            media_type=media_type,
            headers={"Content-Disposition": f'attachment; filename="{out_name}"'},
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Plot export error: {e!s}") from e


@router.get("/{filename}/explore", response_model=DataExplorationResponse)
def get_explore_dataset_from_path(
    filename: str,
    response: Response,
    metrics: Annotated[str | None, Query()] = None,
    algorithms: Annotated[str | None, Query()] = None,
    instances: Annotated[str | None, Query()] = None,
    alpha: Annotated[float, Query()] = 0.05,
) -> DataExplorationResponse:
    """Explore dataset observations via HTTP GET."""
    file_path = _resolve_readable_dataset(filename)

    try:
        metrics_list = _parse_csv_list(metrics)
        algos_list = _parse_csv_list(algorithms)
        inst_list = _parse_csv_list(instances)
        response.headers["Cache-Control"] = "private, no-store"
        return cached_file_result(
            file_path,
            "explore",
            {
                "metrics": metrics_list,
                "algorithms": algos_list,
                "instances": inst_list,
                "alpha": alpha,
            },
            lambda: saes.explore(
                dataset=get_cached_dataset(file_path),
                metrics=metrics_list,
                algorithms=algos_list,
                instances=inst_list,
                alpha=alpha,
            ),
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Data exploration error: {e!s}") from e


@router.post("/{filename}/explore", response_model=DataExplorationResponse)
def explore_dataset_from_path(
    filename: str,
    metrics: Annotated[str | None, Form()] = None,
    algorithms: Annotated[str | None, Form()] = None,
    instances: Annotated[str | None, Form()] = None,
    alpha: Annotated[float, Form()] = 0.05,
) -> DataExplorationResponse:
    """Explore observations, reveal multi-metric pivots, check normality, and recommend tests for a saved dataset."""
    file_path = _resolve_readable_dataset(filename)

    try:
        metrics_list = _parse_csv_list(metrics)
        algos_list = _parse_csv_list(algorithms)
        inst_list = _parse_csv_list(instances)
        return cached_file_result(
            file_path,
            "explore",
            {
                "metrics": metrics_list,
                "algorithms": algos_list,
                "instances": inst_list,
                "alpha": alpha,
            },
            lambda: saes.explore(
                dataset=get_cached_dataset(file_path),
                metrics=metrics_list,
                algorithms=algos_list,
                instances=inst_list,
                alpha=alpha,
            ),
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Data exploration error: {e!s}") from e


@router.get("/{filename}/explore/export")
def export_explore_dataset_get(
    filename: str,
    export_format: Annotated[str, Query()] = "csv",
    view_mode: Annotated[str, Query()] = "reveal_metrics",
    stat_format: Annotated[str, Query()] = "mean_std",
    normality_filter: Annotated[str, Query()] = "all",
    metrics: Annotated[str | None, Query()] = None,
    algorithms: Annotated[str | None, Query()] = None,
    instances: Annotated[str | None, Query()] = None,
    alpha: Annotated[float, Query()] = 0.05,
) -> Response:
    """Export an Observations & Data exploration view via HTTP GET."""
    return export_explore_dataset(
        filename=filename,
        export_format=export_format,
        view_mode=view_mode,
        stat_format=stat_format,
        normality_filter=normality_filter,
        metrics=metrics,
        algorithms=algorithms,
        instances=instances,
        alpha=alpha,
    )


@router.post("/{filename}/explore/export")
def export_explore_dataset(
    filename: str,
    export_format: Annotated[str, Form()] = "csv",
    view_mode: Annotated[str, Form()] = "reveal_metrics",
    stat_format: Annotated[str, Form()] = "mean_std",
    normality_filter: Annotated[str, Form()] = "all",
    metrics: Annotated[str | None, Form()] = None,
    algorithms: Annotated[str | None, Form()] = None,
    instances: Annotated[str | None, Form()] = None,
    alpha: Annotated[float, Form()] = 0.05,
) -> Response:
    """Export an Observations & Data exploration view for a saved dataset in PDF, DOCX, LaTeX, CSV, MD, or HTML."""
    file_path = _resolve_readable_dataset(filename)

    try:
        metrics_list = _parse_csv_list(metrics)
        algos_list = _parse_csv_list(algorithms)
        inst_list = _parse_csv_list(instances)
        exp_res = cached_file_result(
            file_path,
            "explore",
            {
                "metrics": metrics_list,
                "algorithms": algos_list,
                "instances": inst_list,
                "alpha": alpha,
            },
            lambda: saes.explore(
                dataset=get_cached_dataset(file_path),
                metrics=metrics_list,
                algorithms=algos_list,
                instances=inst_list,
                alpha=alpha,
            ),
        )
        file_bytes, media_type, ext = export_exploration_table(
            exploration=exp_res,
            view_mode=view_mode,
            export_format=export_format,
            stat_format=stat_format,
            normality_filter=normality_filter,
        )
        out_name = _safe_download_name(f"saes_observations_{view_mode}.{ext}")
        return Response(
            content=file_bytes,
            media_type=media_type,
            headers={
                "Content-Disposition": f'attachment; filename="{out_name}"',
                "Cache-Control": "private, no-store",
            },
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Observation export error: {e!s}") from e


@router.get("/{filename}/profiles", response_model=PerformanceProfilesResponse)
@router.post("/{filename}/profiles", response_model=PerformanceProfilesResponse)
def get_dataset_profiles(
    filename: str,
    metric: Annotated[str | None, Query()] = None,
    alpha: Annotated[float, Query()] = 0.05,
    max_tau: Annotated[float | None, Query()] = None,
    paired: Annotated[bool, Query()] = False,
    posthoc_correction: Annotated[str, Query()] = "holm",
    epsilon: Annotated[float, Query()] = 1e-8,
) -> PerformanceProfilesResponse:
    """Compute Dolan-Moré performance profiles and multiplicity-adjusted Win/Tie/Loss matrix."""
    file_path = _resolve_readable_dataset(filename)

    try:
        return cached_file_result(
            file_path,
            "profiles",
            {
                "metric": metric,
                "alpha": alpha,
                "max_tau": max_tau,
                "paired": paired,
                "posthoc_correction": posthoc_correction,
                "epsilon": epsilon,
            },
            lambda: saes.compute_performance_profiles(
                dataset=get_cached_dataset(file_path),
                metric=metric,
                alpha=alpha,
                max_tau=max_tau,
                paired=paired,
                posthoc_correction=posthoc_correction,
                epsilon=epsilon,
            ),
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Performance profile error: {e!s}") from e


@router.get("/{filename}/power", response_model=PowerAnalysisResponse)
@router.post("/{filename}/power", response_model=PowerAnalysisResponse)
def get_dataset_power(
    filename: str,
    metric: Annotated[str | None, Query()] = None,
    alpha: Annotated[float, Query()] = 0.05,
    target_power: Annotated[float, Query()] = 0.80,
    target_effect_size: Annotated[float, Query()] = 0.50,
    paired: Annotated[bool, Query()] = False,
) -> PowerAnalysisResponse:
    """Compute statistical power analysis, MDES sensitivity audit, and sample size planning."""
    file_path = _resolve_readable_dataset(filename)

    try:
        return cached_file_result(
            file_path,
            "power",
            {
                "metric": metric,
                "alpha": alpha,
                "target_power": target_power,
                "target_effect_size": target_effect_size,
                "paired": paired,
            },
            lambda: saes.analyze_statistical_power(
                dataset=get_cached_dataset(file_path),
                metric=metric,
                alpha=alpha,
                target_power=target_power,
                target_effect_size=target_effect_size,
                paired=paired,
            ),
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Power analysis error: {e!s}") from e


@router.get("/{filename}/posthoc", response_model=PostHocResponse)
@router.post("/{filename}/posthoc", response_model=PostHocResponse)
def get_dataset_posthoc(
    filename: str,
    metric: Annotated[str | None, Query()] = None,
    instance: Annotated[str | None, Query()] = None,
    method: Annotated[str, Query()] = "auto",
    control: Annotated[str | None, Query()] = None,
    p_adjust: Annotated[str, Query()] = "holm",
    alpha: Annotated[float, Query()] = 0.05,
) -> PostHocResponse:
    """Run Tukey HSD, Games-Howell, Dunnett, Dunn, or Conover-Iman post-hoc tests on a stored dataset."""
    file_path = _resolve_readable_dataset(filename)

    try:
        return cached_file_result(
            file_path,
            "posthoc",
            {
                "metric": metric,
                "instance": instance,
                "method": method,
                "control": control,
                "p_adjust": p_adjust,
                "alpha": alpha,
            },
            lambda: run_posthoc_for_dataset(
                dataset=get_cached_dataset(file_path),
                metric=metric,
                instance=instance,
                method=method,
                control=control,
                p_adjust=p_adjust,
                alpha=alpha,
            ),
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Post-hoc analysis error: {e!s}") from e


@router.get("/{filename}/tost", response_model=TOSTResponse)
@router.post("/{filename}/tost", response_model=TOSTResponse)
def get_dataset_tost(
    filename: str,
    metric: Annotated[str | None, Query()] = None,
    algo_a: Annotated[str | None, Query()] = None,
    algo_b: Annotated[str | None, Query()] = None,
    low_eqbound: Annotated[float, Query()] = 0.05,
    high_eqbound: Annotated[float | None, Query()] = None,
    scope: Annotated[str, Query()] = "single-instance",
    instance: Annotated[str | None, Query()] = None,
    alpha: Annotated[float, Query()] = 0.05,
    paired: Annotated[bool, Query()] = False,
    equal_var: Annotated[bool, Query()] = False,
    rho: Annotated[float | None, Query()] = None,
) -> TOSTResponse:
    """Run Two One-Sided Tests (TOST) for statistical equivalence on a stored dataset."""
    file_path = _resolve_readable_dataset(filename)

    try:
        return cached_file_result(
            file_path,
            "tost",
            {
                "metric": metric,
                "algo_a": algo_a,
                "algo_b": algo_b,
                "low_eqbound": low_eqbound,
                "high_eqbound": high_eqbound,
                "scope": scope,
                "instance": instance,
                "alpha": alpha,
                "paired": paired,
                "equal_var": equal_var,
                "rho": rho,
            },
            lambda: run_tost_for_dataset(
                dataset=get_cached_dataset(file_path),
                metric=metric,
                algo_a=algo_a,
                algo_b=algo_b,
                low_eqbound=low_eqbound,
                high_eqbound=high_eqbound,
                scope=scope,
                instance=instance,
                alpha=alpha,
                paired=paired,
                equal_var=equal_var,
                rho=rho,
            ),
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"TOST equivalence error: {e!s}") from e


@router.get("/{filename}/bayesian/correlated-ttest", response_model=BayesianCorrelatedTResponse)
@router.post("/{filename}/bayesian/correlated-ttest", response_model=BayesianCorrelatedTResponse)
def get_dataset_bayesian_correlated_t(
    filename: str,
    metric: Annotated[str | None, Query()] = None,
    algo_a: Annotated[str | None, Query()] = None,
    algo_b: Annotated[str | None, Query()] = None,
    scope: Annotated[str, Query()] = "single-instance",
    instance: Annotated[str | None, Query()] = None,
    rope: Annotated[float, Query()] = 0.01,
    rho: Annotated[float | None, Query()] = None,
) -> BayesianCorrelatedTResponse:
    """Run Bayesian Correlated t-test (Nadeau & Bengio 2003; Benavoli et al. 2017) on a stored dataset."""
    file_path = _resolve_readable_dataset(filename)

    try:
        return cached_file_result(
            file_path,
            "bayesian_correlated_t",
            {
                "metric": metric,
                "algo_a": algo_a,
                "algo_b": algo_b,
                "scope": scope,
                "instance": instance,
                "rope": rope,
                "rho": rho,
            },
            lambda: run_bayesian_correlated_t_for_dataset(
                dataset=get_cached_dataset(file_path),
                metric=metric,
                algo_a=algo_a,
                algo_b=algo_b,
                scope=scope,
                instance=instance,
                rope=rope,
                rho=rho,
            ),
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Bayesian correlated t-test error: {e!s}") from e


@router.get("/{filename}/effect-sizes", response_model=EffectSizeForestResponse)
@router.post("/{filename}/effect-sizes", response_model=EffectSizeForestResponse)
def get_dataset_effect_sizes(
    filename: str,
    metric: Annotated[str | None, Query()] = None,
    scope: Annotated[str, Query()] = "single-instance",
    instance: Annotated[str | None, Query()] = None,
    reference_algorithm: Annotated[str | None, Query()] = None,
    alpha: Annotated[float, Query()] = 0.05,
    paired: Annotated[bool, Query()] = False,
    p_adjust: Annotated[str, Query()] = "holm",
) -> EffectSizeForestResponse:
    """Compute pairwise standardized effect sizes with exact 95% CIs for a stored dataset."""
    file_path = _resolve_readable_dataset(filename)

    try:
        def _compute() -> EffectSizeForestResponse:
            dataset = get_cached_dataset(file_path)
            target_metric = metric if (metric and metric in dataset.metrics) else dataset.metrics[0]
            return saes.statistics.effect_size_forest(
                dataset=dataset,
                metric=target_metric,
                scope=scope,
                instance=instance,
                reference_algorithm=reference_algorithm,
                alpha=alpha,
                paired=paired,
                p_adjust=p_adjust,
            )

        return cached_file_result(
            file_path,
            "effect_sizes",
            {
                "metric": metric,
                "scope": scope,
                "instance": instance,
                "reference_algorithm": reference_algorithm,
                "alpha": alpha,
                "paired": paired,
                "p_adjust": p_adjust,
            },
            _compute,
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Effect-size computation error: {e!s}") from e


@router.get("/{filename}/reproducibility", response_model=ReproducibilityResponse)
@router.post("/{filename}/reproducibility", response_model=ReproducibilityResponse)
def get_dataset_reproducibility(
    filename: str,
    metric: Annotated[str | None, Query()] = None,
    alpha: Annotated[float, Query()] = 0.05,
) -> ReproducibilityResponse:
    """Generate reproducible Python script, Jupyter notebook, and FAIR manifest for a stored dataset."""
    file_path = _resolve_readable_dataset(filename)

    try:
        def _compute() -> ReproducibilityResponse:
            with open(file_path, encoding="utf-8", errors="replace") as f:
                raw_text = f.read()
            dataset = get_cached_dataset(file_path)
            return saes.generate_reproducibility_artifacts(
                dataset=dataset,
                metric=metric,
                alpha=alpha,
                filename=file_path.name,
                raw_csv=raw_text,
            )

        return cached_file_result(
            file_path,
            "reproducibility",
            {"metric": metric, "alpha": alpha},
            _compute,
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Reproducibility error: {e!s}") from e


@router.delete("/{filename}")
def delete_dataset(filename: str) -> dict[str, str]:
    """Delete a user dataset from the active workspace (built-ins are read-only)."""
    deleted_name = get_workspace().delete(filename)
    return {"status": "deleted", "filename": deleted_name}
