"""Programmatic CSV schema inspection and repair utilities backed by SAES validator rules.

Centralizes raw CSV schema diagnostics, synonym-based column-mapping suggestions,
row-by-row cell inspection, and repair operations in Python so both programmatic
users and thin clients (e.g., ``saes-ui``) share a single authoritative source of truth.
"""

from __future__ import annotations

import csv
import io
import math

from saes.domain.models import CSVInspectionResult, CSVRepairResult, CSVRowIssue
from saes.validation.validator import REQUIRED_COLUMNS, VALID_BOOL_STRINGS

_COLUMN_SYNONYMS: dict[str, set[str]] = {
    "algorithm": {"algorithm", "algo", "alg", "method", "solver", "model", "optimizer", "classifier", "name"},
    "instance": {"instance", "problem", "dataset", "benchmark", "task", "case", "function", "prob"},
    "metric": {"metric", "indicator", "measure", "objective", "criterion", "kpi", "score_name"},
    "run_id": {"run_id", "run", "execution", "exec_id", "seed", "fold", "trial", "iteration", "rep", "id"},
    "value": {"value", "val", "score", "result", "fitness", "performance", "metric_value", "y"},
    "maximize": {"maximize", "max", "higher_is_better", "direction", "is_max", "opt_dir"},
}

_INVALID_ID_LITERALS = {"nan", "null", "none", "na", "n/a"}


def _parse_csv_rows(raw_csv: str) -> tuple[list[str], list[list[str]]]:
    """Parse non-empty header and data rows from raw CSV text."""
    stripped = raw_csv.strip()
    if not stripped:
        return [], []
    reader = csv.reader(io.StringIO(stripped))
    all_rows = [row for row in reader if any(cell.strip() for cell in row)]
    if not all_rows:
        return [], []
    return [h.strip() for h in all_rows[0]], all_rows[1:]


def _suggest_column_mapping(headers: list[str]) -> dict[str, str]:
    """Suggest a mapping from required SAES columns to raw CSV headers."""
    lower_to_raw = {h.strip().lower(): h for h in headers}
    mapping: dict[str, str] = {}
    used_headers: set[str] = set()

    # Exact case-insensitive matches first
    for req in REQUIRED_COLUMNS:
        if req in lower_to_raw:
            mapping[req] = lower_to_raw[req]
            used_headers.add(lower_to_raw[req])

    # Synonym matches for remaining missing columns
    for req in REQUIRED_COLUMNS:
        if req in mapping:
            continue
        synonyms = _COLUMN_SYNONYMS.get(req, set())
        for raw_h in headers:
            if raw_h in used_headers:
                continue
            if raw_h.strip().lower() in synonyms:
                mapping[req] = raw_h
                used_headers.add(raw_h)
                break

    return mapping


def inspect_csv(raw_csv: str) -> CSVInspectionResult:
    """Inspect raw CSV text for schema completeness, column mappings, and row-level issues.

    Args:
        raw_csv: Raw CSV text string.

    Returns:
        :class:`CSVInspectionResult` detailing missing columns, suggested header mappings,
        and per-cell validation issues aligned with :class:`DatasetValidator`.
    """
    headers, data_rows = _parse_csv_rows(raw_csv)
    if not headers:
        return CSVInspectionResult(
            is_valid=False,
            headers=[],
            required_columns=list(REQUIRED_COLUMNS),
            missing_columns=list(REQUIRED_COLUMNS),
            suggested_mapping={},
            total_rows=0,
            valid_rows=0,
            problematic_rows=0,
            problematic_row_indices=[],
            issues=[
                CSVRowIssue(
                    row_index=0,
                    column="all",
                    issue_type="EMPTY_DATASET",
                    found_value="",
                    message="CSV input is empty or contains no header row.",
                )
            ],
        )

    lower_headers = [h.lower() for h in headers]
    missing_columns = [col for col in REQUIRED_COLUMNS if col not in lower_headers]
    suggested_mapping = _suggest_column_mapping(headers)

    col_indices: dict[str, int] = {
        col: lower_headers.index(col) for col in REQUIRED_COLUMNS if col in lower_headers
    }

    issues: list[CSVRowIssue] = []
    bad_rows: set[int] = set()

    for idx, row in enumerate(data_rows):
        row_num = idx + 1  # 1-indexed data row
        for str_col in ("algorithm", "instance", "metric"):
            if str_col not in col_indices:
                continue
            ci = col_indices[str_col]
            cell = row[ci].strip() if ci < len(row) else ""
            if not cell:
                bad_rows.add(row_num)
                issues.append(
                    CSVRowIssue(
                        row_index=row_num,
                        column=str_col,
                        issue_type="EMPTY_CELL",
                        found_value="",
                        message=f"Row {row_num}: Empty cell in '{str_col}'.",
                    )
                )
            elif cell.lower() in _INVALID_ID_LITERALS:
                bad_rows.add(row_num)
                issues.append(
                    CSVRowIssue(
                        row_index=row_num,
                        column=str_col,
                        issue_type="INVALID_TYPE",
                        found_value=cell,
                        message=f"Row {row_num}: Column '{str_col}' contains invalid literal '{cell}'.",
                    )
                )

        if "run_id" in col_indices:
            ci = col_indices["run_id"]
            cell = row[ci].strip() if ci < len(row) else ""
            if not cell:
                bad_rows.add(row_num)
                issues.append(
                    CSVRowIssue(
                        row_index=row_num,
                        column="run_id",
                        issue_type="EMPTY_CELL",
                        found_value="",
                        message=f"Row {row_num}: Empty cell in 'run_id'.",
                    )
                )
            else:
                try:
                    fval = float(cell)
                    ival = int(fval)
                    if not math.isfinite(fval) or ival != fval or ival < 0:
                        raise ValueError("negative or non-integer")
                except ValueError:
                    bad_rows.add(row_num)
                    issues.append(
                        CSVRowIssue(
                            row_index=row_num,
                            column="run_id",
                            issue_type="INVALID_INTEGER",
                            found_value=cell,
                            message=f"Row {row_num}: 'run_id' must be a non-negative integer, found '{cell}'.",
                        )
                    )

        if "value" in col_indices:
            ci = col_indices["value"]
            cell = row[ci].strip() if ci < len(row) else ""
            if not cell:
                bad_rows.add(row_num)
                issues.append(
                    CSVRowIssue(
                        row_index=row_num,
                        column="value",
                        issue_type="EMPTY_CELL",
                        found_value="",
                        message=f"Row {row_num}: Empty cell in 'value'.",
                    )
                )
            else:
                try:
                    fval = float(cell)
                    if not math.isfinite(fval):
                        raise ValueError("non-finite")
                except ValueError:
                    bad_rows.add(row_num)
                    issues.append(
                        CSVRowIssue(
                            row_index=row_num,
                            column="value",
                            issue_type="NAN_VALUE",
                            found_value=cell,
                            message=f"Row {row_num}: 'value' must be a finite number, found '{cell}'.",
                        )
                    )

        if "maximize" in col_indices:
            ci = col_indices["maximize"]
            cell = row[ci].strip() if ci < len(row) else ""
            if not cell:
                bad_rows.add(row_num)
                issues.append(
                    CSVRowIssue(
                        row_index=row_num,
                        column="maximize",
                        issue_type="EMPTY_CELL",
                        found_value="",
                        message=f"Row {row_num}: Empty cell in 'maximize'.",
                    )
                )
            elif cell.lower() not in VALID_BOOL_STRINGS:
                bad_rows.add(row_num)
                issues.append(
                    CSVRowIssue(
                        row_index=row_num,
                        column="maximize",
                        issue_type="INVALID_BOOLEAN",
                        found_value=cell,
                        message=f"Row {row_num}: 'maximize' must be boolean (True/False), found '{cell}'.",
                    )
                )

    total_rows = len(data_rows)
    problematic_indices = sorted(bad_rows)
    problematic_count = len(problematic_indices)
    valid_rows = max(0, total_rows - problematic_count)
    is_valid = len(missing_columns) == 0 and total_rows > 0 and problematic_count == 0

    return CSVInspectionResult(
        is_valid=is_valid,
        headers=headers,
        required_columns=list(REQUIRED_COLUMNS),
        missing_columns=missing_columns,
        suggested_mapping=suggested_mapping,
        total_rows=total_rows,
        valid_rows=valid_rows,
        problematic_rows=problematic_count,
        problematic_row_indices=problematic_indices,
        issues=issues,
    )


def repair_csv(
    raw_csv: str,
    *,
    column_mapping: dict[str, str] | None = None,
    cell_edits: dict[int, dict[str, str]] | None = None,
    drop_row_indices: list[int] | None = None,
    drop_invalid_rows: bool = False,
) -> CSVRepairResult:
    """Apply column remapping, explicit cell edits, and/or row drops to raw CSV text.

    Args:
        raw_csv: Raw CSV text.
        column_mapping: Optional mapping ``{required_col: raw_header_col}`` to rename columns.
        cell_edits: Optional mapping ``{row_index (1-indexed): {column_name: new_value}}``.
        drop_row_indices: Optional list of 1-indexed data rows to drop.
        drop_invalid_rows: If True, drops all rows that still fail inspection after edits.

    Returns:
        :class:`CSVRepairResult` containing the cleaned CSV and post-repair validity status.
    """
    headers, data_rows = _parse_csv_rows(raw_csv)
    if not headers:
        return CSVRepairResult(
            repaired_csv=raw_csv,
            dropped_rows=0,
            edited_cells=0,
            applied_mapping={},
            remaining_issues=1,
            is_valid=False,
        )

    applied_mapping: dict[str, str] = {}
    new_headers = list(headers)
    if column_mapping:
        # Map raw header names to canonical SAES required column names
        raw_to_canonical = {raw_col.strip(): req_col.strip().lower() for req_col, raw_col in column_mapping.items()}
        for idx, h in enumerate(new_headers):
            if h in raw_to_canonical:
                canonical = raw_to_canonical[h]
                new_headers[idx] = canonical
                applied_mapping[canonical] = h

    lower_headers = [h.strip().lower() for h in new_headers]
    drop_set = set(drop_row_indices or [])
    edited_cells = 0
    kept_rows: list[list[str]] = []
    dropped_count = 0

    for idx, row in enumerate(data_rows):
        row_num = idx + 1
        if row_num in drop_set:
            dropped_count += 1
            continue
        mutable_row = list(row)
        while len(mutable_row) < len(new_headers):
            mutable_row.append("")
        if cell_edits and row_num in cell_edits:
            for col_name, new_val in cell_edits[row_num].items():
                col_key = col_name.strip().lower()
                if col_key in lower_headers:
                    ci = lower_headers.index(col_key)
                    mutable_row[ci] = str(new_val)
                    edited_cells += 1
        kept_rows.append(mutable_row)

    def _serialize(hdrs: list[str], rows: list[list[str]]) -> str:
        buf = io.StringIO()
        writer = csv.writer(buf, lineterminator="\n")
        writer.writerow(hdrs)
        writer.writerows(rows)
        return buf.getvalue()

    repaired_text = _serialize(new_headers, kept_rows)
    inspection = inspect_csv(repaired_text)

    if drop_invalid_rows and inspection.problematic_row_indices:
        bad_set = set(inspection.problematic_row_indices)
        filtered_rows = [r for i, r in enumerate(kept_rows) if (i + 1) not in bad_set]
        dropped_count += len(kept_rows) - len(filtered_rows)
        repaired_text = _serialize(new_headers, filtered_rows)
        inspection = inspect_csv(repaired_text)

    return CSVRepairResult(
        repaired_csv=repaired_text,
        dropped_rows=dropped_count,
        edited_cells=edited_cells,
        applied_mapping=applied_mapping,
        remaining_issues=len(inspection.issues),
        is_valid=inspection.is_valid,
    )
