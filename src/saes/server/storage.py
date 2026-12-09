"""Unified workspace storage for SAES datasets and plugin artifacts.

Every request resolves a :class:`DatasetWorkspace`:
- In default single-user mode (``SAES_MULTIUSER_MODE=false``), the workspace is
  the trivial single-tenant root at ``SAES_DATASETS_DIR`` (or ``datasets/``).
- In partitioned multi-user mode (``SAES_MULTIUSER_MODE=true``), the workspace
  is isolated under ``<SAES_DATASETS_DIR>/sessions/<uuid4>/`` with shared
  read-only built-in benchmarks, upload size limits, and per-session quotas.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal

from fastapi import HTTPException, UploadFile

from saes.datasets import BUNDLED_DATASETS, dataset_path
from saes.server.cache import invalidate_dataset_cache
from saes.server.config import get_server_config
from saes.server.sessions import (
    get_base_datasets_dir,
    get_current_session_id,
    resolve_session_dir,
    touch_session_activity,
    validate_session_id,
)

DatasetSource = Literal["user", "builtin"]
_UPLOAD_CHUNK_SIZE = 64 * 1024  # 64 KiB


@dataclass(frozen=True)
class DatasetRecord:
    """Internal metadata record returned by :meth:`DatasetWorkspace.list_datasets`."""

    name: str
    filename: str
    path: str
    size_bytes: int
    row_count: int
    modified_at: float
    readonly: bool
    source: DatasetSource


@lru_cache(maxsize=1)
def get_builtin_dataset_map() -> dict[str, Path]:
    """Return a read-only mapping of ``filename -> Path`` for packaged benchmarks."""
    mapping: dict[str, Path] = {}
    for canonical_name, info in sorted(BUNDLED_DATASETS.items()):
        try:
            resolved = dataset_path(canonical_name).resolve()
        except Exception:
            continue
        if resolved.is_file():
            mapping[info["filename"]] = resolved
    return mapping


_SUPPORTED_DATASET_SUFFIXES = (".csv", ".parquet", ".pq")
_PARQUET_SUFFIXES = (".parquet", ".pq")


def is_parquet_path(path_or_name: Path | str) -> bool:
    """Return ``True`` when a filename or path has a Parquet extension."""
    return Path(path_or_name).suffix.lower() in _PARQUET_SUFFIXES


def count_csv_rows(file_path: Path) -> int:
    """Count non-empty data rows in a CSV file, excluding the header."""
    try:
        count = 0
        with open(file_path, encoding="utf-8", errors="ignore") as f:
            for line in f:
                if line.strip():
                    count += 1
        return max(0, count - 1)
    except Exception:
        return 0


def count_dataset_rows(file_path: Path) -> int:
    """Count data rows in a CSV or Parquet dataset file."""
    if is_parquet_path(file_path):
        try:
            import pyarrow.parquet as pq

            return int(pq.read_metadata(file_path).num_rows)
        except Exception:
            try:
                import saes

                return int(len(saes.load(file_path).df))
            except Exception:
                return 0
    return count_csv_rows(file_path)


def sanitize_csv_filename(filename: str, *, append_csv: bool = False) -> str:
    """Validate a dataset filename strictly against path traversal and dotfiles."""
    raw = (filename or "").strip()
    if (
        not raw
        or "\x00" in raw
        or "/" in raw
        or "\\" in raw
        or ".." in raw
        or raw in {".", ".."}
        or raw.startswith(".")
    ):
        raise HTTPException(status_code=400, detail="Invalid dataset filename.")

    lower = raw.lower()
    if append_csv and not lower.endswith(_SUPPORTED_DATASET_SUFFIXES):
        raw = f"{raw}.csv"
        lower = raw.lower()

    if not lower.endswith(_SUPPORTED_DATASET_SUFFIXES):
        raise HTTPException(
            status_code=400,
            detail="Dataset filename must have a .csv, .parquet, or .pq extension.",
        )

    return raw


async def read_upload_bytes(upload: UploadFile, max_bytes: int | None = None) -> bytes:
    """Read an uploaded file in bounded chunks, rejecting payloads over ``max_bytes``."""
    limit = get_workspace().max_upload_bytes if max_bytes is None else max_bytes
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await upload.read(_UPLOAD_CHUNK_SIZE)
        if not chunk:
            break
        total += len(chunk)
        if limit is not None and total > limit:
            max_mb = limit / (1024 * 1024)
            raise HTTPException(
                status_code=413,
                detail=f"Uploaded file exceeds the maximum allowed size of {max_mb:.1f} MB.",
            )
        chunks.append(chunk)
    return b"".join(chunks)


@dataclass(frozen=True)
class DatasetWorkspace:
    """Uniform storage facade for a single-user or session-partitioned workspace."""

    workspace_id: str
    root: Path
    pareto_root: Path
    is_partitioned: bool
    expose_builtins: bool
    max_upload_bytes: int | None
    max_datasets: int | None

    def _public_path(self, file_path: Path, *, source: DatasetSource) -> str:
        if not self.is_partitioned:
            return str(file_path)
        prefix = "builtin" if source == "builtin" else "session"
        return f"{prefix}/{file_path.name}"

    def _ensure_root(self) -> Path:
        self.root.mkdir(parents=True, exist_ok=True)
        if self.is_partitioned:
            touch_session_activity(self.root, force=True)
        return self.root

    def _resolve_user_path(self, safe_name: str) -> Path:
        root_resolved = self.root.resolve()
        target = (root_resolved / safe_name).resolve()
        if not target.is_relative_to(root_resolved) or target == root_resolved:
            raise HTTPException(status_code=400, detail="Invalid dataset path.")
        return target

    def is_builtin_filename(self, filename: str) -> bool:
        """Return ``True`` if ``filename`` corresponds to an exposed built-in dataset."""
        if not self.expose_builtins:
            return False
        return filename in get_builtin_dataset_map()

    def build_record(self, file_path: Path, *, readonly: bool = False, source: DatasetSource = "user") -> DatasetRecord:
        """Construct metadata for a CSV file in this workspace."""
        stat = file_path.stat()
        return DatasetRecord(
            name=file_path.stem,
            filename=file_path.name,
            path=self._public_path(file_path, source=source),
            size_bytes=stat.st_size,
            row_count=count_dataset_rows(file_path),
            modified_at=stat.st_mtime,
            readonly=readonly,
            source=source,
        )

    def list_datasets(self) -> list[DatasetRecord]:
        """List user datasets in this workspace plus read-only built-ins when enabled."""
        records: list[DatasetRecord] = []
        seen_names: set[str] = set()

        if self.root.is_dir():
            user_files = sorted(
                (
                    p
                    for p in self.root.iterdir()
                    if p.is_file()
                    and not p.name.startswith(".")
                    and p.suffix.lower() in _SUPPORTED_DATASET_SUFFIXES
                ),
                key=lambda x: x.stat().st_mtime,
                reverse=True,
            )
            for p in user_files:
                records.append(self.build_record(p, readonly=False, source="user"))
                seen_names.add(p.name)

        if self.expose_builtins:
            for fname, bpath in get_builtin_dataset_map().items():
                if fname not in seen_names and bpath.is_file():
                    records.append(self.build_record(bpath, readonly=True, source="builtin"))

        return records

    def resolve_read(self, filename: str) -> tuple[Path, bool]:
        """Resolve a dataset for read/analysis access, returning ``(path, readonly)``."""
        safe_name = sanitize_csv_filename(filename, append_csv=False)
        if self.root.is_dir():
            user_path = self._resolve_user_path(safe_name)
            if user_path.is_file():
                return user_path, False

        if self.expose_builtins:
            builtin_path = get_builtin_dataset_map().get(safe_name)
            if builtin_path is not None and builtin_path.is_file():
                return builtin_path, True

        raise HTTPException(status_code=404, detail=f"Dataset '{safe_name}' not found.")

    def check_payload_size(self, size_bytes: int) -> None:
        """Enforce ``max_upload_bytes`` when configured."""
        if self.max_upload_bytes is not None and size_bytes > self.max_upload_bytes:
            max_mb = self.max_upload_bytes / (1024 * 1024)
            raise HTTPException(
                status_code=413,
                detail=f"Dataset exceeds the maximum allowed size of {max_mb:.1f} MB.",
            )

    def _check_dataset_quota(self, target_path: Path) -> None:
        if self.max_datasets is None or target_path.exists():
            return
        existing_count = 0
        if self.root.is_dir():
            existing_count = sum(
                1
                for p in self.root.iterdir()
                if p.is_file()
                and not p.name.startswith(".")
                and p.suffix.lower() in _SUPPORTED_DATASET_SUFFIXES
            )
        if existing_count >= self.max_datasets:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Maximum number of datasets per session ({self.max_datasets}) reached. "
                    "Please delete an existing dataset before adding a new one."
                ),
            )

    def write_bytes(self, filename: str, content: bytes) -> Path:
        """Write raw CSV bytes into the user's writable workspace."""
        safe_name = sanitize_csv_filename(filename, append_csv=True)
        if self.is_builtin_filename(safe_name):
            raise HTTPException(
                status_code=403,
                detail=f"Built-in dataset '{safe_name}' is read-only and cannot be overwritten.",
            )
        self.check_payload_size(len(content))
        target = self._resolve_user_path(safe_name)
        self._check_dataset_quota(target)
        self._ensure_root()
        target.write_bytes(content)
        invalidate_dataset_cache(target)
        return target

    def write_text(self, filename: str, content: str) -> Path:
        """Write UTF-8 CSV text (or serialize to Parquet for ``.parquet``/``.pq`` targets)."""
        safe_name = sanitize_csv_filename(filename, append_csv=True)
        if is_parquet_path(safe_name):
            import io

            from saes.io.csv_reader import CSVReader

            df = CSVReader().read(io.StringIO(content))
            buf = io.BytesIO()
            df.to_parquet(buf, engine="pyarrow", index=False)
            return self.write_bytes(safe_name, buf.getvalue())
        return self.write_bytes(safe_name, content.encode("utf-8"))

    def delete(self, filename: str) -> str:
        """Delete a user dataset, protecting read-only built-in datasets."""
        safe_name = sanitize_csv_filename(filename, append_csv=False)
        user_path = self._resolve_user_path(safe_name)
        if self.root.is_dir() and user_path.is_file():
            user_path.unlink()
            invalidate_dataset_cache(user_path)
            if self.is_partitioned:
                touch_session_activity(self.root, force=True)
            return safe_name

        if self.is_builtin_filename(safe_name):
            raise HTTPException(
                status_code=403,
                detail=f"Built-in dataset '{safe_name}' is read-only and cannot be deleted.",
            )

        raise HTTPException(status_code=404, detail=f"Dataset '{safe_name}' not found.")

    def get_pareto_dir(self, *, create: bool = True) -> Path:
        """Return the Pareto front collections directory for this workspace."""
        if create:
            if self.is_partitioned:
                self._ensure_root()
            self.pareto_root.mkdir(parents=True, exist_ok=True)
        return self.pareto_root


def get_workspace() -> DatasetWorkspace:
    """Resolve the active :class:`DatasetWorkspace` for the current request context."""
    cfg = get_server_config()
    base_dir = get_base_datasets_dir()

    if not cfg.multiuser_mode:
        custom_pareto = os.getenv("SAES_PARETO_DIR")
        pareto_root = (
            Path(custom_pareto).resolve()
            if custom_pareto
            else (base_dir / "_pareto_collections").resolve()
        )
        return DatasetWorkspace(
            workspace_id="default",
            root=base_dir,
            pareto_root=pareto_root,
            is_partitioned=False,
            expose_builtins=cfg.expose_builtins,
            max_upload_bytes=cfg.max_upload_bytes,
            max_datasets=cfg.max_datasets_per_session,
        )

    session_id = get_current_session_id()
    try:
        validated = validate_session_id(session_id)
        session_dir = resolve_session_dir(validated, base_dir=base_dir)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Valid session required in multi-user mode.") from exc

    return DatasetWorkspace(
        workspace_id=validated,
        root=session_dir,
        pareto_root=(session_dir / "_pareto_collections").resolve(),
        is_partitioned=True,
        expose_builtins=cfg.expose_builtins,
        max_upload_bytes=cfg.max_upload_bytes,
        max_datasets=cfg.max_datasets_per_session,
    )


def get_datasets_dir(*, create: bool = True) -> Path:
    """Return the active workspace datasets directory.

    In single-user mode this resolves ``SAES_DATASETS_DIR`` (or ``datasets/``).
    In multi-user mode this resolves the active session's isolated directory.
    """
    ws = get_workspace()
    if create:
        ws._ensure_root()
    return ws.root


def get_pareto_dir(*, create: bool = True) -> Path:
    """Return the active workspace Pareto collections directory."""
    return get_workspace().get_pareto_dir(create=create)
