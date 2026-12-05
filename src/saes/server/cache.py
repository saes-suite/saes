"""Thread-safe, multi-user-safe server-side LRU caching for SAES REST endpoints.

Caches both parsed :class:`~saes.domain.models.Dataset` objects and computed
statistical responses keyed by ``(resolved_path, st_size, content_blake2b)`` plus
canonicalized query parameters.

Design properties:
- **Zero cross-session leakage**: User datasets in multi-user mode live under
  ``<root>/sessions/<session_id>/``, so their resolved paths are strictly
  disjoint. Read-only built-in datasets share a single canonical path and
  safely benefit from shared caching across sessions.
- **Automatic freshness**: Any file edit, overwrite, or replacement changes the
  BLAKE2b content digest (immune to coarse Linux/Docker ``mtime`` granularity),
  immediately invalidating stale entries. Explicit invalidation is also invoked
  on upload, update, and delete.
- **Thread-safe & bounded**: Guarded by an ``RLock`` with strict LRU eviction
  for FastAPI's sync worker threadpool.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

import saes
from saes.domain.models import Dataset

T = TypeVar("T")

_DEFAULT_DATASET_CACHE_ENTRIES = 32
_DEFAULT_RESULT_CACHE_ENTRIES = 256


@dataclass(frozen=True)
class CacheStats:
    """Runtime statistics for observability and testing."""

    enabled: bool
    dataset_entries: int
    result_entries: int
    dataset_hits: int
    dataset_misses: int
    result_hits: int
    result_misses: int


def _is_cache_enabled() -> bool:
    raw = os.getenv("SAES_SERVER_CACHE_ENABLED", "true").strip().lower()
    return raw not in {"0", "false", "no", "off"}


def _parse_limit(env_var: str, default: int) -> int:
    raw = os.getenv(env_var)
    if raw is None or not raw.strip():
        return default
    try:
        return max(0, int(raw.strip()))
    except ValueError:
        return default


def _file_fingerprint(file_path: Path) -> tuple[str, int, str]:
    resolved = file_path.resolve()
    raw = resolved.read_bytes()
    digest = hashlib.blake2b(raw, digest_size=16).hexdigest()
    return (str(resolved), len(raw), digest)


def _canonicalize_params(params: dict[str, Any]) -> str:
    normalized: dict[str, Any] = {}
    for key, value in params.items():
        if isinstance(value, list):
            normalized[key] = sorted(value) if all(isinstance(x, str) for x in value) else value
        elif isinstance(value, tuple):
            normalized[key] = list(value)
        else:
            normalized[key] = value
    return json.dumps(normalized, sort_keys=True, separators=(",", ":"), default=str)


class ServerResultCache:
    """Two-tier thread-safe bounded LRU cache for parsed datasets and endpoint results."""

    def __init__(
        self,
        *,
        max_dataset_entries: int | None = None,
        max_result_entries: int | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._max_dataset_entries = max_dataset_entries
        self._max_result_entries = max_result_entries
        self._datasets: OrderedDict[tuple[str, int, str], Dataset] = OrderedDict()
        self._results: OrderedDict[tuple[str, str, int, str, str], Any] = OrderedDict()
        self._dataset_hits = 0
        self._dataset_misses = 0
        self._result_hits = 0
        self._result_misses = 0

    def _dataset_limit(self) -> int:
        if self._max_dataset_entries is not None:
            return max(0, self._max_dataset_entries)
        return _parse_limit("SAES_SERVER_DATASET_CACHE_MAX_ENTRIES", _DEFAULT_DATASET_CACHE_ENTRIES)

    def _result_limit(self) -> int:
        if self._max_result_entries is not None:
            return max(0, self._max_result_entries)
        return _parse_limit("SAES_SERVER_CACHE_MAX_ENTRIES", _DEFAULT_RESULT_CACHE_ENTRIES)

    def load_dataset(self, file_path: Path) -> Dataset:
        """Load a CSV dataset with bounded LRU caching keyed by file fingerprint."""
        limit = self._dataset_limit()
        if not _is_cache_enabled() or limit == 0:
            return saes.load(file_path)

        key = _file_fingerprint(file_path)
        with self._lock:
            cached = self._datasets.get(key)
            if cached is not None:
                self._datasets.move_to_end(key)
                self._dataset_hits += 1
                return cached
            self._dataset_misses += 1

        dataset = saes.load(file_path)
        with self._lock:
            self._datasets[key] = dataset
            self._datasets.move_to_end(key)
            while len(self._datasets) > limit:
                self._datasets.popitem(last=False)
        return dataset

    def get_or_compute(
        self,
        file_path: Path,
        namespace: str,
        params: dict[str, Any],
        compute_fn: Callable[[], T],
    ) -> T:
        """Return a cached computation result or compute, store, and return it."""
        limit = self._result_limit()
        if not _is_cache_enabled() or limit == 0:
            return compute_fn()

        resolved_str, size, digest = _file_fingerprint(file_path)
        params_key = _canonicalize_params(params)
        key = (namespace, resolved_str, size, digest, params_key)

        with self._lock:
            if key in self._results:
                self._results.move_to_end(key)
                self._result_hits += 1
                return self._results[key]  # type: ignore[no-any-return]
            self._result_misses += 1

        value = compute_fn()
        with self._lock:
            self._results[key] = value
            self._results.move_to_end(key)
            while len(self._results) > limit:
                self._results.popitem(last=False)
        return value

    def invalidate_path(self, file_path: Path) -> None:
        """Remove all cached datasets and results associated with ``file_path``."""
        resolved_str = str(file_path.resolve())
        with self._lock:
            for dkey in [k for k in self._datasets if k[0] == resolved_str]:
                self._datasets.pop(dkey, None)
            for rkey in [k for k in self._results if k[1] == resolved_str]:
                self._results.pop(rkey, None)

    def clear(self) -> None:
        """Clear all cached datasets, computed results, and counters."""
        with self._lock:
            self._datasets.clear()
            self._results.clear()
            self._dataset_hits = 0
            self._dataset_misses = 0
            self._result_hits = 0
            self._result_misses = 0

    def stats(self) -> CacheStats:
        """Return current cache sizes and hit/miss counters."""
        with self._lock:
            return CacheStats(
                enabled=_is_cache_enabled(),
                dataset_entries=len(self._datasets),
                result_entries=len(self._results),
                dataset_hits=self._dataset_hits,
                dataset_misses=self._dataset_misses,
                result_hits=self._result_hits,
                result_misses=self._result_misses,
            )


_SERVER_CACHE = ServerResultCache()


def get_cached_dataset(file_path: Path) -> Dataset:
    """Load a dataset from ``file_path`` using the process-wide server cache."""
    return _SERVER_CACHE.load_dataset(file_path)


def cached_file_result(
    file_path: Path,
    namespace: str,
    params: dict[str, Any],
    compute_fn: Callable[[], T],
) -> T:
    """Return or compute a cached result for ``file_path`` + ``(namespace, params)``."""
    return _SERVER_CACHE.get_or_compute(file_path, namespace, params, compute_fn)


def invalidate_dataset_cache(file_path: Path) -> None:
    """Invalidate all server cache entries for ``file_path``."""
    _SERVER_CACHE.invalidate_path(file_path)


def clear_server_cache() -> None:
    """Clear the entire server-side cache."""
    _SERVER_CACHE.clear()


def get_server_cache_stats() -> CacheStats:
    """Inspect server-side cache hit/miss counters and occupancy."""
    return _SERVER_CACHE.stats()
