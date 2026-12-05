"""Unit and FastAPI integration tests for server-side LRU result caching."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from saes.server.app import app
from saes.server.cache import (
    ServerResultCache,
    clear_server_cache,
    get_server_cache_stats,
)

SAMPLE_CSV = """algorithm,instance,metric,run_id,value,maximize
NSGAII,ZDT1,HV,1,0.72,True
NSGAII,ZDT1,HV,2,0.74,True
NSGAII,ZDT1,HV,3,0.73,True
NSGAII,ZDT1,HV,4,0.75,True
NSGAII,ZDT1,HV,5,0.71,True
SMPSO,ZDT1,HV,1,0.62,True
SMPSO,ZDT1,HV,2,0.64,True
SMPSO,ZDT1,HV,3,0.63,True
SMPSO,ZDT1,HV,4,0.61,True
SMPSO,ZDT1,HV,5,0.65,True
"""

UPDATED_CSV = """algorithm,instance,metric,run_id,value,maximize
NSGAII,ZDT1,HV,1,0.50,True
NSGAII,ZDT1,HV,2,0.52,True
NSGAII,ZDT1,HV,3,0.51,True
NSGAII,ZDT1,HV,4,0.53,True
NSGAII,ZDT1,HV,5,0.49,True
SMPSO,ZDT1,HV,1,0.90,True
SMPSO,ZDT1,HV,2,0.92,True
SMPSO,ZDT1,HV,3,0.91,True
SMPSO,ZDT1,HV,4,0.89,True
SMPSO,ZDT1,HV,5,0.93,True
"""


def test_server_result_cache_lru_and_fingerprint(tmp_path: Path) -> None:
    """Cache hits on identical file+params, misses on file change, and evicts LRU entries."""
    csv_file = tmp_path / "bench.csv"
    csv_file.write_text(SAMPLE_CSV, encoding="utf-8")

    cache = ServerResultCache(max_dataset_entries=2, max_result_entries=2)
    calls = 0

    def compute(tag: str) -> dict[str, object]:
        nonlocal calls
        calls += 1
        return {"tag": tag, "call": calls}

    r1 = cache.get_or_compute(csv_file, "tables", {"alpha": 0.05, "algos": ["B", "A"]}, lambda: compute("a"))
    # Reversed list order should hit the same canonical key
    r2 = cache.get_or_compute(csv_file, "tables", {"alpha": 0.05, "algos": ["A", "B"]}, lambda: compute("a"))
    assert r1 == r2
    assert calls == 1

    # Two more distinct keys -> evicts oldest (LRU limit = 2)
    cache.get_or_compute(csv_file, "tables", {"alpha": 0.01}, lambda: compute("b"))
    cache.get_or_compute(csv_file, "tables", {"alpha": 0.10}, lambda: compute("c"))
    assert cache.stats().result_entries == 2

    # Modifying file content changes fingerprint -> recomputes
    csv_file.write_text(UPDATED_CSV, encoding="utf-8")
    r_updated = cache.get_or_compute(csv_file, "tables", {"alpha": 0.10}, lambda: compute("c2"))
    assert r_updated["tag"] == "c2"
    assert calls == 4


def test_server_cache_disabled_via_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Setting SAES_SERVER_CACHE_ENABLED=false bypasses both dataset and result caches."""
    monkeypatch.setenv("SAES_SERVER_CACHE_ENABLED", "false")
    csv_file = tmp_path / "bench.csv"
    csv_file.write_text(SAMPLE_CSV, encoding="utf-8")

    cache = ServerResultCache()
    calls = 0

    def compute() -> int:
        nonlocal calls
        calls += 1
        return calls

    assert cache.get_or_compute(csv_file, "explore", {"alpha": 0.05}, compute) == 1
    assert cache.get_or_compute(csv_file, "explore", {"alpha": 0.05}, compute) == 2
    assert cache.stats().enabled is False
    assert cache.stats().result_entries == 0


def test_dataset_routes_cache_hits_and_invalidation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Dataset endpoints cache repeated queries and invalidate automatically on PUT/DELETE."""
    monkeypatch.setenv("SAES_DATASETS_DIR", str(tmp_path))
    monkeypatch.setenv("SAES_MULTIUSER_MODE", "false")
    clear_server_cache()

    client = TestClient(app)

    # Upload dataset
    res_up = client.post(
        "/api/v1/datasets/upload",
        files={"file": ("cache_test.csv", SAMPLE_CSV.encode("utf-8"), "text/csv")},
    )
    assert res_up.status_code == 200

    # First call -> miss
    r1 = client.get("/api/v1/datasets/cache_test.csv/tables", params={"metric": "HV", "alpha": 0.05})
    assert r1.status_code == 200
    stats_after_1 = get_server_cache_stats()
    assert stats_after_1.result_misses == 1
    assert stats_after_1.result_hits == 0

    # Second identical call -> hit
    r2 = client.get("/api/v1/datasets/cache_test.csv/tables", params={"metric": "HV", "alpha": 0.05})
    assert r2.status_code == 200
    assert r2.json() == r1.json()
    stats_after_2 = get_server_cache_stats()
    assert stats_after_2.result_hits == 1
    assert stats_after_2.result_misses == 1

    # Different endpoint on same dataset reuses cached Dataset object (dataset_hits increases)
    r_exp = client.get("/api/v1/datasets/cache_test.csv/explore", params={"alpha": 0.05})
    assert r_exp.status_code == 200
    stats_after_exp = get_server_cache_stats()
    assert stats_after_exp.dataset_hits >= 1

    # PUT update invalidates cache and returns recomputed values
    res_put = client.put("/api/v1/datasets/cache_test.csv", json={"content": UPDATED_CSV})
    assert res_put.status_code == 200
    assert get_server_cache_stats().result_entries == 0

    r3 = client.get("/api/v1/datasets/cache_test.csv/tables", params={"metric": "HV", "alpha": 0.05})
    assert r3.status_code == 200
    assert r3.json() != r1.json()

    # DELETE invalidates cache
    res_del = client.delete("/api/v1/datasets/cache_test.csv")
    assert res_del.status_code == 200
    assert get_server_cache_stats().result_entries == 0
