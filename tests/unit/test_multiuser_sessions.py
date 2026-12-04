"""Tests for unified workspace storage, multi-user session isolation, limits, and TTL cleanup."""

from __future__ import annotations

import io
import os
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from saes.server.app import create_app
from saes.server.sessions import (
    LAST_ACCESS_FILE,
    cleanup_expired_sessions,
    generate_session_id,
    resolve_session_dir,
    sign_session_id,
    validate_session_id,
    verify_session_token,
)

SAMPLE_CSV = """algorithm,instance,metric,run_id,value,maximize
NSGAII,ZDT1,HV,0,0.662145,True
NSGAII,ZDT1,HV,1,0.661890,True
NSGAII,ZDT1,HV,2,0.662012,True
MOEAD,ZDT1,HV,0,0.665421,True
MOEAD,ZDT1,HV,1,0.665100,True
MOEAD,ZDT1,HV,2,0.665900,True
"""

TEST_SECRET = "test-super-secret-signing-key-2026"


def _enable_multiuser(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, **extra: str) -> None:
    monkeypatch.setenv("SAES_DATASETS_DIR", str(tmp_path))
    monkeypatch.setenv("SAES_MULTIUSER_MODE", "true")
    monkeypatch.setenv("SAES_SESSION_SECRET", TEST_SECRET)
    for k, v in extra.items():
        monkeypatch.setenv(k, v)


def test_default_single_user_mode_exposes_builtins(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("SAES_DATASETS_DIR", str(tmp_path))
    monkeypatch.delenv("SAES_MULTIUSER_MODE", raising=False)
    monkeypatch.delenv("SAES_SESSION_SECRET", raising=False)
    monkeypatch.delenv("SAES_EXPOSE_BUILTINS", raising=False)

    with TestClient(create_app()) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["multiuser_mode"] is False
        assert "set-cookie" not in health.headers

        listing = client.get("/api/v1/datasets")
        assert listing.status_code == 200
        items = listing.json()
        assert len(items) > 0
        assert all(item["source"] == "builtin" and item["readonly"] is True for item in items)

    monkeypatch.setenv("SAES_EXPOSE_BUILTINS", "false")
    with TestClient(create_app()) as client:
        listing = client.get("/api/v1/datasets")
        assert listing.status_code == 200
        assert listing.json() == []


def test_multiuser_requires_session_secret(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("SAES_DATASETS_DIR", str(tmp_path))
    monkeypatch.setenv("SAES_MULTIUSER_MODE", "true")
    monkeypatch.delenv("SAES_SESSION_SECRET", raising=False)

    with pytest.raises(RuntimeError, match="SAES_SESSION_SECRET"):
        with TestClient(create_app()):
            pass


def test_session_signing_and_strict_uuid4_validation(tmp_path: Path) -> None:
    sid = generate_session_id()
    assert validate_session_id(sid) == sid

    signed = sign_session_id(sid, TEST_SECRET)
    assert verify_session_token(signed, TEST_SECRET) == sid
    assert verify_session_token(signed, "wrong-secret") is None
    assert verify_session_token(f"{sid}.{'0' * 64}", TEST_SECRET) is None
    assert verify_session_token("not-a-token", TEST_SECRET) is None

    for bad_id in [
        "",
        "../etc/passwd",
        "../../sessions",
        "00000000-0000-0000-0000-000000000000",  # not UUIDv4
        sid.upper(),  # must be canonical lowercase
        f"{sid}/../other",
        f"{sid}\x00",
    ]:
        with pytest.raises(ValueError):
            validate_session_id(bad_id)
        with pytest.raises(ValueError):
            resolve_session_dir(bad_id, base_dir=tmp_path)


def test_session_cookie_flags_and_user_isolation(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _enable_multiuser(monkeypatch, tmp_path, SAES_COOKIE_SECURE="true")
    app = create_app()

    with (
        TestClient(app, base_url="https://testserver") as client_a,
        TestClient(app, base_url="https://testserver") as client_b,
    ):
        # First request mints signed HttpOnly cookie without creating empty session dirs
        health_a = client_a.get("/health")
        assert health_a.status_code == 200
        assert health_a.json()["multiuser_mode"] is True
        cookie_hdr = health_a.headers.get("set-cookie", "")
        assert "saes_session=" in cookie_hdr
        assert "HttpOnly" in cookie_hdr
        assert "SameSite=lax" in cookie_hdr
        assert "Secure" in cookie_hdr
        assert not (tmp_path / "sessions").exists()

        # Client A uploads a private dataset
        up_a = client_a.post(
            "/api/v1/datasets/upload",
            files={"file": ("client_a_only.csv", io.BytesIO(SAMPLE_CSV.encode("utf-8")), "text/csv")},
        )
        assert up_a.status_code == 200
        assert up_a.json()["readonly"] is False
        assert up_a.json()["source"] == "user"
        assert up_a.json()["path"] == "session/client_a_only.csv"

        # Client A sees its dataset and built-ins
        list_a = client_a.get("/api/v1/datasets").json()
        names_a = {item["filename"] for item in list_a}
        assert "client_a_only.csv" in names_a
        assert "metaheuristics_benchmark.csv" in names_a

        # Client B cannot see, read, analyze, or delete Client A's dataset
        list_b = client_b.get("/api/v1/datasets").json()
        names_b = {item["filename"] for item in list_b}
        assert "client_a_only.csv" not in names_b
        assert "metaheuristics_benchmark.csv" in names_b

        assert client_b.get("/api/v1/datasets/client_a_only.csv").status_code == 404
        assert client_b.post("/api/v1/datasets/client_a_only.csv/analyze").status_code == 404
        assert client_b.delete("/api/v1/datasets/client_a_only.csv").status_code == 404

        # Forged cookie pointing to Client A's session ID with invalid HMAC gets fresh isolated session
        sid_a = verify_session_token(client_a.cookies.get("saes_session"), TEST_SECRET)
        assert sid_a is not None
        with TestClient(app, base_url="https://testserver") as client_forged:
            client_forged.cookies.set("saes_session", f"{sid_a}.{'a' * 64}")
            res_forged = client_forged.get("/api/v1/datasets/client_a_only.csv")
            assert res_forged.status_code == 404
            assert "saes_session=" in res_forged.headers.get("set-cookie", "")

        # Pareto collections are also isolated per session
        demo_a = client_a.post("/api/v1/plugins/pareto/collections/demo", params={"name": "study_a"})
        assert demo_a.status_code == 200
        assert [c["name"] for c in client_a.get("/api/v1/plugins/pareto/collections").json()] == ["study_a"]
        assert client_b.get("/api/v1/plugins/pareto/collections").json() == []


def test_builtin_datasets_are_shared_and_readonly(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _enable_multiuser(monkeypatch, tmp_path)

    with TestClient(create_app()) as client:
        items = client.get("/api/v1/datasets").json()
        builtins = [item for item in items if item["source"] == "builtin"]
        assert len(builtins) > 0
        assert all(item["readonly"] is True for item in builtins)

        target = builtins[0]["filename"]

        # Read and analyze work on built-in dataset
        detail = client.get(f"/api/v1/datasets/{target}")
        assert detail.status_code == 200
        assert detail.json()["readonly"] is True
        assert detail.json()["source"] == "builtin"

        val = client.post(f"/api/v1/datasets/{target}/validate")
        assert val.status_code == 200
        assert val.json()["is_valid"] is True

        tbl = client.get(f"/api/v1/datasets/{target}/tables")
        assert tbl.status_code == 200
        assert "private" in tbl.headers.get("cache-control", "").lower()

        # Overwrite via PUT, upload, or DELETE are blocked with 403
        assert client.put(f"/api/v1/datasets/{target}", json={"content": SAMPLE_CSV}).status_code == 403
        assert (
            client.post(
                "/api/v1/datasets/upload",
                files={"file": (target, io.BytesIO(SAMPLE_CSV.encode("utf-8")), "text/csv")},
            ).status_code
            == 403
        )
        assert client.delete(f"/api/v1/datasets/{target}").status_code == 403


def test_anti_path_traversal_on_dataset_routes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _enable_multiuser(monkeypatch, tmp_path)
    secret_file = tmp_path / "outside.csv"
    secret_file.write_text(SAMPLE_CSV, encoding="utf-8")

    with TestClient(create_app()) as client:
        for bad_name in ["..%2F..%2Foutside.csv", "..\\outside.csv", ".last_access", "bad.txt"]:
            res_get = client.get(f"/api/v1/datasets/{bad_name}")
            assert res_get.status_code in {400, 404}
            res_del = client.delete(f"/api/v1/datasets/{bad_name}")
            assert res_del.status_code in {400, 404}

        res_upload_traversal = client.post(
            "/api/v1/datasets/upload",
            files={"file": ("../escape.csv", io.BytesIO(SAMPLE_CSV.encode("utf-8")), "text/csv")},
        )
        assert res_upload_traversal.status_code == 400
        assert not (tmp_path / "escape.csv").exists()


def test_upload_size_and_dataset_count_limits(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    # Set ~0.001 MB (~1048 bytes) max upload and max 2 datasets per session
    _enable_multiuser(
        monkeypatch,
        tmp_path,
        SAES_MAX_UPLOAD_MB="0.001",
        SAES_MAX_DATASETS_PER_SESSION="2",
    )

    with TestClient(create_app()) as client:
        oversized = SAMPLE_CSV + ("NSGAII,ZDT1,HV,99,0.5,True\n" * 200)
        res_big = client.post(
            "/api/v1/datasets/upload",
            files={"file": ("big.csv", io.BytesIO(oversized.encode("utf-8")), "text/csv")},
        )
        assert res_big.status_code == 413

        res_stateless_big = client.post(
            "/api/v1/validate",
            files={"file": ("big.csv", io.BytesIO(oversized.encode("utf-8")), "text/csv")},
        )
        assert res_stateless_big.status_code == 413

        # Upload up to quota (2)
        for idx in (1, 2):
            r = client.post(
                "/api/v1/datasets/upload",
                files={"file": (f"ds_{idx}.csv", io.BytesIO(SAMPLE_CSV.encode("utf-8")), "text/csv")},
            )
            assert r.status_code == 200

        # Updating an existing dataset at quota is allowed
        r_upd = client.put("/api/v1/datasets/ds_1.csv", json={"content": SAMPLE_CSV})
        assert r_upd.status_code == 200

        # Adding a 3rd dataset exceeds quota
        r_third = client.post(
            "/api/v1/datasets/upload",
            files={"file": ("ds_3.csv", io.BytesIO(SAMPLE_CSV.encode("utf-8")), "text/csv")},
        )
        assert r_third.status_code == 400
        assert "Maximum number of datasets" in r_third.json()["detail"]

        # Deleting one frees capacity
        assert client.delete("/api/v1/datasets/ds_1.csv").status_code == 200
        r_third_ok = client.post(
            "/api/v1/datasets/upload",
            files={"file": ("ds_3.csv", io.BytesIO(SAMPLE_CSV.encode("utf-8")), "text/csv")},
        )
        assert r_third_ok.status_code == 200


def test_session_ttl_cleanup(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _enable_multiuser(monkeypatch, tmp_path, SAES_SESSION_TTL_HOURS="24")
    sessions_root = tmp_path / "sessions"
    sessions_root.mkdir(parents=True)

    expired_id = generate_session_id()
    active_id = generate_session_id()
    non_uuid_dir = sessions_root / "keep_me_not_uuid"

    expired_dir = sessions_root / expired_id
    active_dir = sessions_root / active_id
    for d in (expired_dir, active_dir, non_uuid_dir):
        d.mkdir()
        (d / "sample.csv").write_text(SAMPLE_CSV, encoding="utf-8")

    now = time.time()
    old_ts = now - (25 * 3600)
    fresh_ts = now - (1 * 3600)

    expired_marker = expired_dir / LAST_ACCESS_FILE
    expired_marker.touch()
    os.utime(expired_marker, (old_ts, old_ts))

    active_marker = active_dir / LAST_ACCESS_FILE
    active_marker.touch()
    os.utime(active_marker, (fresh_ts, fresh_ts))

    removed = cleanup_expired_sessions(base_dir=tmp_path, ttl_hours=24.0, now=now)
    assert removed == 1
    assert not expired_dir.exists()
    assert active_dir.exists()
    assert non_uuid_dir.exists()


def test_ip_rate_limit_middleware(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("SAES_DATASETS_DIR", str(tmp_path))
    monkeypatch.setenv("SAES_RATE_LIMIT_RPM", "3")

    with TestClient(create_app()) as client:
        # /health is exempt from rate limiting
        for _ in range(5):
            assert client.get("/health").status_code == 200

        assert client.get("/api/v1/datasets").status_code == 200
        assert client.get("/api/v1/datasets").status_code == 200
        assert client.get("/api/v1/datasets").status_code == 200
        limited = client.get("/api/v1/datasets")
        assert limited.status_code == 429
        assert "retry-after" in limited.headers
