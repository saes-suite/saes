"""Unit tests for SAES data readers (CSV and Apache Parquet)."""

import importlib.util
import io
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

import saes
from saes.app.pipeline import AnalysisPipeline
from saes.domain.exceptions import ConfigurationError, InputError
from saes.io.csv_reader import CSVReader
from saes.io.parquet_reader import ParquetReader
from saes.server.app import app


def _sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "algorithm": ["NSGAII", "MOEAD", "NSGAII", "MOEAD"],
            "instance": ["ZDT1", "ZDT1", "ZDT1", "ZDT1"],
            "metric": ["HV", "HV", "HV", "HV"],
            "run_id": [0, 0, 1, 1],
            "value": [0.662145, 0.665421, 0.663010, 0.664890],
            "maximize": [True, True, True, True],
        }
    )


def _df_to_parquet_bytes(df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    df.to_parquet(buf, engine="pyarrow", index=False)
    return buf.getvalue()


def test_csv_reader_valid_data() -> None:
    csv_data = """algorithm,instance,metric,run_id,value,maximize
NSGAII,ZDT1,HV,0,0.662145,True
MOEAD,ZDT1,HV,0,0.665421,True
"""
    reader = CSVReader()
    df = reader.read(io.StringIO(csv_data))
    assert len(df) == 2
    assert list(df.columns) == ["algorithm", "instance", "metric", "run_id", "value", "maximize"]


def test_csv_reader_empty_file() -> None:
    reader = CSVReader()
    with pytest.raises(InputError, match="empty"):
        reader.read(io.StringIO(""))


def test_parquet_reader_from_file_path(tmp_path: Path) -> None:
    parquet_path = tmp_path / "benchmark.parquet"
    _sample_df().to_parquet(parquet_path, engine="pyarrow", index=False)

    reader = ParquetReader()
    df_from_path = reader.read(parquet_path)
    df_from_str = reader.read(str(parquet_path))

    assert len(df_from_path) == 4
    assert list(df_from_path.columns) == ["algorithm", "instance", "metric", "run_id", "value", "maximize"]
    assert df_from_path.equals(df_from_str)


def test_parquet_reader_from_bytes_io() -> None:
    raw_bytes = _df_to_parquet_bytes(_sample_df())
    reader = ParquetReader()
    df = reader.read(io.BytesIO(raw_bytes))

    assert len(df) == 4
    assert list(df.columns) == ["algorithm", "instance", "metric", "run_id", "value", "maximize"]


def test_parquet_reader_casts_string_identifier_columns(tmp_path: Path) -> None:
    parquet_path = tmp_path / "numeric_ids.parquet"
    df_in = pd.DataFrame(
        {
            "algorithm": [1, 2],
            "instance": [101, 101],
            "metric": [99, 99],
            "run_id": [0, 0],
            "value": [0.5, 0.7],
            "maximize": [True, True],
        }
    )
    df_in.to_parquet(parquet_path, engine="pyarrow", index=False)

    df_out = ParquetReader().read(parquet_path)
    for col in ("algorithm", "instance", "metric"):
        assert all(isinstance(v, str) for v in df_out[col])
    assert df_out["algorithm"].tolist() == ["1", "2"]


def test_parquet_reader_empty_dataframe_raises_input_error(tmp_path: Path) -> None:
    parquet_path = tmp_path / "empty.parquet"
    empty_df = pd.DataFrame(columns=["algorithm", "instance", "metric", "run_id", "value", "maximize"])
    empty_df.to_parquet(parquet_path, engine="pyarrow", index=False)

    with pytest.raises(InputError, match="empty"):
        ParquetReader().read(parquet_path)


def test_parquet_reader_missing_file_raises_input_error(tmp_path: Path) -> None:
    missing_path = tmp_path / "does_not_exist.parquet"
    with pytest.raises(InputError, match="Failed to read Parquet input"):
        ParquetReader().read(missing_path)


def test_parquet_reader_corrupted_file_raises_input_error(tmp_path: Path) -> None:
    corrupted_path = tmp_path / "corrupted.parquet"
    corrupted_path.write_bytes(b"PAR1not-a-valid-parquet-payload")

    with pytest.raises(InputError, match="Failed to read Parquet input"):
        ParquetReader().read(corrupted_path)

    with pytest.raises(InputError, match="Failed to read Parquet input"):
        ParquetReader().read(io.BytesIO(b"PAR1corrupted"))


def test_parquet_reader_missing_pyarrow_raises_configuration_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_find_spec = importlib.util.find_spec

    def _fake_find_spec(name: str, package: str | None = None) -> object:
        if name == "pyarrow":
            return None
        return original_find_spec(name, package)

    monkeypatch.setattr(importlib.util, "find_spec", _fake_find_spec)

    with pytest.raises(ConfigurationError, match=r'pip install "saes\[parquet\]"'):
        ParquetReader().read(io.BytesIO(b"PAR1"))


def test_pipeline_and_saes_load_autodetect_parquet(tmp_path: Path) -> None:
    parquet_path = tmp_path / "experiment.parquet"
    _sample_df().to_parquet(parquet_path, engine="pyarrow", index=False)

    # Path auto-detection via .parquet extension
    ds_path = saes.load(parquet_path)
    report_path = saes.validate(ds_path)
    assert report_path.is_valid
    assert len(ds_path.df) == 4

    # Binary buffer auto-detection via PAR1 magic header
    raw_bytes = _df_to_parquet_bytes(_sample_df())
    ds_buf = saes.load(io.BytesIO(raw_bytes))
    report_buf = saes.validate(ds_buf)
    assert report_buf.is_valid
    assert len(ds_buf.df) == 4

    # Direct pipeline.load_parquet()
    pipeline = AnalysisPipeline()
    ds_direct = pipeline.load_parquet(parquet_path)
    assert len(ds_direct.df) == 4


def test_saes_load_parquet_schema_validation_detects_missing_columns(tmp_path: Path) -> None:
    bad_path = tmp_path / "invalid_schema.parquet"
    pd.DataFrame({"algo": ["A", "B"], "score": [1.0, 2.0]}).to_parquet(bad_path, engine="pyarrow", index=False)

    ds = saes.load(bad_path)
    report = saes.validate(ds)
    assert not report.is_valid
    assert any(issue.issue_type == "MissingColumns" for issue in report.errors)


def test_saes_load_csv_backwards_compatibility(tmp_path: Path) -> None:
    csv_path = tmp_path / "experiment.csv"
    _sample_df().to_csv(csv_path, index=False)

    ds_from_path = saes.load(csv_path)
    ds_from_bytes = saes.load(io.BytesIO(csv_path.read_bytes()))
    assert saes.validate(ds_from_path).is_valid
    assert saes.validate(ds_from_bytes).is_valid


def test_rest_validate_endpoint_accepts_parquet() -> None:
    raw_bytes = _df_to_parquet_bytes(_sample_df())
    client = TestClient(app)
    response = client.post(
        "/api/v1/validate",
        files={"file": ("benchmark.parquet", raw_bytes, "application/octet-stream")},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["is_valid"] is True
    assert payload["error_count"] == 0


def test_rest_workspace_upload_list_get_validate_delete_parquet(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SAES_DATASETS_DIR", str(tmp_path))
    raw_bytes = _df_to_parquet_bytes(_sample_df())
    client = TestClient(app)

    upload_resp = client.post(
        "/api/v1/datasets/upload",
        files={"file": ("bench_parquet.parquet", raw_bytes, "application/octet-stream")},
    )
    assert upload_resp.status_code == 200
    item = upload_resp.json()
    assert item["filename"] == "bench_parquet.parquet"
    assert item["row_count"] == 4

    list_resp = client.get("/api/v1/datasets")
    assert list_resp.status_code == 200
    assert any(d["filename"] == "bench_parquet.parquet" for d in list_resp.json())

    get_resp = client.get("/api/v1/datasets/bench_parquet.parquet")
    assert get_resp.status_code == 200
    detail = get_resp.json()
    assert detail["filename"] == "bench_parquet.parquet"
    assert "NSGAII" in detail["content"]

    val_resp = client.post("/api/v1/datasets/bench_parquet.parquet/validate")
    assert val_resp.status_code == 200
    assert val_resp.json()["is_valid"] is True

    del_resp = client.delete("/api/v1/datasets/bench_parquet.parquet")
    assert del_resp.status_code == 200

