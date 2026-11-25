"""Unit tests for shared local/S3 NASA data access (no live AWS calls)."""

import io
import json
from unittest.mock import Mock

import pandas as pd
import pytest

from nasa_pm.data.s3_artifacts import (
    load_bronze_dataset,
    load_experiment_metrics,
    load_test_predictions,
    project_settings,
)

RUN = "20261124T220133Z-fb18c358"


def _fake_s3(objects: dict[str, bytes]):
    """Supply paginated listings and reads using only in-memory objects."""
    client = Mock()
    paginator = client.get_paginator.return_value

    def paginate(**kwargs):
        keys = [k for k in objects if k.startswith(kwargs["Prefix"])]
        yield {"Contents": [{"Key": k, "Size": len(objects[k])} for k in keys[:1]]}
        yield {"Contents": [{"Key": k, "Size": len(objects[k])} for k in keys[1:]]}

    paginator.paginate.side_effect = paginate
    client.get_object.side_effect = lambda **kwargs: {"Body": io.BytesIO(objects[kwargs["Key"]])}
    return client


def _parquet_bytes(frame):
    handle = io.BytesIO()
    frame.to_parquet(handle, index=False)
    return handle.getvalue()


def test_project_settings_env_precedence(tmp_path, monkeypatch):
    """Project .env takes precedence over shell values for explicitly set keys."""
    (tmp_path / ".env").write_text(
        "NASA_S3_BUCKET=from-file\nAWS_REGION=us-west-2\nAWS_PROFILE=project-profile\n"
    )
    monkeypatch.setenv("NASA_S3_BUCKET", "from-environment")
    monkeypatch.setenv("AWS_REGION", "us-east-1")
    monkeypatch.setenv("AWS_PROFILE", "shell-profile")
    config = project_settings(tmp_path)
    assert config["NASA_S3_BUCKET"] == "from-file"
    assert config["AWS_REGION"] == "us-west-2"
    assert config["AWS_PROFILE"] == "project-profile"


def test_project_settings_env_fallback(tmp_path, monkeypatch):
    """Shell values fill settings that are absent from the project .env."""
    (tmp_path / ".env").write_text("NASA_S3_BUCKET=from-file\n")
    monkeypatch.setenv("AWS_REGION", "us-west-2")
    monkeypatch.setenv("AWS_PROFILE", "shell-profile")
    config = project_settings(tmp_path)
    assert config["NASA_S3_BUCKET"] == "from-file"
    assert config["AWS_REGION"] == "us-west-2"
    assert config["AWS_PROFILE"] == "shell-profile"


def test_local_bronze(tmp_path):
    pytest.importorskip("pyarrow")
    folder = tmp_path / "data/interim/bronze/FD001/train"
    folder.mkdir(parents=True)
    pd.DataFrame({"engine_id": [1, 2], "cycle": [1, 1]}).to_parquet(folder / "part-0.parquet")
    result = load_bronze_dataset(root=tmp_path, source="local")
    assert result.engine_id.tolist() == [1, 2]


def test_missing_local_bronze_fails(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_bronze_dataset(root=tmp_path, source="local")


def test_s3_parquet_pagination(tmp_path, monkeypatch):
    pytest.importorskip("pyarrow")
    monkeypatch.setenv("NASA_S3_BUCKET", "example-bucket")
    prefix = "bronze/nasa/cmapss/FD001/train/"
    client = _fake_s3(
        {
            prefix + "part-1.parquet": _parquet_bytes(pd.DataFrame({"x": [2]})),
            prefix + "part-0.parquet": _parquet_bytes(pd.DataFrame({"x": [1]})),
            prefix + "_SUCCESS": b"",
        }
    )
    df = load_bronze_dataset(root=tmp_path, source="s3", client=client)
    assert df.x.tolist() == [1, 2]


def test_missing_s3_parquet_fails(tmp_path, monkeypatch):
    monkeypatch.setenv("NASA_S3_BUCKET", "example-bucket")
    with pytest.raises(FileNotFoundError):
        load_bronze_dataset(root=tmp_path, source="s3", client=_fake_s3({}))


def test_s3_predictions_and_metrics(tmp_path, monkeypatch):
    pytest.importorskip("pyarrow")
    monkeypatch.setenv("NASA_S3_BUCKET", "example-bucket")
    prefix = f"artifacts/models/csc555/FD001/{RUN}/"
    report = {"status": "completed", "subset": "FD001", "run_path": f"s3://example-bucket/{prefix}"}
    client = _fake_s3(
        {
            prefix + "predictions/test/part-0.parquet": _parquet_bytes(
                pd.DataFrame({"prediction": [22.0]})
            ),
            prefix + "reports/metrics/part-00000.txt": json.dumps(report).encode(),
        }
    )
    assert load_test_predictions(root=tmp_path, run_id=RUN, client=client).prediction.tolist() == [
        22.0
    ]
    assert load_experiment_metrics(root=tmp_path, run_id=RUN, client=client) == report


def test_mismatched_local_metrics_rejected(tmp_path):
    path = tmp_path / "reports/metrics/fd001_experiment_results.json"
    path.parent.mkdir(parents=True)
    path.write_text(
        json.dumps({"status": "completed", "subset": "FD001", "run_path": "s3://x/another-run"})
    )
    with pytest.raises(ValueError, match="does not match"):
        load_experiment_metrics(root=tmp_path, run_id=RUN, source="local")


@pytest.mark.parametrize("name", ["../FD001", "FD005", "invalid"])
def test_invalid_subset(tmp_path, name):
    with pytest.raises(ValueError):
        load_bronze_dataset(root=tmp_path, subset=name, source="local")
