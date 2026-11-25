"""Shared local/S3 data access for NASA Predictive Maintenance notebooks.

Script Summary:
    Read validated Bronze Parquet and versioned ML experiment artifacts from
    either a local mirror or the authoritative Amazon S3 bucket.
Purpose:
    Centralize AWS access and remove duplicated notebook download logic while
    keeping offline analysis supported and maintaining fail-closed behavior.
Functionality:
    Resolve non-secret deployment settings, list Parquet part objects, read
    pandas frames, and retrieve matching experiment JSON metrics.

Credentials are obtained exclusively through boto3's usual provider chain.
This module never starts EMR, writes to S3, or silently falls back from S3.
"""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    import pandas as pd

Source = Literal["s3", "local"]
VALID_SPLITS = frozenset({"train", "test", "rul"})


def project_settings(root: Path) -> dict[str, str]:
    """Read settings from root .env first; fall back to shell environment."""
    allowed = ("AWS_REGION", "NASA_S3_BUCKET", "AWS_PROFILE")
    values: dict[str, str] = {}
    dotenv = root / ".env"
    if dotenv.is_file():
        for line in dotenv.read_text(encoding="utf-8").splitlines():
            raw = line.strip()
            if not raw or raw.startswith("#"):
                continue
            if raw.startswith("export "):
                raw = raw[7:].strip()
            if "=" not in raw:
                continue
            key, value = raw.split("=", 1)
            if key.strip() in allowed:
                values[key.strip()] = value.strip().strip("\"'")
    for key in allowed:
        if not values.get(key) and os.environ.get(key):
            values[key] = os.environ[key]
    values.setdefault("AWS_REGION", "us-east-1")
    return values


def _s3_client(settings: dict[str, str]):
    """Build an S3 client through the standard AWS credential provider chain."""
    import boto3

    options = {"region_name": settings.get("AWS_REGION", "us-east-1")}
    if settings.get("AWS_PROFILE"):
        options["profile_name"] = settings["AWS_PROFILE"]
    return boto3.Session(**options).client("s3")


def _read_parquet_local(folder: Path) -> pd.DataFrame:
    """Read all data part files from a local folder, never Spark marker files."""
    import pandas as pd

    paths = sorted(folder.rglob("*.parquet"))
    if not paths:
        raise FileNotFoundError(f"No Parquet parts under {folder}")
    return pd.concat((pd.read_parquet(p, engine="pyarrow") for p in paths), ignore_index=True)


def _read_parquet_s3(client, bucket: str, prefix: str) -> pd.DataFrame:
    """Page through S3 Parquet objects; read each directly into pandas memory."""
    import pandas as pd

    if not bucket:
        raise ValueError("NASA_S3_BUCKET is required for S3 access")
    keys = []
    pages = client.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix)
    for page in pages:
        keys.extend(
            item["Key"]
            for item in page.get("Contents", [])
            if item["Key"].endswith(".parquet") and item.get("Size", 1) > 0
        )
    if not keys:
        raise FileNotFoundError(f"No Parquet parts under s3://{bucket}/{prefix}")
    frames = []
    for key in sorted(keys):
        response = client.get_object(Bucket=bucket, Key=key)
        frames.append(pd.read_parquet(io.BytesIO(response["Body"].read()), engine="pyarrow"))
    return pd.concat(frames, ignore_index=True)


def load_bronze_dataset(
    *,
    root: Path,
    subset: str = "FD001",
    split: str = "train",
    source: Source = "s3",
    client=None,
) -> pd.DataFrame:
    """Load one validated Bronze split from S3 or its explicitly chosen local mirror."""
    if subset not in {f"FD{i:03d}" for i in range(1, 5)}:
        raise ValueError(f"Unsupported C-MAPSS subset: {subset}")
    if split not in VALID_SPLITS:
        raise ValueError(f"Unsupported split: {split}")
    if source == "local":
        return _read_parquet_local(root / "data" / "interim" / "bronze" / subset / split)
    if source != "s3":
        raise ValueError(f"Invalid source: {source}; choose 's3' or 'local'")
    config = project_settings(root)
    return _read_parquet_s3(
        client or _s3_client(config),
        config.get("NASA_S3_BUCKET", ""),
        f"bronze/nasa/cmapss/{subset}/{split}/",
    )


def _experiment_prefix(subset: str, run_id: str) -> str:
    """Validate bounded identifiers to prevent accidental cross-run access."""
    if subset not in {f"FD{i:03d}" for i in range(1, 5)}:
        raise ValueError(f"Unsupported subset: {subset}")
    if not run_id or not all(c.isalnum() or c == "-" for c in run_id):
        raise ValueError("run_id must contain only letters, digits, and hyphens")
    return f"artifacts/models/csc555/{subset}/{run_id}/"


def load_test_predictions(
    *,
    root: Path,
    run_id: str,
    subset: str = "FD001",
    source: Source = "s3",
    client=None,
) -> pd.DataFrame:
    """Read predictions from one explicitly selected completed experiment."""
    prefix = _experiment_prefix(subset, run_id)
    if source == "local":
        return _read_parquet_local(root / "reports" / "metrics" / "fd001_test_predictions")
    if source != "s3":
        raise ValueError(f"Invalid source: {source}")
    settings = project_settings(root)
    return _read_parquet_s3(
        client or _s3_client(settings),
        settings.get("NASA_S3_BUCKET", ""),
        prefix + "predictions/test/",
    )


def load_experiment_metrics(
    *,
    root: Path,
    run_id: str,
    subset: str = "FD001",
    source: Source = "s3",
    client=None,
) -> dict:
    """Load and verify the JSON metrics report for an explicitly selected run."""
    prefix = _experiment_prefix(subset, run_id)
    if source == "local":
        path = root / "reports" / "metrics" / "fd001_experiment_results.json"
        if not path.is_file():
            raise FileNotFoundError(f"Missing local experiment report: {path}")
        report = json.loads(path.read_text(encoding="utf-8"))
    elif source == "s3":
        settings = project_settings(root)
        bucket = settings.get("NASA_S3_BUCKET", "")
        if not bucket:
            raise ValueError("NASA_S3_BUCKET is required for S3 access")
        s3 = client or _s3_client(settings)
        keys = []
        for page in s3.get_paginator("list_objects_v2").paginate(
            Bucket=bucket, Prefix=prefix + "reports/metrics/"
        ):
            keys.extend(
                o["Key"]
                for o in page.get("Contents", [])
                if Path(o["Key"]).name.startswith("part-") and o.get("Size", 1) > 0
            )
        if len(keys) != 1:
            raise ValueError(f"Expected one metrics part file for {run_id}, found {len(keys)}")
        report = json.loads(s3.get_object(Bucket=bucket, Key=keys[0])["Body"].read())
    else:
        raise ValueError(f"Invalid source: {source}")
    if (
        report.get("status") != "completed"
        or report.get("subset") != subset
        or report.get("run_path", "").rstrip("/").split("/")[-1] != run_id
    ):
        raise ValueError("Metrics report does not match the completed experiment and subset")
    return report
