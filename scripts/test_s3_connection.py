"""Test NASA Predictive Maintenance's read-only Amazon S3 integration.

Script Summary:
    Validate repository .env configuration, AWS identity, and S3 artifact access.
Purpose:
    Provide a repeatable, safe integration smoke test before running notebooks.
Functionality:
    Load project settings, confirm AWS identity, list the expected Bronze prefix,
    read the FD001 Parquet split via the shared data-access module, and optionally
    verify a versioned experiment's predictions and metrics.

No objects are created, modified, or deleted. No EMR cluster is started.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def project_root() -> Path:
    root = Path(__file__).resolve().parent.parent
    if not (root / "pyproject.toml").is_file():
        raise FileNotFoundError(f"Expected pyproject.toml at {root}")
    return root


def run() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subset", default="FD001", choices=[f"FD{i:03d}" for i in range(1, 5)])
    parser.add_argument("--split", default="train", choices=["train", "test", "rul"])
    parser.add_argument(
        "--run-id", help="Also verify saved MLlib test predictions and metrics for this run"
    )
    args = parser.parse_args()

    try:
        root = project_root()
        sys.path.insert(0, str(root / "src"))
        import boto3

        from nasa_pm.data.s3_artifacts import (
            load_bronze_dataset,
            load_experiment_metrics,
            load_test_predictions,
            project_settings,
        )

        config = project_settings(root)
        region = config["AWS_REGION"]
        bucket = config.get("NASA_S3_BUCKET")
        if not bucket:
            raise ValueError("NASA_S3_BUCKET is not configured in repository .env")

        print("[1/4] Configuration")
        print(f"  .env: {root / '.env'}")
        print(f"  AWS_REGION: {region}")
        print(f"  NASA_S3_BUCKET: {bucket}")
        print(f"  AWS_PROFILE: {config.get('AWS_PROFILE', '(default credential chain)')}")

        session_args = {"region_name": region}
        if config.get("AWS_PROFILE"):
            session_args["profile_name"] = config["AWS_PROFILE"]
        session = boto3.Session(**session_args)

        print("[2/4] AWS identity")
        identity = session.client("sts").get_caller_identity()
        print(f"  Account: {identity['Account']}")
        print(f"  Principal: {identity['Arn']}")

        print("[3/4] S3 listing")
        s3 = session.client("s3")
        prefix = f"bronze/nasa/cmapss/{args.subset}/{args.split}/"
        pages = s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix)
        parquet_count = sum(
            1
            for page in pages
            for item in page.get("Contents", [])
            if item["Key"].endswith(".parquet") and item.get("Size", 0) > 0
        )
        print(f"  Prefix: s3://{bucket}/{prefix}")
        print(f"  Nonempty Parquet objects: {parquet_count}")
        if parquet_count == 0:
            raise FileNotFoundError("No nonempty Parquet objects found at the requested prefix")

        print("[4/4] Shared-loader Parquet read")
        frame = load_bronze_dataset(
            root=root, subset=args.subset, split=args.split, source="s3", client=s3
        )
        print(f"  Shape: {frame.shape}")
        if args.subset == "FD001":
            expected = {"train": (20631, 26), "test": (13096, 26), "rul": (100, 1)}
            if frame.shape != expected[args.split]:
                raise AssertionError(
                    f"FD001 {args.split}: expected {expected[args.split]}, got {frame.shape}"
                )
        print("PASS: S3 connection and shared data loader verified")

        if args.run_id:
            print("[Optional] Saved MLlib experiment artifacts")
            predictions = load_test_predictions(
                root=root, subset=args.subset, run_id=args.run_id, source="s3", client=s3
            )
            metrics = load_experiment_metrics(
                root=root, subset=args.subset, run_id=args.run_id, source="s3", client=s3
            )
            print(f"  Prediction shape: {predictions.shape}")
            print(f"  Metrics status: {metrics.get('status')}")
            if args.subset == "FD001" and len(predictions) != 100:
                raise AssertionError(f"FD001 expected 100 test predictions, got {len(predictions)}")
            print("PASS: Versioned experiment predictions and metrics verified")
        return 0
    except Exception as exc:  # noqa: BLE001
        print(f"FAIL: {type(exc).__name__}: {exc}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(run())
