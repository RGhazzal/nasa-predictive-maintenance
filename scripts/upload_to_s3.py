"""Stage NASA C-MAPSS raw data in S3 without overwriting existing objects.

Script Summary:
    Upload validated local NASA raw-data artifacts to a configured S3 prefix.
Purpose:
    Repeatable raw-data ingestion with explicit reporting of conflicts.
Functionality:
    Read project .env settings and dataset YAML; verify the input archive and
    manifest exist; invoke the established upload_directory implementation;
    report counts and fail when conflicts are detected.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from nasa_pm.data.s3_artifacts import project_settings
from nasa_pm.ingestion.s3 import upload_directory

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    """Validate configuration and stage existing raw artifacts into Amazon S3."""
    parser = argparse.ArgumentParser(description="Stage NASA C-MAPSS raw data in Amazon S3")
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs/data.yaml",
        help="Dataset YAML configuration (default: configs/data.yaml)",
    )
    args = parser.parse_args()

    config_path = args.config.resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"Dataset configuration missing: {config_path}")

    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise TypeError("Dataset configuration must be a YAML mapping")

    aws_config = config.get("aws", {})
    dataset_config = config.get("dataset", {})
    if not isinstance(aws_config, dict):
        raise TypeError("Configuration 'aws' must be a YAML mapping")
    if not isinstance(dataset_config, dict):
        raise TypeError("Configuration 'dataset' must be a YAML mapping")

    prefix = aws_config.get("prefix")
    archive_name = dataset_config.get("archive_name")
    if not isinstance(prefix, str) or not prefix.strip():
        raise ValueError("Configuration 'aws.prefix' must be a nonempty string")
    if not isinstance(archive_name, str) or not archive_name.strip():
        raise ValueError("Configuration 'dataset.archive_name' must be a nonempty string")

    settings = project_settings(ROOT)
    bucket = settings.get("NASA_S3_BUCKET")
    region = settings.get("AWS_REGION", "us-east-1")
    if not bucket:
        raise ValueError("NASA_S3_BUCKET is missing from the project .env or environment")

    data_root = ROOT / "data/raw/nasa/cmapss"
    archive = data_root / "archive" / archive_name
    manifest = data_root / "archive" / "manifest.json"
    for path in (archive, manifest):
        if not path.is_file():
            raise FileNotFoundError(f"Required ingestion artifact missing: {path}")

    print("NASA C-MAPSS raw-data ingestion")
    print(f"Bucket: {bucket}")
    print(f"Region: {region}")
    print(f"Prefix: {prefix}")

    # upload_directory owns the existing skip/conflict/no-overwrite behavior.
    # This wrapper does not modify its upload semantics.
    results = upload_directory(
        local_dir=data_root,
        bucket=bucket,
        prefix=prefix,
        region=region,
    )

    print("\nIngestion results")
    print(f"Uploaded: {results['uploaded']}")
    print(f"Skipped: {results['skipped']}")
    print(f"Conflicts: {results['conflicts']}")

    if results["conflicts"]:
        raise RuntimeError("S3 ingestion detected conflicts; review the existing objects")

    print("PASS: NASA raw-data ingestion completed")


if __name__ == "__main__":
    main()
