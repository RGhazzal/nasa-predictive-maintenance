
"""
Purpose: Run NASA raw-data ingestion into S3.
Functionality: Load environment settings, validate source files,
               and upload only missing objects without overwriting existing data.
"""

import argparse
import os
from pathlib import Path

import yaml
from dotenv import load_dotenv

from nasa_pm.ingestion.s3 import upload_directory

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    """
    Purpose: Execute NASA S3 ingestion.
    Functionality: Resolve configuration, validate local files,
                   and upload or skip S3 objects.
    """
    parser = argparse.ArgumentParser(
        description="Stage NASA C-MAPSS data in S3"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs/data.yaml",
    )
    args = parser.parse_args()

    load_dotenv(ROOT / ".env", override=False)

    config = yaml.safe_load(
        args.config.read_text(encoding="utf-8")
    )

    bucket = os.getenv("NASA_S3_BUCKET")
    region = os.getenv("AWS_REGION") or config["aws"].get(
        "region", "us-east-1"
    )
    prefix = config["aws"]["prefix"]

    if not bucket:
        raise ValueError(
            "NASA_S3_BUCKET must be set in .env or the environment"
        )

    root = ROOT / "data/raw/nasa/cmapss"
    archive = root / "archive" / config["dataset"]["archive_name"]
    manifest = root / "archive/manifest.json"

    if not archive.is_file() or not manifest.is_file():
        raise FileNotFoundError(
            "NASA archive/manifest missing; run download_data.py first"
        )

    results = upload_directory(
        local_dir=root,
        bucket=bucket,
        prefix=prefix,
        region=region,
    )

    print("NASA S3 ingestion completed")
    print(f"Uploaded: {results['uploaded']}")
    print(f"Skipped: {results['skipped']}")
    print(f"Conflicts: {results['conflicts']}")


if __name__ == "__main__":
    main()
