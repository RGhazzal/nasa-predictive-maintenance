#!/usr/bin/env bash

# Purpose: Execute NASA dataset ingestion into Amazon S3.
# Functionality: Ensures the bucket exists, downloads and validates
# NASA data, and uploads the dataset to S3.

set -Eeuo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

echo "[1/3] Verify or create S3 bucket"
python infrastructure/aws/s3/create_bucket.py

echo "[2/3] Download and extract NASA dataset"
python scripts/download_data.py

echo "[3/3] Upload NASA dataset to S3"
python scripts/upload_to_s3.py

echo "NASA ingestion pipeline completed successfully."
