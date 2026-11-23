# NASA C-MAPSS ingestion

**Purpose:** Acquire NASA turbofan degradation data and stage validated source files in S3.

**Functionality:** Download and validate the NASA-published archive, extract the 12 FD001–FD004 train/test/RUL text files, generate a SHA-256 manifest, then upload and verify S3 objects. Repeated uploads skip unchanged objects.

## Existing project files

| File | Purpose and functionality |
| --- | --- |
| `src/nasa_pm/ingestion/download.py` | Download, validate, safely extract, and fingerprint archives |
| `src/nasa_pm/ingestion/s3.py` | Upload files, verify size/checksum metadata, and skip unchanged objects |
| `scripts/download_data.py` | Run acquisition using `configs/data.yaml` |
| `scripts/upload_to_s3.py` | Load `.env` and stage raw files in S3 |
| `scripts/ingest_data.sh` | Execute acquisition then S3 ingestion |
| `tests/test_ingestion.py` | Test ingestion behavior offline |

## Configuration

Keep `configs/data.yaml` in its existing location, with:

```yaml
dataset:
  name: nasa_cmapss
  version: "2008"
  repository_url: "https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/"
  source_url: "https://phm-datasets.s3.amazonaws.com/NASA/6.+Turbofan+Engine+Degradation+Simulation+Data+Set.zip"
  archive_name: "nasa_cmapss_original.zip"
  subsets: [FD001, FD002, FD003, FD004]
local:
  archive_dir: "data/raw/nasa/cmapss/archive"
  extracted_dir: "data/raw/nasa/cmapss/extracted"
aws:
  region: "us-east-1"
  prefix: "raw/nasa/cmapss"
```

Set `.env` from `.env.example` and keep `.env` out of Git. Use AWS CLI credentials or an AWS profile; do not store AWS secrets in `.env`.

Add `python-dotenv>=1.0,<2` to existing `[project].dependencies` in `pyproject.toml`; keep `requirements.txt` as `-e .`.

## Execute

```bash
python -m pip install -e ".[dev]"
python -m ruff check .
python -m pytest -q
chmod +x scripts/ingest_data.sh
./scripts/ingest_data.sh
```

Confirm uploads with `aws s3 ls s3://YOUR_BUCKET/raw/nasa/cmapss/ --recursive --summarize`.

The S3 metadata verification compares size and stored SHA-256 metadata; it is not an independent byte-for-byte verification. The NASA direct download and AWS upload require network access and appropriate permissions.
