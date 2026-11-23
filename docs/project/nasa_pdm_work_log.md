# NASA Predictive Maintenance Platform — Work Log

**Purpose:** Track implemented engineering work, validation evidence, decisions, and remaining tasks.

**Functionality:** Maintain an auditable, chronological record of project progress without duplicating source code or replacing the project architecture documentation.

**Last updated:** 2026-11-23  
**Project phase:** Raw data acquisition and S3 staging completed; distributed processing pending.  
**Primary dataset:** NASA PCoE Turbofan Engine Degradation Simulation (C-MAPSS, FD001–FD004).  
**AWS Region:** `us-east-1`  
**S3 destination:** `s3://${NASA_S3_BUCKET}/raw/nasa/cmapss/` (bucket configured through `.env`).

## 1. Completed work

| Area | Work performed | Evidence / validation | Status |
|---|---|---|---|
| Repository | Established Cookiecutter project structure with `configs/`, `src/nasa_pm/`, `scripts/`, `tests/`, `docs/`, and `infrastructure/`; preserved existing tree during implementation | Repository `tree` output supplied | Complete |
| Dependency management | Centralized direct dependencies and optional groups in `pyproject.toml`; reduced `requirements.txt` to `-e .` | Editable package installation succeeded in `data-science` | Complete |
| Development environment | Used Conda `data-science` (Python 3.13.13); installed required AWS SDK authentication support | Successful Python imports, package installation and authenticated AWS operation | Complete for ingestion |
| Configuration | Configured NASA dataset metadata in `configs/data.yaml`; separated bucket/region settings into Git-ignored `.env` | YAML validation succeeded; S3 upload used configured bucket | Complete for ingestion |
| Dataset source | Selected NASA PCoE Dataset #6 and its NASA-linked archive | NASA catalog and configured official download URL; acquisition command succeeded | Complete |
| Acquisition | Implemented `src/nasa_pm/ingestion/download.py` and `scripts/download_data.py` to acquire and extract source archives | `Validated 12 NASA data files; manifest: .../archive/manifest.json` | Complete |
| Provenance | Preserved original and nested ZIP archives; generated manifest with file checksums | S3 inventory showed two ZIP objects plus `manifest.json` | Complete |
| Bucket provisioning | Implemented `infrastructure/aws/s3/create_bucket.py` to create a missing bucket and continue when it already exists | `Bucket already exists: ...` during pipeline run | Complete for observed existing-bucket case |
| S3 ingestion | Implemented `src/nasa_pm/ingestion/s3.py`, `scripts/upload_to_s3.py`, and `scripts/ingest_data.sh` | First run: `Uploaded: 15`, `Skipped: 0`, `Conflicts: 0` | Complete |
| Duplicate protection | Matched existing objects using size and stored SHA-256 metadata; skipped identical objects without overwriting them | Second run: `Uploaded: 0`, `Skipped: 15`, `Conflicts: 0` | Verified on rerun |
| Code quality | Cleaned duplicate imports/docstring in `s3.py` and followed Purpose / Functionality documentation convention | `python -m ruff check .`: all checks passed | Complete for current code |
| Tests | Executed offline unit tests for ingestion-related code | `python -m pytest -q`: 8 passed | Passed; expand coverage as pipeline grows |

## 2. Current raw data inventory

**Observed S3 upload:** 15 objects total.

| Category | Count | Object pattern |
|---|---:|---|
| NASA archives | 2 | `archive/*.zip` |
| Provenance manifest | 1 | `archive/manifest.json` |
| Training data | 4 | `extracted/train_FD00*.txt` |
| Test data | 4 | `extracted/test_FD00*.txt` |
| RUL labels | 4 | `extracted/RUL_FD00*.txt` |

The S3 uploader's verification compares object size and stored checksum metadata. It is **not** an independent full-content re-download verification. File-by-file cloud inventory and total bytes should also be captured with `aws s3 ls ... --recursive --human-readable --summarize`.

## 3. Engineering decisions

| Decision | Rationale |
|---|---|
| Use NASA PCoE as the authoritative dataset source | Preserve traceable provenance; avoid third-party mirrors |
| Preserve Cookiecutter repository tree | Maintain modularity and avoid disruption to existing work |
| Use Python for ingestion and a shell script for orchestration | Keep business logic reusable/testable and execution simple |
| Load AWS destination through `.env`, using AWS credential providers | Avoid hardcoding environment-specific settings or credentials |
| Treat S3 raw objects as immutable | Skip verified duplicates; stop on mismatch instead of silently overwriting |
| Document scripts/functions with Purpose and Functionality | Maintain concise, consistent engineering documentation |
| Keep data layers separate | Raw source preservation first; bronze/silver/gold processing later |

## 4. Outstanding work

| Priority | Task | Completion evidence |
|---|---|---|
| **Critical — CSC 555** | Resolve the course's **at least 1 GB source dataset** requirement; original C-MAPSS alone is below threshold | Selected authentic dataset and measured S3 source bytes; rationale documented |
| **Critical — CSC 555** | Run Apache Spark on AWS EMR and read NASA data from S3 | Successful EMR Spark job and reproducible run log |
| **Critical — CSC 555** | Implement Spark transformations and write typed Parquet data | Schema validation, counts and S3 output objects |
| **Critical — CSC 555** | Train/evaluate a Spark MLlib model | Metrics and held-out evaluation output |
| **Critical — CSC 555** | Produce architecture diagram, visualizations and ≤5-page report | Submitted report and code |
| Next | Add C-MAPSS schema, sensor data-quality checks, and data dictionary | Tests and documented schema |
| Next | Document archive nesting, source checksums and raw object sizes | Manifest review and S3 inventory |
| Next | Expand S3 tests for conflicts, missing metadata, permissions and bucket Region | Automated tests for failure modes |
| Later — CSC 483 | Temporal feature/sequence preparation, neural network training and evaluation | Reproducible experiments and metrics |
| Later | Model-serving, CI/CD, monitoring and deployment | Tested application and operations documentation |

**Academic deadline:** CSC 555 project due **2026-11-24, 11:59 PM Central Time**, per the supplied course requirements.

## 5. Execution and verification commands

Run from the existing repository root with the `data-science` environment activated.

```bash
# Quality gates
python -m ruff check .
python -m pytest -q

# Full acquisition and upload pipeline
./scripts/ingest_data.sh

# Independent upload verification (use a shell with the .env variables loaded)
set -a
source .env
set +a
aws s3 ls "s3://${NASA_S3_BUCKET}/raw/nasa/cmapss/" \
  --recursive --human-readable --summarize
```

Do not commit `.env`, credentials, local raw data, Conda exports, or temporary Office lock files.

## 6. Update convention

Add one entry after each meaningful development or validation milestone:

| Date | Component | Change / result | Validation | Next action |
|---|---|---|---|---|
| 2026-11-23 | Ingestion | Official NASA C-MAPSS archive extracted; 12 dataset files validated | Download script completed | Stage in S3 |
| 2026-11-23 | S3 | Initial upload of 15 objects completed | 15 uploaded; 0 conflicts | Verify rerun behavior |
| 2026-11-23 | S3 | Identical objects skipped on rerun | 0 uploaded; 15 skipped; 0 conflicts | Begin Spark processing |
| 2026-11-23 | Testing | Ruff clean; 8 tests passing | Terminal output | Add pipeline-level integration checks |

For each new entry, record **what changed**, **what proves it worked**, and **what follows**. Mark unexecuted tasks as planned, not complete.
