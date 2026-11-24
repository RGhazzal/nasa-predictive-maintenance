
# NASA Predictive Maintenance Platform — System Architecture

**Purpose:** Document the architecture, infrastructure, data flows, processing components, and engineering decisions supporting the NASA Predictive Maintenance Platform.

**Functionality:** Provide a technical reference for the distributed data engineering, machine learning, and MLOps workflows developed for CSC 555 and CSC 483.

**Last updated:** 2026-11-24

**Primary dataset:** NASA PCoE C-MAPSS Turbofan Engine Degradation Simulation

**Cloud platform:** Amazon Web Services (AWS)

**Distributed processing:** Amazon EMR, Apache Spark 4.1.1

**Architecture pattern:** Raw → Bronze → Silver → Gold → Machine Learning

**Current status:** Raw ingestion, Bronze transformation, and Bronze quality validation completed. Silver, Gold, and Spark MLlib modeling are planned.

---

## 1. Architecture Overview

The NASA Predictive Maintenance Platform is designed to process simulated turbofan engine telemetry and develop machine learning models for Remaining Useful Life (RUL) estimation.

The platform separates data ingestion, distributed processing, validation, feature engineering, modeling, and evaluation into independent components.

The architecture supports two academic objectives:

- **CSC 555 — Data Mining:** Distributed data processing and machine learning using Apache Spark and AWS EMR.
- **CSC 483 — Applied Deep Learning:** Temporal neural-network modeling using shared, validated engine telemetry.

The longer-term objective is to demonstrate production-oriented data engineering and machine learning systems development.

### 1.1 System Architecture

```text
                    NASA PCoE C-MAPSS
                    Official Source
                           |
                           v
                 DATA ACQUISITION
                 Python ingestion
                 Archive validation
                 Provenance manifest
                           |
                           v
                 AMAZON S3 — RAW
                 Original archives
                 Train/Test/RUL files
                 Source metadata
                           |
                           v
                  AWS EMR CLUSTER
                  Apache Spark 4.1.1
                           |
                           v
                 BRONZE PROCESSING
                 Raw text parsing
                 Schema enforcement
                 Parquet conversion
                           |
                           v
                 AMAZON S3 — BRONZE
                 FD001 through FD004
                 Train / Test / RUL
                           |
                           v
                 BRONZE QUALITY GATE
                 Schema validation
                 Row reconciliation
                 Numeric integrity
                 Duplicate detection
                 RUL cardinality
                           |
                           v
                 QUALITY REPORT — S3
                 PASS / FAIL
                 Dataset-level results
                           |
                     [VALIDATED]
                           |
                           v
                 SILVER PROCESSING
                     (PLANNED)
                 Engine trajectories
                 Cycle consistency
                 Dataset metadata
                           |
                           v
                 GOLD PROCESSING
                     (PLANNED)
                 RUL target generation
                 Feature engineering
                 ML-ready datasets
                           |
              +------------+------------+
              |                         |
              v                         v
       CSC 555 — SPARK MLLIB     CSC 483 — DEEP LEARNING
             (PLANNED)                (PLANNED)
              |                         |
              v                         v
       Regression models          Temporal models
       Model evaluation           Sequence modeling
              |                         |
              +------------+------------+
                           |
                           v
                    MLOPS LIFECYCLE
                       (PLANNED)
                    Experiment tracking
                    Artifact versioning
                    Model evaluation
                    Deployment
                    Monitoring
```

**Implementation boundary:** Raw acquisition, Bronze processing, Bronze storage, and Bronze quality validation have been executed. Downstream stages remain proposed until their implementations and verification evidence are recorded.

---

## 2. Technology Stack

| Component | Technology | Responsibility | Status |
|---|---|---|---|
| Development | Python 3.13, Conda | Local development and testing | Implemented |
| Source control | Git, GitHub | Version control | Implemented |
| Infrastructure interface | AWS CLI | AWS resource and job operations | Implemented |
| Object storage | Amazon S3 | Data and artifact storage | Implemented |
| Cluster computing | Amazon EMR | Distributed execution | Implemented |
| Processing engine | Apache Spark 4.1.1 | Distributed data transformations | Implemented |
| Processing API | PySpark | Python-based Spark applications | Implemented |
| Columnar storage | Apache Parquet | Bronze datasets | Implemented |
| Data quality | Custom PySpark validation | Dataset validation and reconciliation | Implemented |
| Testing | pytest | Automated local tests | Implemented |
| Static analysis | Ruff | Python linting | Implemented |
| ML training | Spark MLlib | Distributed regression modeling | Planned |
| Deep learning | TensorFlow/Keras | Neural-network experiments | Planned for this pipeline |
| Experiment tracking | MLflow | Run and model tracking | Planned |
| CI/CD | GitHub Actions | Automated development quality gates | Planned |
| Model serving | To be determined | Inference deployment | Planned |

---

## 3. Development and Execution Architecture

### 3.1 Local Development Environment

Development is performed on macOS in the Conda `data-science` environment.

The local environment supports:

- Python package development.
- Unit testing.
- Static code analysis.
- Git version control.
- AWS CLI operations.
- Application packaging.
- Remote EMR job submission.
- Retrieval and inspection of S3 artifacts.

Apache Spark and PySpark are not required in the local environment for the current execution strategy.

Pure Python tests execute locally.

Spark-dependent integration tests execute on AWS EMR.

### 3.2 Distributed Execution Environment

**AWS Region:** `us-east-1`

**Amazon EMR release:** `emr-spark-8.1.0`

**Apache Spark:** `4.1.1`

**Installed applications observed:**

- Apache Spark.
- Apache Livy.
- Jupyter Enterprise Gateway.

The cluster executes PySpark applications through the EMR Steps API.

### 3.3 Execution Workflow

```text
Local Python source
        |
        v
Package nasa_pm source
        |
        v
Upload application artifacts to S3
        |
        v
Submit AWS EMR Step
        |
        v
Execute spark-submit on EMR
        |
        v
Read source data from S3
        |
        v
Perform distributed processing
        |
        v
Write outputs and reports to S3
        |
        v
Retrieve execution status
```

The implementation does not require an interactive SSH session or local Spark installation.

---

## 4. Repository Architecture

The project follows a modular Cookiecutter-inspired Python package structure.

```text
nasa-predictive-maintenance/
|
|-- configs/
|   |-- data.yaml
|   |-- features.yaml
|   |-- model.yaml
|   `-- pipeline.yaml
|
|-- data/
|   |-- raw/
|   |-- interim/
|   |-- processed/
|   `-- external/
|
|-- docs/
|   |-- csc483/
|   |-- csc555/
|   `-- project/
|       |-- architecture.md
|       |-- data_dictionary.md
|       |-- nasa_pdm_work_log.md
|       `-- project_scope.md
|
|-- infrastructure/
|   `-- aws/
|       |-- README.md
|       |-- s3/
|       |   `-- create_bucket.py
|       `-- emr/
|           |-- list_emr_clusters.sh
|           `-- submit_emr_job.sh
|
|-- scripts/
|   |-- download_data.py
|   |-- upload_to_s3.py
|   |-- ingest_data.sh
|   |-- preprocess.py
|   |-- validate_bronze.py
|   |-- train.py
|   `-- evaluate.py
|
|-- src/
|   `-- nasa_pm/
|       |-- ingestion/
|       |   |-- download.py
|       |   `-- s3.py
|       |
|       |-- data/
|       |   |-- loader.py
|       |   |-- preprocessing.py
|       |   `-- validation.py
|       |
|       |-- features/
|       |   `-- engineering.py
|       |
|       |-- models/
|       |   |-- baseline.py
|       |   |-- train.py
|       |   |-- evaluate.py
|       |   `-- predict.py
|       |
|       |-- pipelines/
|       |   |-- preprocessing_pipeline.py
|       |   |-- training_pipeline.py
|       |   `-- inference_pipeline.py
|       |
|       `-- utils/
|           |-- logging.py
|           `-- paths.py
|
|-- tests/
|
|-- pyproject.toml
|-- requirements.txt
`-- .gitignore
```

**Note:** Repository paths represent the intended project structure. The presence of a file does not imply that its functionality has been implemented.

---

## 5. Data Storage Architecture

Amazon S3 serves as the durable storage layer for source data, transformed datasets, quality reports, and application artifacts.

### 5.1 S3 Organization

```text
s3://${NASA_S3_BUCKET}/
|
|-- raw/
|   `-- nasa/
|       `-- cmapss/
|           |-- archive/
|           `-- extracted/
|
|-- bronze/
|   `-- nasa/
|       `-- cmapss/
|           |-- FD001/
|           |   |-- train/
|           |   |-- test/
|           |   `-- rul/
|           |-- FD002/
|           |-- FD003/
|           `-- FD004/
|
|-- jobs/
|   |-- bronze/
|   `-- validate-bronze/
|
`-- reports/
    `-- quality/
        `-- bronze/
```

**Implemented prefixes:** Raw, Bronze, submitted job artifacts, and Bronze quality reports.

Future Silver, Gold, and model artifact prefixes must be defined before implementation.

### 5.2 Storage Design Principles

1. Preserve original source records.
2. Separate source data from transformed datasets.
3. Use Parquet for analytical processing.
4. Maintain distinct dataset and split identities.
5. Retain execution artifacts for traceability.
6. Prevent unintended Bronze overwrites.
7. Persist validation outcomes.
8. Maintain consistent naming conventions.

### 5.3 Immutability and Reprocessing

Raw data ingestion skips matching source objects and detects conflicting objects.

Bronze transformation uses Spark's `errorifexists` writer mode.

This prevents accidental replacement of previously generated Bronze outputs.

A future reprocessing strategy should use versioned dataset outputs or a controlled replacement process.

---

## 6. Data Ingestion Architecture

### 6.1 Components

| File | Responsibility |
|---|---|
| `src/nasa_pm/ingestion/download.py` | Official dataset acquisition and extraction |
| `src/nasa_pm/ingestion/s3.py` | S3 upload handling and object verification |
| `scripts/download_data.py` | Dataset acquisition entry point |
| `scripts/upload_to_s3.py` | S3 upload entry point |
| `scripts/ingest_data.sh` | Ingestion workflow orchestration |
| `infrastructure/aws/s3/create_bucket.py` | S3 bucket provisioning and reuse |

### 6.2 Ingestion Results

Initial execution:

- 15 objects uploaded.
- Zero conflicts.

Repeated execution:

- Zero new uploads.
- 15 objects skipped.
- Zero conflicts.

**Engineering outcome:** The ingestion process demonstrated idempotent behavior for unchanged input files.

### 6.3 Source Provenance

The project retains:

- Original NASA source archives.
- Extracted dataset files.
- Provenance metadata.
- File checksum information.

The provenance manifest supports reproducibility and future source-integrity auditing.

---

## 7. Bronze Processing Architecture

### 7.1 Responsibilities

The Bronze layer transforms original NASA text records into typed Apache Parquet datasets.

Processing includes:

- Reading source files from Amazon S3.
- Parsing whitespace-delimited records.
- Validating expected field counts.
- Converting numeric values.
- Enforcing the Bronze schema.
- Rejecting invalid records.
- Writing Parquet outputs.

### 7.2 Implementation

**Primary module:** `src/nasa_pm/data/preprocessing.py`

**Application entry point:** `scripts/preprocess.py`

**EMR submission script:** `infrastructure/aws/emr/submit_emr_job.sh`

### 7.3 Schema Contracts

Training and test telemetry datasets contain:

- Engine identifier.
- Operating cycle.
- Three operating settings.
- Twenty-one sensor measurements.

Total: 26 columns.

The RUL datasets contain one numeric column.

Refer to `docs/project/data_dictionary.md` for detailed definitions and types.

### 7.4 Successful Execution

**EMR step:** `s-03800773HSQNGX3PHGON`

**Status:** COMPLETED

**Execution date:** 2026-11-24.

**Observed output:**

- 12 logical datasets.
- 19 Parquet part files.
- 12 `_SUCCESS` markers.
- 31 S3 objects.
- 10,170,346 bytes.

---

## 8. Bronze Quality Architecture

### 8.1 Quality Gate Design

The Bronze quality gate independently reads the original source files and generated Parquet datasets.

It evaluates:

1. Column names and order.
2. Spark SQL data types.
3. Raw and Bronze record counts.
4. Empty datasets.
5. Null values.
6. NaN and infinite values.
7. Positive engine identifiers and cycles.
8. Nonnegative RUL labels.
9. Duplicate engine-cycle keys.
10. Test-engine and RUL-label cardinality.

### 8.2 Components

| File | Responsibility |
|---|---|
| `src/nasa_pm/data/validation.py` | Dataset-level quality contracts |
| `src/nasa_pm/pipelines/preprocessing_pipeline.py` | Validation orchestration and report persistence |
| `src/nasa_pm/utils/logging.py` | Status messages and execution progress |
| `scripts/validate_bronze.py` | Spark validation entry point |
| `tests/test_validation.py` | Validation contract tests |

### 8.3 Failure Handling

If any required quality check fails:

1. The validation result is recorded.
2. The quality report is written to S3.
3. The application raises an exception.
4. The EMR step reports failure.
5. The quality gate rejects acceptance for downstream processing.

**Current limitation:** Silver promotion is not yet implemented, so the quality gate's failure prevents successful validation but does not yet control a deployed Silver promotion job.

### 8.4 Validation Incident

The initial remote validation failed because the expected schema used `integer`, while Spark returned `int` for integer columns.

**Failed EMR step:** `s-08882973R0D9UR9MIZ1C`

The diagnostic report was successfully preserved.

The contract was corrected without modifying the underlying Bronze datasets.

### 8.5 Successful Validation

**EMR step:** `s-06578511TPQM6UKGJ8OQ`

**Status:** COMPLETED

**Execution duration:** 118 seconds.

**Validated datasets:** 12/12.

**Total reconciled records:** 265,963.

**Invalid records:** 0.

**Duplicate engine-cycle keys:** 0.

**Quality report:**

`s3://nasa-pdm-107851813908-us-east-1/reports/quality/bronze/20261124T085110Z-ac92016c/part-00000`

The report is stored as a JSON record inside a Spark text-output directory.

### 8.6 Acceptance Boundary

The implemented checks demonstrate dataset-level consistency.

They do not yet establish:

- Full source-to-Bronze record-value equality.
- Complete engine-cycle continuity.
- Statistical distribution stability.
- Model feature quality.
- Production deployment readiness.

These require separate validation stages.

---

## 9. EMR Job Orchestration

### 9.1 Submission Script

**File:** `infrastructure/aws/emr/submit_emr_job.sh`

The script:

- Loads configuration from `.env`.
- Validates the target EMR cluster.
- Confirms Apache Spark availability.
- Selects an application using `--job`.
- Packages reusable Python modules.
- Uploads timestamped artifacts to S3.
- Submits an EMR step.
- Optionally monitors the step using `--wait`.
- Displays execution status and elapsed time.

### 9.2 Supported Jobs

```bash id="gcwmp7"
# Bronze transformation
./infrastructure/aws/emr/submit_emr_job.sh --job bronze

# Bronze validation
./infrastructure/aws/emr/submit_emr_job.sh --job validate-bronze

# Bronze validation with monitoring
./infrastructure/aws/emr/submit_emr_job.sh \
    --job validate-bronze \
    --wait
```

**Important:** The Bronze transformation has already been completed. Do not rerun it against the same output prefix without a deliberate reprocessing policy.

### 9.3 Execution Status

The submission workflow distinguishes between:

- Step submission accepted.
- Step pending.
- Step running.
- Step completed.
- Step failed or interrupted.

When `--wait` is enabled, successful completion is reported only after EMR returns `COMPLETED`.

### 9.4 Logging

The orchestration scripts provide:

- Colored status messages.
- Progress stages.
- Error reporting.
- Elapsed-time information.
- Execution identifiers.
- S3 artifact locations.

Color output is disabled for noninteractive terminals and when `NO_COLOR` is configured.

---

## 10. Silver Architecture — Planned

**Status:** Not implemented.

### 10.1 Purpose

Transform validated Bronze telemetry into consistent engine trajectories.

### 10.2 Planned Operations

- Preserve dataset and split identifiers.
- Validate trajectory ordering.
- Verify engine-cycle continuity.
- Preserve original numeric measurements.
- Enforce unique engine-cycle keys.
- Maintain lineage to Bronze records.
- Produce validated Silver datasets.

### 10.3 Acceptance Criteria

- No missing required fields.
- No duplicate trajectory keys.
- Valid cycle ordering.
- Expected record counts.
- Reproducible output schema.
- Persisted validation evidence.

---

## 11. Gold Feature Architecture — Planned

**Status:** Not implemented.

### 11.1 Purpose

Prepare model-ready datasets for RUL regression and temporal neural-network modeling.

### 11.2 Training RUL Generation

For each training engine:

```text id="k9q62u"
RUL = maximum observed training cycle - current cycle
```

The failure endpoint is used to construct supervised labels but must not be exposed as a predictive feature.

### 11.3 Test RUL Alignment

Official test RUL labels correspond to the final observed cycle of each test engine.

For the initial baseline, one prediction per test engine will be evaluated against the official final-cycle label.

Label alignment must be deterministic and independently tested.

### 11.4 Proposed Features

- Operating settings.
- Sensor measurements.
- Optional cycle-based features.
- Lagged sensor values.
- Rolling statistics.
- Historical sensor trends.

Feature generation must not use observations from future cycles.

### 11.5 Leakage Prevention

- Split training and validation datasets by engine.
- Fit data transformations only on training partitions.
- Preserve official test datasets for final evaluation.
- Exclude training failure endpoints from model inputs.
- Prevent temporal windows from crossing engine boundaries.

---

## 12. Spark MLlib Architecture — Planned

**Status:** Not implemented.

### 12.1 Objective

Train supervised regression models that estimate Remaining Useful Life using NASA turbofan engine telemetry.

### 12.2 Initial Experiment

**Dataset:** FD001.

**Target:** RUL.

**Candidate models:**

- Linear Regression.
- Random Forest Regression.

### 12.3 Training Workflow

```text id="c6u29h"
Validated Bronze / Future Gold
              |
              v
       RUL Target Generation
              |
              v
     Engine-Level Data Split
              |
              v
       Feature Assembly
              |
              v
   Training-Only Preprocessing
              |
              v
       Spark MLlib Training
              |
              v
       Validation Metrics
              |
              v
     Model Selection / Freeze
              |
              v
     Official Held-Out Test
              |
              v
      Evaluation Artifacts
```

### 12.4 Evaluation

Primary metrics:

- Mean Absolute Error (MAE).
- Root Mean Squared Error (RMSE).
- Coefficient of Determination (R²).

Validation and test results must be distinguished.

### 12.5 Model Artifacts

Future experiments should preserve:

- Model configuration.
- Feature definitions.
- Random seeds.
- Dataset references.
- Validation split assignments.
- Fitted model artifacts.
- Predictions.
- Evaluation metrics.
- Execution metadata.

---

## 13. Deep Learning Architecture — Planned

**Status:** Not implemented in the shared pipeline.

CSC 483 will use the same NASA dataset and data contracts.

### 13.1 Model Inputs

Temporal sequences will be constructed from ordered engine telemetry.

### 13.2 Candidate Architecture

Recurrent neural-network approaches may include:

- Simple RNN.
- LSTM.
- GRU.

Final selection should be driven by course requirements and controlled experimental results.

### 13.3 Training Constraints

- Maintain engine boundaries.
- Preserve temporal order.
- Use past and current observations only.
- Prevent validation leakage.
- Track experimental parameters.
- Evaluate predictions using consistent metrics.

---

## 14. Security and Configuration

### 14.1 Configuration Management

The project uses environment variables for deployment-specific configuration.

Examples:

```text id="zqv4nk"
AWS_REGION
NASA_S3_BUCKET
EMR_CLUSTER_ID
```

The `.env` file is Git-ignored.

AWS credentials are provided through the configured AWS credential provider or CLI profile rather than stored in source code.

### 14.2 Access Control

AWS IAM governs permission to:

- Read source data.
- Write transformed datasets.
- Upload job artifacts.
- Submit EMR steps.
- Retrieve execution logs.
- Read quality reports.

The specific least-privilege IAM policies have not yet been independently audited as part of this project.

### 14.3 Operational Safety

- Avoid printing unnecessary resource identifiers.
- Do not commit secrets.
- Preserve existing Bronze outputs.
- Require explicit job selection.
- Inspect failures before retrying.
- Avoid unreviewed destructive operations.

---

## 15. Testing and Quality Assurance

### 15.1 Local Testing

Local development uses:

- pytest.
- Ruff.
- Shell syntax validation.
- Git whitespace checks.

Latest verified local results:

```text id="0z5kl9"
Ruff: All checks passed
pytest: 21 passed, 2 skipped
git diff --check: No errors
```

The two skipped tests require PySpark.

### 15.2 Remote Testing

AWS EMR executes:

- Spark transformations.
- Spark DataFrame validation.
- Dataset reconciliation.
- Distributed quality checks.

### 15.3 Verification Levels

| Level | Meaning |
|---|---|
| Implemented | Source code exists |
| Locally verified | Local tests or static checks passed |
| Remotely executed | Cloud job finished |
| Validated | Defined acceptance criteria passed |
| Production-ready | Operational requirements demonstrated |

The current Raw-to-Bronze workflow is implemented and validated for its defined acceptance criteria.

It has not yet demonstrated every requirement of a production deployment.

---

## 16. Observability and Incident Management

### 16.1 Implemented Observability

- Colored terminal status messages.
- Stage-by-stage progress output.
- EMR step monitoring.
- Execution timing.
- EMR failure details.
- Persisted quality reports.

### 16.2 Recorded Incident

**Incident:** Bronze schema validation false positives.

**Cause:** Spark integer type-name mismatch.

**Detection:** Failed remote EMR validation step.

**Evidence:** Persisted diagnostic quality report.

**Correction:** Updated schema contract.

**Recovery:** Successful validation rerun.

### 16.3 Future Improvements

- Structured application logs.
- Aggregated job metrics.
- Automated quality alerts.
- Retry policies.
- Resource and cost monitoring.
- Model performance monitoring.
- Data drift detection.

---

## 17. Reproducibility and MLOps

### 17.1 Current Capabilities

- Version-controlled source code.
- Modular Python package.
- Environment-based configuration.
- Timestamped application artifacts.
- Automated local tests.
- Distributed Spark processing.
- Dataset-level quality validation.
- Persisted quality reports.

### 17.2 Planned Capabilities

- Model experiment tracking.
- Feature and model versioning.
- MLflow integration.
- Reproducible training pipelines.
- Automated CI/CD.
- Model registry.
- Model deployment.
- Continuous monitoring.

These capabilities should be introduced incrementally and supported by executable tests and recorded evidence.

---

## 18. Academic Alignment

### 18.1 CSC 555 — Data Mining

The project uses AWS EMR and Apache Spark for distributed data processing.

Completed components include:

- Dataset acquisition.
- Cloud storage.
- Distributed transformations.
- Data validation.
- Execution orchestration.

Remaining components include:

- Spark MLlib model training.
- Distributed model evaluation.
- Experiment reporting.
- Final project deliverables.

**Outstanding requirement:** The authentic extracted C-MAPSS dataset is approximately 44.9 MB, below the documented minimum 1 GB source-data requirement.

Any alternative must satisfy the actual academic requirements or receive explicit approval.

### 18.2 CSC 483 — Applied Deep Learning

The shared dataset and processing architecture will support deep learning experiments using temporal turbofan sensor sequences.

Neural-network development and course-specific experiments remain separate deliverables.

---

## 19. Implementation Roadmap

| Milestone | Deliverable | Status |
|---|---|---|
| 1 | Repository and development environment | Complete |
| 2 | Official NASA ingestion and S3 storage | Complete |
| 3 | Bronze Spark processing | Complete |
| 4 | Bronze quality validation | Complete |
| 5 | Data dictionary and architecture documentation | Documentation prepared; Git checkpoint pending |
| 6 | Silver and Gold feature engineering | Planned |
| 7 | Spark MLlib baseline | Planned |
| 8 | CSC 555 evaluation and report | Pending |
| 9 | CSC 483 deep learning experiments | Pending |
| 10 | Extended MLOps lifecycle | Planned |

---

## 20. Engineering Decisions and Constraints

The following principles govern future development:

1. Preserve the authoritative source data.
2. Reuse the existing Cookiecutter project structure.
3. Avoid unnecessary duplicate modules.
4. Keep local development separate from distributed execution.
5. Require data-quality validation before downstream acceptance.
6. Preserve failed execution evidence.
7. Avoid label leakage and engine-level data contamination.
8. Record model configuration and evaluation metrics.
9. Prefer repeatable pipelines over manual notebook-only workflows.
10. Document completed work separately from planned functionality.
11. Preserve working code during iterative development.
12. Validate changes before committing and deploying them.

---

## 21. Next Engineering Milestone

**Milestone: Spark MLlib RUL Regression Baseline**

### Immediate Actions

1. Review existing feature-engineering and model modules.
2. Define the initial FD001 training and evaluation workflow.
3. Implement training RUL generation.
4. Establish engine-level train/validation separation.
5. Assemble Spark MLlib features.
6. Train a baseline regression model on AWS EMR.
7. Evaluate against the official test labels.
8. Persist model metrics and artifacts.
9. Update the engineering work log with verified results.

### Planned Files

```text id="gfa6j9"
src/nasa_pm/features/engineering.py
src/nasa_pm/models/baseline.py
src/nasa_pm/models/train.py
src/nasa_pm/models/evaluate.py
configs/features.yaml
configs/model.yaml
scripts/train.py
scripts/evaluate.py
tests/test_features.py
tests/test_models.py
```

**Current engineering conclusion:** The NASA Predictive Maintenance Platform has a validated Raw-to-Bronze processing foundation running on AWS EMR. Its next development stage is reproducible RUL feature engineering and distributed Spark MLlib regression modeling.
