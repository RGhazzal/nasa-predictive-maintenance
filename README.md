
# NASA Predictive Maintenance Platform

**Distributed Data Engineering | Predictive Maintenance | Machine Learning | MLOps**

An end-to-end machine learning engineering project that develops a reproducible data processing and predictive maintenance platform using NASA's C-MAPSS turbofan engine degradation dataset.

The platform integrates Python, Amazon S3, AWS EMR, Apache Spark, and Spark MLlib to transform aircraft engine telemetry into validated, machine-learning-ready data for Remaining Useful Life (RUL) prediction.

The broader objective is to demonstrate the engineering practices required to build, evaluate, deploy, and maintain intelligent data systems.

## 1. Project Objectives

- Build reproducible data acquisition and ingestion pipelines.
- Preserve authoritative source data and dataset provenance.
- Process NASA engine telemetry using distributed computing.
- Implement data-quality validation and automated reporting.
- Develop leakage-resistant feature-engineering pipelines.
- Train and evaluate machine learning models for RUL prediction.
- Compare traditional machine learning and deep learning approaches.
- Implement experiment tracking and model versioning.
- Develop a predictive maintenance inference service.
- Apply software engineering, testing, and MLOps best practices.

## 2. Problem Statement

Predictive maintenance aims to estimate equipment degradation and remaining operational life before failure.

Aircraft engines generate multivariate sensor measurements over repeated operating cycles. These measurements may contain patterns associated with component deterioration.

The objective of this project is to estimate:

**Remaining Useful Life (RUL): The number of operating cycles remaining before an engine reaches its simulated failure endpoint.**

The project investigates how distributed data engineering and machine learning can support asset health analysis, maintenance planning, and equipment reliability.

## 3. Dataset

**Source:** NASA Prognostics Center of Excellence (PCoE)

**Dataset:** Commercial Modular Aero-Propulsion System Simulation (C-MAPSS)

**Subsets:** FD001, FD002, FD003, FD004

Each telemetry observation contains:

- Engine identifier.
- Operating cycle.
- Three operating settings.
- Twenty-one sensor measurements.

The dataset includes complete training trajectories, truncated test trajectories, and official test RUL labels.

### Dataset Inventory

| Subset | Training Records | Test Records | Test RUL Labels |
|---|---:|---:|---:|
| FD001 | 20,631 | 13,096 | 100 |
| FD002 | 53,759 | 33,991 | 259 |
| FD003 | 24,720 | 16,596 | 100 |
| FD004 | 61,249 | 41,214 | 248 |
| **Total** | **160,359** | **104,897** | **707** |

**Total source records:** 265,963.

**Extracted source size:** 44,913,306 bytes.

The initial machine learning baseline uses FD001.

**Academic constraint:** CSC 555 requires a dataset of at least 1 GB. The current authentic C-MAPSS source data is smaller than this requirement. This remains an open compliance issue requiring an eligible data source or an explicitly approved alternative.

## 4. System Architecture

The platform follows a layered data processing architecture.
<img width="1439" height="972" alt="Screenshot 2026-11-24 at 6 30 55 PM" src="https://github.com/user-attachments/assets/d258c91e-f359-4bfc-a0a4-237bbb595e14" />


```text
                    NASA C-MAPSS
                  Official Dataset
                         |
                         v
                 Data Acquisition
                   Python / CLI
                         |
                         v
                    Amazon S3
                     Raw Layer
                         |
                         v
                    AWS EMR
                 Apache Spark 4.1.1
                         |
                         v
                    Bronze Layer
                  Parquet / Snappy
                         |
                         v
                 Bronze Quality Gate
                         |
                         v
                   Quality Reports
                      Amazon S3
                         |
                         v
                  ML Input Validation
                    FD001 Verified
                         |
                         v
                  Feature Engineering
                   RUL / 24 Features
                         |
              +----------+----------+
              |                     |
              v                     v
         Spark MLlib          Deep Learning
       Linear Regression      Temporal Models
       Random Forest
              |                     |
              +----------+----------+
                         |
                         v
                  Model Evaluation
                   MAE / RMSE / R²
                         |
                         v
                 Experiment Tracking
                   Model Artifacts
                         |
                         v
                 Inference / Monitoring
```

**Implementation status:** Raw ingestion, Bronze processing, Bronze quality validation, and FD001 ML input validation have been executed and verified on AWS EMR.

Model configuration and evaluation utilities have passed local tests. Distributed model fitting, persistent Silver/Gold datasets, experiment tracking, and model serving remain to be implemented.

See [System Architecture](docs/project/architecture.md) for more details.

## 5. Technology Stack

| Category | Technology |
|---|---|
| Programming | Python |
| Data Engineering | PySpark, Apache Spark |
| Cloud Computing | AWS EMR |
| Object Storage | Amazon S3 |
| Data Format | Apache Parquet, Snappy |
| Machine Learning | Spark MLlib |
| Deep Learning | TensorFlow / Keras |
| Testing | pytest |
| Code Quality | Ruff |
| Version Control | Git / GitHub |
| Infrastructure Operations | AWS CLI, Bash |
| Configuration | Environment variables, YAML |
| Experiment Tracking | MLflow (planned) |
| Deployment | Inference service (planned) |

### Execution Environments

**Local development**

- macOS
- Conda `data-science`
- Python 3.13.13
- Git, pytest, Ruff, and AWS CLI

**Distributed execution**

- AWS Region: `us-east-1`
- Amazon EMR: `emr-spark-8.1.0`
- Apache Spark: `4.1.1`

PySpark is executed on AWS EMR rather than installed in the local development environment.

## 6. Implemented Data Engineering Pipeline

### 6.1 Data Acquisition and Ingestion

The ingestion pipeline:

1. Acquires the official NASA dataset.
2. Extracts the source archives.
3. Preserves source provenance and checksums.
4. Uploads source data to Amazon S3.
5. Detects matching objects to avoid unnecessary uploads.

Verified ingestion behavior:

| Execution | Uploaded | Skipped | Conflicts |
|---|---:|---:|---:|
| Initial ingestion | 15 | 0 | 0 |
| Repeated ingestion | 0 | 15 | 0 |

### 6.2 Bronze Transformation

The Bronze pipeline uses PySpark on AWS EMR to:

- Read original NASA text datasets.
- Parse whitespace-delimited telemetry records.
- Enforce numeric schemas.
- Convert records into Parquet.
- Preserve dataset subset and split identities.
- Reject unintended overwrites.

**Successful EMR step:** `s-03800773HSQNGX3PHGON`

**Output:**

- 12 logical Bronze datasets.
- 19 Snappy Parquet files.
- 12 Spark completion markers.

### 6.3 Bronze Data Quality

The data-quality framework validates:

- Expected schemas and data types.
- Raw-to-Bronze record counts.
- Null, NaN, and infinite values.
- Positive engine IDs and operating cycles.
- Nonnegative RUL labels.
- Duplicate engine-cycle keys.
- Test engine and RUL label cardinality.

**Verified result: 12/12 datasets passed.**

**Successful EMR step:** `s-06578511TPQM6UKGJ8OQ`

The quality report is persisted in Amazon S3.

### 6.4 FD001 Machine Learning Input Validation

A separate Spark validation application verifies that FD001 can be used for supervised RUL modeling.

**Verified results:**

| Validation | Result |
|---|---|
| Quality checks | 9/9 passed |
| Training observations | 20,631 |
| Test observations | 13,096 |
| Training engines | 100 |
| Test engines | 100 |
| Model features | 24 |
| Invalid feature rows | 0 |
| Invalid training RUL targets | 0 |
| Official test endpoints | 100 |
| Engine overlap | 0 |

The deterministic engine-level split assigned:

- 84 engines to training.
- 16 engines to validation.

**Successful EMR steps:**

- `s-0756119FWI25KVNFM8A`
- `s-0478637WYEPOXVJ4A09`

The reports confirm that all implemented ML input quality checks passed.

## 7. Machine Learning Methodology

### 7.1 Prediction Target

For training engines, Remaining Useful Life is calculated as:

```text
RUL = Maximum Engine Cycle - Current Cycle
```

The final failure cycle is used to derive supervised training labels but is excluded from the predictive features.

### 7.2 Candidate Features

The initial baseline uses 24 features:

- Three operating settings.
- Twenty-one sensor measurements.

Engine identifiers and RUL labels are excluded from the feature vector.

### 7.3 Baseline Models

Two Spark MLlib models are configured:

**Linear Regression**

Provides an interpretable reference model for RUL prediction.

**Random Forest Regression**

Models nonlinear relationships between operating conditions, sensor measurements, and remaining useful life.

Model configuration contracts have passed local unit tests. Distributed training and predictive results are not yet available.

### 7.4 Validation Strategy

The project uses engine-level separation rather than random row-level splitting.

This prevents observations from the same training engine from appearing in both training and validation partitions.

The training pipeline will use reproducible validation observation cutoffs and select models using validation metrics only.

The official NASA test RUL labels remain reserved for held-out evaluation.

### 7.5 Evaluation Metrics

The project uses:

- Mean Absolute Error (MAE).
- Root Mean Squared Error (RMSE).
- Coefficient of Determination (R²).

Evaluation functions and their metric validation contracts are implemented and locally tested.

No measured predictive performance is claimed until the models have been trained and evaluated on AWS EMR.

## 8. Repository Structure

```text
nasa-predictive-maintenance/
|
|-- configs/                 Pipeline and model configurations
|-- data/                    Local data directories
|-- docs/
|   |-- csc483/              Applied deep learning documentation
|   |-- csc555/              Big data mining documentation
|   `-- project/             Architecture, dictionary, work log
|
|-- infrastructure/
|   `-- aws/
|       |-- emr/             EMR job orchestration
|       `-- s3/              S3 infrastructure utilities
|
|-- notebooks/               EDA and experiments
|-- reports/                 Local reporting artifacts
|-- models/                  Local model artifact directory
|
|-- scripts/                 Executable pipeline entry points
|
|-- src/
|   `-- nasa_pm/
|       |-- ingestion/       Dataset acquisition and S3 ingestion
|       |-- data/            Loading, preprocessing, validation
|       |-- features/        Feature and RUL target engineering
|       |-- models/          Estimators, training, evaluation
|       |-- pipelines/       Processing and ML orchestration
|       `-- utils/           Shared utilities
|
|-- tests/                   Automated tests
|-- pyproject.toml
|-- requirements.txt
`-- README.md
```

## 9. Running the Project

### 9.1 Local Environment

Activate the project's Conda environment:

```bash
conda activate data-science
```

Run from the repository root.

### 9.2 Local Quality Checks

```bash
python -m ruff check .
python -m pytest -q
git diff --check
```

Latest verified results:

```text
All checks passed!
54 passed, 4 skipped
```

Spark-dependent tests are skipped locally because PySpark is not installed in the development environment.

### 9.3 AWS Configuration

AWS execution requires an existing configured AWS environment and an authorized EMR cluster.

Deployment-specific variables are loaded from a Git-ignored `.env` file:

```text
AWS_REGION
NASA_S3_BUCKET
EMR_CLUSTER_ID
```

Do not commit credentials or environment files containing sensitive configuration.

### 9.4 EMR Job Submission

View available jobs:

```bash
./infrastructure/aws/emr/submit_emr_job.sh --help
```

Supported jobs:

```text
bronze
validate-bronze
validate-ml-inputs
```

Validate existing Bronze datasets:

```bash
./infrastructure/aws/emr/submit_emr_job.sh \
    --job validate-bronze \
    --wait
```

Validate FD001 ML inputs:

```bash
./infrastructure/aws/emr/submit_emr_job.sh \
    --job validate-ml-inputs \
    --wait
```

These operations may incur AWS charges.

**Do not rerun the Bronze transformation against existing output locations without an explicit reprocessing strategy.**

## 10. Project Documentation

| Document | Description |
|---|---|
| [System Architecture](docs/project/architecture.md) | Components, AWS services, data flow, and execution architecture |
| [Data Dictionary](docs/project/data_dictionary.md) | Dataset schemas, RUL targets, features, and quality contracts |
| [Engineering Work Log](docs/project/nasa_pdm_work_log.md) | Verified milestones, incidents, execution history, and remaining work |

## 11. Development Roadmap

| Milestone | Status |
|---|---|
| Repository scaffolding and environment setup | Complete |
| Official NASA dataset acquisition | Complete |
| Amazon S3 Raw ingestion | Complete |
| AWS EMR Bronze transformation | Complete |
| Bronze quality validation | Passed |
| FD001 ML input validation | Passed |
| Spark MLlib baseline model configuration | Locally tested |
| Regression evaluation utilities | Locally tested |
| Distributed Spark MLlib model training | Next |
| Held-out model evaluation | Planned |
| Persistent Silver and Gold datasets | Planned |
| CSC 483 temporal deep learning | Planned |
| MLflow experiment tracking | Planned |
| Model deployment and inference API | Planned |
| Production-style monitoring | Planned |

## 12. Academic Alignment

This project integrates work from two DePaul University courses.

### CSC 555 — Data Mining

Focuses on:

- Distributed processing using Apache Spark.
- Cloud data storage using Amazon S3.
- AWS EMR execution.
- Spark MLlib modeling.
- Model evaluation.
- Architecture documentation.
- Data analysis, visualization, and reporting.

The final project additionally requires a dataset of at least 1 GB. This requirement has not yet been satisfied by the current source data.

### CSC 483 — Applied Deep Learning

Focuses on:

- Neural-network development.
- Temporal sequence modeling.
- Recurrent neural networks.
- Model experimentation.
- Evaluation of remaining-life predictions.

Both courses share the underlying NASA dataset and may reuse compatible data preparation and cloud infrastructure.

## 13. Current Engineering Status

The platform has demonstrated:

- Reproducible ingestion of authoritative NASA source data.
- Distributed Raw-to-Bronze transformation using AWS EMR.
- Parquet-based analytical storage.
- Automated data-quality validation.
- Machine-readable validation evidence.
- RUL target engineering.
- Engine-level data partitioning.
- Deterministic official test-label alignment.
- Locally tested MLlib estimator configurations.
- Locally tested regression evaluation contracts.

**Current priority:** Complete distributed model training, held-out evaluation, and reproducible model artifacts.

The long-term objective is to extend this foundation into a production-oriented predictive maintenance platform with versioned datasets, experiment tracking, automated model pipelines, inference services, and monitoring.

---

**Project status:** Active development

**Last updated:** November 24, 2026
