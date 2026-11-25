# NASA Predictive Maintenance Platform — System Architecture

**Purpose:** Document the infrastructure, executed dataflow, component ownership, interfaces, and design constraints of the NASA C-MAPSS predictive maintenance project.

**Functionality:** Reference implementation of distributed ingestion, validation, Spark MLlib modeling, artifact storage, notebook analytics, and reproducible evaluation configuration.

**Last updated:** 2026-11-24  
**Source:** NASA PCoE C-MAPSS, FD001–FD004  
**Platform:** AWS `us-east-1`, Amazon EMR `emr-spark-8.1.0`, Apache Spark 4.1.1  
**Architecture status:** Raw/Bronze, quality gates, FD001 Spark MLlib training and official evaluation **executed**. Shared S3 loader **live verified**. Hydra evaluation configuration **locally verified**. Persisted Silver/Gold and deployed serving/monitoring **planned**.

---

## 1. Architecture Overview

The platform estimates remaining useful life (RUL) in simulated turbofan engines. It separates local development and analysis from distributed Spark processing, uses S3 for durable data and run artifacts, and keeps validation-based model selection distinct from final test evaluation.

### 1.1 System Architecture

**Implemented pipeline:**

```mermaid
flowchart TD
    A[NASA PCoE C-MAPSS<br/>original archives and 12 text files] --> B[Python download + ingestion<br/>manifest and conflict checks]
    B --> C[(Amazon S3<br/>Raw / Provenance)]
    C --> D[Amazon EMR + Apache Spark 4.1.1<br/>parse, cast, convert to Parquet]
    D --> E[(S3 Bronze Parquet<br/>FD001–FD004 train/test/RUL)]
    E --> F[Bronze quality validation<br/>12/12 datasets pass]
    F --> G[FD001 ML input validation<br/>9/9 gates pass]
    G --> H[Training-only RUL labels<br/>Engine-level train/validation split]
    H --> I[Spark MLlib pipelines<br/>Linear Regression + Random Forest]
    I --> J[Validation RMSE selection<br/>Linear Regression chosen]
    J --> K[Official FD001 held-out evaluation<br/>100 engine endpoints]
    K --> L[(S3 versioned experiment artifacts<br/>models / predictions / metrics)]
    E -. read-only .-> M[Shared Boto3/PyArrow loader]
    L -. read-only .-> M
    M --> N[Local Jupyter + pandas<br/>EDA / diagnostic plots / reports]
    P[.env / IAM credential chain] -. AWS settings/auth .-> M
    Q[Hydra evaluation.yaml<br/>explicit run selection] -. experiment config .-> N
```

**Editable architecture artifact:** `docs/project/architecture/nasa_pdm_architecture.drawio` (recommended location). Keep PNG/SVG exports in `reports/figures/`; these are separate supplied artifacts and are not assumed committed.

**Boundary:** MLlib is implemented; `Silver`, `Gold`, neural serving, MLflow, inference APIs and monitoring are not currently deployed within this pipeline.

## 2. Technology Stack

| Layer | Technology | Status / use |
|---|---|---|
| Development | macOS, Conda `data-science`, Python 3.13.13 | Implemented |
| Quality | pytest, Ruff | Verified; latest 99 passed / 4 skipped |
| Object storage | Amazon S3 | Raw, Bronze, quality reports, run artifacts |
| Distributed execution | Amazon EMR, Spark 4.1.1, PySpark | Executed |
| Columnar data | Snappy Parquet | Bronze; official predictions also stored as Parquet |
| Machine learning | Spark MLlib | Linear Regression and Random Forest fitted remotely |
| Local analytics | Jupyter, pandas, PyArrow, matplotlib | Notebooks 01/02 executed; Notebook 06 full rerun unconfirmed |
| S3 client | Boto3 and `src/nasa_pm/data/s3_artifacts.py` | Live read path verified twice |
| Configuration | `.env`, Hydra 1.3.8, OmegaConf 2.3.1 | AWS settings `.env`; pinned evaluation YAML Hydra |
| Security | AWS IAM/credential-provider chain | Actual integration authenticated; least privilege not audited |
| Versioning | Git | Used; latest push not confirmed |
| Future | MLflow, persisted Silver/Gold, TensorFlow/Keras model in this pipeline, serving, monitoring | Planned, not established |

## 3. Development and Execution Architecture

### 3.1 Local Development Environment

`data-science` runs tests, quality checks, S3 connection diagnostics and Jupyter analysis. Python 3.13.13, Hydra 1.3.8, OmegaConf 2.3.1, pandas 3.0.3 and PyArrow 23.0.1 were previously observed. Local PySpark is not required for the recorded EMR execution strategy; four PySpark-dependent tests are skipped locally.

### 3.2 Distributed Execution Environment

AWS region `us-east-1`, EMR `emr-spark-8.1.0`, Spark 4.1.1. Training cluster `j-0187056OP5X8OTX946F` used one `m4.xlarge` primary plus two `m4.large` core nodes. Spark applications are submitted using EMR Steps and S3-uploaded Python packages.

**Cost status:** At last recorded inspection the training cluster was `RUNNING` and auto-termination policy returned `null`. Verify termination independently; completed steps do not prove compute is stopped.

### 3.3 Execution Workflow

```text
Local package + explicit CLI job selection
  → upload application package to S3
  → submit EMR Spark step
  → read S3 Raw/Bronze
  → transform / validate / fit model
  → save quality reports or versioned model artifacts to S3
  → inspect EMR completion and S3 metrics
  → read analysis artifacts locally through shared storage module
```

This workflow does not require local Spark installation or SSH into EMR.

## 4. Repository Architecture

Representative **implemented or observed** files:

```text
nasa-predictive-maintenance/
├── .env                         # untracked AWS-specific settings
├── configs/
│   ├── data.yaml
│   ├── features.yaml
│   ├── model.yaml
│   ├── pipeline.yaml
│   └── evaluation.yaml          # Hydra explicit run selection
├── data/
│   ├── raw/nasa/cmapss/
│   └── interim/bronze/FD001/   # optional local mirror
├── docs/
│   ├── csc483/
│   ├── csc555/final_report.md
│   └── project/
│       ├── architecture.md
│       ├── data_dictionary.md
│       ├── nasa_pdm_work_log.md
│       └── architecture/       # editable diagrams: proposed repository location
├── infrastructure/aws/
│   ├── emr/submit_emr_job.sh
│   ├── emr/inspect_emr_training.sh
│   └── s3/
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_exploratory_analysis.ipynb
│   └── 06_model_evaluation.ipynb
├── scripts/
│   ├── download_data.py
│   ├── upload_to_s3.py
│   ├── test_s3_connection.py
│   ├── preprocess.py
│   ├── validate_bronze.py
│   ├── validate_ml_inputs.py
│   └── train.py
├── src/nasa_pm/
│   ├── ingestion/
│   ├── data/{preprocessing,validation,loader,s3_artifacts}.py
│   ├── features/engineering.py
│   ├── models/{baseline,train,evaluate}.py
│   └── pipelines/
├── reports/{figures,metrics,tables}/
├── tests/
└── pyproject.toml
```

Repository inventory is representative and not proof of a clean Git working tree, remote push, or every planned file's implementation.

## 5. Data Storage Architecture

### 5.1 S3 Organization

```text
s3://${NASA_S3_BUCKET}/
├── raw/nasa/cmapss/
│   ├── archive/
│   └── extracted/
├── bronze/nasa/cmapss/
│   ├── FD001/{train,test,rul}/
│   ├── FD002/{train,test,rul}/
│   ├── FD003/{train,test,rul}/
│   └── FD004/{train,test,rul}/
├── reports/quality/
│   ├── bronze/
│   └── ml-inputs/
└── artifacts/models/csc555/FD001/<run-id>/
    ├── models/linear_regression/
    ├── models/random_forest/
    ├── predictions/test/
    └── reports/metrics/part-*.txt
```

### 5.2 Storage Design Principles

Raw source is preserved; Bronze is typed and columnar; datasets remain segregated by subset/split; quality evidence and run outputs are durable; versioned run folders identify experimental artifacts. A successful read of predictions does not establish a successful model reload.

### 5.3 Immutability and Reprocessing

Raw upload skips unchanged objects and detects conflicts. Bronze writes use `errorifexists`, so reprocessing occupied prefixes requires a deliberate versioned plan. Experiment runs are stored under unique IDs; the evaluation config selects an *existing* pinned run rather than generating a new ID.

## 6. Data Ingestion Architecture

### 6.1 Components

| Component | Purpose |
|---|---|
| `scripts/download_data.py` | Acquire original NASA archives and source files |
| `src/nasa_pm/ingestion/s3.py` | S3 upload/skip/conflict behavior |
| `scripts/upload_to_s3.py` | Validate paths and YAML, read project `.env`, stage raw source |
| `scripts/ingest_data.sh` | Ingestion workflow entry point |

### 6.2 Ingestion Results

Initial: **15 uploaded, 0 skipped, 0 conflicts**. Rerun: **0 uploaded, 15 skipped, 0 conflicts**.

### 6.3 Source Provenance

Two original archives, 12 dataset text files, a provenance manifest and checksum metadata. Source authenticity does not imply satisfaction of the course's ≥1 GB size requirement; extracted data is only 44,913,306 bytes.

## 7. Bronze Processing Architecture

### 7.1 Responsibilities

Read whitespace-delimited S3 text, validate 26 telemetry fields or single-column RUL labels, parse numeric fields, write Snappy Parquet, and fail rather than silently overwrite occupied targets.

### 7.2 Implementation

`src/nasa_pm/data/preprocessing.py`, `scripts/preprocess.py`, `infrastructure/aws/emr/submit_emr_job.sh`.

### 7.3 Schema Contracts

Telemetry: `engine_id: int`, `cycle: int`, `setting_1`–`setting_3: double`, `sensor_1`–`sensor_21: double`. RUL: `rul: double`. Full dictionary in `docs/project/data_dictionary.md`.

### 7.4 Successful Execution

EMR step `s-03800773HSQNGX3PHGON` **COMPLETED** on 2026-11-24; 12 logical datasets, 19 part files, 12 `_SUCCESS` objects, 31 S3 objects, approximately 10,170,346 bytes.

## 8. Bronze Quality Architecture

### 8.1 Quality Gate Design

Contract checks: ordered schema/Spark data types, count reconciliation, finite measurements, nonempty datasets, positive IDs/cycles, nonnegative RUL, unique engine-cycle keys, test-label cardinality.

### 8.2 Components

`src/nasa_pm/data/validation.py`, `src/nasa_pm/pipelines/preprocessing_pipeline.py`, `scripts/validate_bronze.py`, `tests/test_validation.py`.

### 8.3 Failure Handling

Failed checks produce an S3 report and unsuccessful EMR step. A successful quality report is required for documented acceptance; no automated Silver promotion gate is deployed.

### 8.4 Validation Incident

Failed step `s-08882973R0D9UR9MIZ1C` resulted from expecting `integer` rather than Spark's `int`; the validator contract was corrected without modifying Bronze data.

### 8.5 Successful Validation

Step `s-06578511TPQM6UKGJ8OQ` **COMPLETED**; **12/12** logical split datasets passed; **265,963** combined telemetry and label records; no invalid, duplicate or count discrepancies reported. Report: `s3://nasa-pdm-107851813908-us-east-1/reports/quality/bronze/20261124T085110Z-ac92016c/part-00000`.

### 8.6 Acceptance Boundary

The checks do not establish full raw-vs-Bronze numerical equality, causal information, or production deployment.

## 9. EMR Job Orchestration

### 9.1 Submission Script

`infrastructure/aws/emr/submit_emr_job.sh` resolves resource configuration, packages code, uploads jobs to S3, submits selected EMR steps, and can wait for terminal completion.

### 9.2 Supported Jobs

```bash
./infrastructure/aws/emr/submit_emr_job.sh --job bronze
./infrastructure/aws/emr/submit_emr_job.sh --job validate-bronze --wait
./infrastructure/aws/emr/submit_emr_job.sh --job train-ml --wait
```

**Safety:** These are example entry points, not instructions to rerun completed jobs. Bronze target paths are already occupied and compute may incur charges.

### 9.3 Execution Status

Submitted, pending, running, completed, failed and interrupted are distinct; successful training is supported by three actual `COMPLETED` EMR step IDs, not merely successful submission.

### 9.4 Logging

Step status, timestamps, failure details, S3 locations and persisted machine-readable reports are used for incident reconstruction. Model monitoring and alerting remain future work.

## 10. Silver Architecture — Planned

**Status: Not implemented as persisted Silver datasets.** Intended purpose is validated, ordered engine trajectories with strict continuity, lineage, unique `(dataset, split, engine_id, cycle)` identifiers and explicit acceptance reports.

### 10.1 Purpose

Standardize engine histories and prepare controlled transformations beyond the Bronze source contract.

### 10.2 Planned Operations

Per-engine continuity validation, cycle ordering, provenance and consistent trajectory fields; do not replace original numeric measurements silently.

### 10.3 Acceptance Criteria

Persisted Silver Parquet, schema validation, count reconciliation, reproducible transforms and quality report.

## 11. Gold Feature Architecture — Planned Persistence

**Status:** Gold *storage* and promotion not implemented. **Important distinction:** Training RUL and 24-feature assembly were implemented **in-memory in the completed Spark MLlib job**.

### 11.1 Purpose

Persist reusable ML-ready tables/features for later experiments and CSC 483 sequences.

### 11.2 Training RUL Generation

Already implemented in-memory: for training engine `e`, `rul = max_training_cycle(e) - cycle`. Maximum/future cycle is used to construct labels, never passed into model predictors.

### 11.3 Test RUL Alignment

Official ordered RUL file labels apply at each test engine's last observed cycle; final evaluation uses one endpoint per engine. Do not use test labels in training or validation model selection.

### 11.4 Feature Representation

Initial model assembled three operating settings and 21 sensor readings. Proposed future: lagged measures, rolling statistics, historical trends and temporal windows.

### 11.5 Leakage Prevention

Separate entire engines for train/validation; preserve test-label holdout until final evaluation; do not include future cycles, failure times, or target labels as predictors.

## 12. Spark MLlib Architecture — Executed

**Status: Completed for FD001 baseline.** This section supersedes the earlier architecture draft that listed Spark MLlib as planned.

### 12.1 Objective

Estimate RUL in operating cycles from engine telemetry using distributed Spark MLlib regression.

### 12.2 Initial Experiment

Models: Linear Regression and Random Forest Regression; original 24 features; seed 42; 84 train / 16 validation engines; validation endpoints chosen at simulated 50–85% lifetime cutoffs.

### 12.3 Training Workflow

Training-only RUL → engine-disjoint partition → VectorAssembler → both model fits → validation MAE/RMSE/R² → select lowest RMSE → official test endpoint evaluation → run-versioned S3 artifacts.

### 12.4 Evaluation

| Model | Validation MAE | Validation RMSE | Validation R² |
|---|---:|---:|---:|
| Linear Regression | 27.7184 | **32.0496** | 0.1337 |
| Random Forest | **26.1670** | 35.4175 | -0.0579 |

**Selected Linear Regression official FD001 test:** 100 engines; MAE **25.3632**, RMSE **31.4475** cycles, R² **0.4273**. These results are EMR-reported and reproducible across three close runs. They do not establish deployment readiness. The fitted model was not retrained with all 100 original training engines.

### 12.5 Model Artifacts

Versioned `s3://${NASA_S3_BUCKET}/artifacts/models/csc555/FD001/<run-id>/` contains reported fitted-model paths, persisted prediction Parquet and metrics. Run `20261124T220133Z-fb18c358` predictions `(100, 6)` and completed metrics were directly read twice; fitted PipelineModel reload is unverified. `source_revision` is null for the historical runs.

## 13. Deep Learning Architecture — Planned in This Platform

**Status:** Sequence-model training, RNN/LSTM/GRU integration and deployment are not evidenced within this platform. Separate CSC 483 work may exist and should be linked only with verified artifacts.

### 13.1 Model Inputs

Proposed ordered `(samples, time steps, features)` windows from telemetry, grouped by engine.

### 13.2 Candidate Architecture

RNN, LSTM and GRU experiments with appropriate sequence-length and target contracts.

### 13.3 Training Constraints

No cross-engine windows, no future sensor leakage, engine-level validation separation, documented preprocessing and independently evaluated metrics.

## 14. Security and Configuration

### 14.1 Configuration Management

**`.env`:** Deployment-specific AWS settings (`AWS_REGION`, `NASA_S3_BUCKET`, optional `AWS_PROFILE`, `EMR_CLUSTER_ID`). The shared S3 loader gives the repository `.env` values precedence over existing shell environment values when provided. Never commit credential material.

**Hydra:** `configs/evaluation.yaml` is version-controlled and uses `experiment.selection: explicit`, `experiment.run_id: 20261124T220133Z-fb18c358`, FD001, expected model, 100 endpoints and metric tolerance. Hydra 1.3.8 / OmegaConf 2.3.1 configuration composition passed locally. Existing EMR training runs were **not launched via Hydra**. Hydra selects an existing run; it does not track or discover runs without additional code.

### 14.2 Access Control

Boto3 uses AWS credential-provider chain. Live read-only S3 integration authenticated successfully to AWS account `107851813908`. IAM least-privilege review and required instructor access (`pbondare`) are not confirmed.

### 14.3 Operational Safety

Use read-only connection diagnostics for routine verification. Validate targets before upload; protect source objects; do not put access keys in `.env` or Git. Recheck running EMR compute and termination state.

## 15. Testing and Quality Assurance

### 15.1 Local Testing

Latest recorded suite: **99 passed, 4 skipped**. Ruff lint/format passed for updated S3 scripts and Notebook 06. Four local tests skip PySpark-specific dependencies. This evidence is narrower than full production-system validation.

### 15.2 Remote Testing

Bronze processing, Bronze validation, FD001 input validation, and three model-training EMR steps all completed. Two live runs of `scripts/test_s3_connection.py --run-id 20261124T220133Z-fb18c358` loaded Bronze train `(20631,26)`, official predictions `(100,6)` and matching metrics status `completed`.

### 15.3 Verification Levels

| Level | Definition |
|---|---|
| Implemented | Source or artifact exists |
| Locally verified | Local checks/units passed |
| Remotely executed | AWS work observed as successful |
| Validated | Measured acceptance criteria passed |
| Production-ready | Deployed operational reliability and controls established; **not achieved** |

Notebook 01 and 02 executed; Notebook 02 verified 14 nonempty EDA outputs. Notebook 06's revised S3/Hydra loading and local quality gates passed, but a full executed diagnostic notebook and its 9 artifacts have **not** yet been provided as acceptance evidence.

## 16. Observability and Incident Management

### 16.1 Implemented Observability

EMR step states, Spark execution logs, persisted validation reports, terminal diagnostics, experiment JSON metrics and test predictions.

### 16.2 Recorded Incidents

Bronze Spark type string mismatch (`integer` versus `int`), fixed; earlier Notebook 06 local Parquet `FileNotFoundError`, addressed through S3 loader migration; source revision missing in historical experiment reports.

### 16.3 Future Improvements

Structured end-to-end alerts, automated drift checks, serving metrics, retries/recovery procedures, source-hash/run lineage, cost monitoring and MLflow.

## 17. Reproducibility and MLOps

### 17.1 Current Capabilities

Modular package, explicit quality gates, versioned S3 run artifacts, fixed train/validation seed, validation-only model selection, an S3-compatible local analytic interface, and Hydra-pinned evaluation configuration. Notebook 01/02 provide executed descriptive evidence; Notebook 06 still needs final run acceptance.

### 17.2 Planned Capabilities

Dynamic completed-run discovery, Git SHA in training reports, automatic experiment registries, MLflow, CI/CD, persisted Gold features, production model serving and ongoing monitoring. **Do not claim these are operational.**

## 18. Academic Alignment

### 18.1 CSC 555 — Data Mining

Recorded completed: Spark on EMR, S3 raw staging, distributed Bronze transformation, two quality gates, Spark MLlib model training, and official held-out evaluation. Required report diagram now generated as an artifact; actual report inclusion, instructor IAM access and submission remain unverified. **Dataset ≥1 GB criterion remains unmet** by the 44,913,306-byte authentic extracted source. Assignment deadline: 2026-11-24 11:59 PM Central.

### 18.2 CSC 483 — Applied Deep Learning

The same C-MAPSS family and engine boundaries can support temporal modeling. A deployed sequence-learning pipeline and its course-specific evaluations are not recorded in the AWS MLlib evidence above.

## 19. Implementation Roadmap

| Milestone | Status |
|---|---|
| Repository and development environment | Implemented |
| NASA acquisition and raw S3 ingestion | Completed |
| Bronze Spark processing and validation | Completed |
| FD001 ML input validation | Completed |
| FD001 Spark MLlib baseline and official evaluation | Completed |
| Notebook 01/02 EDA | Executed |
| Shared S3 access and live integration | Verified |
| Hydra configuration loading | Verified locally |
| Architecture drawing assets | Generated; commit/report embedding not verified |
| Notebook 06 end-to-end diagnostics | Pending execution evidence |
| CSC 555 final academic submission | Not confirmed |
| Persisted Silver/Gold, neural modeling in platform, MLflow and serving | Planned |

## 20. Engineering Decisions and Constraints

Preserve the authoritative NASA source; separate local code from cloud compute; use explicit data-quality contracts; keep model/validation/test partitions distinct; do not mistake correlational EDA for causal evidence; pin report-producing experiment IDs; keep AWS settings out of versioned experiment configuration; avoid uncontrolled S3 overwrites and EMR charges; store precise provenance as future work; distinguish planned architecture from deployed behavior.

## 21. Next Engineering Milestone

**Milestone: CSC 555 reproducible final-report acceptance.** Complete Notebook 06 using pinned Hydra run and direct S3 loader, reconcile the three official test metrics, verify nine diagnostic outputs, embed the draw.io architecture image in a report of no more than five pages, disclose the source data size limitation, confirm required AWS instructor access and submission, and inspect/terminate idle EMR if appropriate.

**Current engineering conclusion:** Distributed ingestion, data validation and FD001 Spark MLlib modeling are established. The platform is a reproducible academic ML systems prototype, not a production maintenance application.
