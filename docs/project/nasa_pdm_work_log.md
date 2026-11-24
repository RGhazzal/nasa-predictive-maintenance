
# NASA Predictive Maintenance Platform — Engineering Work Log

**Purpose:** Document project implementation, architectural decisions, technical milestones, validation evidence, and outstanding engineering work.

**Functionality:** Maintain an auditable record of the NASA Predictive Maintenance Platform as it progresses from raw data ingestion through distributed processing, feature engineering, machine learning, and MLOps.

**Last updated:** 2026-11-24

**Project phase:** Raw ingestion, AWS EMR Bronze transformation, and Bronze quality validation completed. ML-ready feature engineering, Spark MLlib modeling, and remaining CSC 555 deliverables are outstanding.

**Primary dataset:** NASA PCoE Turbofan Engine Degradation Simulation (C-MAPSS, FD001–FD004).

**Execution environment:** AWS EMR `emr-spark-8.1.0`, Apache Spark 4.1.1.

**AWS Region:** `us-east-1`

**Configuration:** `NASA_S3_BUCKET`, `AWS_REGION`, and `EMR_CLUSTER_ID` are loaded from a Git-ignored `.env` file. AWS authentication uses the configured AWS CLI credentials.

**Raw prefix:** `s3://${NASA_S3_BUCKET}/raw/nasa/cmapss/`

**Bronze prefix:** `s3://${NASA_S3_BUCKET}/bronze/nasa/cmapss/`

**Quality report prefix:** `s3://${NASA_S3_BUCKET}/reports/quality/bronze/`

---

## 1. Executive Engineering Status

| Component | Status | Evidence |
|---|---|---|
| Git repository and Cookiecutter structure | Complete | Established reusable source, configuration, infrastructure, documentation, and testing directories |
| NASA dataset acquisition | Complete | Official C-MAPSS source; 12 extracted dataset files |
| Dataset provenance | Implemented | Source archives, checksums, and manifest retained |
| S3 provisioning | Complete | Existing bucket successfully discovered and reused |
| Raw data ingestion | Complete | 15 objects uploaded; subsequent ingestion skipped all 15 unchanged objects |
| Bronze transformation | Complete | AWS EMR Spark step completed |
| Bronze Parquet storage | Complete | 12 logical datasets; 19 Parquet part files |
| Bronze schema validation | Passed | 12/12 datasets passed after schema contract correction |
| Raw-to-Bronze row reconciliation | Passed | 265,963 records reconciled |
| Numeric integrity checks | Passed | Zero invalid records reported |
| Duplicate engine-cycle detection | Passed | Zero duplicate keys reported |
| RUL/test-engine count validation | Passed | Four dataset subsets passed |
| Machine-readable quality reporting | Complete | Spark-generated JSON report persisted to S3 |
| Local code quality | Passed | Ruff clean; 21 tests passed, 2 Spark-dependent tests skipped |
| Silver transformations | Not started | Pending feature-engineering implementation |
| Spark MLlib baseline | Not started | Required CSC 555 deliverable |
| CSC 483 deep learning | Not completed | Shared dataset and infrastructure intended for temporal models |
| Full MLOps lifecycle | In progress | Testing and orchestration established; tracking, deployment, and monitoring remain |

**Current milestone:** The implemented Bronze quality gate passed on AWS EMR.

**Important limitation:** The completed checks establish schema correctness, record-count reconciliation, numeric integrity, key uniqueness, and RUL count consistency. They do not establish full record-by-record source-value equivalence.

---

## 2. Project Architecture

### 2.1 Engineering Layers

```text
NASA PCoE C-MAPSS
        |
        v
Official source acquisition
        |
        v
Raw Layer — Amazon S3
  - Source archives
  - Original text datasets
  - Provenance manifest
        |
        v
AWS EMR — Apache Spark 4.1.1
        |
        v
Bronze Layer — Parquet
  - FD001 / train, test, rul
  - FD002 / train, test, rul
  - FD003 / train, test, rul
  - FD004 / train, test, rul
        |
        v
Bronze Quality Gate
  - Schema validation
  - Row-count reconciliation
  - Numeric integrity
  - Duplicate key detection
  - RUL/test-engine consistency
        |
        v
Quality Report — Amazon S3
        |
        v
Silver Layer — Planned
  - Validated telemetry
  - Engine trajectories
  - Temporal ordering
        |
        v
Gold Layer — Planned
  - RUL targets
  - Engine-level features
  - Temporal model inputs
        |
        +----------------------+
        |                      |
        v                      v
CSC 555 — Spark MLlib    CSC 483 — Deep Learning
        |                      |
        +-----------+----------+
                    |
                    v
       Model Evaluation / MLOps
```

### 2.2 Local and Cloud Responsibilities

| Environment | Responsibility |
|---|---|
| Local Mac | Python development, unit testing, Ruff, Git, AWS CLI |
| Amazon S3 | Raw data, Bronze outputs, Spark application artifacts, quality reports |
| AWS EMR | Distributed Spark transformations, validation, and future MLlib processing |
| Git repository | Version-controlled source code, infrastructure scripts, tests, documentation |
| Future MLOps services | Experiment tracking, reproducible training, model registration, CI/CD, and monitoring |

Spark is not required in the local Conda environment. Spark-dependent integration tests are executed remotely on EMR.

---

## 3. Raw Data Ingestion

### 3.1 Official Dataset

**Dataset:** NASA C-MAPSS Turbofan Engine Degradation Simulation.

**Subsets:**
- FD001
- FD002
- FD003
- FD004

Each subset includes:
- Training trajectories
- Test trajectories
- Remaining Useful Life labels

### 3.2 Source Inventory

| Category | File count |
|---|---:|
| Source ZIP archives | 2 |
| Provenance manifest | 1 |
| Training datasets | 4 |
| Test datasets | 4 |
| RUL datasets | 4 |
| **Total S3 ingestion objects** | **15** |

**Extracted dataset size:** 44,913,306 bytes across 12 original data files.

### 3.3 Ingestion Idempotency

Initial execution:

```text
Uploaded: 15
Skipped: 0
Conflicts: 0
```

Second execution:

```text
Uploaded: 0
Skipped: 15
Conflicts: 0
```

**Engineering outcome:** Matching source objects are skipped rather than unnecessarily reuploaded.

**Remaining verification:** Independently audit downloaded source checksums against the retained provenance manifest.

---

## 4. AWS EMR Bronze Transformation

### 4.1 Cluster Environment

| Component | Version |
|---|---|
| Amazon EMR | emr-spark-8.1.0 |
| Apache Spark | 4.1.1 |
| Jupyter Enterprise Gateway | 2.6.0 |
| Apache Livy | 0.9.0 |
| Spark Connect | Disabled |

**Execution strategy:** Package local Python source, upload application artifacts to S3, and submit the Spark application using the EMR Steps API.

Spark Connect and local PySpark are not required for the current batch-processing workflow.

### 4.2 Bronze Processing Implementation

Primary files:

```text
src/nasa_pm/data/preprocessing.py
scripts/preprocess.py
infrastructure/aws/emr/submit_emr_job.sh
tests/test_preprocessing.py
```

Responsibilities:
- Parse whitespace-separated NASA telemetry records.
- Validate source field counts and numeric conversion.
- Apply the expected Bronze schema.
- Convert source records into Parquet.
- Preserve all four NASA subsets.
- Prevent accidental output replacement using `errorifexists`.

### 4.3 Successful Bronze Execution

**EMR step:** `s-03800773HSQNGX3PHGON`

**Status:** COMPLETED

**Execution date:** 2026-11-24

**Approximate execution duration:** 2 minutes 6 seconds.


### Milestone 4.4 — FD001 ML Input Validation

**Date:** 2026-11-24
**Status:** COMPLETE — REMOTE VALIDATION PASSED

**Environment:** AWS EMR / Apache Spark 4.1.1

**Successful EMR Steps:**
- `s-0756119FWI25KVNFM8A`
- `s-0478637WYEPOXVJ4A09`

**Validation Results:**
- Quality checks: 9/9 passed
- Failed checks: 0
- Training records: 20,631
- Test records: 13,096
- Training engines: 100
- Test engines: 100
- Candidate ML features: 24
- Invalid feature rows: 0
- Invalid training RUL rows: 0
- Zero-RUL training endpoints: 100
- Official labeled test endpoints: 100
- Engine partition overlap: 0

**Engine-Level Partition:**
- Training: 84 engines
- Validation: 16 engines
- Hash seed: 42
- Requested validation fraction: 0.20

**Quality Reports:**
- `reports/quality/ml-inputs/20261124T094123Z-1c350832/`
- `reports/quality/ml-inputs/20261124T094259Z-79222a1b/`

**Conclusion:**
FD001 passed all implemented ML input validation
contracts on AWS EMR. Training RUL generation,
feature integrity, engine-level partitioning, and
official test-label alignment checks completed
successfully.

The results establish readiness for baseline
model development under the implemented contracts.
They do not yet establish predictive model quality
or fully independent verification of label ordering.

**Next Milestone:**
Implement Spark MLlib Linear Regression and Random
Forest baselines, evaluate with MAE/RMSE/R²,
and persist reproducible modeling artifacts.


## 5. Bronze Data Quality Validation

### 5.1 Implemented Components

```text
src/nasa_pm/data/validation.py
src/nasa_pm/utils/logging.py
src/nasa_pm/pipelines/preprocessing_pipeline.py
scripts/validate_bronze.py
tests/test_validation.py
```

### 5.2 Validation Contracts

The validation layer checks:

1. Required column names and order.
2. Expected Spark SQL data types.
3. Raw-to-Bronze record counts.
4. Empty datasets.
5. Null numeric values.
6. NaN and infinite values.
7. Positive engine identifiers and cycle numbers.
8. Nonnegative RUL values.
9. Duplicate engine-cycle keys.
10. RUL label counts against distinct test engines.

**Telemetry schema:** 26 columns.

**RUL schema:** 1 column.

**Data-quality behavior:** Failed checks are recorded in a quality report; the orchestration pipeline raises an exception if the overall quality gate fails.

### 5.3 Initial Validation Incident

**Failed EMR step:** `s-08882973R0D9UR9MIZ1C`

**Status:** FAILED

**Root cause:** The schema validator expected `integer` for `engine_id` and `cycle`, while Spark's `IntegerType.simpleString()` returned `int`.

**Observed behavior:**
- Eight telemetry datasets failed the schema comparison.
- Four RUL datasets passed.
- Raw and Bronze record counts matched.
- No invalid records were reported.
- No duplicate engine-cycle keys were reported.
- The validation job persisted its diagnostic report before exiting with code 1.

**Root-cause classification:** Validation contract defect, not an observed Bronze data defect.

**Correction:** Updated `schema_issues()` to compare against Spark's canonical `int` representation.

**Engineering lesson:** Data-quality gates must distinguish data defects from errors in validation rules. Persisting failure evidence enables diagnosis without overwriting datasets.

### 5.4 Successful Validation Execution

**EMR step:** `s-06578511TPQM6UKGJ8OQ`

**Status:** COMPLETED

**Execution date:** 2026-11-24

**Execution duration:** 118 seconds.

**Platform:** AWS EMR, Apache Spark 4.1.1.

**Quality report:**

```text
s3://nasa-pdm-107851813908-us-east-1/reports/quality/bronze/20261124T085110Z-ac92016c/part-00000
```

### 5.5 Verified Dataset Results

| Dataset | Train rows | Test rows | RUL labels | Quality gate |
|---|---:|---:|---:|---|
| FD001 | 20,631 | 13,096 | 100 | PASS |
| FD002 | 53,759 | 33,991 | 259 | PASS |
| FD003 | 24,720 | 16,596 | 100 | PASS |
| FD004 | 61,249 | 41,214 | 248 | PASS |
| **Total** | **160,359** | **104,897** | **707** | **12/12 PASS** |

**Total reconciled records:** 265,963.

### 5.6 Validation Summary

| Quality metric | Result |
|---|---|
| Datasets evaluated | 12 |
| Datasets passed | 12 |
| Raw-to-Bronze row-count mismatches | 0 |
| Invalid records | 0 |
| Duplicate engine-cycle keys | 0 |
| RUL/test-engine count checks | Passed |
| Overall quality gate | PASS |

**Acceptance decision:** Bronze quality validation completed successfully for the implemented contracts.

### 5.7 Reporting Improvement

The successful report contained `passed: true` and a dataset-level result for each of the 12 datasets.

The original report did not include an explicit `datasets_passed` summary field, causing a local report-reading utility to display `None` for that optional field.

`validate_all()` was subsequently updated to return:

```python
{
    "passed": failed_count == 0,
    "datasets_checked": len(results),
    "datasets_passed": passed_count,
    "datasets_failed": failed_count,
    "datasets": results,
}
```

**Verification:** Local Ruff and pytest passed after the change.

**Note:** This reporting enhancement affects future generated reports; the existing successful S3 report remains unchanged.

---

## 6. Local Testing and Code Quality

### 6.1 Development Environment

**Conda environment:** `data-science`

**Python:** 3.13.13

**Primary tools:**
- Python
- pytest
- Ruff
- AWS CLI
- Git

### 6.2 Latest Verified Results

```text
python -m ruff check .
All checks passed!

python -m pytest -q
21 passed, 2 skipped

git diff --check
No reported whitespace errors.
```

The skipped tests depend on PySpark, which is intentionally not installed in the local development environment.

### 6.3 Testing Strategy

| Test type | Execution environment |
|---|---|
| Pure Python contracts | Local |
| Schema expectation tests | Local |
| Configuration validation | Local |
| Logging behavior | Local |
| Spark DataFrame integration | AWS EMR |
| Distributed row reconciliation | AWS EMR |
| Distributed quality validation | AWS EMR |

**Outstanding test improvement:** Ensure the corrected Spark schema contract has a regression test in `tests/test_validation.py`, then verify the expanded suite.

---

## 7. Engineering and MLOps Decisions

| Decision | Rationale |
|---|---|
| Use official NASA C-MAPSS data | Preserve source credibility and reproducibility |
| Share infrastructure between CSC 555 and CSC 483 | Minimize duplicated engineering work |
| Retain the Cookiecutter repository structure | Maintain modularity and clear separation of responsibilities |
| Preserve original source data | Keep ingestion reproducible and auditable |
| Separate Raw, Bronze, Silver, and Gold | Isolate responsibilities and establish promotion boundaries |
| Develop locally and execute Spark remotely | Avoid unnecessary local Spark dependencies |
| Package `nasa_pm` with `--py-files` | Support remote imports during `spark-submit` |
| Use timestamped job artifacts | Preserve evidence of distinct executions |
| Require explicit `--job` selection | Reduce accidental Bronze reprocessing |
| Support `--wait` monitoring | Make remote execution state visible from the local terminal |
| Implement fail-closed quality gates | Prevent unvalidated Bronze data from being accepted for Silver |
| Persist validation reports | Support debugging, incident analysis, and reproducibility |
| Use colored terminal progress | Make execution stages, failures, and outcomes easy to identify |
| Preserve historical failures | Maintain a truthful engineering incident record |
| Document Purpose and Functionality | Improve code readability and maintainability |

---

## 8. Outstanding Work and Acceptance Criteria

### 8.1 Critical — CSC 555

| Priority | Task | Acceptance criteria |
|---|---|---|
| Critical | Resolve the minimum 1 GB authentic source-data requirement | Verified eligible source data or explicitly approved alternative |
| Critical | Implement Spark MLlib baseline | Successful distributed training and reproducible metrics |
| Critical | Complete final project report | Architecture, methodology, implementation, experimental results, and conclusions |
| High | Implement ML-ready features | Reproducible feature transformations without engine-level leakage |
| High | Evaluate held-out data | MAE, RMSE, and documented generalization performance |

**Dataset-size limitation:** The 44,913,306-byte extracted C-MAPSS source does not satisfy a minimum 1 GB authentic source-data requirement. Repartitioning, format expansion, and synthetic duplication do not establish compliance.

**Recorded CSC 555 deadline:** 2026-11-24 at 11:59 PM Central Time.

### 8.2 CSC 483 — Applied Deep Learning

- Develop temporal input sequences from NASA telemetry.
- Establish train/validation separation at the engine level.
- Implement an appropriate neural-network baseline.
- Evaluate RUL prediction performance.
- Document training configuration, results, and limitations.
- Reuse shared data and infrastructure where practical.

### 8.3 Subsequent MLOps Engineering

- Independent record-level source-to-Bronze fidelity verification.
- Silver telemetry transformations and data contracts.
- Gold features and RUL target generation.
- Config-driven experiments.
- MLflow tracking and model artifacts.
- Automated pipeline tests.
- CI/CD.
- Deployment and inference workflows.
- Monitoring and model performance reporting.

---

## 9. Execution and Verification Commands

Run from the repository root.

### Local verification

```bash
python -m ruff check .
python -m pytest -q

bash -n infrastructure/aws/emr/list_emr_clusters.sh
bash -n infrastructure/aws/emr/submit_emr_job.sh

git diff --check
git status --short
```

### Load AWS environment configuration

```bash
set -a
source .env
set +a
```

### Inspect the successful Bronze transformation

```bash
aws emr describe-step \
  --region "$AWS_REGION" \
  --cluster-id "$EMR_CLUSTER_ID" \
  --step-id s-03800773HSQNGX3PHGON \
  --query 'Step.Status' \
  --output json
```

### Inspect the successful Bronze validation

```bash
aws emr describe-step \
  --region "$AWS_REGION" \
  --cluster-id "$EMR_CLUSTER_ID" \
  --step-id s-06578511TPQM6UKGJ8OQ \
  --query 'Step.Status' \
  --output json
```

### Inspect existing Bronze output

```bash
aws s3 ls \
  "s3://${NASA_S3_BUCKET}/bronze/nasa/cmapss/" \
  --recursive \
  --summarize
```

### Inspect the successful quality report

```bash
aws s3 cp \
  "s3://${NASA_S3_BUCKET}/reports/quality/bronze/20261124T085110Z-ac92016c/part-00000" \
  - --only-show-errors | python -m json.tool
```

### Submit Bronze validation when a new run is intentionally needed

```bash
./infrastructure/aws/emr/submit_emr_job.sh \
  --job validate-bronze \
  --wait
```

**Safety:** Do not rerun `--job bronze` against the existing output prefix without an approved reprocessing strategy. Do not commit `.env`, AWS credentials, source archives, local datasets, or other sensitive files.

---

## 10. Chronological Engineering Milestones

| Date | Component | Implementation / event | Evidence | Outcome |
|---|---|---|---|---|
| 2026-11-23 | NASA ingestion | Downloaded and validated the official C-MAPSS dataset | 12 validated source files and manifest | Complete |
| 2026-11-23 | Amazon S3 | Uploaded source files and provenance artifacts | 15 objects uploaded | Complete |
| 2026-11-23 | Ingestion idempotency | Repeated ingestion against existing objects | 15 skipped, 0 conflicts | Passed |
| 2026-11-24 | Bronze processing | Implemented PySpark parsing and Parquet transformation | Local processing tests and Ruff | Complete |
| 2026-11-24 | AWS EMR | Verified Spark-enabled existing cluster | EMR cluster discovery and application inspection | Complete |
| 2026-11-24 | EMR orchestration | Implemented versioned packaging and step submission | AWS EMR Steps API | Complete |
| 2026-11-24 | Bronze execution | Executed Raw-to-Bronze processing | Step `s-03800773HSQNGX3PHGON` COMPLETED | Passed |
| 2026-11-24 | Bronze storage | Produced 12 Parquet datasets | 19 Parquet files and 12 completion markers | Passed |
| 2026-11-24 | Validation implementation | Added schema, numeric integrity, reconciliation, and duplicate-key checks | Local tests and lint | Complete |
| 2026-11-24 | Validation incident | Initial quality gate rejected Spark `int` schemas because `integer` was expected | Step `s-08882973R0D9UR9MIZ1C` FAILED; diagnostic JSON retained | Root cause identified |
| 2026-11-24 | Incident remediation | Corrected Spark SQL schema contract | Validator updated to expect `int` | Resolved |
| 2026-11-24 | Bronze quality gate | Reexecuted distributed validation | Step `s-06578511TPQM6UKGJ8OQ` COMPLETED | Passed |
| 2026-11-24 | Data reconciliation | Validated all NASA C-MAPSS subsets | 265,963 records reconciled; 12/12 datasets passed | Passed |
| 2026-11-24 | Validation reporting | Extended summary with explicit passed/failed dataset counts | Local tests passed; future remote output not yet verified | Implemented |
| 2026-11-24 | Local code quality | Verified current codebase | Ruff passed; 21 tests passed, 2 skipped | Passed |
| 2026-11-24 | Project documentation | Updated engineering work log with execution and validation evidence | This document | Updated |

---

## 11. Next Engineering Milestone

**Milestone 4 — ML-Ready Feature Engineering and Spark MLlib Baseline**

### Objectives

1. Preserve the completed Bronze implementation through Git version control.
2. Inspect existing feature-engineering and baseline-model modules before modifying them.
3. Define leakage-resistant RUL prediction targets.
4. Implement a controlled baseline using FD001.
5. Train and evaluate a Spark MLlib regression model on AWS EMR.
6. Record actual model metrics, configuration, and artifacts.
7. Address the outstanding CSC 555 source-data size requirement.
8. Complete the CSC 555 final report using verified implementation evidence.

### Planned files to inspect

```text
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

**Implementation principle:** Inspect existing code, retain working functionality, implement missing components in their intended modules, and verify each stage before promoting it to the next architectural layer.

---

## 12. Engineering Work-Log Conventions

For each future milestone, record:

- Date and engineering component.
- Purpose and implementation details.
- Files created or modified.
- Execution environment.
- Tests performed.
- Actual results and artifacts.
- Failures or incidents encountered.
- Root-cause findings and corrections.
- Remaining limitations.
- Next required action.

Do not mark a feature complete solely because code has been written.

Distinguish among:

- **Implemented:** Code exists.
- **Locally verified:** Unit tests or static checks passed.
- **Remotely executed:** Cloud job completed.
- **Validated:** Acceptance criteria passed using recorded evidence.
- **Production-ready:** Reliability, observability, security, recovery, and operational requirements have been demonstrated.

**Current engineering conclusion:** The NASA C-MAPSS Raw-to-Bronze data pipeline and its implemented quality gate have been successfully executed and validated on AWS EMR. The project is ready to proceed with downstream feature engineering, subject to completing the outstanding academic requirements and further data-fidelity checks.
