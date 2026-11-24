
# NASA Predictive Maintenance Platform — Data Dictionary

**Purpose:** Define the source datasets, schemas, data types, integrity constraints, target variables, and feature-engineering contracts for the NASA Predictive Maintenance Platform.

**Functionality:** Provide a consistent reference for Raw ingestion, Bronze validation, Silver transformations, Gold feature engineering, Spark MLlib training, and deep learning experiments.

**Last updated:** 2026-11-24

**Dataset:** NASA PCoE C-MAPSS Turbofan Engine Degradation Simulation

**Subsets:** FD001, FD002, FD003, FD004

**Execution environment:** AWS EMR, Apache Spark 4.1.1

**Status:** Raw and Bronze implemented and validated; Silver, Gold, and modeling contracts proposed.

---

## 1. Dataset Overview

NASA's Commercial Modular Aero-Propulsion System Simulation (C-MAPSS) dataset contains simulated aircraft turbofan engine degradation trajectories.

Each engine is represented by sequential observations across operating cycles.

The predictive maintenance objective is to estimate an engine's **Remaining Useful Life (RUL)** using its observed operating conditions and sensor measurements.

### 1.1 Dataset Organization

| Subset | Training records | Test records | Test RUL labels |
|---|---:|---:|---:|
| FD001 | 20,631 | 13,096 | 100 |
| FD002 | 53,759 | 33,991 | 259 |
| FD003 | 24,720 | 16,596 | 100 |
| FD004 | 61,249 | 41,214 | 248 |
| **Total** | **160,359** | **104,897** | **707** |

**Total records including test RUL labels:** 265,963.

These counts were independently verified through Raw-to-Bronze reconciliation on AWS EMR.

### 1.2 Dataset Splits

| Split | Source file | Description |
|---|---|---|
| Train | `train_FD00x.txt` | Complete simulated engine run-to-failure trajectories |
| Test | `test_FD00x.txt` | Engine trajectories truncated before failure |
| RUL | `RUL_FD00x.txt` | Remaining-life labels at the final observed test cycles |

Training and test engine identifiers are local to their respective files. An identical engine ID appearing in different subsets or splits does not establish that the records belong to the same simulated engine.

---

## 2. Raw Data Layer

**S3 prefix:** `s3://${NASA_S3_BUCKET}/raw/nasa/cmapss/`

**Extracted source prefix:** `raw/nasa/cmapss/extracted/`

**Format:** Original NASA whitespace-delimited text.

**Source files:** 12.

**Total extracted source size:** 44,913,306 bytes.

### 2.1 Raw Data Principles

- Preserve the original source records.
- Retain source archives and checksum metadata.
- Do not modify original training, test, or RUL files.
- Detect conflicting object uploads.
- Maintain consistent subset and split naming.
- Preserve original data for reproducibility and reconciliation.

**Status:** Implemented and verified for observed ingestion executions.

---

## 3. Bronze Data Layer

**S3 prefix:** `s3://${NASA_S3_BUCKET}/bronze/nasa/cmapss/`

**Storage format:** Apache Parquet with Snappy compression.

**Processing framework:** PySpark on AWS EMR.

**Schema:** 26 telemetry columns for train/test and one RUL column for label files.

### 3.1 Bronze Telemetry Schema

| Column | Spark type | Meaning |
|---|---|---|
| `engine_id` | `int` | Engine identifier within a dataset split |
| `cycle` | `int` | Sequential operating cycle |
| `setting_1` | `double` | Operating setting 1 |
| `setting_2` | `double` | Operating setting 2 |
| `setting_3` | `double` | Operating setting 3 |
| `sensor_1` | `double` | Sensor measurement 1 |
| `sensor_2` | `double` | Sensor measurement 2 |
| `sensor_3` | `double` | Sensor measurement 3 |
| `sensor_4` | `double` | Sensor measurement 4 |
| `sensor_5` | `double` | Sensor measurement 5 |
| `sensor_6` | `double` | Sensor measurement 6 |
| `sensor_7` | `double` | Sensor measurement 7 |
| `sensor_8` | `double` | Sensor measurement 8 |
| `sensor_9` | `double` | Sensor measurement 9 |
| `sensor_10` | `double` | Sensor measurement 10 |
| `sensor_11` | `double` | Sensor measurement 11 |
| `sensor_12` | `double` | Sensor measurement 12 |
| `sensor_13` | `double` | Sensor measurement 13 |
| `sensor_14` | `double` | Sensor measurement 14 |
| `sensor_15` | `double` | Sensor measurement 15 |
| `sensor_16` | `double` | Sensor measurement 16 |
| `sensor_17` | `double` | Sensor measurement 17 |
| `sensor_18` | `double` | Sensor measurement 18 |
| `sensor_19` | `double` | Sensor measurement 19 |
| `sensor_20` | `double` | Sensor measurement 20 |
| `sensor_21` | `double` | Sensor measurement 21 |

The dataset contains three operating settings and 21 sensor signals.

Sensor-specific physical descriptions and units must be confirmed against authoritative NASA documentation before they are assigned to individual columns.

No physical units are assumed by this dictionary.

### 3.2 RUL Label Schema

| Column | Spark type | Description |
|---|---|---|
| `rul` | `double` | Remaining useful life in operating cycles at the final observed test cycle |

The original RUL files do not provide explicit engine identifier columns.

Each label corresponds to a test engine according to the ordering established by the original dataset.

The alignment must be explicitly preserved when constructing machine learning targets.

### 3.3 Bronze Validation Constraints

| Validation | Contract |
|---|---|
| Schema | Exact ordered column names and Spark types |
| Engine identifier | Non-null integer greater than zero |
| Operating cycle | Non-null integer greater than zero |
| Operating settings | Non-null finite numeric values |
| Sensor measurements | Non-null finite numeric values |
| RUL labels | Non-null, finite, and nonnegative |
| Engine-cycle keys | No duplicate `(engine_id, cycle)` pairs |
| Dataset completeness | Raw and Bronze row counts must match |
| Empty datasets | Not permitted |
| Test label cardinality | RUL label count equals distinct test-engine count |

### 3.4 Validation Evidence

**Successful EMR step:** `s-06578511TPQM6UKGJ8OQ`

**Execution result:** COMPLETED

**Quality gate:** PASS

**Datasets validated:** 12/12

**Invalid records:** 0

**Duplicate engine-cycle keys:** 0

**Raw/Bronze row-count discrepancies:** 0

**Quality report:**

`s3://nasa-pdm-107851813908-us-east-1/reports/quality/bronze/20261124T085110Z-ac92016c/part-00000`

**Limitation:** These checks establish schema correctness, integrity constraints, and matching record counts, not full record-by-record source-to-Bronze value equality.

---

## 4. Silver Data Layer — Proposed Contract

**Status:** Not implemented.

**Purpose:** Prepare consistent engine trajectories for downstream feature engineering.

### 4.1 Proposed Silver Schema

| Column | Spark type | Description |
|---|---|---|
| `dataset_id` | `string` | FD001, FD002, FD003, or FD004 |
| `data_split` | `string` | Train or test |
| `engine_id` | `int` | Original engine identifier |
| `cycle` | `int` | Engine operating cycle |
| `setting_1`–`setting_3` | `double` | Original operating settings |
| `sensor_1`–`sensor_21` | `double` | Original sensor measurements |

### 4.2 Silver Processing Requirements

- Preserve dataset and split identity.
- Enforce uniqueness of `(dataset_id, data_split, engine_id, cycle)`.
- Order observations by cycle when performing temporal transformations.
- Verify engine trajectory continuity.
- Preserve numerical precision where practical.
- Distinguish original measurements from derived features.
- Reject datasets that fail required quality contracts.

**Important:** Engine-cycle continuity checks remain a future Silver acceptance requirement.

---

## 5. Remaining Useful Life Target Engineering

**Target variable:** `rul`

**Unit:** Remaining operating cycles.

**Task type:** Supervised regression.

### 5.1 Training RUL

Training engine trajectories progress to simulated failure.

For engine `e` at cycle `t`:

\[
RUL_{e,t} = T_e - t
\]

Where:

- `T_e` is the maximum observed cycle for training engine `e`.
- `t` is the current cycle.
- `RUL_e,t` is the remaining number of cycles before failure.

Example:

| Engine | Cycle | Maximum cycle | Derived RUL |
|---|---:|---:|---:|
| 1 | 1 | 192 | 191 |
| 1 | 100 | 192 | 92 |
| 1 | 191 | 192 | 1 |
| 1 | 192 | 192 | 0 |

**Critical restriction:** The failure endpoint can be used to construct supervised training labels, but must not be included as a model feature.

### 5.2 Test RUL

The official test RUL files supply each engine's remaining life at its last observed cycle.

Let:

- `T_obs` = final observed test cycle.
- `RUL_official` = official remaining-life label.

For earlier observed test cycles:

\[
RUL_{e,t} = RUL^{official}_e + (T^{obs}_e - t)
\]

**Initial baseline decision:** Predict RUL at the last observed cycle of each test engine.

This produces one prediction per held-out test engine, aligned directly with the official labels.

The official test RUL labels must not be used for training, feature transformation fitting, or hyperparameter selection.

### 5.3 Optional Capped RUL

A capped RUL target may be evaluated in a separate experiment:

\[
RUL_{capped} = \min(RUL, RUL_{max})
\]

The cap must be configurable and documented.

**Initial decision:** Use uncapped RUL for the first baseline.

---

## 6. Gold Data Layer — Proposed Feature Contract

**Status:** Not implemented.

**Purpose:** Create reproducible features and targets for Spark MLlib and deep learning.

### 6.1 Proposed Gold Fields

| Field | Type | Role |
|---|---|---|
| `dataset_id` | `string` | Dataset lineage |
| `data_split` | `string` | Partition metadata |
| `engine_id` | `int` | Grouping identifier |
| `cycle` | `int` | Temporal context |
| `setting_1`–`setting_3` | `double` | Candidate model inputs |
| `sensor_1`–`sensor_21` | `double` | Candidate model inputs |
| `rul` | `double` | Regression target |
| `features` | Spark ML vector | Assembled machine learning input |

For the initial baseline, use the original operating settings and sensor measurements.

### 6.2 Feature Categories

**Operating conditions**

- Operating setting 1
- Operating setting 2
- Operating setting 3

**Sensor observations**

- Sensor 1 through sensor 21

**Potential temporal features**

- Previous-cycle sensor measurements
- Rolling averages
- Rolling standard deviations
- Sensor differences
- Historical sensor trends

Temporal features must only use observations available at or before the prediction cycle.

### 6.3 Metadata Excluded from Model Inputs

By default, exclude:

- Dataset ID
- Data split
- Engine ID
- Official RUL labels
- Maximum future engine cycle

Cycle may be evaluated as a candidate feature if its inference-time availability and generalization behavior are documented.

---

## 7. Data Leakage Prevention

### 7.1 Engine-Level Separation

All observations from the same training engine must remain in the same training or validation partition.

Do not randomly split individual engine-cycle records when constructing validation datasets.

This avoids leakage caused by correlated observations from the same engine trajectory appearing in both partitions.

### 7.2 Feature Availability

Features must be available at inference time.

The following information must not be used as predictive features:

- Future sensor observations.
- Future operating settings.
- Maximum engine lifetime from complete training trajectories.
- Official test RUL labels.
- Information from later prediction cycles.

### 7.3 Preprocessing

Any fitted transformation must be trained using the training partition only.

Examples include:

- Standard scaling.
- Imputation.
- Feature selection.
- Learned dimensionality reduction.

Validation and test data must use the same fitted transformations.

### 7.4 Test Isolation

The official NASA test data and RUL labels must remain held out during model development.

Hyperparameter tuning should use engine-level validation partitions derived from the original training trajectories.

---

## 8. Spark MLlib Baseline — Proposed Contract

**Status:** Planned.

**Initial dataset:** FD001.

**Problem type:** Supervised regression.

**Prediction target:** Remaining Useful Life.

### 8.1 Candidate Models

| Model | Spark MLlib estimator | Purpose |
|---|---|---|
| Linear Regression | `LinearRegression` | Establish a linear benchmark |
| Random Forest Regression | `RandomForestRegressor` | Evaluate nonlinear sensor relationships |

### 8.2 Inputs and Outputs

**Inputs:** Operating settings and sensor measurements.

**Target:** Derived training RUL.

**Output:** Predicted RUL in operating cycles.

### 8.3 Evaluation Metrics

| Metric | Interpretation |
|---|---|
| MAE | Average absolute prediction error |
| RMSE | Root mean squared prediction error |
| R² | Regression goodness-of-fit relative to the mean-target benchmark |

Metrics must identify whether they were computed on training, validation, or held-out test engines.

### 8.4 Required Artifacts

- Feature configuration.
- Engine-level training/validation split policy.
- Model hyperparameters.
- Trained model artifacts.
- Evaluation metrics.
- Prediction outputs.
- Execution metadata.
- Dataset and configuration references.

---

## 9. Deep Learning Integration — CSC 483

**Status:** Planned.

The shared Gold data layer should support temporal neural-network training.

### 9.1 Temporal Input Shape

\[
X \in \mathbb{R}^{N \times L \times F}
\]

Where:

- `N` = number of sequence samples.
- `L` = sequence length in cycles.
- `F` = number of selected features.

### 9.2 Deep Learning Requirements

- Preserve engine trajectory order.
- Avoid sequences crossing engine boundaries.
- Prevent future observations from appearing in earlier prediction windows.
- Maintain engine-level validation separation.
- Document sequence length.
- Document target alignment.
- Evaluate on held-out engines.

Implementation details and experiments will be maintained in CSC 483 documentation.

---

## 10. Data Lineage and Reproducibility

Every derived dataset should be traceable to:

1. Authoritative NASA source data.
2. Dataset subset and split.
3. Input S3 location.
4. Transformation implementation.
5. Feature configuration.
6. Execution environment.
7. Output location.
8. Validation report.

Future Gold datasets should additionally record:

- RUL label-generation policy.
- Feature schema.
- Feature selection.
- Temporal window configuration.
- Data partition strategy.

---

## 11. Outstanding Engineering Work

| Priority | Task | Acceptance criteria |
|---|---|---|
| High | Implement Silver telemetry processing | Validated trajectories and cycle continuity |
| High | Implement Gold RUL targets | Correct training labels from `max_cycle - cycle` |
| High | Align official test labels | Exact correspondence with engine identifiers |
| High | Establish engine-level validation | No engine appears in multiple development partitions |
| High | Implement Spark MLlib baseline | Successful EMR model training |
| High | Persist model artifacts and metrics | Reproducible training outputs |
| Medium | Verify full Bronze source fidelity | Record-level value comparison |
| Medium | Add temporal feature engineering | Leakage-resistant transformations |
| Critical — CSC 555 | Resolve 1 GB source-data requirement | Authentic qualifying dataset or approved alternative |

---

## 12. Acceptance Status

| Layer or capability | Status |
|---|---|
| NASA source acquisition | Complete |
| Raw S3 ingestion | Complete |
| Bronze transformation | Complete |
| Bronze schema validation | Passed |
| Raw-to-Bronze row reconciliation | Passed |
| RUL/test-engine cardinality validation | Passed |
| Machine-readable quality reporting | Complete |
| Silver transformation | Not implemented |
| Gold feature engineering | Not implemented |
| Spark MLlib baseline | Not implemented |
| Deep learning integration | Not completed |

**Engineering conclusion:** NASA C-MAPSS data has been acquired, ingested into S3, transformed to Bronze Parquet, and validated using Apache Spark 4.1.1 on AWS EMR.

The next engineering stage is leakage-resistant feature preparation, RUL target construction, and distributed Spark MLlib modeling.

**Documentation principle:** Distinguish implemented and verified behavior from proposed designs. Do not treat future features or models as completed functionality.
