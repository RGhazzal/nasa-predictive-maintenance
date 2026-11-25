# NASA Predictive Maintenance Platform — Data Dictionary

**Purpose:** Define authoritative source data, Raw/Bronze schemas, quality contracts, derived RUL target, baseline feature set, prediction artifacts, and proposed Silver/Gold/sequence representations.

**Functionality:** Provide a single schema and data-lineage reference across ingestion, AWS EMR processing, Spark MLlib training, S3 analytics, and CSC 483 follow-on work.

**Last updated:** 2026-11-24  
**Source:** NASA PCoE C-MAPSS Turbofan Engine Degradation Simulation  
**Subsets:** FD001, FD002, FD003, FD004  
**Distributed environment:** AWS EMR `emr-spark-8.1.0`, Spark 4.1.1  
**Current status:** Raw/Bronze and FD001 in-memory ML feature/target engineering, training and official test evaluation **executed**; persisted Silver/Gold **not implemented**.

---

## 1. Dataset Overview

C-MAPSS is simulated aircraft turbofan engine telemetry. Each engine has a sequence of measurements indexed by operating cycle. The learning target is **remaining useful life (RUL), measured in operating cycles**.

### 1.1 Dataset Organization

| Subset | Train telemetry rows | Test telemetry rows | Official test RUL labels | Bronze gate |
|---|---:|---:|---:|---|
| FD001 | 20,631 | 13,096 | 100 | PASS |
| FD002 | 53,759 | 33,991 | 259 | PASS |
| FD003 | 24,720 | 16,596 | 100 | PASS |
| FD004 | 61,249 | 41,214 | 248 | PASS |
| **Total** | **160,359** | **104,897** | **707** | **12/12 PASS** |

**Total reconciled source/Bronze records:** 265,963, including standalone RUL labels. These counts were checked by the executed EMR Bronze quality gate.

### 1.2 Dataset Splits

| Split | Source pattern | Meaning | Label treatment |
|---|---|---|---|
| Train | `train_FD00x.txt` | Complete simulated run-to-failure engine trajectories | Training RUL derived from final cycle |
| Test | `test_FD00x.txt` | Truncated engine trajectories | No failure endpoint contained in telemetry |
| Official RUL | `RUL_FD00x.txt` | Remaining life at final observed test cycle | One ordered label per test engine; held out until evaluation |

**Key scope:** `engine_id` is a split-local identifier. Repeated IDs across different subsets or across train/test do **not** imply the same physical engine. Use `(subset, split, engine_id)` as logical engine identity when combining datasets.

## 2. Raw Data Layer

**S3 prefix:** `s3://${NASA_S3_BUCKET}/raw/nasa/cmapss/`  
**Source extraction prefix:** `raw/nasa/cmapss/extracted/`  
**Format:** Official whitespace-delimited text in archived NASA packages  
**Files:** 12 original data text files across four subsets  
**Total extracted source size:** **44,913,306 bytes** (not ≥1 GB).

### 2.1 Raw Data Principles

Original records remain unchanged, accompanied by two archives and a provenance manifest with source/checksum metadata. The initial raw S3 staging uploaded 15 objects with zero conflicts; the repeated upload skipped 15 matching objects. A stable source should not be expanded by invented rows to satisfy an academic size requirement. Source existence/row equality does not independently prove byte-for-byte transformation fidelity.

## 3. Bronze Data Layer

**S3 prefix:** `s3://${NASA_S3_BUCKET}/bronze/nasa/cmapss/<subset>/<split>/`  
**Format:** Snappy-compressed Parquet  
**Engine:** PySpark on AWS EMR  
**Status:** 12 logical split datasets processed and validated; 19 Parquet parts, 12 `_SUCCESS` markers.

### 3.1 Bronze Telemetry Schema

All train/test split Parquet datasets have the following **26 ordered fields**:

| Column | Spark type | Meaning | Role |
|---|---|---|---|
| `engine_id` | `int` | One-based engine ID within a split | Group/join key, not model input |
| `cycle` | `int` | Positive operating-cycle index | Temporal ordering, not baseline model input |
| `setting_1` | `double` | Operating setting 1 | Candidate predictor |
| `setting_2` | `double` | Operating setting 2 | Candidate predictor |
| `setting_3` | `double` | Operating setting 3 | Candidate predictor; constant in FD001 train |
| `sensor_1` | `double` | Sensor measurement 1 | Candidate predictor; constant in FD001 train |
| `sensor_2` | `double` | Sensor measurement 2 | Candidate predictor |
| `sensor_3` | `double` | Sensor measurement 3 | Candidate predictor |
| `sensor_4` | `double` | Sensor measurement 4 | Candidate predictor |
| `sensor_5` | `double` | Sensor measurement 5 | Candidate predictor; constant in FD001 train |
| `sensor_6` | `double` | Sensor measurement 6 | Candidate predictor; only two unique FD001 train values |
| `sensor_7` | `double` | Sensor measurement 7 | Candidate predictor |
| `sensor_8` | `double` | Sensor measurement 8 | Candidate predictor |
| `sensor_9` | `double` | Sensor measurement 9 | Candidate predictor |
| `sensor_10` | `double` | Sensor measurement 10 | Candidate predictor; constant in FD001 train |
| `sensor_11` | `double` | Sensor measurement 11 | Candidate predictor |
| `sensor_12` | `double` | Sensor measurement 12 | Candidate predictor |
| `sensor_13` | `double` | Sensor measurement 13 | Candidate predictor |
| `sensor_14` | `double` | Sensor measurement 14 | Candidate predictor |
| `sensor_15` | `double` | Sensor measurement 15 | Candidate predictor |
| `sensor_16` | `double` | Sensor measurement 16 | Candidate predictor; constant in FD001 train |
| `sensor_17` | `double` | Sensor measurement 17 | Candidate predictor |
| `sensor_18` | `double` | Sensor measurement 18 | Candidate predictor; constant in FD001 train |
| `sensor_19` | `double` | Sensor measurement 19 | Candidate predictor; constant in FD001 train |
| `sensor_20` | `double` | Sensor measurement 20 | Candidate predictor |
| `sensor_21` | `double` | Sensor measurement 21 | Candidate predictor |

**Units/semantics:** The source-backed generic sensor names are preserved. Specific sensor physical meanings and engineering units have not been verified and must not be invented. The labels are in operating cycles, not elapsed wall-clock time.

### 3.2 Official RUL Label Schema

| Column | Spark type | Meaning |
|---|---|---|
| `rul` | `double` | Nonnegative remaining operating cycles at the *last observed test cycle* |

Standalone official RUL source files have **no explicit engine ID column**. The association to test engines comes from original source ordering, aligned to one-based test engine IDs. Never rely on unordered Spark/Parquet row order to join these labels.

### 3.3 Bronze Validation Constraints

| Contract | Required behavior |
|---|---|
| Column schema | Exact ordered names and correct Spark types |
| IDs/cycles | Positive, non-null integer `engine_id` and `cycle` |
| Predictor measurements | Non-null finite numerical settings/sensors |
| Official labels | Non-null finite nonnegative `rul` |
| Uniqueness | No duplicate `(engine_id, cycle)` within telemetry split |
| Row reconciliation | Same record count in corresponding source and Bronze dataset |
| Data completeness | No empty dataset |
| RUL cardinality | Label rows equal number of distinct test engines |

The source/Bronze tests do **not** guarantee complete numeric equality or every engine cycle being continuous.

### 3.4 Validation Evidence

Successful EMR Bronze validation step: `s-06578511TPQM6UKGJ8OQ`; **12/12 datasets PASS**, 265,963 records; zero reported invalid rows, duplicate engine-cycle keys or count mismatches. Report:

```text
s3://nasa-pdm-107851813908-us-east-1/reports/quality/bronze/20261124T085110Z-ac92016c/part-00000
```

Initial failure `s-08882973R0D9UR9MIZ1C` came from a validator expectation of `integer` rather than Spark canonical `int`, not proven data corruption. The code was corrected and the gate rerun.

## 4. Silver Data Layer — Proposed Contract

**Status:** No persistent Silver datasets established. The MLlib job works from validated Bronze and derives its training features in memory; this does not count as Silver promotion.

### 4.1 Proposed Silver Schema

| Field | Type | Purpose |
|---|---|---|
| `dataset_id` | `string` | `FD001`–`FD004` |
| `data_split` | `string` | `train` / `test` |
| `engine_id` | `int` | Engine identifier local to subset/split |
| `cycle` | `int` | Operating cycle |
| `setting_1`–`setting_3` | `double` | Retained operating settings |
| `sensor_1`–`sensor_21` | `double` | Retained sensor readings |

### 4.2 Silver Processing Requirements

Validate full engine-cycle ordering/continuity, enforce uniqueness of `(dataset_id,data_split,engine_id,cycle)`, retain source precision, preserve lineage to Bronze source objects, and save structured acceptance evidence. None of these persisted-Silver contracts has yet been accepted on EMR.

## 5. Remaining Useful Life Target Engineering

**Target:** `rul`  
**Units:** Remaining simulated operating cycles  
**Task:** Supervised regression  
**FD001 training target status:** Implemented in Spark MLlib baseline; target computed in training only.

### 5.1 Training RUL

For a complete training engine `e` at cycle `t`:

\[
\mathrm{RUL}_{e,t} = T_e - t
\]

Here `T_e` is the maximum observed cycle for engine `e` in its complete training trajectory. For example, if `T_e = 192`, cycle 1 has RUL 191; cycle 192 has RUL 0. **Neither `T_e` nor the training target is fed into the predictor vector.**

### 5.2 Test RUL

Official test labels give the remaining operating cycles at the final observed test cycle `T_obs`. To derive the label at an earlier test cycle `t` *for research only*:

\[
\mathrm{RUL}_{e,t} = \mathrm{RUL}_{e}^{\mathrm{official}} + (T_{e}^{\mathrm{obs}} - t)
\]

**Implemented baseline:** Predict at **one last observed endpoint per test engine**, with the ordered source labels used only for held-out evaluation. Do not infer true test failure lifetime from the last observed test cycle alone.

### 5.3 Optional Capped RUL

A capped target `min(RUL, RUL_cap)` is proposed as a separate controlled experiment. The executed FD001 baseline uses **uncapped RUL**. The RUL cap is not part of historical run selection.

## 6. Gold Data Layer — Proposed Feature Contract

**Status:** No persisted Gold layer. In-memory RUL labels, feature assembly and endpoint selection **were executed** during Spark MLlib training. This distinction supersedes the old data dictionary's blanket "modeling planned" status.

### 6.1 Proposed Gold Fields

| Field | Type | Purpose |
|---|---|---|
| `dataset_id` / `data_split` | `string` | Lineage and partition identity |
| `engine_id` / `cycle` | `int` | Grouping and chronology |
| `setting_1`–`setting_3` | `double` | Baseline features |
| `sensor_1`–`sensor_21` | `double` | Baseline features |
| `rul` | `double` | Training regression target |
| `features` | Spark vector | MLlib-assembled predictor vector |

### 6.2 Feature Categories and EDA Evidence

**Implemented baseline:** 24 candidate predictors (`setting_1`–`setting_3` and `sensor_1`–`sensor_21`) assembled using Spark MLlib's `VectorAssembler`. The baseline does **not** include `cycle` as a predictor or use lag/rolling/sequence features.

**FD001 training EDA:** Seven constant variables: `setting_3`, `sensor_1`, `sensor_5`, `sensor_10`, `sensor_16`, `sensor_18`, `sensor_19`; 17 vary. These are observations for FD001, not universal conditions across all subsets. `sensor_6` has only two unique training values. Candidate feature pruning is future controlled work, **not** retrospectively incorporated in the three completed training runs.

**Observed correlations (post-hoc descriptive only):**

| Relationship | Statistic |
|---|---:|
| `sensor_9` vs `sensor_14` | Pearson `r = 0.963157` |
| `sensor_11` vs training-derived RUL | Pearson `r = -0.696228` |
| `sensor_11` vs normalized within-engine lifecycle position | Median Spearman `rho = 0.819030` |
| `sensor_12` vs normalized within-engine lifecycle position | Median Spearman `rho = -0.807523` |
| `sensor_11` unlabeled train/test mean shift | Standardized difference `-0.467877` |

Correlations do not prove causal degradation or out-of-sample feature importance. Train/test mean differences also reflect unequal truncation and cannot be diagnosed as independent domain drift from these numbers alone. Normalized complete lifecycle fraction uses future failure information and is **visualization-only**, never an inference-time feature.

### 6.3 Metadata Excluded from Model Inputs

`engine_id`, `cycle`, training `rul`, `max_cycle` and official test labels are excluded from the **executed baseline predictor vector**. Later experiments may legitimately consider cycle-derived or history-based features only when available at inference time and validated without leakage.

## 7. Data Leakage Prevention

### 7.1 Engine-Level Separation

Validation splits by whole training engines, not individual rows. Actual deterministic assignment: **84 training engines / 16 validation engines** using seed 42 and requested validation fraction 0.20. No overlap was observed by the EMR input checks.

### 7.2 Feature Availability

Do not predict with future sensor readings, final failure cycle, official RUL labels, or observations after the prediction point. C-MAPSS test histories are truncated; their final observed cycle is not the true failure cycle.

### 7.3 Preprocessing and Selection

Fitted transforms should be learned on training partitions only; validation is used for candidate selection. The executed baseline selected the model by **validation RMSE** using one simulated endpoint per validation engine at 50%–85% observed complete lifetime.

### 7.4 Official Test Isolation

Official test RUL is used only after model selection for the fixed final evaluation of **100 FD001 engines**. Notebook 02 inspects unlabeled test telemetry descriptively and must not repurpose those comparisons for tuning while claiming a fully untouched test protocol. Notebook 06's labels are post-hoc diagnostics only.

## 8. Spark MLlib Baseline — Executed Contract

**Status:** Implemented and executed three times on AWS EMR.  
**Dataset:** FD001  
**Problem:** Regression  
**Inputs:** 24 settings/sensors  
**Target:** Uncapped RUL in operating cycles.

### 8.1 Candidate Models

| Model | MLlib estimator | Validation MAE | RMSE | R² |
|---|---|---:|---:|---:|
| **Linear Regression** | `LinearRegression` | 27.7184 | **32.0496** | 0.1337 |
| Random Forest Regression | `RandomForestRegressor` | **26.1670** | 35.4175 | -0.0579 |

Linear Regression was selected based on **minimum validation RMSE**. Random Forest's lower MAE does not change the recorded selection criterion.

### 8.2 Inputs and Outputs

Training uses telemetry rows with derived RUL; each test engine yields one endpoint prediction. The fitted selected model was trained on 84 original training engines and **not refitted on all 100** before official test evaluation.

### 8.3 Evaluation Metrics

| Metric | Official FD001 test result | Meaning |
|---|---:|---|
| MAE | **25.3632 cycles** | Average absolute error |
| RMSE | **31.4475 cycles** | Root mean squared error |
| R² | **0.4273** | Relative fit against mean-target baseline |

These are the **EMR-recorded official test metrics**. The revised Notebook 06 should independently recalculate them from S3 predictions; its complete successful run is not yet evidenced by an executed PDF.

### 8.4 Required Artifacts and Prediction Contract

```text
s3://${NASA_S3_BUCKET}/artifacts/models/csc555/FD001/20261124T220133Z-fb18c358/
├── models/linear_regression/
├── models/random_forest/
├── predictions/test/
└── reports/metrics/part-*.txt
```

**Live read verification:** Prediction Parquet loaded as `(100, 6)` and matching JSON metrics report had `status: completed`. The raw six-column prediction schema's exact column names have **not** been independently captured in the shared connection-test output; Notebook 06 explicitly detects accepted engine/label/prediction aliases and normalizes the downstream diagnostic frame to `engine_id`, `actual_rul`, `predicted_rul`. Do not assert unobserved raw column names.

**Metric report keys actually used by existing notebook logic:** `status`, `subset`, `selected_model`, `run_path`, `official_test_endpoints`, `official_test_metrics`, `selection_metric`; save run IDs and provenance with diagnostic outputs. Three historical EMR reports recorded `source_revision: null`.

**Run identity:** Unique IDs are generated by the training workflow; for reporting, Hydra's `configs/evaluation.yaml` explicitly pins a **previously completed** run. Dynamic `latest_completed` discovery and MLflow tracking are **not implemented**.

## 9. Deep Learning Integration — CSC 483

**Status:** Proposed within this combined platform; CSC 483 experiments should be linked based on their own verified course artifacts.

### 9.1 Temporal Input Shape

Future window tensors are expected to have shape `N × L × F`, where `N` is the number of samples, `L` is the number of past/current time steps per sequence, and `F` is the selected feature dimension.

### 9.2 Deep Learning Requirements

Keep windows within an engine, use ordered past/current observations, avoid future leakage, split validation by engine, document sequence length and label alignment, and report independent evaluation. Sequence-model deployment is not established here.

## 10. Data Lineage and Reproducibility

Each artifact should be traceable through source archive/manifest → subset/split → S3 raw path → Spark processing step → Bronze dataset and quality report → feature/label policy → validation split and seed → selected training run ID → versioned S3 metrics/predictions → local diagnostic outputs.

**Actual current provenance gap:** `source_revision` is null in historical training reports. Future runs should record a Git SHA, resolved Hydra configuration, source checksum, selected feature schema and model parameters.

**Hydra evidence:** `configs/evaluation.yaml` with dataset FD001, explicit run `20261124T220133Z-fb18c358`, expected Linear Regression, 100 endpoints, tolerance `0.0001` was loaded successfully via Hydra 1.3.8/OmegaConf 2.3.1. The existing Spark jobs were not executed using Hydra.

## 11. Outstanding Engineering Work

| Priority | Work | Current evidence / acceptance |
|---|---|---|
| High | Complete Notebook 06 end-to-end | Recalculate official test metrics; inspect residuals; verify 9 saved artifacts |
| High | Include architecture diagram in final report | Diagram generated; report embedding unconfirmed |
| **Critical — CSC 555** | Meet or obtain exception to source ≥1 GB requirement | Authentic source 44,913,306 bytes; unresolved |
| High | Submit final report/code | ≤5 pages, required architecture image, instructor IAM and final upload unverified |
| High | Confirm idle EMR termination | Last recorded RUNNING, auto-termination null |
| Medium | Verify trained PipelineModel reload | Paths reported; model load not tested |
| Medium | Record exact raw prediction schema and Git SHA | Full prediction columns not shown by shared transcript; historical source SHA null |
| Future | Persist Silver and Gold | Not implemented |
| Future | Add temporal features, MLflow, CI/CD, serving and monitoring | Not implemented |

## 12. Acceptance Status

| Layer or capability | State |
|---|---|
| Official NASA acquisition and provenance | Completed |
| Raw S3 staging and idempotent rerun | Executed |
| Bronze conversion (12 logical datasets) | Executed |
| Bronze schema and count validation | 12/12 PASS |
| FD001 ML input validation | 9/9 PASS twice |
| FD001 Spark MLlib Linear Regression + Random Forest | Three completed EMR runs |
| Validation-only model selection | Completed (Linear Regression) |
| Official test endpoint evaluation | Completed on EMR (100 engines) |
| Notebook 01 Data Understanding | Executed |
| Notebook 02 Exploratory Analysis | Executed, 14 nonempty outputs checked |
| S3 shared loader live integration | Passed twice; Bronze `(20631,26)` and prediction `(100,6)` |
| Hydra evaluation configuration | Locally validated |
| Notebook 06 S3/Hydra diagnostics | Code linted; full end-to-end acceptance **pending** |
| Persisted Silver and Gold layers | Not implemented |
| Deep learning in shared AWS pipeline | Not established |
| Production model serving / monitoring / MLflow | Not implemented |
| CSC 555 ≥1 GB data and final submission | Not verified / unresolved |

**Engineering conclusion:** C-MAPSS data ingestion, Bronze validation, FD001 MLlib training and held-out evaluation are supported by live AWS evidence. The source data dictionary must continue to distinguish persisted data layers, in-memory training features, exploratory correlations, and official held-out metrics. The system is an academic prototype, not an operational engine-health service.
