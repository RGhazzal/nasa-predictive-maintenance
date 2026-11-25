# NASA Predictive Maintenance Platform — Engineering Work Log

**Document summary:** Auditable implementation history and current engineering status for the NASA C-MAPSS predictive maintenance platform.

**Purpose:** Record engineering decisions, implementations, tests, remote executions, incidents, deliverables, and outstanding limitations without overstating maturity.

**Functionality:** Distinguish implemented code, local verification, live AWS acceptance, completed modeling, exploratory evidence, and future work; retain experiment identifiers and reproducible commands.

**Last updated:** 2026-11-24  
**Dataset:** NASA PCoE C-MAPSS FD001–FD004; initial model: FD001  
**AWS:** `us-east-1`; EMR `emr-spark-8.1.0`, Spark 4.1.1  
**Local:** Conda `data-science`, Python 3.13.13; Hydra 1.3.8 / OmegaConf 2.3.1  
**Current phase:** CSC 555 final evaluation/report and submission; platform research continues after coursework.

## 1. Executive Engineering Status

| Component | Status | Recorded evidence / boundary |
|---|---|---|
| Repository and package | Implemented | `src/nasa_pm/`, `scripts/`, `tests/`, `infrastructure/`, `notebooks/`, `docs/`; latest Git commit/push not confirmed |
| NASA acquisition | Completed | Two ZIP archives, 12 original data files, provenance manifest |
| Raw S3 staging | Executed | 15 objects uploaded; repeat upload skipped all 15 without conflicts |
| Raw → Bronze on EMR | Executed | Step `s-03800773HSQNGX3PHGON` completed |
| Bronze validation | Validated | 12/12 split datasets passed; 265,963 records reconciled |
| FD001 ML input validation | Validated | Two EMR runs passed 9/9 checks each |
| Spark MLlib training | Executed | Three completed EMR runs; both Linear Regression and Random Forest fitted |
| Validation model selection | Completed | Minimum validation RMSE selected Linear Regression; 84/16 training/validation engines |
| Official FD001 test evaluation | Completed on EMR | 100 test-engine endpoints; MAE 25.3632, RMSE 31.4475 cycles, R² 0.4273 |
| Notebook 01 — Data Understanding | Executed | FD001 Bronze profiling, lifecycle/RUL distributions and saved figures/tables shown in executed PDF |
| Notebook 02 — Exploratory Analysis | Executed and artifact-checked | 14 nonempty artifacts; correlation, lifecycle, RUL association, train/test description |
| Notebook 06 — Model Diagnostics | **Full execution not yet verified** | Earlier exported PDF failed on obsolete local Parquet path; notebook subsequently revised for S3 and Hydra; no successful executed PDF provided |
| Shared S3 data access | **Live integration passed** | `.env`-first settings; Bronze FD001 train `(20631, 26)`; test predictions `(100, 6)`; matching metrics status `completed`; executed twice |
| Hydra evaluation config | **Locally verified** | `configs/evaluation.yaml` loads using Hydra compose; explicitly pins run `20261124T220133Z-fb18c358` |
| Static checks and tests | **Locally verified** | Latest full suite: **99 passed, 4 skipped**; Ruff check and formatting passed for target scripts/notebook |
| Architecture diagram | Created | Editable draw.io file and PNG/SVG/Mermaid source supplied; inclusion in final report not yet verified |
| S3 model artifacts | Partial acceptance | Prediction Parquet and metrics remotely loaded; fitted model reload not independently demonstrated |
| Model provenance | Incomplete | Source revision in saved run reports is `null` |
| CSC 555 ≥1 GB source data | **Unresolved requirement** | Authentic 12 extracted source files total 44,913,306 bytes; do not claim ≥1 GB |
| CSC 555 final report / instructor IAM / submission | **Not verified** | Five-page report, IAM access, and actual submission need confirmation |
| Production monitoring / model serving / Silver–Gold persistence / MLflow | Not implemented | Planned architecture, not deployed capabilities |

**Engineering conclusion:** The verified platform performs authoritative ingestion, distributed validation, Spark MLlib training and official held-out evaluation. Exploratory and S3-integrated analysis are established. Neither the remaining report work nor production readiness is implied by completed EMR steps.

## 2. Architecture and Responsibility Boundaries

**Implemented path:**

```text
NASA C-MAPSS original text + provenance manifest
  → Python acquisition and idempotent upload
  → S3 raw/nasa/cmapss/
  → Amazon EMR / PySpark transformation
  → S3 bronze/nasa/cmapss/FD001–FD004/{train,test,rul}/
  → Bronze quality gates (12/12 PASS)
  → FD001 ML input validation (9/9 PASS)
  → Training-only RUL generation + engine-disjoint validation split
  → Spark MLlib VectorAssembler → Linear Regression / Random Forest
  → validation-RMSE model selection
  → selected fitted model → official FD001 endpoint evaluation
  → S3 run-versioned models, Parquet predictions, JSON metrics
  → read-only Boto3/PyArrow loader → local Jupyter EDA/diagnostics
```

| Boundary | Responsibility |
|---|---|
| Local macOS / Conda | Development, Git, Ruff/pytest, notebook charts and reports |
| AWS IAM / Boto3 | Authenticate and authorize data/artifact access; no credentials embedded |
| `.env` (untracked) | AWS region, bucket, optional profile/cluster identifiers; local project values take precedence in shared loader |
| Hydra `configs/evaluation.yaml` | Version-controlled dataset/run selection and expected evaluation contract; separate from AWS environment settings |
| Amazon S3 | Durable Raw/Bronze data, application packages, quality reports, versioned models/predictions/metrics |
| Amazon EMR / Spark | Distributed ingestion, quality checks, feature assembly, fitting, evaluation |
| `src/nasa_pm/data/s3_artifacts.py` | Shared S3/local data access for notebooks; no EMR cluster required for reads |
| Notebook 01/02/06 | Descriptive analysis and post-hoc diagnostics; no training in Notebook 06 |

**Architecture artifacts:** `docs/project/architecture/nasa_pdm_architecture.drawio` and `.mmd` are recommended repository paths; report exports belong in `reports/figures/`. These were generated as deliverables, but insertion/commit into the repository is not confirmed.

**Not yet implemented:** Persisted Silver/Gold promotion, MLflow, production inference API, online monitoring, production CI/CD. The CSC 483 temporal neural-network track is separate and not established by the FD001 Spark baseline.

## 3. Source Data and Ingestion

**Source:** NASA Prognostics Center of Excellence C-MAPSS, subsets FD001–FD004. Each subset includes complete training engine trajectories, truncated test trajectories, and an ordered official RUL label file. Training/test telemetry has 26 fields: `engine_id`, `cycle`, `setting_1`–`setting_3`, `sensor_1`–`sensor_21`.

| Raw objects | Count |
|---|---:|
| ZIP archives | 2 |
| Provenance manifest | 1 |
| Train / test / RUL text files | 4 / 4 / 4 |
| **Total S3 source objects** | **15** |

**Authentic extracted source size:** **44,913,306 bytes** across 12 original dataset files. Raw S3 prefix: `s3://${NASA_S3_BUCKET}/raw/nasa/cmapss/`.

**Execution evidence:** Initial S3 upload 15 uploaded / 0 skipped / 0 conflicts; repeated upload 0 uploaded / 15 skipped / 0 conflicts. `scripts/download_data.py`, `scripts/upload_to_s3.py`, and `src/nasa_pm/ingestion/s3.py` implement the workflow. The upload script reads bucket and region from project `.env` via `project_settings()`. Raw existence/row-count checks are not a replacement for checksum validation.

## 4. Distributed Bronze Processing

**Modules:** `src/nasa_pm/data/preprocessing.py`, `scripts/preprocess.py`, `infrastructure/aws/emr/submit_emr_job.sh`, `tests/test_preprocessing.py`.

**EMR step:** `s-03800773HSQNGX3PHGON`, **COMPLETED** on 2026-11-24 (about 2m06s). **EMR:** `emr-spark-8.1.0`, Apache Spark 4.1.1.

**Bronze S3 prefix:** `s3://${NASA_S3_BUCKET}/bronze/nasa/cmapss/`; 12 logical train/test/RUL datasets, 19 Snappy Parquet part files, 12 `_SUCCESS` markers, 31 observed S3 objects, about 10,170,346 bytes. Writer uses `errorifexists`: do not blindly rerun processing into the occupied output prefixes.

## 5. Bronze Quality Gate and Incident Record

**Components:** `src/nasa_pm/data/validation.py`, `src/nasa_pm/pipelines/preprocessing_pipeline.py`, `src/nasa_pm/utils/logging.py`, `scripts/validate_bronze.py`, `tests/test_validation.py`.

Checks included ordered schema/types, source/Bronze row reconciliation, nonempty tables, finite numeric measurements, valid IDs/cycles and RULs, unique engine-cycle keys, and test-engine/RUL cardinality.

**Incident:** Step `s-08882973R0D9UR9MIZ1C` failed due to a validator mismatch between `integer` and Spark canonical `int`—a validation-code defect, not observed Bronze corruption. The schema contract was corrected.

**Recovery:** Step `s-06578511TPQM6UKGJ8OQ` **COMPLETED**, 118 seconds; quality report `s3://nasa-pdm-107851813908-us-east-1/reports/quality/bronze/20261124T085110Z-ac92016c/part-00000`.

| Subset | Train | Test | Official test RUL | Quality |
|---|---:|---:|---:|---|
| FD001 | 20,631 | 13,096 | 100 | PASS |
| FD002 | 53,759 | 33,991 | 259 | PASS |
| FD003 | 24,720 | 16,596 | 100 | PASS |
| FD004 | 61,249 | 41,214 | 248 | PASS |
| **Total** | **160,359** | **104,897** | **707** | **12/12 PASS** |

**Reconciled records:** 265,963. The accepted checks do **not** establish byte-for-byte source equality or complete numeric record-value fidelity.

## 6. FD001 Features and Input Validation

**Modules:** `src/nasa_pm/features/engineering.py`, `src/nasa_pm/data/loader.py`, `scripts/validate_ml_inputs.py`, `tests/test_features.py`, `tests/test_loader.py`.

**24 model predictors:** three settings and 21 sensors; exclude `engine_id`, `cycle`, `rul`, and `max_cycle` from the baseline predictor vector. Training target: `max_observed_training_cycle(engine) - cycle`. This uses complete training histories for labels only, not inference-time features. Align official test RUL from the source's original ordered labels and one-based engine IDs.

**EMR steps:** `s-0756119FWI25KVNFM8A` and `s-0478637WYEPOXVJ4A09`, **COMPLETED**; **9/9** checks passed in each. Reports:

```text
s3://${NASA_S3_BUCKET}/reports/quality/ml-inputs/20261124T094123Z-1c350832/
s3://${NASA_S3_BUCKET}/reports/quality/ml-inputs/20261124T094259Z-79222a1b/
```

Validation: seed 42, requested 20% validation, actual 84 training engines and 16 validation engines; no overlap. Validation endpoints simulated at 50–85% of complete engine life. A requested fraction does not guarantee exactly 20 engines under the implemented deterministic splitting algorithm.

## 7. Distributed Spark MLlib Experiment — Completed

### 7.1 Code and methodology

**Modules:** `src/nasa_pm/models/baseline.py`, `src/nasa_pm/models/evaluate.py`, `src/nasa_pm/models/train.py`, `src/nasa_pm/features/engineering.py`, `src/nasa_pm/data/loader.py`; entry point `scripts/train.py`; launcher `infrastructure/aws/emr/submit_emr_job.sh`.

Train Linear Regression and Random Forest using Spark MLlib pipelines and `VectorAssembler`. Evaluate models on disjoint validation engines, select the smallest validation RMSE, then evaluate only that selected fitted model on the 100 official FD001 test-engine endpoints. The selected model was **not** refitted on all 100 training engines. These completed EMR jobs used Python/CLI configuration—not Hydra.

### 7.2 Successful AWS EMR steps

**Cluster:** `j-0187056OP5X8OTX946F` (`NASA-PDM-CSC555-MLlib`), one `m4.xlarge` primary and two `m4.large` core nodes.

| Step ID | Status |
|---|---|
| `s-0871275APTECX14BU1F` | COMPLETED |
| `s-06749353BGBX6UOTUG2D` | COMPLETED |
| `s-02484693SMBBBBIOKZ2P` | COMPLETED |

### 7.3 Validation results — latest run

**Pinned run:** `20261124T220133Z-fb18c358`; 84 training / 16 validation engines; selection = minimum RMSE.

| Model | Validation MAE | Validation RMSE | Validation R² |
|---|---:|---:|---:|
| **Linear Regression** | 27.7184 | **32.0496** | **0.1337** |
| Random Forest | **26.1670** | 35.4175 | -0.0579 |

**Model selection:** Linear Regression. Random Forest's lower MAE did not override the prespecified validation-RMSE criterion.

### 7.4 Official held-out test results

| Metric | Selected Linear Regression |
|---|---:|
| Test endpoints | 100 |
| MAE | **25.3632 cycles** |
| RMSE | **31.4475 cycles** |
| R² | **0.4273** |

The baseline has moderate explanatory performance and substantial errors; no production-maintenance effectiveness or Random Forest official-test performance is established.

### 7.5 Repeatability across three runs

| Run ID | Official test MAE | RMSE | R² |
|---|---:|---:|---:|
| `20261124T212244Z-ca600c56` | 25.363173 | 31.447499 | 0.427319 |
| `20261124T213123Z-f7c5702f` | 25.363198 | 31.447515 | 0.427319 |
| `20261124T220133Z-fb18c358` | 25.363175 | 31.447487 | 0.427320 |

Near-identical metrics support empirical repeatability, not bit-identical outputs. `source_revision: null` in reports limits precise code traceability.

### 7.6 S3 artifacts and verification

```text
s3://${NASA_S3_BUCKET}/artifacts/models/csc555/FD001/<run-id>/
├── models/linear_regression/
├── models/random_forest/
├── predictions/test/
└── reports/metrics/part-*.txt
```

**Improved evidence on 2026-11-24:** `scripts/test_s3_connection.py --run-id 20261124T220133Z-fb18c358` successfully read actual saved predictions `(100, 6)` and the matching metrics report (`status: completed`) **twice** using the shared loader. Trained MLlib PipelineModel reload is not yet verified.

### 7.7 Exploratory notebooks — observed results

**Notebook 01, FD001 data understanding:** completed local execution; training observations 20,631, test 13,096, labels 100; zero missing/duplicate engine-cycle/nonpositive-cycle violations. Complete training lifetimes: median 199, min 128, max 362 cycles; training-derived RUL median 103. Seven constant features: `setting_3`, `sensor_1`, `sensor_5`, `sensor_10`, `sensor_16`, `sensor_18`, `sensor_19`.

**Notebook 02, FD001 EDA:** completed; 8 CSV tables, 5 PNG plots, one JSON finding summary, **14/14 nonempty outputs verified**. Leading correlations: `sensor_9`–`sensor_14` Pearson **0.963157**; `sensor_11`–training RUL Pearson **−0.696228**; median within-engine Spearman `sensor_11` **0.819030**, `sensor_12` **−0.807523**. Largest unlabeled train/test standardized mean difference: `sensor_11` **−0.467877**. These are descriptive retrospective associations, **not** validated predictive importances or causal effects. A `ConstantInputWarning` occurred for some within-engine series; undefined correlations were dropped.

**Notebook 06, official test diagnostics:** updated to load S3 predictions/metrics and to read pinned run configuration from Hydra `configs/evaluation.yaml`. Local Ruff and tests passed. **Successful full notebook execution, recomputed metrics and nine diagnostic files have not yet been evidenced by an executed PDF**; an earlier PDF contained the old local-file `FileNotFoundError`.

## 8. Local Tests, Code Quality, and Corrections

**Most recent verified shell results (2026-11-24):**

```text
python -m ruff check scripts/upload_to_s3.py scripts/test_s3_connection.py
All checks passed!
python -m ruff format --check scripts/upload_to_s3.py scripts/test_s3_connection.py
2 files already formatted
python -m pytest -q
99 passed, 4 skipped

python -m ruff check notebooks/06_model_evaluation.ipynb
All checks passed!
python -m ruff format notebooks/06_model_evaluation.ipynb
1 file left unchanged
```

Earlier code-quality checkpoint: 88 passed / 4 skipped, Ruff clean; superseded by latest 99/4 result. Four local PySpark-dependent tests are skipped; successful remote EMR runs provide separate execution evidence, not comprehensive local integration coverage.

**Code fixes:** Resolved Spark `int`/`integer` schema mismatch; restored model module versus script separation after a circular import; fixed `.env` precedence tests; corrected Ruff `TRY004`, `EXE001`, `BLE001`, notebook import/loop warnings. These changes do not imply the S3-connected Notebook 06 was fully run.

## 9. Engineering, Security, and MLOps Decisions

| Decision | Rationale and current maturity |
|---|---|
| Single authoritative dataset family | NASA PCoE C-MAPSS retained for both course tracks |
| Raw/Bronze and quality gates | Auditable transformation with explicit failure evidence |
| Engine-disjoint split | Prevent within-engine leakage between training/validation |
| Validation-RMSE selection | Keep official test labels out of model selection |
| Versioned S3 run folders | Preserve model, prediction and metric artifact identity |
| Shared S3 loader | Avoid duplicate per-notebook Boto3 code; support local fallback |
| `.env` for AWS settings | Region/bucket/profile remain environment-specific and not committed |
| Hydra for experiment selection | `configs/evaluation.yaml` is successfully composed; **not** used retroactively for EMR training |
| Immutable run selection for reporting | Explicitly pin run `20261124T220133Z-fb18c358` |
| Optional future run discovery | `latest_completed` resolver not implemented; do not claim otherwise |
| MLflow, production model registry, serving, monitoring | Planned, not deployed |
| Git SHA tracking | `source_revision` currently `null`; attach to future runs |
| AWS permissions | Use credential provider chain; do not commit or disclose credentials |

**Live integration test:** `.env` selected `us-east-1`, bucket `nasa-pdm-107851813908-us-east-1`; authenticated AWS account `107851813908`; S3 Bronze training prefix had 1 nonempty Parquet file; shared loader produced `(20631, 26)`, and optional experiment load `(100, 6)`, `completed`. The two identical successful runs demonstrate read-path repeatability.

## 10. Outstanding Academic and Engineering Requirements

### 10.1 CSC 555 — submission-critical

| Priority | Requirement | State |
|---|---|---|
| **Critical** | Authentic source dataset ≥1 GB | **Unresolved:** 44,913,306 bytes; obtain instructor approval for exception or qualifying genuine data source; never inflate by duplicating rows |
| High | Complete Notebook 06 metrics reconciliation and residual plots | Not yet confirmed; run revised S3/Hydra notebook |
| High | Architecture image within final report | Diagram delivered; report insertion not confirmed |
| High | Final project report (≤5 pages) | Not verified |
| High | Instructor AWS IAM user `pbondare` / secure access | Not verified; do not publish passwords |
| High | All code and report submitted | Not verified |
| Operational | Verify/terminate idle EMR training cluster | Termination unconfirmed; running compute may accrue cost |
| Engineering | Reload saved fitted model | Not yet evidenced |

**Deadline per course assignment:** Tuesday **2026-11-24 11:59 PM Central** (9:59 PM Pacific).

### 10.2 CSC 483 and portfolio follow-on

Sequence windowing and neural networks, persisted Silver/Gold layers, time-aware features, MLflow registry, CI/CD, monitored inference, and automated run discovery remain **planned** for this shared platform. Existing course work outside the platform should not be mislabeled as deployment here.

## 11. Reproducible Inspection and Submission Commands

Run from repository root:

```bash
conda activate data-science
python -m ruff check .
python -m ruff format --check .
python -m pytest -q

# Live S3 check
python scripts/test_s3_connection.py --run-id 20261124T220133Z-fb18c358

# Hydra evaluation config validation
python - <<'PY'
from pathlib import Path
from hydra import compose, initialize_config_dir
with initialize_config_dir(version_base=None, config_dir=str(Path('configs').resolve())):
    cfg = compose(config_name='evaluation')
assert cfg.dataset.subset == 'FD001'
assert cfg.experiment.run_id == '20261124T220133Z-fb18c358'
print('PASS: Hydra evaluation configuration loaded')
PY

# Inspect EMR safely; load shell environment for CLI only
set -a; source .env; set +a
aws emr describe-cluster --region "$AWS_REGION" --cluster-id "$EMR_CLUSTER_ID" \
  --query 'Cluster.{State:Status.State,AutoTermination:AutoTerminationPolicy}' --output json
aws emr list-steps --region "$AWS_REGION" --cluster-id "$EMR_CLUSTER_ID" \
  --step-states PENDING RUNNING CANCEL_PENDING --output table

# Intentionally terminate idle compute only after confirming no active work:
# aws emr terminate-clusters --region "$AWS_REGION" --cluster-ids "$EMR_CLUSTER_ID"
```

**Local notebook execution:** VS Code → `notebooks/06_model_evaluation.ipynb` → Python (`data-science`) → **Restart & Run All**. The final cell must independently reconcile metrics and verify **9 nonempty diagnostic artifacts**. Do not infer this result from Ruff or connection tests alone.

**Historical EMR step identifiers may belong to different clusters.** Use their recorded cluster associations for inspections.

## 12. Chronological Engineering Milestones

| Date | Milestone | Recorded outcome |
|---|---|---|
| 2026-11-23 | NASA acquisition/provenance | Two archives, 12 source files, manifest |
| 2026-11-23 | S3 upload and idempotency | 15 uploaded, then 15 skipped |
| 2026-11-24 | Bronze processing | `s-03800773HSQNGX3PHGON` completed |
| 2026-11-24 | Bronze validation failure/recovery | Spark int-name fix; successful 12/12 rerun |
| 2026-11-24 | FD001 ML quality checks | Two runs, 9/9 each |
| 2026-11-24 | Spark MLlib training | Three successful runs; validation selected Linear Regression |
| 2026-11-24 | Official held-out evaluation | RMSE ≈31.4475, R² ≈0.4273 on 100 engines |
| 2026-11-24 | Notebook 01 EDA | Completed PDF; lifetimes, RUL and seven constant features |
| 2026-11-24 | Notebook 02 EDA | 14/14 artifacts; sensor correlations/lifecycle trends |
| 2026-11-24 | Shared S3 loader | Config + tests integrated; twice passed live S3 read |
| 2026-11-24 | Local engineering checks | 99 passed, 4 skipped; Ruff script/notebook checks passed |
| 2026-11-24 | Hydra evaluation setup | Hydra 1.3.8/OmegaConf 2.3.1; explicit YAML compose passed |
| 2026-11-24 | Architecture documentation artifacts | draw.io editable diagram and report PNG/SVG generated |
| 2026-11-24 | Notebook 06 S3/Hydra migration | Code updated and linted; execution acceptance **pending** |

## 13. Next Milestone — Finish CSC 555 Submission

1. Run Notebook 06 end-to-end against the pinned S3 experiment; verify MAE, RMSE, R² and nine diagnostic files; keep the run ID and full output.
2. Embed the actual, editable-source architecture diagram as a raster/vector figure inside the ≤5-page CSC 555 report.
3. Finalize the report with authentic data size, distributed ETL, validation/model selection methodology, model results, EDA limitations, and cost/operational tradeoffs.
4. Resolve/disclose the genuine ≥1 GB source-data shortfall and obtain any necessary instructor exception; do not manufacture scale.
5. Confirm instructor IAM access using secure credential handoff; confirm report/code submission and Git checkpoint.
6. Inspect EMR cluster state and terminate idle compute if safe; preserve artifacts in S3.

## 14. Engineering Documentation and Evidence Conventions

Each new or modified executable script should contain **Script Summary**, **Purpose**, and **Functionality**, plus accurate function-level documentation. For each milestone record the date, changed files, scope, environment, test commands, actual results, S3 prefixes/run IDs, failures and fixes, limitations, and next action.

| Evidence term | Meaning |
|---|---|
| Implemented | Code/configuration/artifact exists; no execution implied |
| Locally verified | Tests and/or static checks passed in the stated environment |
| Remotely executed | AWS job or read actually executed and observed |
| Validated | Acceptance criteria and measured outputs corroborated |
| Production-ready | Deployment, security, recovery, reliability and monitoring verified (not achieved) |

**Evidence rule:** Do not overwrite historical EMR metrics, present post-hoc test analyses as training decisions, claim automated run discovery or MLflow tracking exists, or assert report submission/cluster termination without confirmation.
