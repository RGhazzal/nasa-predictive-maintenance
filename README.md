# NASA Predictive Maintenance Platform

**Distributed Data Engineering · AWS EMR / Apache Spark · Spark MLlib · Remaining Useful Life (RUL) Estimation**

A reproducible research and engineering prototype that ingests NASA C-MAPSS turbofan telemetry, validates it on AWS, trains distributed regression baselines, and evaluates how well they estimate engines' **remaining useful life (RUL)**. The project combines a modular Python repository, Amazon S3, Amazon EMR, PySpark, Spark MLlib, data-quality contracts, and experiment-level evaluation artifacts.

**Current maturity:** Completed CSC 555 distributed-data and FD001 MLlib baseline; research prototype, **not a deployed maintenance decision system**. Silver/Gold persistence, deep-learning integration, MLflow, model serving, and continuous monitoring remain future work.

## 1. At a glance

| Area | Verified result |
|---|---|
| Dataset | NASA PCoE C-MAPSS, FD001–FD004; FD001 is the modeling subset |
| Source inventory | 12 extracted data files; **44,913,306 bytes** of authentic source data |
| Distributed processing | AWS EMR `emr-spark-8.1.0`, Apache Spark `4.1.1`, region `us-east-1` |
| Bronze quality | **12/12** datasets passed; **265,963** records reconciled, including test-label records |
| FD001 ML input validation | **9/9** gates passed; 100 train engines and 100 held-out test engines |
| Model comparison | Spark MLlib Linear Regression and Random Forest Regression |
| Model selection | Linear Regression, lowest validation RMSE (**32.0496 cycles**) |
| Official FD001 test | **MAE 25.3632**, **RMSE 31.4475** cycles, **R² 0.4273**, on 100 engines |
| Model diagnostics | **86 overpredictions**, **14 underpredictions**; mean signed error **+20.91 cycles** |
| Local tests | Last recorded checkpoint: **99 passed, 4 skipped** (PySpark-dependent) |

**Evaluation reference:** `20261124T220133Z-fb18c358`. The executed evaluation notebook loaded this run's predictions and report from S3, independently recomputed all three test metrics, and confirmed **nine nonempty diagnostic artifacts**. Model selection was based on training-only validation; official test labels were used for final evaluation, not tuning.

## 2. Problem and research objective

Aircraft turbofan engines produce multivariate sensor readings over successive operating cycles. In the NASA C-MAPSS simulation, training engines have complete run-to-failure histories; test engines are observed only through a truncated cycle, with an official RUL label at that endpoint.

For training engine `e` and cycle `t`, the uncapped target is:

```text
RUL(e, t) = max_training_cycle(e) - t
```

The failure cycle is used **only to construct training labels**, not as a predictor. The current baseline predicts RUL at the final observed cycle of each held-out test engine. This project assesses both predictive accuracy and **error direction**, since overestimating remaining life could be problematic in maintenance planning. No actual maintenance outcomes or costs are measured by the simulation.

## 3. Dataset and lineage

**Source:** NASA Prognostics Center of Excellence (PCoE), Commercial Modular Aero-Propulsion System Simulation (C-MAPSS).

Each train/test telemetry row has **26 columns**: `engine_id`, `cycle`, three operating settings (`setting_1`–`setting_3`), and 21 sensors (`sensor_1`–`sensor_21`). The separate official RUL files contain one label per test engine, in source order.

| Subset | Train rows | Test rows | Official test RUL labels |
|---|---:|---:|---:|
| FD001 | 20,631 | 13,096 | 100 |
| FD002 | 53,759 | 33,991 | 259 |
| FD003 | 24,720 | 16,596 | 100 |
| FD004 | 61,249 | 41,214 | 248 |
| **Total** | **160,359** | **104,897** | **707** |

**Important academic limitation:** The CSC 555 assignment specifies a **minimum 1 GB dataset**. The authentic extracted NASA source used here is **44.9 MB** and therefore **does not satisfy that requirement**. Replicating or padding the records would not make it a larger authentic source dataset. This limitation is disclosed in the final report; an instructor-approved exception has not been established in the recorded evidence.

See [Data Dictionary](docs/project/data_dictionary.md) for schema contracts, dataset semantics, and leakage constraints.

## 4. System architecture

![NASA Predictive Maintenance implemented architecture](reports/figures/nasa_pdm_architecture.png)

[Architecture documentation](docs/project/architecture.md) · [Editable draw.io diagram](docs/project/architecture/nasa_pdm_architecture.drawio)

**Implemented dataflow:**

```text
NASA C-MAPSS archives + provenance
    -> Python acquisition and idempotent S3 ingestion
    -> Amazon S3 / raw/nasa/cmapss/
    -> AWS EMR / PySpark schema parsing and conversion
    -> Amazon S3 / bronze/nasa/cmapss/ (Snappy Parquet)
    -> Bronze validation (12/12 passes)
    -> FD001 model-input validation (9/9 passes)
    -> Engine-disjoint split and training RUL targets (in memory)
    -> Spark MLlib Linear Regression / Random Forest
    -> Validation-RMSE model selection
    -> Official FD001 held-out test (100 engine endpoints)
    -> S3 run-versioned models, prediction Parquet, JSON metrics
    -> Local S3 loader + Hydra-pinned Jupyter evaluation and reports
```

Source data, transformed data, job packages, quality reports, and model artifacts are stored in S3. Local development, inspection, and reporting occur on macOS with Conda. **Persisted Silver and Gold datasets have not been implemented**; RUL derivation and feature assembly currently occur during Spark jobs. The diagram describes implemented components, not a deployed streaming or serving architecture.

## 5. Data engineering and quality controls

- **Acquisition and provenance:** Two source archives, 12 extracted data files, and provenance metadata; 15 S3 raw objects uploaded in the initial run. An unchanged rerun skipped all 15 without conflicts.
- **Bronze:** PySpark parsed whitespace-delimited NASA records, enforced types, and wrote 12 split datasets as Snappy Parquet. Successful EMR step: `s-03800773HSQNGX3PHGON`.
- **Bronze validation:** Schema/types, nonempty records, row-count reconciliation, finite numeric values, valid IDs/cycles, nonnegative RUL values, engine-cycle uniqueness, and test-label cardinality. Successful step: `s-06578511TPQM6UKGJ8OQ` (**12/12 passes**).
- **FD001 ML inputs:** **9/9** checks passed in two EMR validations, including target validity, 24 feature fields, 100 test endpoints, and disjoint training/validation engines.
- **Reprocessing safety:** Raw ingestion detects object conflicts; Bronze writes use `errorifexists`, so an existing Bronze output must not be overwritten casually.

These checks support the **defined integrity contracts**, not a claim of byte-for-byte source/Parquet value equivalence or complete production-quality data governance.

## 6. Exploratory analysis

Executed notebooks [`01_data_understanding.ipynb`](notebooks/01_data_understanding.ipynb) and [`02_exploratory_analysis.ipynb`](notebooks/02_exploratory_analysis.ipynb) examine training-engine lifetime and RUL distributions, sensor variation, feature associations, operating settings, and train-versus-test observations. In FD001:

- Mean training lifetime: **206.31 cycles**; median **199**, range **128–362**.
- Training RUL average: **107.81 cycles**; median **103**.
- Seven effectively constant inputs: `setting_3`, `sensor_1`, `sensor_5`, `sensor_10`, `sensor_16`, `sensor_18`, `sensor_19`.
- Strong observed associations included `sensor_9` versus `sensor_14` (**r ≈ 0.963**) and `sensor_11` versus derived training RUL (**r ≈ −0.696**).
- Lifecycle trends: median within-engine Spearman **ρ = +0.819** for `sensor_11` and **ρ = −0.808** for `sensor_12`.
- Largest unlabeled train/test standardized mean difference: `sensor_11` (**−0.468**).

Correlations are descriptive, not causal. Differences between complete training histories and truncated test trajectories should not automatically be interpreted as deployment drift. Notebook 02 verified **14 nonempty EDA artifacts**. These retrospective findings did not change the fixed MLlib baselines; future feature selection requires a new training-only validation protocol.

![FD001 training-lifecycle sensor trends](reports/figures/fd001_eda_lifecycle_sensor_trends.png)

## 7. Spark MLlib experiment

The FD001 baseline uses **24 telemetry predictors** (three settings and 21 sensor measurements). `engine_id`, `cycle`, derived RUL, and the maximum engine cycle are **not model predictors**. Training engines are split deterministically (seed `42`) into **84 training** and **16 validation** engines. Each validation engine contributes one simulated endpoint selected at 50%–85% of its lifetime. Models are compared using validation RMSE before the official held-out test is evaluated.

### Validation — model selection

| Model | MAE (cycles) ↓ | RMSE (cycles) ↓ | R² ↑ |
|---|---:|---:|---:|
| **Linear Regression — selected** | 27.7184 | **32.0496** | 0.1337 |
| Random Forest Regression | **26.1670** | 35.4175 | −0.0579 |

Linear Regression had the lower validation RMSE, despite Random Forest's lower validation MAE. The selected fitted model was **not refitted on all 100 training engines** before the official test.

### Official held-out test — selected Linear Regression

| Metric | Result |
|---|---:|
| Engines evaluated | 100 |
| MAE | **25.3632 cycles** |
| RMSE | **31.4475 cycles** |
| R² | **0.4273** |
| Mean signed error (`prediction - actual`) | **+20.9129 cycles** |
| Overpredicted / underpredicted engines | **86 / 14** |
| Maximum absolute error | **77.46 cycles** |
| Negative predicted RUL values | **3** |

The **51–100 actual-RUL** band had the largest measured band-level MAE (**29.93 cycles**, `n=34`). The model tends to **overestimate remaining life**, which limits its suitability for safety- or maintenance-critical use without further evaluation, constraints, and calibration. These are descriptive results on one simulated FD001 test cohort, not verified field performance.

![FD001 official test actual vs predicted RUL](reports/figures/fd001_actual_vs_predicted.png)

Three EMR training runs completed and selected the same model with near-identical test metrics. Notebook 06 independently reconciled the pinned run's saved predictions and metrics (tolerance `1e-4`) and verified nine exported diagnostics. Successful completion and artifact reads are verified; **Spark PipelineModel reload has not been independently established**.

## 8. Technology and repository layout

| Area | Tools / components |
|---|---|
| Python development | Python 3.13, Conda, modular `src/nasa_pm` package |
| Cloud storage and compute | Amazon S3, Amazon EMR, Apache Spark 4.1.1, PySpark |
| Modeling | Spark MLlib `LinearRegression`, `RandomForestRegressor`, `VectorAssembler` |
| Analytical files | Snappy Parquet, JSON metrics, CSV reports |
| Local analysis | Jupyter, pandas, PyArrow, matplotlib |
| Evaluation configuration | Hydra 1.3.8, OmegaConf 2.3.1, `configs/evaluation.yaml` |
| AWS connection | AWS CLI / Boto3, configured credential-provider chain, Git-ignored `.env` |
| Quality | pytest, Ruff, EMR quality gates |
| Source control | Git / GitHub |

```text
nasa-predictive-maintenance/
├── configs/                 # Data, features, models, pipelines, evaluation.yaml
├── data/                    # Local raw inputs and optional caches (not Git artifacts)
├── docs/
│   ├── csc555/              # Final report and course material
│   ├── csc483/              # Applied deep learning work
│   └── project/             # Architecture, data dictionary, engineering work log
├── infrastructure/aws/      # EMR orchestration and S3 utilities
├── notebooks/               # 01 understanding, 02 EDA, 06 evaluation, experiments
├── reports/                 # Figures, metrics, tables
├── scripts/                 # Download, upload, validate, train, S3 diagnostics
├── src/nasa_pm/             # Reusable ingestion, data, features, models, pipelines
├── tests/                   # Automated contract and unit tests
├── pyproject.toml
└── README.md
```

## 9. Running and verifying

### Requirements and access

Use a compatible Python environment with the dependencies declared in `pyproject.toml` / `requirements.txt`. The recorded local environment is Conda `data-science` on macOS; remote Spark execution runs on EMR, so PySpark is **not required locally** to inspect completed runs. AWS access is required for S3-backed notebooks and EMR operations.

```bash
conda activate data-science
python -m pip install -e .
python -m ruff check .
python -m ruff format --check .
python -m pytest -q
```

**Last recorded checkpoint:** 99 passed, 4 skipped. Rerunning checks may yield different counts as code changes.

### Configure AWS resources privately

Create a Git-ignored `.env` in the repository root with **resource identifiers**, not AWS access keys:

```dotenv
AWS_REGION=us-east-1
NASA_S3_BUCKET=<your-existing-bucket>
EMR_CLUSTER_ID=<your-existing-cluster-id>
# AWS_PROFILE=<optional-local-profile>
```

Authenticate separately using an authorized AWS profile, environment, or IAM role. Do not commit `.env`, cloud credentials, downloaded datasets, or session tokens.

### Read completed experiment artifacts without retraining

```bash
python scripts/test_s3_connection.py \
  --run-id 20261124T220133Z-fb18c358
```

The local S3 integration test previously loaded FD001 Bronze train `(20631, 26)`, prediction Parquet `(100, 6)`, and the matching completed experiment report. Notebook `notebooks/06_model_evaluation.ipynb` uses `configs/evaluation.yaml` to pin this run and regenerates post-hoc diagnostics; it **does not retrain**.

### Remote EMR execution (optional; incurs charges)

```bash
./infrastructure/aws/emr/submit_emr_job.sh --help
```

The job launcher supports Bronze processing, quality validation, FD001 input validation, and `train-ml`. **Do not blindly rerun Bronze against occupied S3 output prefixes**; use a planned versioned reprocessing strategy. Inspect the cluster and running steps before submitting jobs, and terminate idle resources when safe. Existing completed experiment reports and S3 artifacts can be reviewed without starting another training run.

## 10. Documentation and submission

- [CSC 555 final report](docs/csc555/final_report.md) — course-specific architecture, methodology, results, limitations, and discussion.
- [System architecture](docs/project/architecture.md) — implemented dataflow, AWS/EMR boundaries, configurations, and future design.
- [Data dictionary](docs/project/data_dictionary.md) — schema, source splits, RUL targets, and validation contracts.
- [Engineering work log](docs/project/nasa_pdm_work_log.md) — executed milestones, incidents, verification evidence, and remaining work.
- [Architecture image](reports/figures/nasa_pdm_architecture.png) — report-ready diagram; [editable source](docs/project/architecture/nasa_pdm_architecture.drawio) when included in the repository.

For an academic submission, provide the course-required PDF report, a sanitized source-code ZIP, and the GitHub repository URL. Generate a ZIP from **committed source** with `git archive` rather than packaging local caches or credentials. Instructor AWS account access, if required, must be configured separately from GitHub access.

## 11. Limitations and next steps

**Verified limits:** authentic source is below CSC 555's 1 GB requirement; FD001 modeling covers one condition/fault subset; validation uses 16 engines and simulated truncation points; the fitted model was not retrained on all training engines; the test errors show substantial overprediction; historical EMR reports have `source_revision: null`; no model reload or deployed inference monitoring has been verified.

**Future work:** persist Silver/Gold, strengthen source-to-Bronze fidelity tests, include Git commit identity and resolved configuration in new run metadata, compare approaches using new training-only validation designs, construct leakage-safe temporal windows for CSC 483, explore RNN/LSTM/GRU experiments, integrate MLflow and CI/CD, and evaluate monitoring and serving before claiming operational readiness.

---

**Academic context:** DePaul University, CSC 555 Data Mining (Fall 2026), with complementary CSC 483 Applied Deep Learning work.  
**Last updated:** November 24, 2026.  
**Project status:** Completed distributed FD001 baseline; continued engineering development.
