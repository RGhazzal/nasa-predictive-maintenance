# NASA C-MAPSS Predictive Maintenance: Distributed RUL Estimation on AWS

**Israail Ghazzal | CSC 555 — Data Mining | Fall 2026 | November 24, 2026**  
**Platform:** Amazon S3, Amazon EMR, Apache Spark 4.1.1, PySpark, Spark MLlib  
**Primary experiment:** NASA C-MAPSS FD001 | **Outcome:** remaining useful life (RUL), measured in engine cycles

## 1. Introduction and Objectives

Predictive maintenance aims to estimate how much useful operating life remains before equipment failure. This project constructs an auditable data-processing and machine-learning workflow for NASA's simulated turbofan degradation data. The objectives were to (1) preserve and stage the original data in Amazon S3, (2) process and validate it using Apache Spark on Amazon EMR, (3) build and compare Spark MLlib RUL regression models without engine-level leakage, and (4) evaluate the selected model on the official held-out test engines. The engineering emphasis is on reproducible data lineage, distributed execution, verifiable quality gates, and honest model evaluation—not a deployed maintenance decision system.

## 2. Data Source, Scale, and Selection

The NASA Prognostics Center of Excellence **C-MAPSS turbofan engine degradation simulation** contains four subsets (FD001–FD004), each with complete training trajectories, truncated test trajectories, and an ordered file of official test-endpoint RUL labels. Each telemetry observation has an engine identifier, operating cycle, three operating settings, and 21 sensor readings (**26 fields**). The data were selected because their degradation sequences and external RUL labels enable a measurable, leakage-aware prognostics task.

| Subset | Train observations | Test observations | Test RUL labels |
|:--|--:|--:|--:|
| FD001 | 20,631 | 13,096 | 100 |
| FD002 | 53,759 | 33,991 | 259 |
| FD003 | 24,720 | 16,596 | 100 |
| FD004 | 61,249 | 41,214 | 248 |
| **Total** | **160,359** | **104,897** | **707** |

The 12 authentic extracted files total **44,913,306 bytes (~44.9 MB)**; the S3 Raw layer also retains two archives and a provenance manifest. **Assignment compliance limitation:** this is below the course's **1 GB minimum dataset requirement**. All four subsets were ingested and processed, but only FD001 was used for the reported ML experiment. The project does **not** claim that conversion to Parquet or duplicated records satisfies the minimum.

## 3. System Architecture and Distributed Data Processing

![Figure 1. Implemented AWS dataflow and local evaluation; editable source is maintained in the project architecture directory.](../../reports/figures/nasa_pdm_architecture.png)

*Figure 1 — Implemented dataflow. Solid arrows show processing and artifact production; dashed arrows show notebook reads and configuration. Silver/Gold persistence, production serving, and MLflow are not deployed.*

Local Python scripts acquired the archives, retained source checksums/provenance, and uploaded **15 S3 objects**. A second upload skipped all 15 unchanged objects, demonstrating idempotent ingestion. EMR **`emr-spark-8.1.0`**, running **Spark 4.1.1**, executed packaged PySpark jobs submitted as EMR Steps. The Bronze job parsed whitespace-delimited source records, applied explicit Spark schemas, and wrote **12 Snappy Parquet datasets** (`FD001`–`FD004` × `train/test/rul`) under `bronze/nasa/cmapss/`. Existing Bronze destinations use an `errorifexists` write policy to prevent silent overwrites.

A separate distributed quality gate checked column ordering and types, source/Bronze row-count agreement, numeric finiteness, positive engine IDs/cycles, nonnegative RUL, duplicate `(engine_id, cycle)` keys, and test-label cardinality. Its successful EMR run passed **12/12 datasets**, reconciling **265,963 records** with no reported invalid rows, duplicate keys, or count mismatches. A further FD001 ML-input gate passed **9/9 checks** in two EMR executions. These gates establish the tested integrity properties, **not** byte-for-byte record equality or future data stability.

## 4. Exploratory Analysis and MLlib Methodology

FD001 includes **100 complete training engine trajectories** with lifetimes from **128 to 362 cycles** (median **199**). For training engine *e* at cycle *t*, the target is `RUL(e,t) = max_training_cycle(e) − t`. The failure endpoint is used **only to derive the training target**, not as a predictor. The initial model uses all **24 operating-setting/sensor columns**, excluding `engine_id`, `cycle`, `max_cycle`, and `rul` as predictive inputs. Seven candidate inputs are constant within FD001 (`setting_3`, `sensor_1`, `sensor_5`, `sensor_10`, `sensor_16`, `sensor_18`, and `sensor_19`); they remain in the reproducible baseline rather than being retrospectively removed using test outcomes.

Executed Data Understanding and EDA notebooks verified **20,631 FD001 training observations**, **13,096 test observations**, and **100 official test RUL labels**, with no missing cells or duplicate engine-cycle keys. Complete training-engine lifetimes averaged **206.31 cycles** (median **199**, range **128–362**); training-derived observation-level RUL averaged **107.81 cycles** (median **103**). Of 24 candidate predictors, **seven were constant** and 17 varied. Across the training data, `sensor_9` and `sensor_14` were strongly correlated (**Pearson r = 0.963**), while `sensor_11` correlated negatively with training RUL (**r = −0.696**). Within complete training trajectories, `sensor_11` generally increased and `sensor_12` decreased with engine age (median within-engine Spearman ρ **+0.819** and **−0.808**, respectively). The largest unlabeled train/test standardized mean difference was **−0.468** for `sensor_11`. These descriptive findings do not demonstrate causality, prove feature importance, or establish distribution drift: complete training and truncated test trajectories differ by design. **Fourteen EDA output artifacts passed verification**, and neither exploratory analysis nor diagnostic review was used to retrospectively change the original trained models.

![Figure 2. Observed FD001 training-lifecycle sensor trends from executed EDA notebook.](../../reports/figures/fd001_eda_lifecycle_sensor_trends.png)

*Figure 2 — Standardized sensor trajectories across complete training-engine lifetimes; normalized life is used for retrospective analysis only, not as an inference-time model input.*

The MLlib workflow used a seeded (**42**) engine-disjoint train/validation partition: **84 training engines / 16 validation engines**, with one deterministic validation endpoint per validation engine sampled from **50%–85%** of its observed lifetime. A Spark `VectorAssembler` fed **Linear Regression** and **Random Forest Regression** pipelines. Validation RMSE was the **predeclared selection metric**. The selected *already-fitted* pipeline was then evaluated against one official endpoint label per held-out test engine (**100 predictions**), after selection; test labels were not used to fit models or choose a winner.

## 5. Model Evaluation, Visualizations, and Insights

| Model | Validation MAE ↓ | Validation RMSE ↓ | Validation R² ↑ |
|:--|--:|--:|--:|
| **Linear Regression (selected)** | 27.7184 | **32.0496** | **0.1337** |
| Random Forest | **26.1670** | 35.4175 | −0.0579 |

Random Forest achieved slightly lower validation MAE, but Linear Regression won on the defined RMSE criterion. On **100 official FD001 held-out endpoints**, the selected Linear Regression produced **MAE = 25.3632 cycles**, **RMSE = 31.4475 cycles**, and **R² = 0.4273**. Its average absolute error is approximately 25 operating cycles, with substantial residual uncertainty. These are **test** metrics for Linear Regression only; no official Random Forest test score is claimed. Across three completed EMR training runs, the same model was selected and the official test RMSE varied only from approximately **31.44749 to 31.44752** cycles, supporting run-to-run consistency but not bitwise reproducibility.

![Figure 3. Official FD001 held-out test: actual versus predicted RUL. Generated by the evaluation notebook from the saved S3 prediction records.](../../reports/figures/fd001_actual_vs_predicted.png)

*Figure 3 — Actual versus predicted remaining life for 100 official test endpoints; the dashed diagonal is perfect prediction. The executed Notebook 06 generated this figure and passed its artifact acceptance checks.*

The executed `06_model_evaluation.ipynb` independently recalculated MAE, RMSE and R² from the **100 saved S3 predictions**, matching the EMR metrics to **0.0001** tolerance; all **nine diagnostic outputs** passed nonempty-artifact checks. The diagnostic results reveal a substantial asymmetric error pattern: **86 overpredictions**, **14 underpredictions**, and **mean signed error +20.91 cycles** (prediction − actual). The median absolute error was **20.61 cycles**, the maximum absolute error **77.46 cycles**, and **three predictions were negative**, which is physically implausible for remaining life. Only 24/100 predictions were within 10 cycles and 48/100 within 20 cycles.

Post-hoc error stratification by **actual** RUL showed the highest band MAE at **51–100 cycles: 29.93 (n=34)**. The **0–25 cycle** band had **MAE 20.64 (n=19)** and **14/19 overpredictions**; the **26–50 cycle** band had **14/14 overpredictions** and MAE **29.22**. These are descriptive results, not inference-time decision thresholds. Overestimating remaining life can be concerning for maintenance planning, but the simulation does **not** measure realized failures, intervention consequences, or safety outcomes. The baseline is not safe for deployment on these results. The model was **not refitted on all 100 training engines**, and validation cutoff distributions differ from the official truncated test trajectories.

## 6. Engineering Challenges and Benefits of Distributed Computing

A first Bronze validator run failed because it compared Spark's canonical `int` type name against `integer`; the schema contract was corrected and a subsequent EMR run validated all 12 datasets. Separating application modules from executable scripts resolved a circular import during training integration. The project preserves EMR step identifiers, failure reports, S3 metrics, model-output directories, and versioned run IDs for diagnosis and repeatable inspection. A read-only S3 artifact loader connects saved Bronze data and experiment predictions to local notebooks; Hydra pins the evaluation run, while `.env` provides local deployment settings. Hydra was **not** used to configure the completed EMR training jobs, and those runs did not record a source revision.

EMR/Spark offered managed distributed execution, typed transformations, parallel data validation, Spark MLlib pipelines, and durable S3 handoffs across compute lifecycles. **This dataset is too small to prove a speedup or economic benefit from distributed execution**; EMR startup, infrastructure cost, and coordination overhead may outweigh parallelism for FD001. No scalability benchmark or comparison against a local single-machine runtime was performed. The benefit demonstrated is a working distributed architecture and its operational contracts, not measured superiority in throughput.

## 7. Conclusion and Future Work

The implemented system ingested authentic NASA C-MAPSS data into S3, produced and validated Bronze Parquet using Spark on EMR, trained two MLlib regressors, and evaluated the validation-selected Linear Regression on the official FD001 holdout. The resulting baseline (**test RMSE 31.4475 cycles**) is reproducible to close numerical agreement across three remote runs, while remaining a research/academic benchmark rather than a production prognostics service.

Next steps are to address the observed overprediction bias and negative predicted RUL values through a new training-only development protocol; improve leakage-resistant feature selection and temporal modeling; refit a selected design under a documented validation protocol; add persisted Silver/Gold stages, source-revision lineage, automated tests, and model tracking; and evaluate CSC 483 recurrent models separately. The **1 GB dataset requirement remains unmet** absent an approved exception or qualifying source. EMR cluster shutdown and instructor AWS access must be verified independently of this report.

**Reproducibility:** Source: `src/nasa_pm/`; execution: `scripts/train.py`, `infrastructure/aws/emr/submit_emr_job.sh`; diagnostics: `notebooks/06_model_evaluation.ipynb`; audit: `docs/project/`. S3 run: `20261124T220133Z-fb18c358`.

**Data source:** NASA Prognostics Center of Excellence, *C-MAPSS Turbofan Engine Degradation Simulation Data Set*. **Course specification:** CSC 555, Fall 2026 Final Project Requirements (P. Bondarenko).
