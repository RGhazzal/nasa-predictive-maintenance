"""
Script Summary:
    Implement reproducible Spark MLlib training and validation
    for NASA C-MAPSS Remaining Useful Life (RUL) prediction.

Purpose:
    Establish baseline predictive maintenance models using
    engine-level data separation to reduce data leakage and
    support defensible model comparison.

Functionality:
    - Validate experiment settings before distributed execution.
    - Generate supervised RUL training targets.
    - Partition complete engine trajectories by engine identifier.
    - Select deterministic pre-failure validation observations.
    - Fit Linear Regression and Random Forest pipelines.
    - Evaluate models using MAE, RMSE, and R².
    - Select the best model using validation RMSE.

Execution Environment:
    Local Python for configuration validation.
    AWS EMR / Apache Spark for distributed training.

Limitations:
    - Official NASA test labels are excluded from this module.
    - Model artifact persistence belongs to the entry-point script.
    - Validation cutoffs are controlled simulated observations.
"""

from __future__ import annotations

import math
from typing import Any

from nasa_pm.features.engineering import (
    FEATURE_COLUMNS,
    add_training_rul,
    split_training_engines,
    validate_feature_contract,
)
from nasa_pm.models.baseline import (
    create_linear_regression,
    create_random_forest,
)
from nasa_pm.models.evaluate import evaluate_regression


def validate_training_config(
    validation_fraction: float = 0.2,
    seed: int = 42,
    min_cutoff_percent: int = 50,
    max_cutoff_percent: int = 85,
) -> None:
    """Validate model-training configuration before execution.

    Purpose:
        Prevent invalid experiment settings from reaching
        distributed Spark workloads.

    Functionality:
        - Validate numeric and integer argument types.
        - Reject nonfinite validation fractions.
        - Enforce valid train/validation fractions.
        - Validate the random seed and cutoff percentages.

    Raises:
        TypeError:
            An argument has an unsupported Python type.
        ValueError:
            An argument is outside its accepted range.
    """
    if isinstance(validation_fraction, bool) or not isinstance(validation_fraction, (int, float)):
        raise TypeError("validation_fraction must be numeric")

    if not math.isfinite(validation_fraction):
        raise ValueError("validation_fraction must be finite")

    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1")

    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer")

    for name, value in (
        ("min_cutoff_percent", min_cutoff_percent),
        ("max_cutoff_percent", max_cutoff_percent),
    ):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name} must be an integer")

    if not 0 < min_cutoff_percent <= max_cutoff_percent < 100:
        raise ValueError("Cutoff percentages must satisfy 0 < min <= max < 100")


def select_validation_endpoints(
    validation_frame: Any,
    seed: int = 42,
    min_cutoff_percent: int = 50,
    max_cutoff_percent: int = 85,
) -> Any:
    """Select one deterministic pre-failure observation per engine.

    Purpose:
        Avoid evaluating validation engines only at their
        final failure cycles, where every RUL equals zero.

    Functionality:
        - Determine the maximum observed cycle per engine.
        - Generate deterministic cutoff percentages.
        - Calculate pre-failure cutoff cycles.
        - Retain one observation per validation engine.

    Args:
        validation_frame:
            Spark DataFrame containing labeled engine trajectories.
        seed:
            Deterministic hash seed.
        min_cutoff_percent:
            Minimum trajectory cutoff percentage.
        max_cutoff_percent:
            Maximum trajectory cutoff percentage.

    Returns:
        Spark DataFrame containing selected validation endpoints.

    Limitations:
        Cutoffs are derived from complete validation trajectories
        and may differ from official NASA test truncation points.
    """
    validate_training_config(
        seed=seed,
        min_cutoff_percent=min_cutoff_percent,
        max_cutoff_percent=max_cutoff_percent,
    )

    from pyspark.sql import functions as F

    engine_lengths = validation_frame.groupBy("engine_id").agg(F.max("cycle").alias("_max_cycle"))

    if engine_lengths.filter(F.col("_max_cycle") < 2).limit(1).count():
        raise ValueError("Validation engines must have at least two operating cycles")

    percent_span = max_cutoff_percent - min_cutoff_percent + 1

    endpoints = (
        engine_lengths.withColumn(
            "_cutoff_percent",
            F.lit(min_cutoff_percent)
            + F.pmod(
                F.xxhash64(
                    F.col("engine_id"),
                    F.lit(seed),
                ),
                F.lit(percent_span),
            ),
        )
        .withColumn(
            "_cutoff_cycle",
            F.greatest(
                F.lit(1),
                F.least(
                    F.col("_max_cycle") - F.lit(1),
                    F.floor(F.col("_max_cycle") * F.col("_cutoff_percent") / F.lit(100)).cast(
                        "int"
                    ),
                ),
            ),
        )
        .select(
            "engine_id",
            F.col("_cutoff_cycle").alias("cycle"),
        )
    )

    return validation_frame.join(
        endpoints,
        on=["engine_id", "cycle"],
        how="inner",
    )


def train_baselines(
    bronze_train_frame: Any,
    validation_fraction: float = 0.2,
    seed: int = 42,
    min_cutoff_percent: int = 50,
    max_cutoff_percent: int = 85,
) -> dict[str, Any]:
    """Train and compare Spark MLlib regression baselines.

    Purpose:
        Establish reproducible RUL prediction baselines using
        engine-disjoint training and validation datasets.

    Functionality:
        1. Validate experiment and feature contracts.
        2. Generate supervised training RUL targets.
        3. Separate training and validation engine identities.
        4. Check for partition overlap.
        5. Select pre-failure validation endpoints.
        6. Assemble numeric model features.
        7. Fit Linear Regression and Random Forest.
        8. Evaluate validation MAE, RMSE, and R².
        9. Select the model with the lowest validation RMSE.

    Args:
        bronze_train_frame:
            Spark DataFrame containing Bronze training telemetry.
        validation_fraction:
            Requested validation engine fraction.
        seed:
            Reproducible partition and estimator seed.
        min_cutoff_percent:
            Minimum validation trajectory cutoff.
        max_cutoff_percent:
            Maximum validation trajectory cutoff.

    Returns:
        Dictionary containing fitted pipelines, validation
        metrics, selected model, and engine counts.

    Limitations:
        This module does not evaluate official test data or
        persist experiment artifacts.
    """
    validate_training_config(
        validation_fraction=validation_fraction,
        seed=seed,
        min_cutoff_percent=min_cutoff_percent,
        max_cutoff_percent=max_cutoff_percent,
    )

    validate_feature_contract()

    from pyspark.ml import Pipeline
    from pyspark.ml.feature import VectorAssembler
    from pyspark.sql import functions as F

    labeled_frame = add_training_rul(bronze_train_frame)

    train_frame, validation_frame = split_training_engines(
        labeled_frame,
        validation_fraction=validation_fraction,
        seed=seed,
    )

    train_engine_ids = train_frame.select("engine_id").distinct()

    validation_engine_ids = validation_frame.select("engine_id").distinct()

    train_engine_count = train_engine_ids.count()
    validation_engine_count = validation_engine_ids.count()

    if train_engine_count == 0 or validation_engine_count == 0:
        raise ValueError("Training and validation partitions must be nonempty")

    overlap_count = train_engine_ids.join(
        validation_engine_ids,
        on="engine_id",
        how="inner",
    ).count()

    if overlap_count != 0:
        raise ValueError("Engine leakage detected between partitions")

    validation_endpoints = select_validation_endpoints(
        validation_frame,
        seed=seed,
        min_cutoff_percent=min_cutoff_percent,
        max_cutoff_percent=max_cutoff_percent,
    )

    endpoint_count = validation_endpoints.count()

    if endpoint_count != validation_engine_count:
        raise ValueError("Expected exactly one validation endpoint per engine")

    if validation_endpoints.filter(F.col("rul") <= 0).limit(1).count():
        raise ValueError("Validation endpoints must precede failure")

    assembler = VectorAssembler(
        inputCols=list(FEATURE_COLUMNS),
        outputCol="features",
        handleInvalid="error",
    )

    estimators = {
        "linear_regression": create_linear_regression(),
        "random_forest": create_random_forest(seed=seed),
    }

    fitted_models: dict[str, Any] = {}
    validation_metrics: dict[str, dict[str, float]] = {}

    for model_name, estimator in estimators.items():
        pipeline = Pipeline(
            stages=[
                assembler,
                estimator,
            ]
        )

        fitted_model = pipeline.fit(train_frame)

        predictions = fitted_model.transform(validation_endpoints)

        metrics = evaluate_regression(
            predictions,
            label_col="rul",
            prediction_col="prediction",
        )

        fitted_models[model_name] = fitted_model
        validation_metrics[model_name] = metrics

    selected_model_name = min(
        validation_metrics,
        key=lambda name: (
            validation_metrics[name]["rmse"],
            validation_metrics[name]["mae"],
            name,
        ),
    )

    return {
        "selected_model": selected_model_name,
        "models": fitted_models,
        "validation_metrics": validation_metrics,
        "training_engines": train_engine_count,
        "validation_engines": validation_engine_count,
        "validation_endpoints": endpoint_count,
        "validation_fraction": validation_fraction,
        "seed": seed,
        "cutoff_percent_range": [
            min_cutoff_percent,
            max_cutoff_percent,
        ],
    }
