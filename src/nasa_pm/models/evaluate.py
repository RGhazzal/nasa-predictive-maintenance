
"""Purpose: Evaluate NASA C-MAPSS remaining useful life predictions.

Functionality:
    Validate regression metrics and calculate Spark MLlib evaluation
    results consistently across models and dataset partitions.
"""

from __future__ import annotations

import math

METRIC_NAMES = ("mae", "rmse", "r2")


def validate_metrics(metrics: dict[str, float]) -> None:
    """Purpose: Validate regression evaluation results.

    Functionality:
        Reject missing, nonfinite, or physically invalid metrics.
    """
    if not isinstance(metrics, dict):
        raise TypeError("metrics must be a dictionary")

    missing = set(METRIC_NAMES) - set(metrics)

    if missing:
        raise ValueError(
            f"Missing regression metrics: {sorted(missing)}"
        )

    for name in METRIC_NAMES:
        value = metrics[name]

        if isinstance(value, bool) or not isinstance(
            value, (int, float)
        ):
            raise TypeError(f"{name} must be numeric")

        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite")

        if name in {"mae", "rmse"} and value < 0:
            raise ValueError(f"{name} cannot be negative")


def evaluate_regression(
    predictions,
    *,
    label_col: str = "rul",
    prediction_col: str = "prediction",
) -> dict[str, float]:
    """Purpose: Evaluate Spark MLlib regression predictions.

    Functionality:
        Calculate MAE, RMSE, and R² from a single prediction dataset.
    """
    from pyspark.ml.evaluation import RegressionEvaluator

    metrics = {}

    for metric_name in METRIC_NAMES:
        evaluator = RegressionEvaluator(
            labelCol=label_col,
            predictionCol=prediction_col,
            metricName=metric_name,
        )

        metrics[metric_name] = float(
            evaluator.evaluate(predictions)
        )

    validate_metrics(metrics)

    return metrics
