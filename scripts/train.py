"""
Script Summary:
    Execute the NASA C-MAPSS FD001 Spark MLlib baseline experiment.

Purpose:
    Train and evaluate reproducible Remaining Useful Life (RUL)
    regression models on AWS EMR, preserving experimental evidence
    for the CSC 555 final project.

Functionality:
    - Parse and validate experiment arguments.
    - Load FD001 Bronze training data from Amazon S3.
    - Train Linear Regression and Random Forest pipelines.
    - Compare models using engine-disjoint validation RMSE.
    - Evaluate the selected model on official test endpoints.
    - Save trained pipelines, predictions, and metrics to S3.
    - Use unique run directories to prevent artifact overwrites.
    - Attempt to save failure diagnostics if execution fails.

Inputs:
    S3 bucket, subset, output prefix, validation settings, and seed.

Outputs:
    S3 model directories, Parquet predictions, and JSON-text
    experiment reports.

Limitations:
    - Initially supports FD001 only.
    - Selected model is fitted on the training partition,
      not retrained using all available training engines.
    - Spark training must execute on AWS EMR.
"""

from __future__ import annotations

import argparse
import json
import os
import traceback
from datetime import datetime, timezone
from uuid import uuid4

from nasa_pm.data.loader import (
    load_bronze,
    load_labeled_test_endpoints,
)
from nasa_pm.models.evaluate import evaluate_regression
from nasa_pm.models.train import (
    train_baselines,
    validate_training_config,
)
from nasa_pm.utils.logging import status


def build_parser() -> argparse.ArgumentParser:
    """Create the experiment command-line interface.

    Purpose:
        Make experiment settings explicit and reproducible.

    Functionality:
        Define AWS storage, dataset, partition, and random seed
        arguments without importing or starting PySpark.
    """
    parser = argparse.ArgumentParser(
        description="Train NASA C-MAPSS Spark MLlib baselines on AWS EMR"
    )

    parser.add_argument(
        "--bucket",
        default=os.getenv("NASA_S3_BUCKET"),
        help="Existing Amazon S3 bucket containing NASA data",
    )
    parser.add_argument(
        "--subset",
        choices=("FD001",),
        default="FD001",
        help="NASA dataset subset (currently FD001 only)",
    )
    parser.add_argument(
        "--output-prefix",
        default="artifacts/models/csc555",
        help="S3 key prefix for unique experiment artifacts",
    )
    parser.add_argument(
        "--validation-fraction",
        type=float,
        default=0.2,
        help="Requested validation fraction of engine IDs",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic partition and model seed",
    )
    parser.add_argument(
        "--min-cutoff-percent",
        type=int,
        default=50,
        help="Minimum validation trajectory cutoff percentage",
    )
    parser.add_argument(
        "--max-cutoff-percent",
        type=int,
        default=85,
        help="Maximum validation trajectory cutoff percentage",
    )
    parser.add_argument(
        "--source-revision",
        default=None,
        help="Optional Git commit hash for experiment provenance",
    )

    return parser


def validate_arguments(args: argparse.Namespace) -> None:
    """Check experiment settings before allocating Spark resources.

    Purpose:
        Avoid unnecessary AWS job failures from invalid inputs.

    Functionality:
        Check S3 arguments and delegate training parameter
        checks to the shared model-training module.
    """
    if not isinstance(args.bucket, str) or not args.bucket.strip():
        raise ValueError("--bucket must specify an existing S3 bucket")

    if not isinstance(args.output_prefix, str):
        raise TypeError("--output-prefix must be a string")

    prefix = args.output_prefix.strip("/")
    if not prefix or prefix in (".", ".."):
        raise ValueError("--output-prefix must be a nonempty S3 key prefix")

    if any(part in ("", ".", "..") for part in prefix.split("/")):
        raise ValueError("--output-prefix contains an invalid path component")

    validate_training_config(
        validation_fraction=args.validation_fraction,
        seed=args.seed,
        min_cutoff_percent=args.min_cutoff_percent,
        max_cutoff_percent=args.max_cutoff_percent,
    )


def write_json_report(spark, path: str, report: dict) -> None:
    """Write machine-readable experiment evidence to S3.

    Purpose:
        Preserve a structured report for audit and report generation.

    Functionality:
        Serialize JSON and write a single Spark text part
        under the requested S3 directory.

    Notes:
        Spark creates a directory containing a part file and
        completion marker; it does not create one named JSON object.
    """
    payload = json.dumps(report, sort_keys=True, allow_nan=False)

    frame = spark.createDataFrame(
        [(payload,)],
        schema=["value"],
    )

    frame.coalesce(1).write.mode("errorifexists").text(path)


def run_experiment(spark, args: argparse.Namespace, run_path: str) -> dict:
    """Train models and persist official test evaluation artifacts.

    Purpose:
        Produce a complete CSC 555 MLlib regression experiment
        using the previously validated FD001 data contracts.

    Functionality:
        Load data, fit models, select using validation RMSE,
        evaluate held-out test endpoints, and save results.

    Returns:
        Experiment metadata and measured evaluation metrics.
    """
    from pyspark.sql import functions as F

    status("INFO", f"Loading {args.subset} Bronze training data")

    training_data = load_bronze(
        spark,
        args.bucket,
        args.subset,
        "train",
    )

    status("INFO", "Training Linear Regression and Random Forest")

    result = train_baselines(
        training_data,
        validation_fraction=args.validation_fraction,
        seed=args.seed,
        min_cutoff_percent=args.min_cutoff_percent,
        max_cutoff_percent=args.max_cutoff_percent,
    )

    selected_name = result["selected_model"]
    selected_model = result["models"][selected_name]

    status("SUCCESS", f"Selected model: {selected_name}")
    status("INFO", "Loading official FD001 test endpoints")

    test_data = load_labeled_test_endpoints(
        spark,
        args.bucket,
        args.subset,
    )

    test_count = test_data.count()

    if test_count != 100:
        raise ValueError(f"FD001 official test endpoints: expected 100, found {test_count}")

    predictions = selected_model.transform(test_data)

    test_metrics = evaluate_regression(
        predictions,
        label_col="rul",
        prediction_col="prediction",
    )

    prediction_records = (
        predictions.select(
            "engine_id",
            "cycle",
            "rul",
            "prediction",
        )
        .withColumn(
            "error",
            F.col("prediction") - F.col("rul"),
        )
        .withColumn(
            "absolute_error",
            F.abs(F.col("error")),
        )
    )

    status("INFO", "Saving trained Spark MLlib pipelines")

    model_paths = {}

    for model_name, model in result["models"].items():
        model_path = f"{run_path}/models/{model_name}"
        model.write().save(model_path)
        model_paths[model_name] = model_path

    predictions_path = f"{run_path}/predictions/test"

    status("INFO", "Saving held-out test predictions")

    prediction_records.write.mode("errorifexists").parquet(predictions_path)

    report = {
        "status": "completed",
        "dataset": "NASA C-MAPSS",
        "subset": args.subset,
        "bucket": args.bucket,
        "source_revision": args.source_revision,
        "bronze_train_path": (f"s3://{args.bucket}/bronze/nasa/cmapss/{args.subset}/train"),
        "run_path": run_path,
        "validation_fraction": args.validation_fraction,
        "seed": args.seed,
        "cutoff_percent_range": [
            args.min_cutoff_percent,
            args.max_cutoff_percent,
        ],
        "training_engines": result["training_engines"],
        "validation_engines": result["validation_engines"],
        "validation_endpoints": result["validation_endpoints"],
        "selection_metric": "validation_rmse",
        "validation_metrics": result["validation_metrics"],
        "selected_model": selected_name,
        "official_test_metrics": test_metrics,
        "official_test_endpoints": test_count,
        "model_paths": model_paths,
        "test_predictions_path": predictions_path,
        "evaluation_note": (
            "Selected pipeline was fitted on the training "
            "engine partition. Validation cutoff points are "
            "simulated pre-failure observations; official test "
            "labels were not used for model selection."
        ),
    }

    report_path = f"{run_path}/reports/metrics"

    write_json_report(spark, report_path, report)

    status("SUCCESS", f"Metrics: {report_path}")
    status("SUCCESS", f"Predictions: {predictions_path}")

    return report


def main() -> None:
    """Execute the distributed experiment with failure reporting.

    Purpose:
        Provide one clear entry point for EMR spark-submit.

    Functionality:
        Parse arguments, start Spark, create a unique run ID,
        execute the experiment, report results, and stop Spark.
    """
    args = build_parser().parse_args()
    validate_arguments(args)

    from pyspark.sql import SparkSession

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]

    run_path = f"s3://{args.bucket}/{args.output_prefix.strip('/')}/{args.subset}/{run_id}"

    status("INFO", f"Experiment run: {run_id}")

    spark = SparkSession.builder.appName(
        f"nasa-cmapss-ml-training-{args.subset.lower()}"
    ).getOrCreate()

    try:
        report = run_experiment(spark, args, run_path)

        status(
            "SUCCESS",
            "Official test metrics: " + json.dumps(report["official_test_metrics"]),
        )

    except Exception as error:
        status("ERROR", f"MLlib experiment failed: {error}")

        failure_report = {
            "status": "failed",
            "run_path": run_path,
            "error_type": type(error).__name__,
            "error_message": str(error),
            "traceback": traceback.format_exc(),
        }

        try:
            write_json_report(
                spark,
                f"{run_path}/reports/failure",
                failure_report,
            )
        except Exception as report_error:  # noqa: BLE001
            status(
                "ERROR",
                f"Could not persist failure report: {report_error}",
            )

        raise

    finally:
        spark.stop()


if __name__ == "__main__":
    main()
