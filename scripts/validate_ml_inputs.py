
"""Purpose: Validate NASA FD001 machine learning inputs on AWS EMR.

Functionality:
    Verify RUL labels, feature integrity, engine-level training/validation
    separation, and official test-label alignment.

    Persist a machine-readable JSON report to Amazon S3 and fail the
    EMR step when any required validation fails.

Execution:
    spark-submit scripts/validate_ml_inputs.py --bucket BUCKET_NAME
"""

from __future__ import annotations

import argparse
import json
import traceback
from datetime import datetime, timezone
from uuid import uuid4

from nasa_pm.data.loader import (
    load_bronze,
    load_labeled_test_endpoints,
)
from nasa_pm.features.engineering import (
    FEATURE_COLUMNS,
    add_training_rul,
    split_training_engines,
    validate_feature_contract,
)

# ---------------------------------------------------------
# 1. Dataset configuration
# ---------------------------------------------------------

SUBSET = "FD001"

EXPECTED_TRAIN_ROWS = 20_631
EXPECTED_TEST_ROWS = 13_096

EXPECTED_TRAIN_ENGINES = 100
EXPECTED_TEST_ENGINES = 100

VALIDATION_FRACTION = 0.20
RANDOM_SEED = 42

DEFAULT_REPORT_PREFIX = "reports/quality/ml-inputs"


# ---------------------------------------------------------
# 2. Report helpers
# ---------------------------------------------------------

def summarize_checks(results: list[dict]) -> dict:
    """Purpose: Summarize ML input validation results.

    Functionality:
        Count passing and failing checks and produce a consistent
        machine-readable result structure.
    """
    passed_count = sum(
        item["passed"] for item in results
    )

    failed_count = sum(
        not item["passed"] for item in results
    )

    return {
        "subset": SUBSET,
        "passed": failed_count == 0 and bool(results),
        "checks_passed": passed_count,
        "checks_failed": failed_count,
        "checks": results,
    }


def record_check(
    results: list[dict],
    name: str,
    passed: bool,
    details: dict,
) -> None:
    """Purpose: Record an individual quality check.

    Functionality:
        Append a structured result and display its status
        in the EMR application logs.
    """
    result = {
        "check": name,
        "passed": bool(passed),
        "details": details,
    }

    results.append(result)

    status = "PASS" if passed else "FAIL"

    print(
        f"[{status}] {name}: {details}",
        flush=True,
    )


# ---------------------------------------------------------
# 3. Validate feature values
# ---------------------------------------------------------

def validate_feature_values(
    frame,
    *,
    name: str,
    results: list[dict],
) -> None:
    """Purpose: Validate numerical feature integrity.

    Functionality:
        Reject records containing null, NaN, or infinite
        values in model feature columns.
    """
    from pyspark.sql import functions as F

    invalid_condition = None

    for column in FEATURE_COLUMNS:
        value = F.col(column)

        condition = (
            value.isNull()
            | F.isnan(value)
            | (F.abs(value) == float("inf"))
        )

        invalid_condition = (
            condition
            if invalid_condition is None
            else invalid_condition | condition
        )

    invalid_count = frame.filter(
        invalid_condition
    ).count()

    record_check(
        results,
        f"{name}_feature_integrity",
        invalid_count == 0,
        {
            "invalid_rows": invalid_count,
            "feature_count": len(FEATURE_COLUMNS),
        },
    )


# ---------------------------------------------------------
# 4. Validate FD001 machine learning inputs
# ---------------------------------------------------------

def validate_inputs(spark, bucket: str) -> dict:
    """Purpose: Verify FD001 readiness for Spark MLlib.

    Functionality:
        Validate Bronze datasets, model feature contracts,
        RUL targets, engine-level partitions, and official
        test labels.

    Returns:
        Dictionary containing the overall validation result
        and individual quality-check evidence.
    """
    from pyspark.sql import functions as F

    results: list[dict] = []

    # -----------------------------------------------------
    # 4.1. Validate feature configuration
    # -----------------------------------------------------

    print(
        "\n[INFO] Validating feature contract",
        flush=True,
    )

    validate_feature_contract()

    record_check(
        results,
        "feature_contract",
        len(FEATURE_COLUMNS) == 24,
        {
            "expected_features": 24,
            "actual_features": len(FEATURE_COLUMNS),
        },
    )

    # -----------------------------------------------------
    # 4.2. Load Bronze datasets
    # -----------------------------------------------------

    print(
        "\n[INFO] Loading FD001 Bronze datasets",
        flush=True,
    )

    train = load_bronze(
        spark,
        bucket,
        SUBSET,
        "train",
    )

    test = load_bronze(
        spark,
        bucket,
        SUBSET,
        "test",
    )

    train_rows = train.count()
    test_rows = test.count()

    train_engines = (
        train.select("engine_id")
        .distinct()
        .count()
    )

    test_engines = (
        test.select("engine_id")
        .distinct()
        .count()
    )

    # -----------------------------------------------------
    # 4.3. Verify row counts
    # -----------------------------------------------------

    record_check(
        results,
        "bronze_row_counts",
        (
            train_rows == EXPECTED_TRAIN_ROWS
            and test_rows == EXPECTED_TEST_ROWS
        ),
        {
            "expected_train_rows": EXPECTED_TRAIN_ROWS,
            "actual_train_rows": train_rows,
            "expected_test_rows": EXPECTED_TEST_ROWS,
            "actual_test_rows": test_rows,
        },
    )

    # -----------------------------------------------------
    # 4.4. Verify engine counts
    # -----------------------------------------------------

    record_check(
        results,
        "engine_counts",
        (
            train_engines == EXPECTED_TRAIN_ENGINES
            and test_engines == EXPECTED_TEST_ENGINES
        ),
        {
            "expected_train_engines": EXPECTED_TRAIN_ENGINES,
            "actual_train_engines": train_engines,
            "expected_test_engines": EXPECTED_TEST_ENGINES,
            "actual_test_engines": test_engines,
        },
    )

    # -----------------------------------------------------
    # 4.5. Verify feature schema
    # -----------------------------------------------------

    required_features = set(FEATURE_COLUMNS)

    train_missing = sorted(
        required_features - set(train.columns)
    )

    test_missing = sorted(
        required_features - set(test.columns)
    )

    feature_schema_passed = (
        not train_missing
        and not test_missing
    )

    record_check(
        results,
        "feature_schema",
        feature_schema_passed,
        {
            "required_feature_count": len(FEATURE_COLUMNS),
            "train_missing": train_missing,
            "test_missing": test_missing,
        },
    )

    if not feature_schema_passed:
        print(
            "[ERROR] Required features are missing",
            flush=True,
        )

        return summarize_checks(results)

    # -----------------------------------------------------
    # 4.6. Verify numerical feature integrity
    # -----------------------------------------------------

    print(
        "\n[INFO] Validating numerical feature values",
        flush=True,
    )

    validate_feature_values(
        train,
        name="train",
        results=results,
    )

    validate_feature_values(
        test,
        name="test",
        results=results,
    )

    # -----------------------------------------------------
    # 4.7. Generate and validate training RUL
    # -----------------------------------------------------

    print(
        "\n[INFO] Generating supervised RUL targets",
        flush=True,
    )

    labeled_train = add_training_rul(train)

    invalid_rul = labeled_train.filter(
        F.col("rul").isNull()
        | F.isnan(F.col("rul"))
        | (F.col("rul") < 0)
        | (F.abs(F.col("rul")) == float("inf"))
    ).count()

    failure_endpoints = labeled_train.filter(
        F.col("rul") == 0
    ).count()

    record_check(
        results,
        "training_rul",
        (
            invalid_rul == 0
            and failure_endpoints == train_engines
        ),
        {
            "invalid_rul_rows": invalid_rul,
            "zero_rul_endpoints": failure_endpoints,
            "expected_failure_endpoints": train_engines,
        },
    )

    # -----------------------------------------------------
    # 4.8. Validate engine-level partitions
    # -----------------------------------------------------

    print(
        "\n[INFO] Validating engine-level split",
        flush=True,
    )

    training, validation = split_training_engines(
        labeled_train,
        validation_fraction=VALIDATION_FRACTION,
        seed=RANDOM_SEED,
    )

    training_ids = (
        training.select("engine_id")
        .distinct()
    )

    validation_ids = (
        validation.select("engine_id")
        .distinct()
    )

    training_count = training_ids.count()
    validation_count = validation_ids.count()

    overlap = training_ids.join(
        validation_ids,
        on="engine_id",
        how="inner",
    ).count()

    partition_passed = (
        training_count > 0
        and validation_count > 0
        and overlap == 0
        and (
            training_count + validation_count
            == train_engines
        )
    )

    record_check(
        results,
        "engine_partition_integrity",
        partition_passed,
        {
            "training_engines": training_count,
            "validation_engines": validation_count,
            "overlapping_engines": overlap,
            "total_engines": train_engines,
            "validation_fraction": VALIDATION_FRACTION,
            "random_seed": RANDOM_SEED,
        },
    )

    # -----------------------------------------------------
    # 4.9. Validate official test-label alignment
    # -----------------------------------------------------

    print(
        "\n[INFO] Aligning official test RUL labels",
        flush=True,
    )

    endpoints = load_labeled_test_endpoints(
        spark,
        bucket,
        SUBSET,
    )

    endpoint_count = endpoints.count()

    unique_endpoints = (
        endpoints.select("engine_id")
        .distinct()
        .count()
    )

    invalid_test_rul = endpoints.filter(
        F.col("rul").isNull()
        | F.isnan(F.col("rul"))
        | (F.col("rul") < 0)
        | (F.abs(F.col("rul")) == float("inf"))
    ).count()

    alignment_passed = (
        endpoint_count == EXPECTED_TEST_ENGINES
        and unique_endpoints == EXPECTED_TEST_ENGINES
        and invalid_test_rul == 0
    )

    record_check(
        results,
        "official_test_alignment",
        alignment_passed,
        {
            "expected_test_endpoints": EXPECTED_TEST_ENGINES,
            "actual_test_endpoints": endpoint_count,
            "unique_engines": unique_endpoints,
            "invalid_rul_labels": invalid_test_rul,
        },
    )

    # -----------------------------------------------------
    # 4.10. Generate final summary
    # -----------------------------------------------------

    return summarize_checks(results)


# ---------------------------------------------------------
# 5. Execute validation and persist evidence
# ---------------------------------------------------------

def main() -> None:
    """Purpose: Execute the EMR machine learning input-quality gate.

    Functionality:
        Initialize Spark, validate the FD001 dataset, write a
        timestamped JSON report to S3, and fail the EMR step
        when any required check fails.
    """
    parser = argparse.ArgumentParser(
        description="Validate NASA FD001 ML inputs"
    )

    parser.add_argument(
        "--bucket",
        required=True,
    )

    parser.add_argument(
        "--report-prefix",
        default=DEFAULT_REPORT_PREFIX,
    )

    args = parser.parse_args()

    from pyspark.sql import SparkSession

    spark = (
        SparkSession.builder
        .appName("nasa-cmapss-ml-input-validation")
        .getOrCreate()
    )

    # -----------------------------------------------------
    # 5.1. Generate unique execution identifier
    # -----------------------------------------------------

    run_id = (
        datetime.now(timezone.utc).strftime(
            "%Y%m%dT%H%M%SZ"
        )
        + "-"
        + uuid4().hex[:8]
    )

    report_path = (
        f"s3://{args.bucket}/"
        f"{args.report_prefix.strip('/')}/{run_id}"
    )

    report = {
        "run_id": run_id,
        "job": "validate-ml-inputs",
        "subset": SUBSET,
        "passed": False,
        "checks_passed": 0,
        "checks_failed": 0,
        "checks": [],
    }

    # -----------------------------------------------------
    # 5.2. Run quality checks
    # -----------------------------------------------------

    try:
        try:
            report.update(
                validate_inputs(
                    spark,
                    args.bucket,
                )
            )

        except Exception as exc:  # noqa: BLE001
            # Purpose: Capture unexpected validation failures.
            # Functionality: Preserve diagnostic evidence before
            # failing the EMR step.
            report["passed"] = False
            report["error"] = str(exc)
            report["traceback"] = traceback.format_exc()

            print(
                f"[ERROR] ML input validation: {exc}",
                flush=True,
            )

        # -------------------------------------------------
        # 5.3. Persist machine-readable report
        # -------------------------------------------------

        payload = json.dumps(
            report,
            sort_keys=True,
            allow_nan=False,
        )

        (
            spark.createDataFrame(
                [(payload,)],
                ["value"],
            )
            .coalesce(1)
            .write.mode("errorifexists")
            .text(report_path)
        )

        print(
            f"[INFO] Validation report: {report_path}",
            flush=True,
        )

        # -------------------------------------------------
        # 5.4. Enforce fail-closed behavior
        # -------------------------------------------------

        if not report["passed"]:
            print(
                "[FAIL] FD001 ML input quality gate failed",
                flush=True,
            )

            raise RuntimeError(
                "FD001 ML input validation failed"
            )

        print(
            "[SUCCESS] FD001 ML inputs validated",
            flush=True,
        )

        print(
            f"[SUCCESS] Checks passed: {report['checks_passed']}",
            flush=True,
        )

    finally:
        spark.stop()


if __name__ == "__main__":
    main()
