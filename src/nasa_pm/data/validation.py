"""Purpose: Audit NASA C-MAPSS Bronze datasets before Silver promotion.
Functionality: Check schemas, record completeness, nulls, numeric integrity, and engine cycles.
"""

from __future__ import annotations

from nasa_pm.data.preprocessing import RUL_COLUMNS, SPLITS, SUBSETS, TELEMETRY_COLUMNS


def expected_columns(split: str) -> tuple[str, ...]:
    """Purpose: Define the data contract. Functionality: Return the expected ordered fields."""
    if split not in SPLITS:
        raise ValueError(f"Unsupported split: {split}")
    return RUL_COLUMNS if split == "RUL" else TELEMETRY_COLUMNS


def schema_issues(fields: list[tuple[str, str]], split: str) -> list[str]:
    """Purpose: Verify Parquet schema. Functionality: Report names, order, and types mismatches."""
    names = expected_columns(split)
    required = [(name, "int" if name in ("engine_id", "cycle") else "double") for name in names]
    if fields == required:
        return []
    return [f"Schema mismatch: expected {required}; received {fields}"]


def validate_dataset(
    spark,
    bucket: str,
    subset: str,
    split: str,
    *,
    raw_prefix: str = "raw/nasa/cmapss/extracted",
    bronze_prefix: str = "bronze/nasa/cmapss",
) -> dict:
    """Purpose: Audit one dataset. Functionality: Reconcile raw records and test Parquet integrity."""
    from pyspark.sql import functions as F

    if subset not in SUBSETS:
        raise ValueError(f"Unsupported subset: {subset}")
    expected_columns(split)
    if not bucket or not raw_prefix.strip("/") or not bronze_prefix.strip("/"):
        raise ValueError("Bucket and prefixes must not be empty")

    source = f"s3://{bucket}/{raw_prefix.strip('/')}/{split}_{subset}.txt"
    target = f"s3://{bucket}/{bronze_prefix.strip('/')}/{subset}/{split.lower()}"
    raw_count = spark.read.text(source).filter(F.length(F.trim(F.col("value"))) > 0).count()
    frame = spark.read.parquet(target)
    bronze_count = frame.count()
    errors = schema_issues(
        [(f.name, f.dataType.simpleString()) for f in frame.schema.fields], split
    )
    if raw_count != bronze_count:
        errors.append(f"Row count mismatch: raw={raw_count}, bronze={bronze_count}")
    if bronze_count == 0:
        errors.append("Dataset is empty")

    available = set(frame.columns)
    expected = set(expected_columns(split))
    if available == expected:
        invalid_any = None
        for name in expected_columns(split):
            col = F.col(name)
            bad = col.isNull()
            if name not in ("engine_id", "cycle"):
                bad = bad | F.isnan(col) | (F.abs(col) == F.lit(float("inf")))
            if name in ("engine_id", "cycle"):
                bad = bad | (col <= 0)
            if name == "rul":
                bad = bad | (col < 0)
            invalid_any = bad if invalid_any is None else invalid_any | bad
        invalid_count = frame.filter(invalid_any).count()
        if invalid_count:
            errors.append(f"Invalid/null/non-finite records: {invalid_count}")
        if split != "RUL":
            dup_count = (
                frame.groupBy("engine_id", "cycle").count().filter(F.col("count") > 1).count()
            )
            if dup_count:
                errors.append(f"Duplicate engine-cycle keys: {dup_count}")
    else:
        invalid_count = None
        dup_count = None

    return {
        "subset": subset,
        "split": split.lower(),
        "raw_rows": raw_count,
        "bronze_rows": bronze_count,
        "invalid_rows": invalid_count,
        "duplicate_keys": dup_count if split != "RUL" else None,
        "source": source,
        "destination": target,
        "passed": not errors,
        "errors": errors,
    }


def validate_all(spark, bucket: str, **kwargs) -> dict:
    """Purpose: Audit all NASA Bronze outputs. Functionality: Produce a fail-closed quality report."""
    from nasa_pm.utils.logging import Progress, status

    progress = Progress(total=len(SUBSETS) * len(SPLITS), label="Bronze validation")
    results = []
    for subset in SUBSETS:
        for split in SPLITS:
            result = validate_dataset(spark, bucket, subset, split, **kwargs)
            results.append(result)
            status(
                "SUCCESS" if result["passed"] else "ERROR",
                f"{subset}/{split.lower()} raw={result['raw_rows']} bronze={result['bronze_rows']}",
            )
            progress.advance(f"{subset}/{split.lower()} checked")

    # NASA's test RUL file provides one final-life offset per test engine.
    for subset in SUBSETS:
        test = next(r for r in results if r["subset"] == subset and r["split"] == "test")
        rul = next(r for r in results if r["subset"] == subset and r["split"] == "rul")
        if test["passed"] and rul["passed"]:
            path = test["destination"]
            engine_count = spark.read.parquet(path).select("engine_id").distinct().count()
            if engine_count != rul["bronze_rows"]:
                rul["errors"].append(
                    f"RUL rows {rul['bronze_rows']} != test engines {engine_count}"
                )
                rul["passed"] = False

    # Purpose: Summarize the Bronze quality-gate results.
    # Functionality: Include explicit pass/fail dataset counts in the JSON report.

    passed_count = sum(result["passed"] for result in results)
    failed_count = len(results) - passed_count

    return {
        "passed": failed_count == 0,
        "datasets_checked": len(results),
        "datasets_passed": passed_count,
        "datasets_failed": failed_count,
        "datasets": results,
    }


def test_valid_spark_telemetry_schema():
    """Purpose: Prevent false schema failures.
    Functionality: Accept Spark's canonical int and double type names.
    """
    from nasa_pm.data.preprocessing import TELEMETRY_COLUMNS
    from nasa_pm.data.validation import schema_issues

    fields = [
        (
            name,
            "int" if name in ("engine_id", "cycle") else "double",
        )
        for name in TELEMETRY_COLUMNS
    ]

    assert schema_issues(fields, "train") == []
    assert schema_issues(fields, "test") == []
