
"""Purpose: Load NASA C-MAPSS Bronze datasets for machine learning.
Functionality: Read validated Parquet datasets, preserve official RUL
label ordering, and construct labeled test-engine endpoints.
"""

from __future__ import annotations

import math

from nasa_pm.data.preprocessing import SPLITS, SUBSETS


def bronze_path(bucket: str, subset: str, split: str) -> str:
    """Purpose: Resolve a Bronze dataset location.
    Functionality: Validate inputs and return the correct S3 URI.
    """
    if not bucket or not bucket.strip():
        raise ValueError("S3 bucket must not be empty")

    if subset not in SUBSETS:
        raise ValueError(f"Unsupported subset: {subset}")

    if split not in SPLITS:
        raise ValueError(f"Unsupported split: {split}")

    return (
        f"s3://{bucket}/bronze/nasa/cmapss/"
        f"{subset}/{split.lower()}"
    )


def parse_rul_labels(text: str) -> list[tuple[int, float]]:
    """Purpose: Preserve official NASA RUL label order.
    Functionality: Map consecutive source labels to one-based engine IDs.
    """
    labels = []

    for line_number, line in enumerate(text.splitlines(), 1):
        value = line.strip()

        if not value:
            continue

        parts = value.split()

        if len(parts) != 1:
            raise ValueError(
                f"Invalid RUL field count at line {line_number}"
            )

        try:
            rul = float(parts[0])
        except ValueError as exc:
            raise ValueError(
                f"Invalid RUL value at line {line_number}"
            ) from exc

        if not math.isfinite(rul) or rul < 0:
            raise ValueError(
                f"RUL must be finite and nonnegative at line {line_number}"
            )

        labels.append((len(labels) + 1, rul))

    if not labels:
        raise ValueError("RUL source contains no labels")

    return labels


def load_bronze(spark, bucket: str, subset: str, split: str):
    """Purpose: Read an existing Bronze dataset.
    Functionality: Load typed Parquet without modifying source data.
    """
    path = bronze_path(bucket, subset, split)
    return spark.read.parquet(path)


def load_official_test_labels(spark, bucket: str, subset: str):
    """Purpose: Load official NASA test RUL labels deterministically.
    Functionality: Read the original RUL text as one binary file,
    preserve line order, and create engine-keyed Spark records.

    Only the small RUL label file is collected to the driver.
    Telemetry remains distributed.
    """
    from pyspark.sql.types import (
        DoubleType,
        IntegerType,
        StructField,
        StructType,
    )

    if not bucket or not bucket.strip():
        raise ValueError("S3 bucket must not be empty")

    if subset not in SUBSETS:
        raise ValueError(f"Unsupported subset: {subset}")

    source = (
        f"s3://{bucket}/raw/nasa/cmapss/extracted/"
        f"RUL_{subset}.txt"
    )

    files = (
        spark.read.format("binaryFile")
        .load(source)
        .select("content")
        .collect()
    )

    if len(files) != 1:
        raise ValueError(
            f"Expected one official RUL file; found {len(files)}"
        )

    text = bytes(files[0]["content"]).decode("utf-8")
    labels = parse_rul_labels(text)

    schema = StructType(
        [
            StructField("engine_id", IntegerType(), False),
            StructField("rul", DoubleType(), False),
        ]
    )

    return spark.createDataFrame(labels, schema=schema)


def load_labeled_test_endpoints(spark, bucket: str, subset: str):
    """Purpose: Construct the official held-out evaluation dataset.
    Functionality: Select each test engine's final observed cycle
    and join the corresponding RUL label by engine ID.
    """
    from pyspark.sql import functions as F

    test = load_bronze(spark, bucket, subset, "test")
    labels = load_official_test_labels(spark, bucket, subset)

    required = {"engine_id", "cycle"}
    missing = required - set(test.columns)

    if missing:
        raise ValueError(
            f"Missing test telemetry columns: {sorted(missing)}"
        )

    invalid_engine_cycles = (
        test.filter(
            F.col("engine_id").isNull()
            | (F.col("engine_id") <= 0)
            | F.col("cycle").isNull()
            | (F.col("cycle") <= 0)
        )
        .limit(1)
        .count()
    )

    if invalid_engine_cycles:
        raise ValueError("Invalid test engine IDs or cycles")

    engine_ids = [
        row["engine_id"]
        for row in (
            test.select("engine_id")
            .distinct()
            .orderBy("engine_id")
            .collect()
        )
    ]

    # Official RUL labels follow sequential engine-ID ordering.
    expected_ids = list(range(1, len(engine_ids) + 1))

    if engine_ids != expected_ids:
        raise ValueError(
            "Test engine IDs are not contiguous from 1"
        )

    label_count = labels.count()

    if label_count != len(engine_ids):
        raise ValueError(
            f"RUL label count {label_count} does not match "
            f"test engine count {len(engine_ids)}"
        )

    # Identify the last observed cycle for each engine.
    endpoints = test.groupBy("engine_id").agg(
        F.max("cycle").alias("cycle")
    )

    # Recover the complete sensor observations at each endpoint.
    last_observations = test.join(
        endpoints,
        on=["engine_id", "cycle"],
        how="inner",
    )

    if last_observations.count() != len(engine_ids):
        raise ValueError(
            "Expected exactly one final observation per test engine"
        )

    labeled = last_observations.join(
        labels,
        on="engine_id",
        how="inner",
    )

    if labeled.count() != label_count:
        raise ValueError(
            "Test labels could not be aligned uniquely"
        )

    return labeled
