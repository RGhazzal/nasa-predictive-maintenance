
"""Purpose: Test NASA RUL feature-engineering contracts.
Functionality: Validate target calculations, feature selection, and
Spark-based engine-level partitioning where PySpark is available.
"""

from __future__ import annotations

import pytest

from nasa_pm.features.engineering import (
    FEATURE_COLUMNS,
    add_training_rul,
    calculate_rul,
    split_training_engines,
    validate_feature_contract,
)


def test_rul_calculation():
    """Purpose: Verify RUL arithmetic.
    Functionality: Check beginning, intermediate, and failure cycles.
    """
    assert calculate_rul(192, 1) == 191
    assert calculate_rul(192, 100) == 92
    assert calculate_rul(192, 192) == 0


def test_invalid_rul_cycles():
    """Purpose: Reject invalid RUL inputs.
    Functionality: Verify invalid cycles raise ValueError.
    """
    with pytest.raises(ValueError):
        calculate_rul(192, 193)

    with pytest.raises(ValueError):
        calculate_rul(192, 0)

    with pytest.raises(ValueError):
        calculate_rul(0, 1)


def test_feature_contract():
    """Purpose: Verify baseline model inputs.
    Functionality: Exclude identifiers, labels, and future information.
    """
    validate_feature_contract()

    assert len(FEATURE_COLUMNS) == 24
    assert "engine_id" not in FEATURE_COLUMNS
    assert "cycle" not in FEATURE_COLUMNS
    assert "rul" not in FEATURE_COLUMNS
    assert "max_cycle" not in FEATURE_COLUMNS



def test_engine_split_parameters():
    """Purpose: Validate engine splitting configuration.
    Functionality: Reject invalid settings without requiring PySpark.
    """
    with pytest.raises(ValueError):
        split_training_engines(
            object(),
            validation_fraction=0.0,
        )

    with pytest.raises(ValueError):
        split_training_engines(
            object(),
            validation_fraction=1.0,
        )

    with pytest.raises(TypeError):
        split_training_engines(
            object(),
            validation_fraction="0.2",
        )

    with pytest.raises(TypeError):
        split_training_engines(
            object(),
            seed="42",
        )

    with pytest.raises(TypeError):
        split_training_engines(
            object(),
            seed=True,
        )



def test_spark_rul_and_engine_split():
    """Purpose: Test feature engineering with Spark.
    Functionality: Verify training RUL and disjoint engine partitions.

    Skipped locally when PySpark is unavailable.
    Intended for Spark integration testing on EMR.
    """
    pytest.importorskip("pyspark")

    from pyspark.sql import SparkSession

    spark = (
        SparkSession.builder
        .master("local[1]")
        .appName("nasa-feature-tests")
        .getOrCreate()
    )

    try:
        rows = [
            (engine, cycle)
            for engine in range(1, 101)
            for cycle in range(1, 6)
        ]

        frame = spark.createDataFrame(
            rows,
            ["engine_id", "cycle"],
        )

        labeled = add_training_rul(frame)

        example = (
            labeled.filter(
                (labeled.engine_id == 1)
                & (labeled.cycle == 3)
            )
            .first()
        )

        assert example.rul == 2.0
        assert "max_cycle" not in labeled.columns

        training, validation = split_training_engines(
            labeled,
            validation_fraction=0.2,
            seed=42,
        )

        train_ids = {
            row.engine_id
            for row in training.select("engine_id").distinct().collect()
        }

        valid_ids = {
            row.engine_id
            for row in validation.select("engine_id").distinct().collect()
        }

        assert train_ids
        assert valid_ids
        assert train_ids.isdisjoint(valid_ids)
        assert train_ids | valid_ids == set(range(1, 101))

        assert training.count() + validation.count() == 500

    finally:
        spark.stop()




def test_missing_engine_id():
    """Purpose: Reject datasets without engine identifiers.
    Functionality: Verify the input schema before importing PySpark.
    """

    class FrameWithoutEngineId:
        def __init__(self):
            """Purpose: Construct a test DataFrame substitute.
            Functionality: Provide columns without an engine identifier.
            """
            self.columns = ["cycle", "sensor_1"]

    with pytest.raises(ValueError, match="engine_id"):
        split_training_engines(FrameWithoutEngineId())