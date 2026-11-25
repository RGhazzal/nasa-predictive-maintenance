"""Purpose: Test NASA C-MAPSS Bronze preprocessing.
Functionality: Validate expected schemas, input guards, and parsing with optional local Spark.
"""

from pathlib import Path

import pytest

from nasa_pm.data.preprocessing import (
    RUL_COLUMNS,
    SPLITS,
    SUBSETS,
    TELEMETRY_COLUMNS,
    parse_source,
    write_bronze,
)


def test_telemetry_schema() -> None:
    """Purpose: Verify sensor layout. Functionality: Check all 26 expected column names."""
    assert TELEMETRY_COLUMNS == (
        "engine_id",
        "cycle",
        "setting_1",
        "setting_2",
        "setting_3",
        *(f"sensor_{i}" for i in range(1, 22)),
    )


def test_rul_schema() -> None:
    """Purpose: Verify RUL layout. Functionality: Confirm a single RUL field."""
    assert RUL_COLUMNS == ("rul",)


def test_dataset_coverage() -> None:
    """Purpose: Check dataset coverage. Functionality: Confirm 12 NASA source files."""
    assert SUBSETS == ("FD001", "FD002", "FD003", "FD004")
    assert SPLITS == ("train", "test", "RUL")
    assert len(SUBSETS) * len(SPLITS) == 12


@pytest.mark.parametrize(
    "bucket,input_prefix,output_prefix",
    [
        ("", "raw/nasa/cmapss/extracted", "bronze/nasa/cmapss"),
        ("example", "", "bronze/nasa/cmapss"),
        ("example", "raw/nasa/cmapss/extracted", ""),
    ],
)
def test_required_s3_configuration(bucket: str, input_prefix: str, output_prefix: str) -> None:
    """Purpose: Reject invalid settings. Functionality: Check required S3 arguments."""
    with pytest.raises(ValueError, match="must not be empty"):
        write_bronze(None, bucket, input_prefix, output_prefix)


def test_reject_same_prefix() -> None:
    """Purpose: Protect raw sources. Functionality: Reject matching input/output paths."""
    with pytest.raises(ValueError, match="must be different"):
        write_bronze(None, "example", "raw/nasa/cmapss", "raw/nasa/cmapss")


def test_parse_local_sample(tmp_path: Path) -> None:
    """Purpose: Check Spark parsing. Functionality: Parse a 26-field row and reject short rows."""
    pyspark = pytest.importorskip("pyspark")
    spark = pyspark.sql.SparkSession.builder.master("local[1]").appName("test-cmapss").getOrCreate()
    try:
        source = tmp_path / "train_FD001.txt"
        source.write_text("1 1 0 0 0 " + " ".join(["1.5"] * 21) + "\n", encoding="utf-8")
        result = parse_source(spark, str(source), "train")
        assert result.count() == 1
        assert result.first()["sensor_21"] == 1.5
        source.write_text("1 2 0\n", encoding="utf-8")
        with pytest.raises(ValueError, match="Invalid field count"):
            parse_source(spark, str(source), "train")
    finally:
        spark.stop()
