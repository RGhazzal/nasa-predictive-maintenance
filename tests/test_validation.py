"""Purpose: Test NASA Bronze data-quality contracts and progress logging.
Functionality: Validate expected schemas, invalid inputs, and optional Spark integration.
"""

from io import StringIO

import pytest

from nasa_pm.data.validation import expected_columns, schema_issues
from nasa_pm.utils.logging import Progress, status


def test_telemetry_contract() -> None:
    """Purpose: Check telemetry structure. Functionality: Require 26 named fields."""
    assert len(expected_columns("train")) == 26
    assert expected_columns("test")[:2] == ("engine_id", "cycle")


def test_rul_contract() -> None:
    """Purpose: Check RUL structure. Functionality: Require one RUL field."""
    assert expected_columns("RUL") == ("rul",)


def test_invalid_split() -> None:
    """Purpose: Fail on unsupported splits. Functionality: Enforce dataset contracts."""
    with pytest.raises(ValueError, match="Unsupported split"):
        expected_columns("validation")


def test_schema_type_failure() -> None:
    """Purpose: Detect schema drift. Functionality: Reject wrong field types."""
    assert schema_issues([("rul", "string")], "RUL")
    assert not schema_issues([("rul", "double")], "RUL")


def test_progress_and_status(capsys) -> None:
    """Purpose: Verify terminal output. Functionality: Display accurate stage counters."""
    progress = Progress(2, "Audit")
    progress.advance("first")
    progress.advance("second")
    text = capsys.readouterr().out
    assert "[1/2] Audit: first" in text
    assert "[2/2] Audit: second" in text
    with pytest.raises(ValueError, match="exceed"):
        progress.advance("third")


def test_status_fallback_without_color() -> None:
    """Purpose: Support logs in CI. Functionality: Use uncolored non-TTY output."""
    stream = StringIO()
    status("SUCCESS", "ok", stream=stream)
    assert stream.getvalue() == "[SUCCESS] ok\n"


def test_spark_validation_fixture() -> None:
    """Purpose: Test Spark schema checks. Functionality: Skip when local Spark is absent."""
    pytest.importorskip("pyspark")
    from pyspark.sql.types import DoubleType, StructField, StructType

    fields = StructType([StructField("rul", DoubleType(), True)]).fields
    assert not schema_issues([(f.name, f.dataType.simpleString()) for f in fields], "RUL")
