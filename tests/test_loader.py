
"""Purpose: Test NASA dataset-loading contracts.
Functionality: Verify S3 path construction and official RUL label parsing.
"""

from __future__ import annotations

import pytest

from nasa_pm.data.loader import (
    bronze_path,
    parse_rul_labels,
)


def test_bronze_path():
    """Purpose: Verify deterministic dataset paths.
    Functionality: Resolve FD001 Bronze train and test locations.
    """
    assert bronze_path("test-bucket", "FD001", "train") == (
        "s3://test-bucket/bronze/nasa/cmapss/FD001/train"
    )

    assert bronze_path("test-bucket", "FD001", "test") == (
        "s3://test-bucket/bronze/nasa/cmapss/FD001/test"
    )


def test_invalid_dataset_path():
    """Purpose: Reject unsupported dataset references.
    Functionality: Validate subset, split, and bucket arguments.
    """
    with pytest.raises(ValueError):
        bronze_path("", "FD001", "train")

    with pytest.raises(ValueError):
        bronze_path("test-bucket", "FD999", "train")

    with pytest.raises(ValueError):
        bronze_path("test-bucket", "FD001", "invalid")


def test_rul_label_alignment():
    """Purpose: Verify original RUL label ordering.
    Functionality: Assign sequential engine IDs to source labels.
    """
    source = "112\n98\n67\n45\n"

    assert parse_rul_labels(source) == [
        (1, 112.0),
        (2, 98.0),
        (3, 67.0),
        (4, 45.0),
    ]


def test_rul_whitespace():
    """Purpose: Support source formatting variations.
    Functionality: Ignore empty lines and surrounding whitespace.
    """
    source = " 112 \n\n 98 \n 67  \n"

    assert parse_rul_labels(source) == [
        (1, 112.0),
        (2, 98.0),
        (3, 67.0),
    ]


@pytest.mark.parametrize(
    "source",
    [
        "",
        "not-a-number",
        "-1",
        "NaN",
        "Infinity",
        "10 20",
    ],
)
def test_invalid_rul_source(source):
    """Purpose: Reject malformed official RUL data.
    Functionality: Prevent corrupted labels from entering evaluation.
    """
    with pytest.raises(ValueError):
        parse_rul_labels(source)
