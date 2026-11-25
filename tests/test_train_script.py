"""
Script Summary:
    Test the NASA C-MAPSS distributed MLlib training entry point.

Purpose:
    Verify argument handling and experiment configuration before
    executing Spark training on AWS EMR.

Functionality:
    - Check command-line defaults and custom options.
    - Reject missing bucket configuration.
    - Reject invalid S3 output prefixes.
    - Reject invalid training configuration.
    - Run without local PySpark.
"""

import pytest

from scripts.train import build_parser, validate_arguments


def test_default_arguments(monkeypatch):
    """Verify default experiment settings."""
    monkeypatch.setenv("NASA_S3_BUCKET", "example-bucket")

    args = build_parser().parse_args([])

    assert args.bucket == "example-bucket"
    assert args.subset == "FD001"
    assert args.validation_fraction == 0.2
    assert args.seed == 42
    assert args.min_cutoff_percent == 50
    assert args.max_cutoff_percent == 85

    validate_arguments(args)


def test_explicit_bucket_argument():
    """Verify bucket selection through the CLI."""
    args = build_parser().parse_args(["--bucket", "nasa-project-test"])

    assert args.bucket == "nasa-project-test"
    validate_arguments(args)


@pytest.mark.parametrize(
    "bucket",
    ["", "  "],
)
def test_reject_missing_bucket(bucket):
    """Reject empty S3 bucket names."""
    args = build_parser().parse_args(["--bucket", bucket])

    with pytest.raises(ValueError):
        validate_arguments(args)


@pytest.mark.parametrize(
    "prefix",
    ["", "/", ".", "..", "models//runs", "models/../runs"],
)
def test_reject_invalid_output_prefix(prefix):
    """Reject invalid experiment artifact paths."""
    args = build_parser().parse_args(
        [
            "--bucket",
            "example-bucket",
            "--output-prefix",
            prefix,
        ]
    )

    with pytest.raises(ValueError):
        validate_arguments(args)


def test_custom_experiment_settings():
    """Verify nondefault reproducible settings."""
    args = build_parser().parse_args(
        [
            "--bucket",
            "example-bucket",
            "--validation-fraction",
            "0.25",
            "--seed",
            "123",
            "--min-cutoff-percent",
            "40",
            "--max-cutoff-percent",
            "75",
        ]
    )

    validate_arguments(args)

    assert args.validation_fraction == 0.25
    assert args.seed == 123
    assert args.min_cutoff_percent == 40
    assert args.max_cutoff_percent == 75


def test_reject_invalid_fraction():
    """Reject an out-of-range validation fraction."""
    args = build_parser().parse_args(
        [
            "--bucket",
            "example-bucket",
            "--validation-fraction",
            "1.5",
        ]
    )

    with pytest.raises(ValueError):
        validate_arguments(args)
