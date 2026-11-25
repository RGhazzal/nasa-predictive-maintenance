"""
Script Summary:
    Unit tests for NASA C-MAPSS Spark MLlib training configuration.

Purpose:
    Verify experiment parameters before distributed execution
    on AWS EMR, reducing configuration failures and unnecessary costs.

Functionality:
    - Validate default training parameters.
    - Test valid custom training configurations.
    - Reject incorrectly typed arguments using TypeError.
    - Reject out-of-range or nonfinite values using ValueError.
    - Execute locally without requiring PySpark.
"""

import pytest

from nasa_pm.models.train import validate_training_config


def test_default_training_config():
    """Verify that the default experiment configuration is valid."""
    validate_training_config()


@pytest.mark.parametrize(
    "fraction",
    [-0.1, 0, 1, 1.5, float("nan"), float("inf")],
)
def test_invalid_validation_fraction_values(fraction):
    """Reject validation fractions outside the accepted range."""
    with pytest.raises(ValueError):
        validate_training_config(validation_fraction=fraction)


@pytest.mark.parametrize(
    "fraction",
    [True, "0.2", None],
)
def test_invalid_validation_fraction_types(fraction):
    """Reject unsupported validation fraction types."""
    with pytest.raises(TypeError):
        validate_training_config(validation_fraction=fraction)


@pytest.mark.parametrize(
    "seed",
    [1.5, "42", True, None],
)
def test_invalid_training_seed(seed):
    """Require the experiment seed to be an integer."""
    with pytest.raises(TypeError):
        validate_training_config(seed=seed)


@pytest.mark.parametrize(
    ("minimum", "maximum"),
    [
        (0, 85),
        (50, 100),
        (90, 50),
        (-5, 85),
    ],
)
def test_invalid_cutoff_values(minimum, maximum):
    """Reject cutoff percentage values outside valid bounds."""
    with pytest.raises(ValueError):
        validate_training_config(
            min_cutoff_percent=minimum,
            max_cutoff_percent=maximum,
        )


@pytest.mark.parametrize(
    ("minimum", "maximum"),
    [
        (50.5, 85),
        (True, 85),
        (50, "85"),
    ],
)
def test_invalid_cutoff_types(minimum, maximum):
    """Reject incorrectly typed cutoff percentages."""
    with pytest.raises(TypeError):
        validate_training_config(
            min_cutoff_percent=minimum,
            max_cutoff_percent=maximum,
        )


def test_custom_training_config():
    """Verify that valid nondefault experiment settings are accepted."""
    validate_training_config(
        validation_fraction=0.25,
        seed=123,
        min_cutoff_percent=40,
        max_cutoff_percent=75,
    )
