
"""Purpose: Test regression evaluation contracts.

Functionality:
    Verify metric validation without requiring local PySpark.
"""

from __future__ import annotations

import pytest

from nasa_pm.models.evaluate import validate_metrics


def test_valid_metrics():
    """Purpose: Accept valid regression results.
    Functionality: Verify MAE, RMSE, and R² contract.
    """
    validate_metrics(
        {
            "mae": 15.0,
            "rmse": 20.0,
            "r2": 0.75,
        }
    )


def test_negative_r2_is_valid():
    """Purpose: Support poor regression performance.
    Functionality: Allow negative R² while rejecting negative errors.
    """
    validate_metrics(
        {
            "mae": 15.0,
            "rmse": 20.0,
            "r2": -0.5,
        }
    )


@pytest.mark.parametrize(
    "metrics",
    [
        {"mae": 5.0, "rmse": 8.0},
        {"mae": -1.0, "rmse": 8.0, "r2": 0.5},
        {"mae": 5.0, "rmse": -1.0, "r2": 0.5},
        {"mae": float("nan"), "rmse": 8.0, "r2": 0.5},
        {"mae": 5.0, "rmse": float("inf"), "r2": 0.5},
        {"mae": True, "rmse": 8.0, "r2": 0.5},
    ],
)
def test_invalid_metrics(metrics):
    """Purpose: Reject invalid regression results.
    Functionality: Verify metric completeness and numerical validity.
    """
    with pytest.raises((TypeError, ValueError)):
        validate_metrics(metrics)
