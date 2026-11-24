
"""Purpose: Test NASA Spark MLlib baseline model contracts.

Functionality:
    Verify model configuration validation locally and test Spark
    estimator construction when PySpark is available.
"""

from __future__ import annotations

import pytest

from nasa_pm.models.baseline import (
    create_linear_regression,
    create_random_forest,
    validate_linear_regression_config,
    validate_random_forest_config,
)


def test_valid_linear_regression_config():
    """Purpose: Accept valid linear regression settings.
    Functionality: Verify supported configuration values.
    """
    validate_linear_regression_config(
        reg_param=0.1,
        elastic_net_param=0.5,
        max_iter=100,
    )


@pytest.mark.parametrize(
    "parameters",
    [
        {"reg_param": -0.1},
        {"elastic_net_param": -0.1},
        {"elastic_net_param": 1.1},
        {"max_iter": 0},
    ],
)
def test_invalid_linear_regression_config(parameters):
    """Purpose: Reject invalid linear regression settings.
    Functionality: Verify configuration validation failures.
    """
    with pytest.raises(ValueError):
        validate_linear_regression_config(**parameters)


def test_valid_random_forest_config():
    """Purpose: Accept valid random forest settings.
    Functionality: Verify supported tree and forest parameters.
    """
    validate_random_forest_config(
        num_trees=100,
        max_depth=10,
        min_instances_per_node=1,
    )


@pytest.mark.parametrize(
    "parameters",
    [
        {"num_trees": 0},
        {"max_depth": -1},
        {"max_depth": 31},
        {"min_instances_per_node": 0},
    ],
)
def test_invalid_random_forest_config(parameters):
    """Purpose: Reject invalid random forest settings.
    Functionality: Verify configuration validation failures.
    """
    with pytest.raises(ValueError):
        validate_random_forest_config(**parameters)


def test_spark_estimator_creation():
    """Purpose: Verify construction of Spark MLlib estimators.
    Functionality: Confirm estimator types and core parameters.

    This test is skipped locally when PySpark is unavailable.
    """
    pytest.importorskip("pyspark")

    from pyspark.ml.regression import (
        LinearRegression,
        RandomForestRegressor,
    )

    linear = create_linear_regression()
    forest = create_random_forest(
        num_trees=25,
        max_depth=5,
    )

    assert isinstance(linear, LinearRegression)
    assert isinstance(forest, RandomForestRegressor)

    assert linear.getLabelCol() == "rul"
    assert linear.getFeaturesCol() == "features"

    assert forest.getNumTrees() == 25
    assert forest.getMaxDepth() == 5
    assert forest.getSeed() == 42
