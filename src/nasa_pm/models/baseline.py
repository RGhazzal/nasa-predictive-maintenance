
"""Purpose: Define baseline Spark MLlib regression models.

Functionality:
    Configure Linear Regression and Random Forest regression
    estimators for NASA C-MAPSS Remaining Useful Life prediction.

    Keep PySpark imports inside factory functions so configuration
    validation can execute locally without a Spark installation.
"""

from __future__ import annotations

DEFAULT_SEED = 42


def validate_linear_regression_config(
    *,
    reg_param: float = 0.0,
    elastic_net_param: float = 0.0,
    max_iter: int = 100,
) -> None:
    """Purpose: Validate linear regression hyperparameters.
    Functionality: Reject invalid regularization and iteration settings.
    """
    if reg_param < 0:
        raise ValueError("reg_param must be nonnegative")

    if not 0 <= elastic_net_param <= 1:
        raise ValueError(
            "elastic_net_param must be between 0 and 1"
        )

    if max_iter <= 0:
        raise ValueError("max_iter must be positive")


def validate_random_forest_config(
    *,
    num_trees: int = 100,
    max_depth: int = 10,
    min_instances_per_node: int = 1,
) -> None:
    """Purpose: Validate random forest hyperparameters.
    Functionality: Reject invalid forest sizes and tree settings.
    """
    if num_trees <= 0:
        raise ValueError("num_trees must be positive")

    if not 0 <= max_depth <= 30:
        raise ValueError(
            "max_depth must be between 0 and 30"
        )

    if min_instances_per_node <= 0:
        raise ValueError(
            "min_instances_per_node must be positive"
        )


def create_linear_regression(
    *,
    features_col: str = "features",
    label_col: str = "rul",
    reg_param: float = 0.0,
    elastic_net_param: float = 0.0,
    max_iter: int = 100,
):
    """Purpose: Create a Spark MLlib Linear Regression estimator.
    Functionality: Return a configured regression model for RUL.
    """
    validate_linear_regression_config(
        reg_param=reg_param,
        elastic_net_param=elastic_net_param,
        max_iter=max_iter,
    )

    from pyspark.ml.regression import LinearRegression

    return LinearRegression(
        featuresCol=features_col,
        labelCol=label_col,
        predictionCol="prediction",
        regParam=reg_param,
        elasticNetParam=elastic_net_param,
        maxIter=max_iter,
    )


def create_random_forest(
    *,
    features_col: str = "features",
    label_col: str = "rul",
    num_trees: int = 100,
    max_depth: int = 10,
    min_instances_per_node: int = 1,
    seed: int = DEFAULT_SEED,
):
    """Purpose: Create a Spark MLlib Random Forest estimator.
    Functionality: Configure nonlinear RUL prediction reproducibly.
    """
    validate_random_forest_config(
        num_trees=num_trees,
        max_depth=max_depth,
        min_instances_per_node=min_instances_per_node,
    )

    from pyspark.ml.regression import RandomForestRegressor

    return RandomForestRegressor(
        featuresCol=features_col,
        labelCol=label_col,
        predictionCol="prediction",
        numTrees=num_trees,
        maxDepth=max_depth,
        minInstancesPerNode=min_instances_per_node,
        seed=seed,
    )
