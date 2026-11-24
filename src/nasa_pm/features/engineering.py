
"""Purpose: Prepare NASA C-MAPSS telemetry for RUL prediction.
Functionality: Define model features, derive training RUL labels, and
split training engines deterministically without trajectory leakage.
"""

from __future__ import annotations

from nasa_pm.data.preprocessing import TELEMETRY_COLUMNS

FEATURE_COLUMNS = (
    "setting_1",
    "setting_2",
    "setting_3",
    *(f"sensor_{index}" for index in range(1, 22)),
)

TARGET_COLUMN = "rul"


def calculate_rul(max_cycle: int, cycle: int) -> int:
    """Purpose: Calculate remaining useful life.
    Functionality: Subtract the current cycle from the failure cycle.
    """
    if max_cycle <= 0 or cycle <= 0:
        raise ValueError("Cycle values must be positive")

    if cycle > max_cycle:
        raise ValueError("Current cycle exceeds the failure cycle")

    return max_cycle - cycle


def validate_feature_contract() -> None:
    """Purpose: Verify the baseline feature contract.
    Functionality: Ensure features exist and exclude identifiers and labels.
    """
    available = set(TELEMETRY_COLUMNS)
    features = set(FEATURE_COLUMNS)

    if len(FEATURE_COLUMNS) != len(features):
        raise ValueError("Duplicate feature names detected")

    if not features.issubset(available):
        raise ValueError("Feature columns missing from telemetry schema")

    forbidden = {"engine_id", "cycle", "rul", "max_cycle"}

    if features & forbidden:
        raise ValueError("Target leakage or identifier in feature contract")


def add_training_rul(frame):
    """Purpose: Generate supervised RUL labels for training trajectories.
    Functionality: Calculate each engine's final cycle and derive RUL.

    The failure-cycle endpoint is used only to construct labels.
    It is removed from the returned feature dataset.
    """
    from pyspark.sql import Window
    from pyspark.sql import functions as F

    required = {"engine_id", "cycle"}
    missing = required - set(frame.columns)

    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    if "rul" in frame.columns or "max_cycle" in frame.columns:
        raise ValueError("Training frame already contains derived labels")

    window = Window.partitionBy("engine_id")

    labeled = (
        frame.withColumn(
            "max_cycle",
            F.max(F.col("cycle")).over(window),
        )
        .withColumn(
            TARGET_COLUMN,
            (
                F.col("max_cycle") - F.col("cycle")
            ).cast("double"),
        )
        .drop("max_cycle")
    )

    return labeled



def split_training_engines(
    frame,
    *,
    validation_fraction: float = 0.2,
    seed: int = 42,
):
    """Purpose: Separate engines into training and validation partitions.
    Functionality: Validate parameters before importing PySpark, then
    assign complete engine trajectories using a deterministic hash.

    Returns:
        Tuple containing (training_frame, validation_frame).
    """

    # -----------------------------------------------------
    # 1. Validate configuration locally
    # -----------------------------------------------------

    if not isinstance(validation_fraction, (int, float)) or isinstance(
        validation_fraction, bool
    ):
        raise TypeError("validation_fraction must be numeric")

    if not 0.0 < validation_fraction < 1.0:
        raise ValueError(
            "validation_fraction must be between 0 and 1"
        )

    if not isinstance(seed, int) or isinstance(seed, bool):
        raise TypeError("seed must be an integer")

    # -----------------------------------------------------
    # 2. Validate the input contract
    # -----------------------------------------------------

    if not hasattr(frame, "columns"):
        raise TypeError("frame must be a Spark DataFrame")

    if "engine_id" not in frame.columns:
        raise ValueError("Missing engine_id column")

    # -----------------------------------------------------
    # 3. Import Spark only after local validation
    # -----------------------------------------------------

    from pyspark.sql import functions as F

    # -----------------------------------------------------
    # 4. Assign entire engines deterministically
    # -----------------------------------------------------

    threshold = int(validation_fraction * 10_000)

    bucket = F.pmod(
        F.xxhash64(
            F.col("engine_id"),
            F.lit(seed),
        ),
        F.lit(10_000),
    )

    assigned = frame.withColumn(
        "_validation_bucket",
        bucket,
    )

    training = (
        assigned.filter(
            F.col("_validation_bucket") >= threshold
        )
        .drop("_validation_bucket")
    )

    validation = (
        assigned.filter(
            F.col("_validation_bucket") < threshold
        )
        .drop("_validation_bucket")
    )

    return training, validation
