"""Purpose: Parse NASA C-MAPSS source records for the Bronze layer.
Functionality: Define typed schemas, validate raw rows, and write Parquet using PySpark.
"""

from __future__ import annotations

TELEMETRY_COLUMNS = (
    "engine_id",
    "cycle",
    "setting_1",
    "setting_2",
    "setting_3",
    *(f"sensor_{index}" for index in range(1, 22)),
)
RUL_COLUMNS = ("rul",)
SUBSETS = ("FD001", "FD002", "FD003", "FD004")
SPLITS = ("train", "test", "RUL")


def parse_source(spark, path: str, split: str):
    """Purpose: Parse a C-MAPSS file. Functionality: Enforce row width and numeric types."""
    from pyspark.sql import functions as F

    columns = RUL_COLUMNS if split == "RUL" else TELEMETRY_COLUMNS
    raw = spark.read.text(path).select(F.trim(F.col("value")).alias("raw_line"))
    raw = raw.filter(F.length("raw_line") > 0)
    tokens = raw.withColumn("parts", F.split(F.col("raw_line"), r"\s+"))

    malformed = tokens.filter(F.size("parts") != len(columns))
    if malformed.limit(1).count():
        example = malformed.select("raw_line").first()[0]
        raise ValueError(f"Invalid field count in {path}; expected {len(columns)}: {example[:120]}")

    expressions = []
    for index, name in enumerate(columns):
        dtype = "int" if name in ("engine_id", "cycle") else "double"
        expressions.append(F.col("parts").getItem(index).cast(dtype).alias(name))
    parsed = tokens.select(*expressions)

    invalid = None
    for name in columns:
        check = F.col(name).isNull()
        invalid = check if invalid is None else (invalid | check)
    if split != "RUL":
        invalid = invalid | (F.col("engine_id") <= 0) | (F.col("cycle") <= 0)
    else:
        invalid = invalid | (F.col("rul") < 0)
    if parsed.filter(invalid).limit(1).count():
        raise ValueError(f"Invalid numeric values in {path}")

    return parsed


def write_bronze(spark, bucket: str, input_prefix: str, output_prefix: str) -> list[dict]:
    """Purpose: Materialize Bronze data. Functionality: Validate 12 source files and publish Parquet."""
    if not bucket or not input_prefix or not output_prefix:
        raise ValueError("Bucket and S3 prefixes must not be empty")
    if input_prefix.strip("/") == output_prefix.strip("/"):
        raise ValueError("Input and output prefixes must be different")

    summary = []
    for subset in SUBSETS:
        for split in SPLITS:
            source = f"s3://{bucket}/{input_prefix.strip('/')}/{split}_{subset}.txt"
            destination = f"s3://{bucket}/{output_prefix.strip('/')}/{subset}/{split.lower()}"
            frame = parse_source(spark, source, split)
            row_count = frame.count()
            if row_count == 0:
                raise ValueError(f"Empty NASA source file: {source}")
            # errorifexists protects previous Bronze outputs from accidental replacement.
            frame.write.mode("errorifexists").parquet(destination)
            summary.append(
                {"subset": subset, "split": split, "rows": row_count, "path": destination}
            )
    return summary
