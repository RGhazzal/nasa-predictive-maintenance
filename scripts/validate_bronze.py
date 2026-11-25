"""Purpose: Run the NASA Bronze data-quality gate on a Spark cluster.
Functionality: Audit source and Parquet data, persist JSON evidence, fail on defects.
"""

from __future__ import annotations

import argparse

from nasa_pm.pipelines.preprocessing_pipeline import run_bronze_validation
from nasa_pm.utils.logging import status


def main() -> None:
    """Purpose: Execute validation. Functionality: Build Spark session and apply quality checks."""
    parser = argparse.ArgumentParser(description="Validate NASA C-MAPSS Bronze data")
    parser.add_argument("--bucket", required=True)
    parser.add_argument("--raw-prefix", default="raw/nasa/cmapss/extracted")
    parser.add_argument("--bronze-prefix", default="bronze/nasa/cmapss")
    parser.add_argument("--report-prefix", default="reports/quality/bronze")
    args = parser.parse_args()

    from pyspark.sql import SparkSession

    spark = SparkSession.builder.appName("nasa-cmapss-bronze-validation").getOrCreate()
    try:
        status("INFO", "Spark session started")
        run_bronze_validation(
            spark,
            args.bucket,
            raw_prefix=args.raw_prefix,
            bronze_prefix=args.bronze_prefix,
            report_prefix=args.report_prefix,
        )
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
