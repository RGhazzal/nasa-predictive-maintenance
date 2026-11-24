"""Purpose: Execute NASA C-MAPSS Bronze processing on Spark.
Functionality: Read raw S3 text files, enforce schemas, and publish Bronze Parquet files.
"""

from __future__ import annotations

import argparse
import json

from nasa_pm.data.preprocessing import write_bronze


def main() -> None:
    """Purpose: Run the Bronze job. Functionality: Parse CLI arguments and control Spark lifecycle."""
    parser = argparse.ArgumentParser(description="Process NASA C-MAPSS raw data to Bronze Parquet")
    parser.add_argument("--bucket", required=True, help="S3 bucket containing the NASA data")
    parser.add_argument("--input-prefix", default="raw/nasa/cmapss/extracted")
    parser.add_argument("--output-prefix", default="bronze/nasa/cmapss")
    args = parser.parse_args()

    from pyspark.sql import SparkSession

    spark = SparkSession.builder.appName("nasa-cmapss-bronze").getOrCreate()
    try:
        for result in write_bronze(spark, args.bucket, args.input_prefix, args.output_prefix):
            print("BRONZE_RESULT " + json.dumps(result, sort_keys=True))
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
