"""Purpose: Orchestrate NASA Bronze quality gates.
Functionality: Validate all datasets, persist a Spark-generated JSON report, and fail on violations.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone

from nasa_pm.data.validation import validate_all
from nasa_pm.utils.logging import status


def run_bronze_validation(spark, bucket: str, *, report_prefix: str = "reports/quality/bronze",
                          raw_prefix: str = "raw/nasa/cmapss/extracted",
                          bronze_prefix: str = "bronze/nasa/cmapss") -> dict:
    """Purpose: Enforce the Bronze quality gate. Functionality: Save findings before failing."""
    if not bucket or not report_prefix.strip("/"):
        raise ValueError("Bucket and report prefix must not be empty")
    status("INFO", "Beginning independent source-to-Bronze validation")
    report = validate_all(spark, bucket, raw_prefix=raw_prefix, bronze_prefix=bronze_prefix)
    report["generated_at_utc"] = datetime.now(timezone.utc).isoformat()
    report["stage"] = "bronze"
    unique = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    uri = f"s3://{bucket}/{report_prefix.strip('/')}/{unique}"
    spark.sparkContext.parallelize([json.dumps(report, sort_keys=True)], 1).saveAsTextFile(uri)
    status("SUCCESS", f"Quality report written: {uri}")
    if not report["passed"]:
        status("ERROR", "Bronze quality gate FAILED; Silver promotion blocked")
        raise RuntimeError(f"Bronze quality gate failed. See {uri}")
    status("SUCCESS", "Bronze quality gate PASSED for all 12 datasets")
    return report
