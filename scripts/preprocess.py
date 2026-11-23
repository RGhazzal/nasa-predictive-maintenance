
"""
Purpose: Provision the NASA Predictive Maintenance S3 bucket.
Functionality: Creates a missing bucket, verifies access,
               and blocks public access on new buckets.
"""

import os
from pathlib import Path

import boto3
from botocore.exceptions import ClientError
from dotenv import load_dotenv


def ensure_bucket(bucket: str, region: str) -> bool:
    """
    Purpose: Ensure the configured S3 bucket exists.
    Functionality: Reuses an accessible bucket or creates
                   and secures it when missing.
    """
    s3 = boto3.client("s3", region_name=region)

    try:
        s3.head_bucket(Bucket=bucket)
    except ClientError as error:
        code = error.response["Error"]["Code"]
        status = error.response["ResponseMetadata"]["HTTPStatusCode"]

        if status != 404 and code not in ("404", "NoSuchBucket"):
            raise RuntimeError(
                f"Cannot verify bucket {bucket}: {code}"
            ) from error

        print(f"Creating S3 bucket: {bucket}")

        if region == "us-east-1":
            s3.create_bucket(Bucket=bucket)
        else:
            s3.create_bucket(
                Bucket=bucket,
                CreateBucketConfiguration={
                    "LocationConstraint": region
                },
            )

        s3.get_waiter("bucket_exists").wait(Bucket=bucket)

        s3.put_public_access_block(
            Bucket=bucket,
            PublicAccessBlockConfiguration={
                "BlockPublicAcls": True,
                "IgnorePublicAcls": True,
                "BlockPublicPolicy": True,
                "RestrictPublicBuckets": True,
            },
        )

        print(f"Created and secured: {bucket}")
        return True

    print(f"Bucket already exists: {bucket}")
    return False


def main() -> None:
    """
    Purpose: Execute S3 bucket provisioning.
    Functionality: Loads environment settings and ensures
                   the NASA bucket is available.
    """
    root = Path(__file__).resolve().parents[3]
    load_dotenv(root / ".env")

    bucket = os.getenv("NASA_S3_BUCKET")
    region = os.getenv("AWS_REGION", "us-east-1")

    if not bucket:
        raise ValueError("NASA_S3_BUCKET is missing from .env")

    ensure_bucket(bucket, region)


if __name__ == "__main__":
    main()
