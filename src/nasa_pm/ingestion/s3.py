"""
Purpose: Manage NASA dataset ingestion into Amazon S3.
Functionality: Uploads new files, verifies checksums, and prevents
               duplicate or conflicting raw data uploads.
"""

from pathlib import Path

import boto3
from botocore.exceptions import ClientError

from nasa_pm.ingestion.download import checksum


def upload_directory(
    local_dir: Path,
    bucket: str,
    prefix: str,
    region: str,
) -> dict:
    """
    Purpose: Upload validated dataset files into Amazon S3.
    Functionality: Skips identical objects, uploads missing objects,
                   and rejects conflicting existing files.
    """
    if not local_dir.is_dir():
        raise FileNotFoundError(local_dir)

    files = sorted(path for path in local_dir.rglob("*") if path.is_file())

    if not files:
        raise ValueError(f"No files found in {local_dir}")

    s3 = boto3.client("s3", region_name=region)

    results = {
        "uploaded": 0,
        "skipped": 0,
        "conflicts": 0,
    }

    for path in files:
        relative = path.relative_to(local_dir).as_posix()
        key = "/".join(
            part for part in (prefix.strip("/"), relative) if part
        )

        local_checksum = checksum(path)
        local_size = path.stat().st_size

        try:
            remote = s3.head_object(
                Bucket=bucket,
                Key=key,
            )
        except ClientError as error:
            code = error.response["Error"]["Code"]
            status = error.response.get(
                "ResponseMetadata", {}
            ).get("HTTPStatusCode")

            if code in ("404", "NoSuchKey", "NotFound") or status == 404:
                remote = None
            else:
                raise

        if remote is not None:
            remote_size = remote["ContentLength"]
            remote_checksum = remote.get("Metadata", {}).get("sha256")

            if (
                remote_size == local_size
                and remote_checksum == local_checksum
            ):
                print(f"SKIPPED: s3://{bucket}/{key}")
                results["skipped"] += 1
                continue

            results["conflicts"] += 1

            raise RuntimeError(
                f"Existing S3 object differs or cannot be verified: "
                f"s3://{bucket}/{key}. Raw data will not be overwritten."
            )

        print(f"UPLOADING: s3://{bucket}/{key}")

        s3.upload_file(
            Filename=str(path),
            Bucket=bucket,
            Key=key,
            ExtraArgs={
                "Metadata": {
                    "sha256": local_checksum,
                }
            },
        )

        verified = s3.head_object(
            Bucket=bucket,
            Key=key,
        )

        if (
            verified["ContentLength"] != local_size
            or verified.get("Metadata", {}).get("sha256")
            != local_checksum
        ):
            raise RuntimeError(
                f"Upload verification failed: s3://{bucket}/{key}"
            )

        results["uploaded"] += 1
        print(f"VERIFIED: s3://{bucket}/{key}")

    return results
