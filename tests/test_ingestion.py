"""
Purpose: Test NASA acquisition and S3 ingestion.
Functionality: Verify ZIP extraction, integrity, caching, and repeat uploads offline.
"""

import io
import zipfile
from unittest.mock import MagicMock, patch

import pytest
from botocore.exceptions import ClientError

from nasa_pm.ingestion.download import (
    checksum,
    download_archive,
    expected_names,
    extract_archive,
    validate_zip,
    write_manifest,
)
from nasa_pm.ingestion.s3 import upload_directory


@pytest.fixture
def archive_path(tmp_path):
    path = tmp_path / "nasa.zip"
    with zipfile.ZipFile(path, "w") as outer:
        nested = io.BytesIO()
        with zipfile.ZipFile(nested, "w") as inner:
            for name in expected_names(["FD001"]):
                inner.writestr(name, "1 2 3\n")
        outer.writestr("CMAPSSData.zip", nested.getvalue())
    return path


def test_valid_archive(archive_path):
    validate_zip(archive_path)
    assert len(checksum(archive_path)) == 64


def test_extract_nested_archive(archive_path, tmp_path):
    files = extract_archive(archive_path, tmp_path / "extracted", ["FD001"])
    assert len(files) == 3
    assert {file.name for file in files} == expected_names(["FD001"])


def test_extract_missing_rejected(archive_path, tmp_path):
    with pytest.raises(ValueError, match="Missing"):
        extract_archive(archive_path, tmp_path / "extracted", ["FD001", "FD002"])


def test_zip_traversal_rejected(tmp_path):
    path = tmp_path / "bad.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("../evil.zip", b"data")
    with pytest.raises(ValueError, match="Unsafe"):
        extract_archive(path, tmp_path / "out", ["FD001"])


def test_cache_skips_download(archive_path):
    with patch("urllib.request.urlopen") as opener:
        assert download_archive("https://nasa.gov/archive.zip", archive_path) == archive_path
    opener.assert_not_called()


def test_manifest_deterministic(archive_path, tmp_path):
    files = extract_archive(archive_path, tmp_path / "extracted", ["FD001"])
    target = tmp_path / "manifest.json"
    write_manifest(target, archive_path, files, "https://example.org/a.zip", "https://nasa.gov")
    first = target.read_bytes()
    write_manifest(target, archive_path, files, "https://example.org/a.zip", "https://nasa.gov")
    assert first == target.read_bytes()


def test_s3_upload_then_skip(tmp_path):
    (tmp_path / "data.txt").write_text("NASA data")
    digest = checksum(tmp_path / "data.txt")
    missing = ClientError({"Error": {"Code": "404", "Message": "Not found"}}, "HeadObject")
    object_state = {"ContentLength": 9, "Metadata": {"sha256": digest}}
    s3 = MagicMock()
    s3.head_object.side_effect = [missing, object_state, object_state]
    with patch("boto3.client", return_value=s3):
        assert upload_directory(tmp_path, "test-bucket", "raw", "us-west-2")["uploaded"] == 1
        assert upload_directory(tmp_path, "test-bucket", "raw", "us-west-2")["skipped"] == 1
    assert s3.upload_file.call_count == 1
