"""
Purpose: Acquire official NASA C-MAPSS source archives.
Functionality: Download, verify, and safely extract required engine data files.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import tempfile
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

MAX_UNCOMPRESSED_BYTES = 2 * 1024**3
MAX_NESTING = 2


def checksum(path: Path, algorithm: str = "sha256") -> str:
    """Purpose: Fingerprint a file. Functionality: Hash file contents in chunks."""
    digest = hashlib.new(algorithm)
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_zip(path: Path) -> None:
    """Purpose: Validate an archive. Functionality: Check ZIP integrity and size limits."""
    if not zipfile.is_zipfile(path):
        raise ValueError(f"Not a ZIP archive: {path}")
    with zipfile.ZipFile(path) as archive:
        if sum(item.file_size for item in archive.infolist()) > MAX_UNCOMPRESSED_BYTES:
            raise ValueError("Archive exceeds extraction size limit")
        bad = archive.testzip()
        if bad:
            raise ValueError(f"Corrupt ZIP member: {bad}")


def download_archive(url: str, destination: Path, expected_sha256: str | None = None) -> Path:
    """Purpose: Preserve NASA source data. Functionality: Cache and atomically download a ZIP."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        validate_zip(destination)
        if expected_sha256 and checksum(destination) != expected_sha256.lower():
            raise ValueError("Cached archive SHA-256 mismatch")
        return destination

    with tempfile.NamedTemporaryFile(dir=destination.parent, suffix=".part", delete=False) as tmp:
        temp_path = Path(tmp.name)
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "NASA-PDM/0.1"})
        with (
            urllib.request.urlopen(request, timeout=120) as response,
            temp_path.open("wb") as output,
        ):
            shutil.copyfileobj(response, output)
        validate_zip(temp_path)
        if expected_sha256 and checksum(temp_path) != expected_sha256.lower():
            raise ValueError("Downloaded archive SHA-256 mismatch")
        os.replace(temp_path, destination)
        return destination
    finally:
        temp_path.unlink(missing_ok=True)


def expected_names(subsets: list[str]) -> set[str]:
    """Purpose: Define required files. Functionality: List train, test, and RUL files."""
    return {f"{kind}_{subset}.txt" for subset in subsets for kind in ("train", "test", "RUL")}


def _members(archive: zipfile.ZipFile) -> list[zipfile.ZipInfo]:
    members = []
    if sum(item.file_size for item in archive.infolist()) > MAX_UNCOMPRESSED_BYTES:
        raise ValueError("Archive exceeds extraction size limit")
    for info in archive.infolist():
        name = PurePosixPath(info.filename)
        mode = info.external_attr >> 16
        if (
            name.is_absolute()
            or ".." in name.parts
            or "\\" in info.filename
            or ":" in info.filename
            or stat.S_ISLNK(mode)
        ):
            raise ValueError(f"Unsafe archive member: {info.filename}")
        if not info.is_dir():
            members.append(info)
    return members


def extract_archive(archive_path: Path, destination: Path, subsets: list[str]) -> list[Path]:
    """Purpose: Extract C-MAPSS records. Functionality: Resolve nested ZIPs and validate 12 files."""
    required = expected_names(subsets)
    found: dict[str, bytes] = {}

    def collect(path: Path, depth: int) -> None:
        if depth > MAX_NESTING:
            raise ValueError("Maximum nested ZIP depth exceeded")
        with zipfile.ZipFile(path) as archive:
            for member in _members(archive):
                name = PurePosixPath(member.filename).name
                if name in required:
                    if name in found:
                        raise ValueError(f"Duplicate C-MAPSS file: {name}")
                    found[name] = archive.read(member)
                elif name.lower().endswith(".zip"):
                    if depth == MAX_NESTING:
                        raise ValueError("Maximum nested ZIP depth exceeded")
                    with tempfile.NamedTemporaryFile(suffix=".zip") as nested:
                        with archive.open(member) as source:
                            shutil.copyfileobj(source, nested)
                        nested.flush()
                        collect(Path(nested.name), depth + 1)

    collect(archive_path, 0)
    missing = required - found.keys()
    if missing:
        raise ValueError(f"Missing NASA C-MAPSS files: {sorted(missing)}")

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as staged:
        staging = Path(staged)
        for name in sorted(required):
            (staging / name).write_bytes(found[name])
        destination.mkdir(parents=True, exist_ok=True)
        for name in sorted(required):
            os.replace(staging / name, destination / name)
    return [destination / name for name in sorted(required)]


def write_manifest(
    path: Path, archive: Path, files: list[Path], source_url: str, repository_url: str
) -> None:
    """Purpose: Record data provenance. Functionality: Save deterministic file hashes and origins."""
    data = {
        "repository_url": repository_url,
        "source_url": source_url,
        "archive": {
            "name": archive.name,
            "size_bytes": archive.stat().st_size,
            "sha256": checksum(archive),
        },
        "files": [
            {"name": item.name, "size_bytes": item.stat().st_size, "sha256": checksum(item)}
            for item in sorted(files)
        ],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
