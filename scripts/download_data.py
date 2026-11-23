"""
Purpose: Run NASA C-MAPSS acquisition.
Functionality: Read project configuration, extract source records, and record provenance.
"""

import argparse
from pathlib import Path

import yaml

from nasa_pm.ingestion.download import download_archive, extract_archive, write_manifest

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    """Purpose: Execute extraction. Functionality: Download and validate configured datasets."""
    parser = argparse.ArgumentParser(description="Acquire NASA C-MAPSS data")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/data.yaml")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    dataset = config["dataset"]
    archive_dir = ROOT / config["local"]["archive_dir"]
    extracted_dir = ROOT / config["local"]["extracted_dir"]
    archive = download_archive(
        dataset["source_url"], archive_dir / dataset["archive_name"],
        dataset.get("sha256"),
    )
    files = extract_archive(archive, extracted_dir, dataset["subsets"])
    manifest_path = archive_dir / "manifest.json"
    write_manifest(
        manifest_path, archive, files, dataset["source_url"], dataset["repository_url"]
    )
    print(f"Validated {len(files)} NASA data files; manifest: {manifest_path}")


if __name__ == "__main__":
    main()
