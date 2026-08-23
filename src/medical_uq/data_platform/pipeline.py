from __future__ import annotations

import json
import shutil
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from medical_uq.data_platform.io import artifact_metadata, read_jsonl, write_json, write_parquet
from medical_uq.data_platform.quality import (
    QualityIssue,
    build_quality_report,
    deduplicate_examples,
    validate_examples,
)
from medical_uq.data_platform.schema import SCHEMA_VERSION, CanonicalExample
from medical_uq.data_platform.sources import SOURCES, normalize_source_record

PIPELINE_VERSION = "0.2.0"


class DataQualityError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class BuildResult:
    dataset_version: str
    processed_dir: Path
    training_dir: Path
    manifest_path: Path
    quality_report_path: Path
    rows: int


def _version_directory(dataset_version: str) -> str:
    version = dataset_version.strip()
    if not version or "/" in version:
        raise ValueError("Dataset version must be a non-empty directory name.")
    return version if version.startswith("v") else f"v{version}"


def _raw_files(raw_root: Path) -> list[tuple[str, str, Path]]:
    files: list[tuple[str, str, Path]] = []
    for dataset in sorted(SOURCES):
        dataset_dir = raw_root / dataset
        if not dataset_dir.exists():
            continue
        for path in sorted(dataset_dir.glob("*.jsonl")):
            files.append((dataset, path.stem, path))
    if not files:
        raise FileNotFoundError(f"No source JSONL files found below {raw_root}")
    return files


def _load_and_normalize(
    raw_root: Path,
) -> tuple[list[CanonicalExample], list[dict], list[dict], dict]:
    examples: list[CanonicalExample] = []
    failures: list[dict] = []
    raw_artifacts: list[dict] = []
    ingestion_manifest_path = raw_root / "manifest.json"
    ingestion_manifest = read_manifest(ingestion_manifest_path) if ingestion_manifest_path.exists() else {}
    source_details = {
        artifact["path"]: {
            key: artifact[key]
            for key in ("source", "source_configuration", "source_split")
            if key in artifact
        }
        for artifact in ingestion_manifest.get("artifacts", [])
    }
    for dataset, split, path in _raw_files(raw_root):
        rows = read_jsonl(path)
        relative_path = path.relative_to(raw_root).as_posix()
        raw_artifacts.append(
            {
                "dataset": dataset,
                "split": split,
                **artifact_metadata(path, rows=len(rows), relative_to=raw_root),
                **source_details.get(relative_path, {}),
            }
        )
        for index, row in enumerate(rows):
            try:
                examples.append(normalize_source_record(dataset, split, row, source_index=index))
            except (KeyError, TypeError, ValueError) as exc:
                failures.append(
                    {
                        "dataset": dataset,
                        "split": split,
                        "source_path": relative_path,
                        "source_row": index + 1,
                        "reason": str(exc),
                    }
                )
    return examples, failures, raw_artifacts, ingestion_manifest


def _write_partitions(
    processed_dir: Path,
    training_dir: Path,
    examples: list[CanonicalExample],
) -> tuple[list[dict], list[dict]]:
    processed_artifacts: list[dict] = []
    for dataset in sorted({example.dataset for example in examples}):
        for split in sorted({example.split for example in examples if example.dataset == dataset}):
            partition = [example for example in examples if example.dataset == dataset and example.split == split]
            path = processed_dir / dataset / f"{split}.parquet"
            rows = write_parquet(path, partition)
            processed_artifacts.append(artifact_metadata(path, rows=rows, relative_to=processed_dir))

    training_artifacts: list[dict] = []
    for split in ("train", "validation", "test"):
        partition = [
            example
            for example in examples
            if example.split == split and example.supervision_type == "supervised"
        ]
        path = training_dir / f"{split}.parquet"
        rows = write_parquet(path, partition)
        training_artifacts.append(artifact_metadata(path, rows=rows, relative_to=training_dir))

    unlabelled = [example for example in examples if example.supervision_type == "unlabelled"]
    unlabelled_path = training_dir / "unlabelled.parquet"
    rows = write_parquet(unlabelled_path, unlabelled)
    training_artifacts.append(artifact_metadata(unlabelled_path, rows=rows, relative_to=training_dir))
    return processed_artifacts, training_artifacts


def build_dataset_version(
    raw_root: str | Path,
    output_root: str | Path,
    dataset_version: str,
    *,
    overwrite: bool = False,
) -> BuildResult:
    """Normalize, validate, deduplicate, and publish one immutable local dataset version."""
    raw_path = Path(raw_root)
    output_path = Path(output_root)
    version_dir = _version_directory(dataset_version)
    processed_destination = output_path / "processed" / version_dir
    training_destination = output_path / "training" / version_dir
    quality_archive = output_path / "quality_reports" / f"{version_dir}.json"

    if (processed_destination.exists() or training_destination.exists()) and not overwrite:
        raise FileExistsError(f"Dataset version {version_dir} already exists; choose a new version or use --overwrite.")

    examples, normalization_failures, raw_artifacts, ingestion_manifest = _load_and_normalize(raw_path)
    deduplicated, duplicate_issues = deduplicate_examples(examples)
    validation_issues = validate_examples(deduplicated)
    issues: list[QualityIssue] = duplicate_issues + validation_issues
    quality_report = build_quality_report(examples, deduplicated, issues, normalization_failures)
    write_json(quality_archive, quality_report)
    if quality_report["status"] == "failed":
        raise DataQualityError(f"Dataset failed quality checks. Review {quality_archive}")

    output_path.mkdir(parents=True, exist_ok=True)
    staging_root = Path(tempfile.mkdtemp(prefix=f".staging-{version_dir}-", dir=output_path))
    processed_staging = staging_root / "processed" / version_dir
    training_staging = staging_root / "training" / version_dir
    try:
        processed_artifacts, training_artifacts = _write_partitions(
            processed_staging,
            training_staging,
            deduplicated,
        )
        write_json(processed_staging / "data_quality_report.json", quality_report)

        manifest = {
            "dataset_version": dataset_version.removeprefix("v"),
            "pipeline_version": PIPELINE_VERSION,
            "schema_version": SCHEMA_VERSION,
            "created_at": datetime.now(UTC).isoformat(),
            "source_format": ingestion_manifest.get("format", "jsonl"),
            "raw_artifacts": raw_artifacts,
            "processed_artifacts": processed_artifacts,
            "training_artifacts": training_artifacts,
            "quality": quality_report["summary"],
            "lineage": {
                "raw_zone": raw_path.as_posix(),
                "processed_zone": f"processed/{version_dir}",
                "training_zone": f"training/{version_dir}",
            },
        }
        write_json(processed_staging / "manifest.json", manifest)
        write_json(training_staging / "manifest.json", manifest)

        if overwrite:
            shutil.rmtree(processed_destination, ignore_errors=True)
            shutil.rmtree(training_destination, ignore_errors=True)
        processed_destination.parent.mkdir(parents=True, exist_ok=True)
        training_destination.parent.mkdir(parents=True, exist_ok=True)
        processed_staging.replace(processed_destination)
        training_staging.replace(training_destination)
    finally:
        shutil.rmtree(staging_root, ignore_errors=True)

    return BuildResult(
        dataset_version=dataset_version.removeprefix("v"),
        processed_dir=processed_destination,
        training_dir=training_destination,
        manifest_path=processed_destination / "manifest.json",
        quality_report_path=processed_destination / "data_quality_report.json",
        rows=len(deduplicated),
    )


def read_manifest(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_dataset_version(output_root: str | Path, dataset_version: str) -> BuildResult:
    output_path = Path(output_root)
    version_dir = _version_directory(dataset_version)
    processed_dir = output_path / "processed" / version_dir
    training_dir = output_path / "training" / version_dir
    manifest_path = processed_dir / "manifest.json"
    quality_report_path = processed_dir / "data_quality_report.json"
    manifest = read_manifest(manifest_path)
    return BuildResult(
        dataset_version=manifest["dataset_version"],
        processed_dir=processed_dir,
        training_dir=training_dir,
        manifest_path=manifest_path,
        quality_report_path=quality_report_path,
        rows=int(manifest["quality"]["valid_rows"]),
    )
