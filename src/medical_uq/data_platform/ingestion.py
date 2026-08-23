from __future__ import annotations

from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path

from medical_uq.data_platform.io import artifact_metadata, write_json, write_jsonl
from medical_uq.data_platform.sources import SOURCES, source_spec


def ingest_sources(
    datasets: Iterable[str],
    raw_root: str | Path = "data/raw",
) -> dict:
    """Download source-native records from Hugging Face into the immutable raw zone."""
    from datasets import load_dataset

    root = Path(raw_root)
    artifacts: list[dict] = []
    for dataset_name in datasets:
        spec = source_spec(dataset_name)
        for canonical_split, source_split in spec.splits.items():
            args = [spec.repository]
            if spec.configuration:
                args.append(spec.configuration)
            dataset = load_dataset(*args, split=source_split)
            path = root / dataset_name / f"{canonical_split}.jsonl"
            rows = write_jsonl(path, (dict(record) for record in dataset))
            artifacts.append(
                {
                    "dataset": dataset_name,
                    "source": f"huggingface://{spec.repository}",
                    "source_configuration": spec.configuration,
                    "source_split": source_split,
                    "canonical_split": canonical_split,
                    **artifact_metadata(path, rows=rows, relative_to=root),
                }
            )

    manifest = {
        "created_at": datetime.now(UTC).isoformat(),
        "format": "source-native-jsonl",
        "datasets": sorted(set(datasets)),
        "artifacts": artifacts,
    }
    write_json(root / "manifest.json", manifest)
    return manifest


def registered_dataset_names() -> list[str]:
    return sorted(SOURCES)
