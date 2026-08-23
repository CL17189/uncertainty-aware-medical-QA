from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class NormalizedExample:
    dataset: str
    split: str
    example_id: str
    question: str
    context: str | None
    choices: list[str]
    label: str | None
    metadata: dict[str, Any]


def dataset_file(data_root: str | Path, dataset_name: str, split: str) -> Path:
    root = Path(data_root)
    candidates = (
        root / dataset_name / f"{split}.parquet",
        root / dataset_name / f"{split}.jsonl",
        root / f"{split}.parquet",
    )
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[1]


def read_jsonl(path: str | Path, limit: int | None = None) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle):
            if limit is not None and line_number >= limit:
                break
            records.append(json.loads(line))
    return records


def read_parquet(path: str | Path, limit: int | None = None) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq

    records = pq.read_table(Path(path)).to_pylist()
    if limit is not None:
        records = records[:limit]
    for record in records:
        metadata_json = record.pop("metadata_json", None)
        if metadata_json is not None:
            record["metadata"] = json.loads(metadata_json)
    return records


def load_local_dataset(
    data_root: str | Path,
    dataset_name: str,
    split: str,
    limit: int | None = None,
) -> list[NormalizedExample]:
    path = dataset_file(data_root, dataset_name, split)
    examples = []
    rows = read_parquet(path) if path.suffix == ".parquet" else read_jsonl(path)
    if rows and "dataset" not in rows[0]:
        from medical_uq.data_platform.sources import normalize_source_record

        rows = [
            normalize_source_record(dataset_name, split, row, source_index=index).to_json_record()
            for index, row in enumerate(rows)
        ]
    rows = [row for row in rows if row.get("dataset") == dataset_name]
    if limit is not None:
        rows = rows[:limit]
    for row in rows:
        examples.append(
            NormalizedExample(
                dataset=row["dataset"],
                split=row["split"],
                example_id=str(row["id"]),
                question=row["question"],
                context=row.get("context"),
                choices=list(row.get("choices", [])),
                label=row.get("label"),
                metadata=dict(row.get("metadata", {})),
            )
        )
    return examples


def format_multiple_choice_prompt(example: NormalizedExample) -> str:
    choices_block = "\n".join(
        f"{chr(65 + index)}. {choice}" for index, choice in enumerate(example.choices)
    )
    context_block = f"Context:\n{example.context}\n\n" if example.context else ""
    return (
        "You are a careful medical QA assistant.\n"
        "Answer the question by selecting the single best option.\n"
        "Return only the option label.\n\n"
        f"{context_block}"
        f"Question:\n{example.question}\n\n"
        f"Options:\n{choices_block}\n\n"
        "Answer:"
    )


def option_labels_for_example(example: NormalizedExample) -> list[str]:
    option_labels = example.metadata.get("option_labels")
    if option_labels:
        return list(option_labels)
    return [chr(65 + index) for index in range(len(example.choices))]


def option_label_to_choice(example: NormalizedExample) -> dict[str, str]:
    labels = option_labels_for_example(example)
    return {label: choice for label, choice in zip(labels, example.choices, strict=True)}
