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
    return Path(data_root) / dataset_name / f"{split}.jsonl"


def read_jsonl(path: str | Path, limit: int | None = None) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle):
            if limit is not None and line_number >= limit:
                break
            records.append(json.loads(line))
    return records


def load_local_dataset(
    data_root: str | Path,
    dataset_name: str,
    split: str,
    limit: int | None = None,
) -> list[NormalizedExample]:
    path = dataset_file(data_root, dataset_name, split)
    examples = []
    for row in read_jsonl(path, limit=limit):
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
