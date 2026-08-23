from __future__ import annotations

import json
from typing import Any


def record_metadata(record: dict[str, Any]) -> dict[str, Any]:
    value = record.get("metadata", record.get("metadata_json", {}))
    return json.loads(value) if isinstance(value, str) else dict(value)


def option_labels(record: dict[str, Any]) -> list[str]:
    metadata = record_metadata(record)
    return list(metadata.get("option_labels") or [chr(65 + index) for index in range(len(record["choices"]))])


def target_option_label(record: dict[str, Any]) -> str:
    metadata = record_metadata(record)
    if metadata.get("correct_option"):
        return str(metadata["correct_option"])
    label = str(record["label"])
    labels = option_labels(record)
    if label in labels:
        return label
    return labels[list(record["choices"]).index(label)]


def format_training_prompt(record: dict[str, Any]) -> str:
    labels = option_labels(record)
    options = "\n".join(
        f"{label}. {choice}" for label, choice in zip(labels, record["choices"], strict=True)
    )
    context = f"Context:\n{record['context']}\n\n" if record.get("context") else ""
    return (
        "You are a careful medical QA assistant. Select the single best option and return only its label.\n\n"
        f"{context}Question:\n{record['question']}\n\nOptions:\n{options}\n\nAnswer:"
    )
