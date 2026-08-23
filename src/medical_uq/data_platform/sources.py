from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from medical_uq.data_platform.schema import CanonicalExample, stable_example_id


@dataclass(frozen=True, slots=True)
class SourceSpec:
    name: str
    repository: str
    configuration: str | None
    splits: dict[str, str]
    labelled: bool


SOURCES: dict[str, SourceSpec] = {
    "pubmedqa": SourceSpec(
        name="pubmedqa",
        repository="openlifescienceai/pubmedqa",
        configuration=None,
        splits={"train": "train", "validation": "validation", "test": "test"},
        labelled=True,
    ),
    "medqa": SourceSpec(
        name="medqa",
        repository="fzkuji/MedQA",
        configuration="med_qa_en_source",
        splits={"train": "train", "validation": "validation", "test": "test"},
        labelled=True,
    ),
    "healthsearchqa": SourceSpec(
        name="healthsearchqa",
        repository="aisc-team-d1/healthsearchqa",
        configuration=None,
        splits={"train": "train"},
        labelled=False,
    ),
}


def source_spec(name: str) -> SourceSpec:
    try:
        return SOURCES[name]
    except KeyError as exc:
        raise ValueError(f"Unsupported dataset {name!r}; choose from {sorted(SOURCES)}") from exc


def _is_canonical(row: dict[str, Any]) -> bool:
    return {"dataset", "split", "id", "question", "choices", "label"}.issubset(row)


def _normalize_pubmedqa(row: dict[str, Any], split: str, source_index: int) -> CanonicalExample:
    data = row.get("data", row)
    options = data.get("Options", data.get("options", {})) or {}
    if isinstance(options, dict):
        option_labels = sorted(options)
        choices = [options[label] for label in option_labels]
    else:
        option_labels = [chr(65 + index) for index in range(len(options))]
        choices = list(options)
    question = data.get("Question", data.get("question"))
    if not question:
        raise ValueError("PubMedQA record has no question")
    source_id = row.get("id", data.get("id", f"{split}:{source_index}"))
    context = data.get("Context", data.get("context"))
    if isinstance(context, list):
        context = " ".join(str(part) for part in context)
    return CanonicalExample(
        dataset="pubmedqa",
        split=split,
        id=stable_example_id("pubmedqa", split, source_id),
        question=question,
        context=context,
        choices=tuple(choices),
        label=data.get("Correct Answer", data.get("label")),
        metadata={
            "source_id": source_id,
            "option_labels": option_labels,
            "correct_option": data.get("Correct Option", data.get("correct_option")),
            "long_answer": data.get("Long Answer", data.get("long_answer")),
        },
    )


def _normalize_medqa(row: dict[str, Any], split: str, source_index: int) -> CanonicalExample:
    question = row.get("question")
    if not question:
        raise ValueError("MedQA record has no question")
    raw_options = row.get("options") or row.get("choices") or []
    if isinstance(raw_options, dict):
        option_labels = list(raw_options)
        choices = [raw_options[label] for label in option_labels]
    elif raw_options and isinstance(raw_options[0], dict):
        option_labels = [str(option["key"]) for option in raw_options]
        choices = [option["value"] for option in raw_options]
    else:
        choices = list(raw_options)
        option_labels = [chr(65 + index) for index in range(len(choices))]
    source_id = row.get("id", f"{split}:{source_index}")
    return CanonicalExample(
        dataset="medqa",
        split=split,
        id=stable_example_id("medqa", split, source_id),
        question=question,
        context=row.get("context"),
        choices=tuple(choices),
        label=row.get("answer_idx", row.get("label")),
        metadata={
            "source_id": source_id,
            "answer_text": row.get("answer", (row.get("metadata") or {}).get("answer_text")),
            "meta_info": row.get("meta_info", (row.get("metadata") or {}).get("meta_info")),
            "option_labels": option_labels,
        },
    )


def _normalize_healthsearchqa(row: dict[str, Any], split: str, source_index: int) -> CanonicalExample:
    question = row.get("question")
    if not question:
        raise ValueError("HealthSearchQA record has no question")
    source_id = row.get("id", f"{split}:{source_index}")
    return CanonicalExample(
        dataset="healthsearchqa",
        split=split,
        id=stable_example_id("healthsearchqa", split, source_id),
        question=question,
        context=row.get("context"),
        choices=(),
        label=None,
        metadata={"source_id": source_id},
    )


def normalize_source_record(
    dataset: str,
    split: str,
    row: dict[str, Any],
    source_index: int = 0,
) -> CanonicalExample:
    """Convert a source-native or legacy canonical record into schema v1."""
    if _is_canonical(row):
        return CanonicalExample.from_mapping(row, dataset=dataset, split=split)
    if dataset == "pubmedqa":
        return _normalize_pubmedqa(row, split, source_index)
    if dataset == "medqa":
        return _normalize_medqa(row, split, source_index)
    if dataset == "healthsearchqa":
        return _normalize_healthsearchqa(row, split, source_index)
    raise ValueError(f"No normalizer registered for {dataset!r}")
