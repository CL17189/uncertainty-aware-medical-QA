from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

SCHEMA_VERSION = "1.0.0"
ALLOWED_DATASETS = frozenset({"pubmedqa", "medqa", "healthsearchqa"})
ALLOWED_SPLITS = frozenset({"train", "validation", "test"})


def normalize_text(value: str) -> str:
    """Normalize text for deterministic comparisons without altering stored content."""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", value)).strip()


def stable_example_id(dataset: str, split: str, source_id: object) -> str:
    source_text = normalize_text(str(source_id))
    prefix = f"{dataset}:{split}:"
    if source_text.startswith(prefix):
        return source_text
    return f"{prefix}{source_text}"


@dataclass(frozen=True, slots=True)
class CanonicalExample:
    dataset: str
    split: str
    id: str
    question: str
    context: str | None
    choices: tuple[str, ...]
    label: str | None
    metadata: dict[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION
    supervision_type: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "dataset", normalize_text(str(self.dataset)).lower())
        object.__setattr__(self, "split", normalize_text(str(self.split)).lower())
        object.__setattr__(self, "id", normalize_text(str(self.id)))
        object.__setattr__(self, "question", normalize_text(str(self.question)))
        context = None if self.context is None else normalize_text(str(self.context))
        object.__setattr__(self, "context", context or None)
        object.__setattr__(self, "choices", tuple(normalize_text(str(choice)) for choice in self.choices))
        label = None if self.label is None else normalize_text(str(self.label))
        object.__setattr__(self, "label", label or None)
        object.__setattr__(self, "metadata", dict(self.metadata or {}))
        object.__setattr__(
            self,
            "supervision_type",
            self.supervision_type or ("supervised" if self.label is not None else "unlabelled"),
        )

    @classmethod
    def from_mapping(
        cls,
        row: dict[str, Any],
        *,
        dataset: str | None = None,
        split: str | None = None,
    ) -> CanonicalExample:
        metadata = row.get("metadata", {})
        if isinstance(metadata, str):
            metadata = json.loads(metadata)
        if "metadata_json" in row and not metadata:
            metadata = json.loads(row["metadata_json"] or "{}")
        dataset_name = dataset or row["dataset"]
        return cls(
            dataset=dataset_name,
            split=split or row["split"],
            id=stable_example_id(dataset_name, split or row["split"], row["id"]),
            question=row["question"],
            context=row.get("context"),
            choices=tuple(row.get("choices") or ()),
            label=row.get("label"),
            metadata=dict(metadata or {}),
            schema_version=row.get("schema_version", SCHEMA_VERSION),
            supervision_type=row.get("supervision_type", ""),
        )

    def to_json_record(self) -> dict[str, Any]:
        return {
            "dataset": self.dataset,
            "split": self.split,
            "id": self.id,
            "question": self.question,
            "context": self.context,
            "choices": list(self.choices),
            "label": self.label,
            "metadata": self.metadata,
            "schema_version": self.schema_version,
            "supervision_type": self.supervision_type,
        }

    def to_parquet_record(self) -> dict[str, Any]:
        record = self.to_json_record()
        record.pop("metadata")
        record["metadata_json"] = json.dumps(self.metadata, ensure_ascii=False, sort_keys=True)
        return record


def canonical_arrow_schema():
    """Return the explicit Arrow contract. Importing PyArrow remains optional until I/O."""
    import pyarrow as pa

    return pa.schema(
        [
            pa.field("dataset", pa.string(), nullable=False),
            pa.field("split", pa.string(), nullable=False),
            pa.field("id", pa.string(), nullable=False),
            pa.field("question", pa.string(), nullable=False),
            pa.field("context", pa.string(), nullable=True),
            pa.field("choices", pa.list_(pa.string()), nullable=False),
            pa.field("label", pa.string(), nullable=True),
            pa.field("schema_version", pa.string(), nullable=False),
            pa.field("supervision_type", pa.string(), nullable=False),
            pa.field("metadata_json", pa.string(), nullable=False),
        ],
        metadata={
            b"schema_name": b"medical_qa_canonical",
            b"schema_version": SCHEMA_VERSION.encode("ascii"),
        },
    )


def examples_to_records(examples: Iterable[CanonicalExample]) -> list[dict[str, Any]]:
    return [example.to_parquet_record() for example in examples]
