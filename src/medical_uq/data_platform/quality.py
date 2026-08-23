from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from typing import Any

from medical_uq.data_platform.schema import (
    ALLOWED_DATASETS,
    ALLOWED_SPLITS,
    SCHEMA_VERSION,
    CanonicalExample,
    normalize_text,
)


@dataclass(frozen=True, slots=True)
class QualityIssue:
    code: str
    severity: str
    message: str
    example_id: str | None = None
    dataset: str | None = None
    split: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {key: value for key, value in asdict(self).items() if value is not None}


def _issue(code: str, message: str, example: CanonicalExample, severity: str = "error") -> QualityIssue:
    return QualityIssue(
        code=code,
        severity=severity,
        message=message,
        example_id=example.id,
        dataset=example.dataset,
        split=example.split,
    )


def deduplicate_examples(
    examples: Iterable[CanonicalExample],
) -> tuple[list[CanonicalExample], list[QualityIssue]]:
    """Remove exact normalized-question duplicates while protecting evaluation splits."""
    groups: dict[str, list[CanonicalExample]] = defaultdict(list)
    for example in examples:
        groups[normalize_text(example.question).casefold()].append(example)

    split_priority = {"test": 0, "validation": 1, "train": 2}
    kept: list[CanonicalExample] = []
    issues: list[QualityIssue] = []
    for group in groups.values():
        ranked = sorted(
            group,
            key=lambda item: (
                item.supervision_type != "supervised",
                split_priority[item.split],
                item.dataset,
                item.id,
            ),
        )
        kept.append(ranked[0])
        for duplicate in ranked[1:]:
            issues.append(
                _issue(
                    "duplicate_question_removed",
                    f"Question duplicates {ranked[0].id}; the retained record protects labelled evaluation data.",
                    duplicate,
                    severity="warning",
                )
            )
    return sorted(kept, key=lambda item: (item.dataset, item.split, item.id)), issues


def validate_examples(examples: Iterable[CanonicalExample]) -> list[QualityIssue]:
    issues: list[QualityIssue] = []
    seen_ids: set[str] = set()

    for example in examples:
        if example.id in seen_ids:
            issues.append(_issue("duplicate_id", "Canonical ID is not unique.", example))
        seen_ids.add(example.id)

        if example.dataset not in ALLOWED_DATASETS:
            issues.append(_issue("invalid_dataset", "Dataset is not registered in the data contract.", example))
        if example.split not in ALLOWED_SPLITS:
            issues.append(_issue("invalid_split", "Split must be train, validation, or test.", example))
        if example.schema_version != SCHEMA_VERSION:
            issues.append(
                _issue(
                    "invalid_schema_version",
                    "Record schema version does not match the pipeline.",
                    example,
                )
            )
        if not example.question:
            issues.append(_issue("missing_question", "Question is required.", example))
        if len(set(example.choices)) != len(example.choices):
            issues.append(
                _issue(
                    "duplicate_choices",
                    "Source record repeats an answer choice; option labels remain usable.",
                    example,
                    severity="warning",
                )
            )

        if example.supervision_type == "supervised":
            if len(example.choices) < 2:
                issues.append(_issue("missing_choices", "A supervised record needs at least two choices.", example))
            option_labels = [str(value) for value in example.metadata.get("option_labels", [])]
            valid_labels = set(example.choices) | set(option_labels)
            if example.label not in valid_labels:
                issues.append(_issue("invalid_label", "Label does not resolve to a choice or option label.", example))
        elif example.label is not None:
            issues.append(_issue("unexpected_label", "An unlabelled record cannot contain a label.", example))

    return issues


def build_quality_report(
    examples_before_deduplication: list[CanonicalExample],
    examples_after_deduplication: list[CanonicalExample],
    issues: list[QualityIssue],
    normalization_failures: list[dict[str, Any]],
) -> dict[str, Any]:
    counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    labels: dict[str, Counter[str]] = defaultdict(Counter)
    for example in examples_after_deduplication:
        counts[example.dataset][example.split] += 1
        if example.label is not None:
            labels[f"{example.dataset}/{example.split}"][example.label] += 1

    errors = sum(issue.severity == "error" for issue in issues) + len(normalization_failures)
    warnings = sum(issue.severity == "warning" for issue in issues)
    status = "failed" if errors else ("passed_with_warnings" if warnings else "passed")
    return {
        "status": status,
        "summary": {
            "input_rows": len(examples_before_deduplication) + len(normalization_failures),
            "valid_rows": len(examples_after_deduplication),
            "normalization_failures": len(normalization_failures),
            "duplicates_removed": len(examples_before_deduplication) - len(examples_after_deduplication),
            "errors": errors,
            "warnings": warnings,
        },
        "rows_by_dataset_and_split": {dataset: dict(splits) for dataset, splits in sorted(counts.items())},
        "label_distribution": {key: dict(value) for key, value in sorted(labels.items())},
        "issues": [issue.to_dict() for issue in issues],
        "normalization_failures": normalization_failures,
    }
