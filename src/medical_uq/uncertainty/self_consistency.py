from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass


OPTION_LABEL_PATTERN = re.compile(r"\b([A-Z])\b")
START_LABEL_PATTERN = re.compile(r"^\s*[\(\[]?([A-Z])[\)\].,:]?(?:\s|$)")
ANSWER_LABEL_PATTERN = re.compile(r"ANSWER\s*[:\-]?\s*([A-Z])\b")


@dataclass
class SelfConsistencyResult:
    raw_samples: list[str]
    parsed_samples: list[str | None]
    valid_samples: list[str]
    majority_label: str | None
    agreement: float
    predictive_entropy: float
    valid_fraction: float


def parse_option_label(text: str, valid_labels: list[str]) -> str | None:
    normalized_valid_labels = {label.upper() for label in valid_labels}
    stripped = text.strip().upper()
    if not stripped:
        return None

    start_match = START_LABEL_PATTERN.search(stripped)
    if start_match:
        label = start_match.group(1)
        if label in normalized_valid_labels:
            return label

    answer_match = ANSWER_LABEL_PATTERN.search(stripped)
    if answer_match:
        label = answer_match.group(1)
        if label in normalized_valid_labels:
            return label

    for match in OPTION_LABEL_PATTERN.finditer(stripped):
        label = match.group(1)
        if label in normalized_valid_labels:
            return label
    return None


def summarize_self_consistency(samples: list[str], valid_labels: list[str]) -> SelfConsistencyResult:
    parsed_samples = [parse_option_label(sample, valid_labels) for sample in samples]
    valid_samples = [sample for sample in parsed_samples if sample is not None]

    if not valid_samples:
        return SelfConsistencyResult(
            raw_samples=samples,
            parsed_samples=parsed_samples,
            valid_samples=[],
            majority_label=None,
            agreement=0.0,
            predictive_entropy=math.nan,
            valid_fraction=0.0,
        )

    counts = Counter(valid_samples)
    total = sum(counts.values())
    majority_label, majority_count = counts.most_common(1)[0]
    agreement = majority_count / total

    entropy = 0.0
    for count in counts.values():
        probability = count / total
        entropy -= probability * math.log(probability + 1e-12)

    return SelfConsistencyResult(
        raw_samples=samples,
        parsed_samples=parsed_samples,
        valid_samples=valid_samples,
        majority_label=majority_label,
        agreement=agreement,
        predictive_entropy=entropy,
        valid_fraction=total / max(len(samples), 1),
    )
