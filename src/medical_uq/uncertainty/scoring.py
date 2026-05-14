from __future__ import annotations


def uncertainty_level(confidence: float) -> str:
    if confidence >= 0.80:
        return "low"
    if confidence >= 0.60:
        return "medium"
    return "high"


def should_abstain(confidence: float, threshold: float) -> bool:
    return confidence < threshold


def uncertainty_from_agreement(agreement: float) -> float:
    return 1.0 - agreement
