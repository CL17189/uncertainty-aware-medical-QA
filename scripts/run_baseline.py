from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
os.environ.setdefault("XDG_CACHE_HOME", str(ROOT / ".cache"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))
os.environ.setdefault("HF_HOME", str(ROOT / "hf_cache"))
os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "1")
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from medical_uq.config import load_config, nested_get
from medical_uq.datasets.loaders import (
    format_multiple_choice_prompt,
    load_local_dataset,
    option_label_to_choice,
    option_labels_for_example,
)
from medical_uq.evaluation.metrics import (
    compute_error_detection_metrics,
    compute_reliability_metrics,
    plot_reliability_diagram,
)
from medical_uq.inference.baseline import MultipleChoiceBaseline
from medical_uq.uncertainty.fusion import bayesian_confidence_fusion
from medical_uq.uncertainty.scoring import (
    should_abstain,
    uncertainty_from_agreement,
    uncertainty_level,
)
from medical_uq.uncertainty.self_consistency import summarize_self_consistency


def option_labels(num_choices: int) -> list[str]:
    return [chr(65 + index) for index in range(num_choices)]


def normalize_label(example_label: str | None, num_choices: int) -> str | None:
    if example_label is None:
        return None
    stripped = example_label.strip()
    labels = option_labels(num_choices)
    if stripped in labels:
        return stripped
    lowered = stripped.lower()
    if lowered in {"yes", "no", "maybe"}:
        return lowered
    return stripped


def slugify_model_name(model_name: str) -> str:
    return model_name.replace("/", "__").replace(":", "_")


def example_gold_option_label(example, normalized_label: str | None) -> str | None:
    correct_option = example.metadata.get("correct_option")
    if correct_option:
        return str(correct_option).strip().upper()

    labels = option_labels_for_example(example)
    normalized_option_labels = [label.upper() for label in labels]
    if normalized_label and normalized_label.upper() in normalized_option_labels:
        return normalized_label.upper()
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Run baseline multiple-choice inference.")
    parser.add_argument("--config")
    parser.add_argument("--dataset", choices=["pubmedqa", "medqa"])
    parser.add_argument("--split")
    parser.add_argument("--data-root")
    parser.add_argument("--model-name")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output-dir")
    parser.add_argument("--abstain-threshold", type=float)
    parser.add_argument("--device")
    parser.add_argument("--dtype", choices=["auto", "float16", "bfloat16", "float32"])
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--experiment-name")
    parser.add_argument("--enable-self-consistency", action="store_true")
    parser.add_argument("--sc-num-samples", type=int)
    parser.add_argument("--sc-temperature", type=float)
    parser.add_argument("--sc-top-p", type=float)
    parser.add_argument("--sc-max-new-tokens", type=int)
    parser.add_argument("--enable-confidence-fusion", action="store_true")
    parser.add_argument("--fusion-prior-alpha", type=float)
    parser.add_argument("--fusion-prior-beta", type=float)
    parser.add_argument("--fusion-logprob-weight", type=float)
    parser.add_argument("--fusion-self-consistency-weight", type=float)
    parser.add_argument("--fusion-credible-mass", type=float)
    parser.add_argument("--fusion-decision-mode", choices=["posterior_mean", "lower_bound"])
    args = parser.parse_args()

    config = load_config(args.config) if args.config else {}

    dataset_name = args.dataset or nested_get(config, "data", "dataset")
    split = args.split or nested_get(config, "data", "split", default="validation")
    data_root = args.data_root or nested_get(config, "data", "root", default="data/raw")
    model_name = args.model_name or nested_get(config, "model", "name")
    limit = args.limit if args.limit is not None else nested_get(config, "data", "limit", default=50)
    output_root = args.output_dir or nested_get(config, "run", "output_dir", default="outputs/baseline")
    abstain_threshold = (
        args.abstain_threshold
        if args.abstain_threshold is not None
        else nested_get(config, "run", "abstain_threshold", default=0.60)
    )
    device = args.device or nested_get(config, "model", "device", default="auto")
    dtype = args.dtype or nested_get(config, "model", "dtype", default="auto")
    local_files_only = args.local_files_only or bool(nested_get(config, "model", "local_files_only", default=False))
    self_consistency_enabled = args.enable_self_consistency or bool(
        nested_get(config, "self_consistency", "enabled", default=False)
    )
    sc_num_samples = (
        args.sc_num_samples
        if args.sc_num_samples is not None
        else nested_get(config, "self_consistency", "num_samples", default=0)
    )
    sc_temperature = (
        args.sc_temperature
        if args.sc_temperature is not None
        else nested_get(config, "self_consistency", "temperature", default=0.7)
    )
    sc_top_p = (
        args.sc_top_p
        if args.sc_top_p is not None
        else nested_get(config, "self_consistency", "top_p", default=1.0)
    )
    sc_max_new_tokens = (
        args.sc_max_new_tokens
        if args.sc_max_new_tokens is not None
        else nested_get(config, "self_consistency", "max_new_tokens", default=4)
    )
    confidence_fusion_enabled = args.enable_confidence_fusion or bool(
        nested_get(config, "confidence_fusion", "enabled", default=False)
    )
    fusion_prior_alpha = (
        args.fusion_prior_alpha
        if args.fusion_prior_alpha is not None
        else nested_get(config, "confidence_fusion", "prior_alpha", default=1.0)
    )
    fusion_prior_beta = (
        args.fusion_prior_beta
        if args.fusion_prior_beta is not None
        else nested_get(config, "confidence_fusion", "prior_beta", default=1.0)
    )
    fusion_logprob_weight = (
        args.fusion_logprob_weight
        if args.fusion_logprob_weight is not None
        else nested_get(config, "confidence_fusion", "logprob_weight", default=2.0)
    )
    fusion_sc_weight = (
        args.fusion_self_consistency_weight
        if args.fusion_self_consistency_weight is not None
        else nested_get(config, "confidence_fusion", "self_consistency_weight", default=3.0)
    )
    fusion_credible_mass = (
        args.fusion_credible_mass
        if args.fusion_credible_mass is not None
        else nested_get(config, "confidence_fusion", "credible_mass", default=0.90)
    )
    fusion_decision_mode = (
        args.fusion_decision_mode
        or nested_get(config, "confidence_fusion", "decision_mode", default="posterior_mean")
    )
    experiment_name = (
        args.experiment_name
        or nested_get(config, "experiment", "name")
        or slugify_model_name(model_name or "model")
    )

    if not dataset_name:
        raise ValueError("A dataset must be provided via --dataset or config.")
    if not model_name:
        raise ValueError("A model name must be provided via --model-name or config.")

    examples = load_local_dataset(data_root, dataset_name, split, limit=limit)
    predictor = MultipleChoiceBaseline(
        model_name,
        device=device,
        dtype=dtype,
        local_files_only=local_files_only,
    )

    output_dir = Path(output_root) / experiment_name / dataset_name / split
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = output_dir / "predictions.jsonl"

    gold_indices: list[int] = []
    predicted_indices: list[int] = []
    all_probabilities: list[list[float]] = []
    confidences: list[float] = []
    correctness: list[int] = []
    sc_agreements: list[float] = []
    sc_entropies: list[float] = []
    sc_error_labels: list[int] = []
    fusion_decision_confidences: list[float] = []
    fusion_error_labels: list[int] = []

    with predictions_path.open("w", encoding="utf-8") as handle:
        for example in tqdm(examples, desc=f"Running {dataset_name} baseline"):
            if not example.choices or example.label is None:
                continue

            labels = option_labels(len(example.choices))
            prompt = format_multiple_choice_prompt(example)

            if dataset_name == "pubmedqa":
                candidate_texts = [choice.lower() for choice in example.choices]
            else:
                candidate_texts = labels

            result = predictor.score_candidates(prompt, candidate_texts)

            normalized_label = normalize_label(example.label, len(example.choices))
            gold_option_label = example_gold_option_label(example, normalized_label)
            predicted_label = result.prediction
            gold_index = candidate_texts.index(normalized_label)
            pred_index = candidate_texts.index(predicted_label)

            gold_indices.append(gold_index)
            predicted_indices.append(pred_index)
            prob_vector = [result.probabilities[candidate] for candidate in candidate_texts]
            all_probabilities.append(prob_vector)
            confidences.append(result.confidence)
            is_correct = int(predicted_label == normalized_label)
            correctness.append(is_correct)

            self_consistency_record = None
            sc_result = None
            if self_consistency_enabled and sc_num_samples > 0:
                valid_option_labels = [label.upper() for label in option_labels_for_example(example)]
                sampled_responses = predictor.sample_responses(
                    prompt,
                    num_samples=sc_num_samples,
                    temperature=sc_temperature,
                    max_new_tokens=sc_max_new_tokens,
                    top_p=sc_top_p,
                )
                sc_result = summarize_self_consistency(sampled_responses, valid_option_labels)
                label_to_choice = option_label_to_choice(example)
                majority_answer = (
                    label_to_choice.get(sc_result.majority_label) if sc_result.majority_label is not None else None
                )
                sc_is_correct = None
                if gold_option_label is not None and sc_result.majority_label is not None:
                    sc_is_correct = sc_result.majority_label == gold_option_label
                    sc_error_labels.append(int(not sc_is_correct))
                    sc_agreements.append(sc_result.agreement)
                    sc_entropies.append(sc_result.predictive_entropy)

                self_consistency_record = {
                    "enabled": True,
                    "num_samples": sc_num_samples,
                    "temperature": sc_temperature,
                    "top_p": sc_top_p,
                    "max_new_tokens": sc_max_new_tokens,
                    "raw_samples": sc_result.raw_samples,
                    "parsed_samples": sc_result.parsed_samples,
                    "majority_label": sc_result.majority_label,
                    "majority_answer": majority_answer,
                    "agreement": sc_result.agreement,
                    "predictive_entropy": sc_result.predictive_entropy,
                    "valid_fraction": sc_result.valid_fraction,
                    "uncertainty": uncertainty_from_agreement(sc_result.agreement),
                    "correct": sc_is_correct,
                }

            fusion_record = None
            decision_confidence = result.confidence
            if confidence_fusion_enabled:
                fusion_result = bayesian_confidence_fusion(
                    logprob_confidence=result.confidence,
                    self_consistency_agreement=sc_result.agreement if sc_result is not None else None,
                    self_consistency_valid_fraction=sc_result.valid_fraction if sc_result is not None else None,
                    prior_alpha=fusion_prior_alpha,
                    prior_beta=fusion_prior_beta,
                    logprob_weight=fusion_logprob_weight,
                    self_consistency_weight=fusion_sc_weight,
                    credible_mass=fusion_credible_mass,
                    decision_mode=fusion_decision_mode,
                )
                decision_confidence = fusion_result.decision_confidence
                fusion_decision_confidences.append(decision_confidence)
                fusion_error_labels.append(int(not is_correct))
                fusion_record = {
                    "enabled": True,
                    "decision_mode": fusion_decision_mode,
                    "posterior_alpha": fusion_result.posterior_alpha,
                    "posterior_beta": fusion_result.posterior_beta,
                    "posterior_mean": fusion_result.posterior_mean,
                    "posterior_variance": fusion_result.posterior_variance,
                    "lower_credible_bound": fusion_result.lower_credible_bound,
                    "upper_credible_bound": fusion_result.upper_credible_bound,
                    "decision_confidence": fusion_result.decision_confidence,
                    "evidence": fusion_result.evidence,
                }

            record = {
                "id": example.example_id,
                "question": example.question,
                "context": example.context,
                "choices": example.choices,
                "gold_label": normalized_label,
                "gold_option_label": gold_option_label,
                "predicted_label": predicted_label,
                "confidence": result.confidence,
                "decision_confidence": decision_confidence,
                "uncertainty_level": uncertainty_level(result.confidence),
                "decision_uncertainty_level": uncertainty_level(decision_confidence),
                "abstain": should_abstain(decision_confidence, abstain_threshold),
                "correct": bool(is_correct),
                "probabilities": result.probabilities,
                "raw_scores": result.raw_scores,
                "self_consistency": self_consistency_record,
                "confidence_fusion": fusion_record,
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    metrics = compute_reliability_metrics(all_probabilities, gold_indices, predicted_indices)
    metrics["model_name"] = model_name
    metrics["device"] = predictor.resolved_device
    metrics["dtype"] = str(predictor.resolved_dtype).replace("torch.", "")
    metrics["dataset"] = dataset_name
    metrics["split"] = split
    metrics["num_examples"] = len(all_probabilities)
    metrics["abstain_threshold"] = abstain_threshold
    metrics["abstention_rate"] = float(
        sum(1 for confidence in confidences if confidence < abstain_threshold) / max(len(confidences), 1)
    )
    metrics["self_consistency_enabled"] = bool(self_consistency_enabled and sc_num_samples > 0)
    if sc_agreements:
        metrics["self_consistency_mean_agreement"] = float(sum(sc_agreements) / len(sc_agreements))
        metrics["self_consistency_mean_uncertainty"] = float(
            sum(uncertainty_from_agreement(score) for score in sc_agreements) / len(sc_agreements)
        )
    if sc_entropies:
        metrics["self_consistency_mean_predictive_entropy"] = float(sum(sc_entropies) / len(sc_entropies))
    metrics.update(
        compute_error_detection_metrics(
            sc_error_labels,
            [uncertainty_from_agreement(score) for score in sc_agreements],
            prefix="self_consistency",
        )
    )
    metrics["confidence_fusion_enabled"] = bool(confidence_fusion_enabled)
    if fusion_decision_confidences:
        metrics["fusion_mean_decision_confidence"] = float(
            sum(fusion_decision_confidences) / len(fusion_decision_confidences)
        )
        metrics["fusion_abstention_rate"] = float(
            sum(1 for score in fusion_decision_confidences if score < abstain_threshold)
            / len(fusion_decision_confidences)
        )
    metrics.update(
        compute_error_detection_metrics(
            fusion_error_labels,
            [1.0 - score for score in fusion_decision_confidences],
            prefix="fusion",
        )
    )

    metrics_path = output_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    run_config = {
        "experiment_name": experiment_name,
        "model": {
            "name": model_name,
            "device": predictor.resolved_device,
            "dtype": metrics["dtype"],
            "local_files_only": local_files_only,
        },
        "data": {
            "root": data_root,
            "dataset": dataset_name,
            "split": split,
            "limit": limit,
        },
        "run": {
            "output_dir": str(output_dir),
            "abstain_threshold": abstain_threshold,
        },
        "self_consistency": {
            "enabled": self_consistency_enabled,
            "num_samples": sc_num_samples,
            "temperature": sc_temperature,
            "top_p": sc_top_p,
            "max_new_tokens": sc_max_new_tokens,
        },
        "confidence_fusion": {
            "enabled": confidence_fusion_enabled,
            "prior_alpha": fusion_prior_alpha,
            "prior_beta": fusion_prior_beta,
            "logprob_weight": fusion_logprob_weight,
            "self_consistency_weight": fusion_sc_weight,
            "credible_mass": fusion_credible_mass,
            "decision_mode": fusion_decision_mode,
        },
        "source_config": args.config,
    }
    (output_dir / "run_config.json").write_text(json.dumps(run_config, indent=2), encoding="utf-8")

    figure_path = output_dir / "reliability_diagram.png"
    plot_reliability_diagram(confidences, correctness, figure_path)

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
