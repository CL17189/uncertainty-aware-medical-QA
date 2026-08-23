from __future__ import annotations

import argparse
import json
import tarfile
from collections import defaultdict
from pathlib import Path

from medical_uq.data_platform.io import read_parquet, write_json, write_jsonl
from medical_uq.datasets.loaders import NormalizedExample, format_multiple_choice_prompt, option_labels_for_example
from medical_uq.evaluation.metrics import compute_reliability_metrics
from medical_uq.inference.baseline import MultipleChoiceBaseline


def model_directory(model_input: Path, extraction_dir: Path) -> Path:
    archive = model_input / "model.tar.gz"
    if archive.exists():
        extraction_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(archive, "r:gz") as handle:
            handle.extractall(extraction_dir, filter="data")
        return extraction_dir
    return model_input


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained Medical QA model in SageMaker Processing.")
    parser.add_argument("--model-input", default="/opt/ml/processing/input/model")
    parser.add_argument("--validation-input", default="/opt/ml/processing/input/training")
    parser.add_argument("--output-dir", default="/opt/ml/processing/output/evaluation")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    model_path = model_directory(Path(args.model_input), Path("/tmp/medical-qa-model"))
    examples = read_parquet(Path(args.validation_input) / "validation.parquet")
    predictor = MultipleChoiceBaseline(str(model_path), device=args.device)
    results_by_dataset: dict[str, dict[str, list]] = defaultdict(
        lambda: {"gold": [], "predicted": [], "probabilities": []}
    )
    predictions: list[dict] = []

    for example in examples:
        normalized = NormalizedExample(
            dataset=example.dataset,
            split=example.split,
            example_id=example.id,
            question=example.question,
            context=example.context,
            choices=list(example.choices),
            label=example.label,
            metadata=example.metadata,
        )
        labels = option_labels_for_example(normalized)
        result = predictor.score_candidates(format_multiple_choice_prompt(normalized), labels)
        gold_label = str(example.metadata.get("correct_option") or example.label)
        dataset_results = results_by_dataset[example.dataset]
        dataset_results["gold"].append(labels.index(gold_label))
        dataset_results["predicted"].append(labels.index(result.prediction))
        dataset_results["probabilities"].append([result.probabilities[label] for label in labels])
        predictions.append(
            {
                "id": example.id,
                "dataset": example.dataset,
                "gold_label": gold_label,
                "predicted_label": result.prediction,
                "confidence": result.confidence,
                "correct": result.prediction == gold_label,
            }
        )

    dataset_metrics = {
        dataset: compute_reliability_metrics(
            values["probabilities"],
            values["gold"],
            values["predicted"],
        )
        for dataset, values in sorted(results_by_dataset.items())
    }
    metrics = {
        "examples": len(examples),
        "accuracy": sum(record["correct"] for record in predictions) / len(predictions),
        "model_path": str(model_path),
        "datasets": dataset_metrics,
    }
    output_dir = Path(args.output_dir)
    write_json(output_dir / "evaluation.json", metrics)
    write_jsonl(output_dir / "predictions.jsonl", predictions)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
