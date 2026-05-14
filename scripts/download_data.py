from __future__ import annotations

import argparse
import json
from pathlib import Path

from datasets import load_dataset


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def normalize_pubmedqa(split: str) -> list[dict]:
    dataset = load_dataset("openlifescienceai/pubmedqa", split=split)
    rows = []
    for sample in dataset:
        data = sample["data"]
        options = data.get("Options", {})
        sorted_option_keys = sorted(options.keys())
        rows.append(
            {
                "dataset": "pubmedqa",
                "split": split,
                "id": sample["id"],
                "question": data["Question"],
                "context": " ".join(data.get("Context", [])),
                "choices": [options[key] for key in sorted_option_keys],
                "label": data.get("Correct Answer"),
                "metadata": {
                    "option_labels": sorted_option_keys,
                    "correct_option": data.get("Correct Option"),
                    "long_answer": data.get("Long Answer"),
                },
            }
        )
    return rows


def normalize_medqa(split: str) -> list[dict]:
    dataset = load_dataset(
        "fzkuji/MedQA",
        "med_qa_en_source",
        split=split,
    )
    rows = []
    for sample in dataset:
        label = sample.get("answer_idx")
        options = sample["options"]
        rows.append(
            {
                "dataset": "medqa",
                "split": split,
                "id": str(sample.get("meta_info", "")) + f"::{len(rows)}",
                "question": sample["question"],
                "context": None,
                "choices": [option["value"] for option in options],
                "label": label,
                "metadata": {
                    "answer_text": sample.get("answer"),
                    "meta_info": sample.get("meta_info"),
                    "option_labels": [option["key"] for option in options],
                },
            }
        )
    return rows


def normalize_healthsearchqa() -> list[dict]:
    dataset = load_dataset("aisc-team-d1/healthsearchqa", split="train")
    rows = []
    for sample in dataset:
        rows.append(
            {
                "dataset": "healthsearchqa",
                "split": "train",
                "id": sample.get("id"),
                "question": sample["question"],
                "context": None,
                "choices": [],
                "label": None,
                "metadata": {},
            }
        )
    return rows


def build_manifest(downloaded: dict[str, dict[str, int]]) -> dict:
    return {
        "datasets": downloaded,
        "format": "jsonl",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and normalize medical QA datasets.")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["pubmedqa", "medqa", "healthsearchqa"],
        choices=["pubmedqa", "medqa", "healthsearchqa"],
    )
    parser.add_argument("--output-dir", default="data/raw")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    manifest: dict[str, dict[str, int]] = {}

    if "pubmedqa" in args.datasets:
        manifest["pubmedqa"] = {}
        for split in ["train", "validation", "test"]:
            rows = normalize_pubmedqa(split)
            write_jsonl(output_dir / "pubmedqa" / f"{split}.jsonl", rows)
            manifest["pubmedqa"][split] = len(rows)

    if "medqa" in args.datasets:
        manifest["medqa"] = {}
        for split in ["train", "validation", "test"]:
            rows = normalize_medqa(split)
            write_jsonl(output_dir / "medqa" / f"{split}.jsonl", rows)
            manifest["medqa"][split] = len(rows)

    if "healthsearchqa" in args.datasets:
        rows = normalize_healthsearchqa()
        write_jsonl(output_dir / "healthsearchqa" / "train.jsonl", rows)
        manifest["healthsearchqa"] = {"train": len(rows)}

    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(build_manifest(manifest), indent=2), encoding="utf-8")
    print(json.dumps(build_manifest(manifest), indent=2))


if __name__ == "__main__":
    main()
