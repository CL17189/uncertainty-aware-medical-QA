from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import pyarrow.parquet as pq

from medical_uq.data_platform.io import read_parquet, write_json, write_jsonl
from medical_uq.data_platform.pipeline import build_dataset_version, read_manifest
from medical_uq.data_platform.quality import deduplicate_examples, validate_examples
from medical_uq.data_platform.schema import CanonicalExample
from medical_uq.data_platform.sources import normalize_source_record
from medical_uq.datasets.loaders import load_local_dataset
from medical_uq.training.formatting import target_option_label

PUBMED_ROW = {
    "id": "p-1",
    "data": {
        "Question": "Does treatment improve recovery?",
        "Context": ["A controlled biomedical study."],
        "Options": {"A": "yes", "B": "no", "C": "maybe"},
        "Correct Answer": "yes",
        "Correct Option": "A",
        "Long Answer": "The study reported an improvement.",
    },
}

MEDQA_ROW = {
    "question": "Which treatment is most appropriate?",
    "options": [
        {"key": "A", "value": "Treatment one"},
        {"key": "B", "value": "Treatment two"},
    ],
    "answer_idx": "B",
    "answer": "Treatment two",
    "meta_info": "step1",
}

HEALTHSEARCH_ROW = {"id": 7, "question": "How can a patient prepare for a routine appointment?"}


class SourceNormalizationTests(unittest.TestCase):
    def test_normalizes_all_three_source_shapes(self) -> None:
        pubmed = normalize_source_record("pubmedqa", "train", PUBMED_ROW)
        medqa = normalize_source_record("medqa", "validation", MEDQA_ROW, source_index=4)
        health = normalize_source_record("healthsearchqa", "train", HEALTHSEARCH_ROW)

        self.assertEqual(pubmed.label, "yes")
        self.assertEqual(target_option_label(pubmed.to_parquet_record()), "A")
        self.assertEqual(medqa.choices, ("Treatment one", "Treatment two"))
        self.assertEqual(health.supervision_type, "unlabelled")
        self.assertEqual(validate_examples([pubmed, medqa, health]), [])

    def test_invalid_supervised_label_is_actionable(self) -> None:
        example = CanonicalExample(
            dataset="medqa",
            split="train",
            id="medqa:train:1",
            question="Which answer is correct?",
            context=None,
            choices=("One", "Two"),
            label="C",
            metadata={"option_labels": ["A", "B"]},
        )
        issues = validate_examples([example])
        self.assertEqual([issue.code for issue in issues], ["invalid_label"])

    def test_deduplication_keeps_labelled_evaluation_record(self) -> None:
        train = normalize_source_record("healthsearchqa", "train", HEALTHSEARCH_ROW)
        evaluation = CanonicalExample(
            dataset="medqa",
            split="test",
            id="medqa:test:1",
            question=HEALTHSEARCH_ROW["question"],
            context=None,
            choices=("A", "B"),
            label="A",
            metadata={"option_labels": ["A", "B"]},
        )
        kept, issues = deduplicate_examples([train, evaluation])
        self.assertEqual([item.id for item in kept], ["medqa:test:1"])
        self.assertEqual(issues[0].code, "duplicate_question_removed")


class PipelineIntegrationTests(unittest.TestCase):
    def test_builds_versioned_processed_and_training_layers(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            raw = root / "raw"
            output = root / "data"
            write_jsonl(raw / "pubmedqa" / "train.jsonl", [PUBMED_ROW])
            validation_row = {
                **PUBMED_ROW,
                "id": "p-2",
                "data": {**PUBMED_ROW["data"], "Question": "Is the intervention safe?"},
            }
            write_jsonl(raw / "pubmedqa" / "validation.jsonl", [validation_row])
            write_jsonl(raw / "medqa" / "train.jsonl", [MEDQA_ROW])
            write_jsonl(raw / "healthsearchqa" / "train.jsonl", [HEALTHSEARCH_ROW])
            write_json(
                raw / "manifest.json",
                {
                    "artifacts": [
                        {
                            "path": "pubmedqa/train.jsonl",
                            "source": "huggingface://openlifescienceai/pubmedqa",
                            "source_split": "train",
                        }
                    ]
                },
            )

            raw_loaded = load_local_dataset(raw, "medqa", "train")
            self.assertEqual(raw_loaded[0].label, "B")
            result = build_dataset_version(raw, output, "test-1")
            manifest = read_manifest(result.manifest_path)

            self.assertEqual(result.rows, 4)
            self.assertEqual(manifest["schema_version"], "1.0.0")
            self.assertEqual(manifest["quality"]["errors"], 0)
            pubmed_artifact = next(
                item for item in manifest["raw_artifacts"] if item["path"] == "pubmedqa/train.jsonl"
            )
            self.assertEqual(pubmed_artifact["source"], "huggingface://openlifescienceai/pubmedqa")
            self.assertEqual(pq.read_table(result.training_dir / "train.parquet").num_rows, 2)
            self.assertEqual(pq.read_table(result.training_dir / "validation.parquet").num_rows, 1)
            self.assertEqual(pq.read_table(result.training_dir / "unlabelled.parquet").num_rows, 1)

            processed = read_parquet(result.processed_dir / "pubmedqa" / "train.parquet")
            self.assertEqual(processed[0].metadata["correct_option"], "A")
            loaded = load_local_dataset(result.training_dir, "medqa", "train")
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0].label, "B")

            report = json.loads(result.quality_report_path.read_text(encoding="utf-8"))
            self.assertEqual(report["status"], "passed")


if __name__ == "__main__":
    unittest.main()
