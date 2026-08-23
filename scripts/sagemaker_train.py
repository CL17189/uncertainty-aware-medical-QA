from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

from medical_uq.training.formatting import format_training_prompt, target_option_label


def load_rows(channel: Path, split: str) -> list[dict[str, Any]]:
    path = channel / f"{split}.parquet" if channel.is_dir() else channel
    return pq.read_table(path).to_pylist()


class MedicalQADataset(Dataset):
    def __init__(self, rows: list[dict[str, Any]], tokenizer, max_length: int) -> None:
        self.items = []
        for row in rows:
            prompt_ids = tokenizer(
                format_training_prompt(row),
                add_special_tokens=True,
                truncation=True,
                max_length=max_length - 8,
            )["input_ids"]
            answer_ids = tokenizer(
                f" {target_option_label(row)}{tokenizer.eos_token or ''}",
                add_special_tokens=False,
            )["input_ids"]
            input_ids = (prompt_ids + answer_ids)[:max_length]
            labels = ([-100] * len(prompt_ids) + answer_ids)[:max_length]
            self.items.append({"input_ids": input_ids, "labels": labels})

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> dict[str, list[int]]:
        return self.items[index]


class CausalLMCollator:
    def __init__(self, pad_token_id: int) -> None:
        self.pad_token_id = pad_token_id

    def __call__(self, features: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        input_ids = pad_sequence(
            [torch.tensor(item["input_ids"]) for item in features],
            batch_first=True,
            padding_value=self.pad_token_id,
        )
        labels = pad_sequence(
            [torch.tensor(item["labels"]) for item in features],
            batch_first=True,
            padding_value=-100,
        )
        return {"input_ids": input_ids, "attention_mask": input_ids.ne(self.pad_token_id), "labels": labels}


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune a small causal LM on canonical Medical QA Parquet.")
    parser.add_argument("--model-name", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--training-dir", default=os.environ.get("SM_CHANNEL_TRAINING", "/opt/ml/input/data/training"))
    parser.add_argument("--model-dir", default=os.environ.get("SM_MODEL_DIR", "/opt/ml/model"))
    parser.add_argument("--output-dir", default=os.environ.get("SM_OUTPUT_DATA_DIR", "/opt/ml/output/data"))
    args = parser.parse_args()

    rows = load_rows(Path(args.training_dir), "train")
    if args.max_samples is not None:
        rows = rows[: args.max_samples]

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model_name)
    dataset = MedicalQADataset(rows, tokenizer, args.max_length)
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        logging_steps=10,
        save_strategy="epoch",
        report_to="none",
        remove_unused_columns=False,
        fp16=torch.cuda.is_available(),
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=CausalLMCollator(tokenizer.pad_token_id),
    )
    metrics = trainer.train().metrics
    trainer.save_model(args.model_dir)
    tokenizer.save_pretrained(args.model_dir)
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    (Path(args.output_dir) / "training_metrics.json").write_text(
        json.dumps({key: float(value) for key, value in metrics.items()}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
