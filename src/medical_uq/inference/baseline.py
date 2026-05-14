from __future__ import annotations

from dataclasses import dataclass

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


@dataclass
class ChoicePrediction:
    prediction: str
    confidence: float
    probabilities: dict[str, float]
    raw_scores: dict[str, float]


@dataclass
class GenerationSample:
    text: str


class MultipleChoiceBaseline:
    def __init__(
        self,
        model_name: str,
        device: str = "auto",
        dtype: str = "auto",
        local_files_only: bool = False,
        attn_implementation: str | None = None,
    ) -> None:
        resolved_device = self._resolve_device(device)
        resolved_dtype = self._resolve_dtype(dtype, resolved_device)
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            local_files_only=local_files_only,
        )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        model_kwargs = {
            "dtype": resolved_dtype,
            "local_files_only": local_files_only,
            "low_cpu_mem_usage": True,
        }
        if attn_implementation:
            model_kwargs["attn_implementation"] = attn_implementation

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            **model_kwargs,
        )
        self.model.to(resolved_device)
        self.model.eval()
        self.resolved_device = resolved_device
        self.resolved_dtype = resolved_dtype
        self.device = next(self.model.parameters()).device

    @staticmethod
    def _resolve_device(device: str) -> str:
        if device != "auto":
            return device
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    @staticmethod
    def _resolve_dtype(dtype: str, device: str) -> torch.dtype:
        if dtype == "float16":
            return torch.float16
        if dtype == "bfloat16":
            return torch.bfloat16
        if dtype == "float32":
            return torch.float32
        if device in {"cuda", "mps"}:
            return torch.float16
        return torch.float32

    @torch.inference_mode()
    def score_candidates(self, prompt: str, candidates: list[str]) -> ChoicePrediction:
        prompt_ids = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        prompt_ids = {key: value.to(self.device) for key, value in prompt_ids.items()}
        prompt_len = prompt_ids["input_ids"].shape[1]

        candidate_scores: dict[str, float] = {}
        for candidate in candidates:
            candidate_text = f" {candidate}"
            candidate_ids = self.tokenizer(
                candidate_text,
                return_tensors="pt",
                add_special_tokens=False,
            )
            full_ids = torch.cat(
                [prompt_ids["input_ids"], candidate_ids["input_ids"].to(self.device)],
                dim=1,
            )
            attention_mask = torch.ones_like(full_ids)
            outputs = self.model(input_ids=full_ids, attention_mask=attention_mask)
            log_probs = torch.log_softmax(outputs.logits[0], dim=-1)

            target_ids = full_ids[0, prompt_len:]
            target_positions = torch.arange(prompt_len - 1, full_ids.shape[1] - 1, device=self.device)
            token_log_probs = log_probs[target_positions, target_ids]
            candidate_scores[candidate] = float(token_log_probs.mean().item())

        score_tensor = torch.tensor(list(candidate_scores.values()), dtype=torch.float32)
        prob_tensor = torch.softmax(score_tensor, dim=0)
        probabilities = {
            candidate: float(prob)
            for candidate, prob in zip(candidate_scores.keys(), prob_tensor.tolist(), strict=True)
        }
        prediction = max(probabilities, key=probabilities.get)
        return ChoicePrediction(
            prediction=prediction,
            confidence=probabilities[prediction],
            probabilities=probabilities,
            raw_scores=candidate_scores,
        )

    @torch.inference_mode()
    def sample_responses(
        self,
        prompt: str,
        num_samples: int,
        temperature: float,
        max_new_tokens: int,
        top_p: float = 1.0,
    ) -> list[str]:
        if num_samples <= 0:
            return []

        encoded = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        input_ids = encoded["input_ids"].to(self.device)
        attention_mask = encoded.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(self.device)

        samples: list[str] = []
        for _ in range(num_samples):
            generated = self.model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                do_sample=True,
                temperature=temperature,
                top_p=top_p,
                max_new_tokens=max_new_tokens,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
            new_tokens = generated[0, input_ids.shape[1]:]
            decoded = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
            samples.append(decoded.strip())
        return samples
