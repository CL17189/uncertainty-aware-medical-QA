# Qwen2.5-7B-Instruct Experiment Setup

## Goal

Establish the formal baseline configuration for `Qwen/Qwen2.5-7B-Instruct` on:

- `PubMedQA` validation
- `MedQA` validation

## Ready-to-use configs

- [configs/experiments/qwen25_7b_pubmedqa_validation.yaml](/Users/lisa/Documents/Codex/2026-04-18-15-uncertainty-quantification-in-llms-healthcare/configs/experiments/qwen25_7b_pubmedqa_validation.yaml)
- [configs/experiments/qwen25_7b_medqa_validation.yaml](/Users/lisa/Documents/Codex/2026-04-18-15-uncertainty-quantification-in-llms-healthcare/configs/experiments/qwen25_7b_medqa_validation.yaml)
- [configs/experiments/qwen25_7b_pubmedqa_sc_validation.yaml](/Users/lisa/Documents/Codex/2026-04-18-15-uncertainty-quantification-in-llms-healthcare/configs/experiments/qwen25_7b_pubmedqa_sc_validation.yaml)
- [configs/experiments/qwen25_7b_pubmedqa_sc_fusion_validation.yaml](/Users/lisa/Documents/Codex/2026-04-18-15-uncertainty-quantification-in-llms-healthcare/configs/experiments/qwen25_7b_pubmedqa_sc_fusion_validation.yaml)

## Recommended commands

### First download and cache Qwen

```bash
.venv/bin/python scripts/run_baseline.py \
  --config configs/experiments/qwen25_7b_pubmedqa_validation.yaml
```

### Then run MedQA

```bash
.venv/bin/python scripts/run_baseline.py \
  --config configs/experiments/qwen25_7b_medqa_validation.yaml
```

### Run PubMedQA with self-consistency

```bash
.venv/bin/python scripts/run_baseline.py \
  --config configs/experiments/qwen25_7b_pubmedqa_sc_validation.yaml
```

### Run PubMedQA with self-consistency plus Bayesian confidence fusion

```bash
.venv/bin/python scripts/run_baseline.py \
  --config configs/experiments/qwen25_7b_pubmedqa_sc_fusion_validation.yaml
```

## Hardware note

This machine is `Apple M2 / 16 GB RAM`.

That is enough for:

- code development
- smoke tests
- small-sample MPS runs

It is not ideal for:

- full `Qwen2.5-7B-Instruct` validation at scale
- later self-consistency runs with multiple samples per question
- prompt ensembles over larger splits

## Practical recommendation

Use this local machine for:

- data preparation
- script development
- 2 to 10 sample smoke tests
- plotting and analysis

Use a remote GPU for:

- full validation runs
- self-consistency
- future calibration sweeps

## Output convention

Config-driven runs now write to:

```text
outputs/baseline/<experiment_name>/<dataset>/<split>/
```

Each run saves:

- `predictions.jsonl`
- `metrics.json`
- `run_config.json`
- `reliability_diagram.png`

## Self-consistency outputs

When self-consistency is enabled, each prediction record also includes:

- `raw_samples`
- `parsed_samples`
- `majority_label`
- `agreement`
- `predictive_entropy`
- `valid_fraction`

The metrics file additionally reports aggregate self-consistency uncertainty statistics.

## Confidence fusion outputs

When Bayesian confidence fusion is enabled, each prediction record additionally includes:

- `decision_confidence`
- `confidence_fusion.posterior_mean`
- `confidence_fusion.posterior_variance`
- `confidence_fusion.lower_credible_bound`
- `confidence_fusion.upper_credible_bound`

The metrics file additionally reports:

- `fusion_mean_decision_confidence`
- `fusion_abstention_rate`
- `fusion_error_auroc`
- `fusion_error_auprc`
