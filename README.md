# Medical UQ Project

Research prototype for uncertainty-aware medical QA and clinical text reliability.

## Recommended environment

Use Python `3.11` or `3.12`. The current local interpreter is Python `3.14`, which is ahead of the most stable PyTorch/Transformers support window.

## Quickstart

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
.venv/bin/python scripts/download_data.py --datasets pubmedqa medqa healthsearchqa
.venv/bin/python scripts/run_baseline.py \
  --config configs/experiments/qwen25_7b_pubmedqa_validation.yaml
```

## Project layout

```text
configs/
data/
notebooks/
outputs/
reports/
scripts/
src/medical_uq/
```

## Current MVP

- Local download and normalization for `PubMedQA`, `MedQA`, and `HealthSearchQA`
- Multiple-choice baseline inference with Hugging Face causal LMs
- Config-driven experiment runs via YAML
- Candidate scoring via conditional log-probabilities
- Self-consistency uncertainty via repeated sampled generations and agreement scoring
- Basic reliability metrics: accuracy, AUROC, AUPRC, ECE, Brier score, NLL
- Threshold-based abstention policy

## Experiment configs

- Formal Qwen configs live under [configs/experiments](/Users/lisa/Documents/Codex/2026-04-18-15-uncertainty-quantification-in-llms-healthcare/configs/experiments)
- Qwen setup notes live in [reports/qwen25_7b_experiment_setup.md](/Users/lisa/Documents/Codex/2026-04-18-15-uncertainty-quantification-in-llms-healthcare/reports/qwen25_7b_experiment_setup.md)
- Qwen self-consistency config: [configs/experiments/qwen25_7b_pubmedqa_sc_validation.yaml](/Users/lisa/Documents/Codex/2026-04-18-15-uncertainty-quantification-in-llms-healthcare/configs/experiments/qwen25_7b_pubmedqa_sc_validation.yaml)
- Qwen fusion config: [configs/experiments/qwen25_7b_pubmedqa_sc_fusion_validation.yaml](/Users/lisa/Documents/Codex/2026-04-18-15-uncertainty-quantification-in-llms-healthcare/configs/experiments/qwen25_7b_pubmedqa_sc_fusion_validation.yaml)
- 中文使用说明: [project_usage_zh.md](/Users/lisa/Documents/Codex/2026-04-18-15-uncertainty-quantification-in-llms-healthcare/project_usage_zh.md)

## Cache behavior

- Hugging Face downloads are stored in `hf_cache/` inside this project
- Matplotlib cache is stored in `.cache/`

## Next planned upgrades

- Prompt ensemble uncertainty
- Calibration layers
- Clinical note datasets such as `MIMIC-IV-Note`
