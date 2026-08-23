# Medical QA Data Platform on AWS

A reproducible data and ML platform for ingesting, validating, versioning, and preparing heterogeneous medical question-answering datasets for model training and uncertainty-aware evaluation.

```mermaid
flowchart LR
    A[PubMedQA<br/>biomedical research] --> I[Source ingestion]
    B[MedQA<br/>medical examinations] --> I
    C[HealthSearchQA<br/>consumer questions] --> I
    I --> R[(S3 raw zone<br/>source-native JSONL)]
    R --> P[SageMaker Processing<br/>normalize · validate · deduplicate]
    P --> D[(S3 processed zone<br/>canonical Parquet)]
    D --> S{Supervision type}
    S -->|labelled| T[(Training-ready<br/>train · validation · test)]
    S -->|unlabelled| M[(Robustness and<br/>monitoring set)]
    T --> F[SageMaker training<br/>small causal LM]
    F --> E[Evaluation<br/>accuracy · calibration · uncertainty]
    E --> O[(S3 artifacts<br/>CloudWatch metrics)]
```

The project treats the LLM as a downstream consumer of a governed data product. Its central engineering problem is converting three sources with different structures and supervision levels into one dependable training contract.

## What is implemented

- Source-native ingestion from PubMedQA, MedQA, and HealthSearchQA
- Layered local and S3 layout: `raw`, `processed`, `training`, and `artifacts`
- Explicit canonical Arrow schema and compressed Parquet output
- Actionable validation for required fields, unique IDs, answer resolution, duplicate choices, and duplicate questions
- Leakage-aware deduplication that protects labelled evaluation records
- Dataset versions with manifests, source lineage, row counts, file sizes, and pipeline/schema versions
- Separate supervised and unlabelled outputs
- Backward-compatible inference loaders for JSONL and Parquet
- SageMaker Processing, training, and evaluation entry points
- Accuracy, ECE, Brier score, NLL, error detection, self-consistency, and abstention evaluation
- Terraform for S3, ECR, IAM, CloudWatch, and operational alarms
- GitHub Actions for tests, Terraform validation, and ECR image publishing

## Data layers

```text
data/
├── raw/
│   ├── pubmedqa/{train,validation,test}.jsonl
│   ├── medqa/{train,validation,test}.jsonl
│   └── healthsearchqa/train.jsonl
├── processed/v2026-08-24/
│   ├── pubmedqa/*.parquet
│   ├── medqa/*.parquet
│   ├── healthsearchqa/*.parquet
│   ├── data_quality_report.json
│   └── manifest.json
└── training/v2026-08-24/
    ├── train.parquet
    ├── validation.parquet
    ├── test.parquet
    ├── unlabelled.parquet
    └── manifest.json
```

Raw files retain each source's native structure. Processed files use the canonical contract. Training files combine labelled datasets by split, while HealthSearchQA remains available for inference, robustness testing, and monitoring.

## Quick start

Use Python 3.11 or 3.12.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -e ".[ml]"
```

Run the complete local pipeline:

```bash
medical-qa-data run \
  --datasets pubmedqa medqa healthsearchqa \
  --dataset-version 2026-08-24
```

Run the stages independently:

```bash
medical-qa-data ingest --datasets pubmedqa medqa healthsearchqa
medical-qa-data build --dataset-version 2026-08-24
```

Every successful build publishes an immutable version directory. Reusing a version is rejected unless `--overwrite` is explicitly supplied. A failed validation writes `data/quality_reports/<version>.json` and does not publish processed or training data.

## Canonical record

```json
{
  "dataset": "medqa",
  "split": "train",
  "id": "medqa:train:42",
  "question": "Which treatment is most appropriate?",
  "context": null,
  "choices": ["Treatment A", "Treatment B"],
  "label": "B",
  "schema_version": "1.0.0",
  "supervision_type": "supervised",
  "metadata_json": "{\"option_labels\":[\"A\",\"B\"]}"
}
```

See [the data contract](docs/data-contract.md) for source mappings, nullability, ID rules, and quality behavior.

## Run the LLM baseline

The existing uncertainty-aware multiple-choice pipeline can consume a processed dataset partition or a combined training-ready directory.

```bash
.venv/bin/python scripts/run_baseline.py \
  --data-root data/processed/v2026-08-24 \
  --dataset pubmedqa \
  --split validation \
  --model-name Qwen/Qwen2.5-0.5B-Instruct \
  --limit 50
```

Experiment YAML files under `configs/experiments/` still work with legacy JSONL data. Change `data.root` to a versioned processed or training directory to run against the new platform output.

## Publish to S3

After provisioning the bucket, publish the same tested local version:

```bash
pip install -e ".[aws]"
medical-qa-data publish \
  --dataset-version 2026-08-24 \
  --s3-uri s3://YOUR_BUCKET
```

The object layout mirrors the local layer names, so local development and SageMaker use the same paths and data contract.

## AWS deployment

Provision the platform foundation:

```bash
cd infra/terraform
cp terraform.tfvars.example terraform.tfvars
terraform init
terraform plan
terraform apply
```

Build and publish the two container images with the manual `Publish SageMaker images` GitHub workflow, or build them locally from `containers/processing.Dockerfile` and `containers/training.Dockerfile`.

Create the three-step SageMaker Pipeline:

```bash
python scripts/launch_sagemaker_pipeline.py \
  --role-arn "$(terraform -chdir=infra/terraform output -raw sagemaker_role_arn)" \
  --bucket "$(terraform -chdir=infra/terraform output -raw data_bucket_name)" \
  --raw-s3-uri "$(terraform -chdir=infra/terraform output -raw raw_s3_uri)" \
  --data-s3-uri "$(terraform -chdir=infra/terraform output -raw data_s3_uri)" \
  --artifacts-s3-uri "$(terraform -chdir=infra/terraform output -raw artifacts_s3_uri)" \
  --processing-image-uri YOUR_PROCESSING_IMAGE \
  --training-image-uri YOUR_TRAINING_IMAGE \
  --dataset-version 2026-08-24 \
  --execute
```

The pipeline performs data preparation, Qwen 0.5B fine-tuning, and held-out evaluation. See [the AWS deployment guide](docs/aws-deployment.md) for prerequisites, permissions, image publishing, and cost controls.

## Repository structure

```text
src/medical_uq/data_platform/   ingestion, schema, quality, Parquet, lineage, S3
src/medical_uq/training/        training prompt and target formatting
src/medical_uq/uncertainty/     confidence, self-consistency, and fusion
src/medical_uq/evaluation/      reliability and error-detection metrics
scripts/                        local, SageMaker, and experiment entry points
containers/                     processing and training images
infra/terraform/                AWS infrastructure
tests/                          source and end-to-end pipeline tests
```

## Tests

```bash
pip install -e ".[dev]"
ruff check src scripts tests
pytest
```

The integration test builds all three data layers from representative source-native fixtures and reads the resulting Parquet through the downstream model loader.

## Data and safety scope

This portfolio project uses public QA datasets. It does not ingest clinical records, protected health information, or MIMIC data. Model outputs are research artifacts and must not be used for diagnosis or patient care.

For deeper design details, read [the architecture guide](docs/architecture.md).
