# Architecture

## Design goal

The platform turns heterogeneous public medical QA sources into a repeatable ML data product. Model training is downstream of ingestion, data quality, and version publication, so an experiment can always identify exactly which logical dataset version it consumed.

## Processing path

1. **Ingestion** downloads each Hugging Face source without forcing it into a shared structure. Source-native JSONL is written to the raw zone.
2. **Normalization** applies a source adapter and constructs the canonical record.
3. **Quality and deduplication** reject malformed supervision, prevent duplicate IDs, remove repeated questions, and record label distributions.
4. **Processed publication** writes compressed Parquet partitions by dataset and split.
5. **Training preparation** combines PubMedQA and MedQA by split. HealthSearchQA is published separately as unlabelled data.
6. **Model training** fine-tunes a small causal language model to return an answer option label.
7. **Evaluation** scores held-out choices and writes reliability and uncertainty metrics.
8. **Operations** stores artifacts in S3 and publishes data-quality counters to CloudWatch.

## Storage boundaries

| Zone | Mutability | Format | Consumer |
|---|---|---|---|
| Raw | append-only by ingestion run | source-native JSONL | normalization job |
| Processed | immutable per dataset version | canonical Parquet | analysis and model jobs |
| Training | immutable per dataset version | combined Parquet | SageMaker training/evaluation |
| Artifacts | append-only per experiment | model and JSON results | evaluation and review |

The local layout and S3 keys are deliberately identical. A pipeline version can be tested locally before the same directories are published to S3.

## Labelled and unlabelled paths

PubMedQA and MedQA are supervised multiple-choice sources. They feed training, validation, test, and calibration workflows. HealthSearchQA contains consumer health questions without reference answers, so the platform does not pretend it is supervised. It feeds generation monitoring, robustness review, and future labelling workflows.

## Failure semantics

Normalization and contract errors are blocking. The builder writes an external quality report, removes its temporary staging directory, and does not publish the version. Duplicate questions are resolved deterministically and reported as warnings. Publication uses a staging directory so downstream consumers do not see half-written Parquet partitions.

## AWS mapping

| Local component | AWS component |
|---|---|
| `data/raw` | S3 `raw/` prefix |
| canonical build | SageMaker Processing custom image |
| `data/processed` | S3 `processed/<version>/` prefix |
| `data/training` | S3 `training/<version>/` prefix |
| fine-tuning script | SageMaker Training custom image |
| evaluation script | SageMaker Processing using the training image |
| quality report | S3 JSON artifact and CloudWatch metrics |
| container definitions | immutable ECR repositories |
| platform resources | Terraform |

The initial model is intentionally small. The engineering value is the reproducible handoff from data source to training job; larger models or parameter-efficient fine-tuning can be added without changing the data contract.
