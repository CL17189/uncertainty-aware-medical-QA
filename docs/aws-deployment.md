# AWS Deployment Guide

## Prerequisites

- AWS CLI authenticated to the target account
- Terraform 1.7 or newer
- Docker
- Python 3.11 or 3.12
- permission to create S3, ECR, IAM, CloudWatch, and SageMaker resources

The default region is `ap-southeast-2`. Override `aws_region` in `terraform.tfvars` when the chosen SageMaker instance types or model access require another region.

## 1. Provision the foundation

```bash
cp infra/terraform/terraform.tfvars.example infra/terraform/terraform.tfvars
terraform -chdir=infra/terraform init
terraform -chdir=infra/terraform plan
terraform -chdir=infra/terraform apply
```

Terraform creates:

- a private, encrypted, versioned S3 bucket;
- immutable ECR repositories for processing and training;
- a scoped SageMaker execution role;
- a CloudWatch dashboard and data-quality alarm;
- an S3 lifecycle rule for raw-zone cost control.

The IAM identity running `launch_sagemaker_pipeline.py` also needs permission to create/update/start SageMaker Pipelines and pass the provisioned execution role.

## 2. Build the data locally

```bash
pip install -e ".[ml,aws]"
medical-qa-data run \
  --datasets pubmedqa medqa healthsearchqa \
  --dataset-version 2026-08-24
```

Review `data/processed/v2026-08-24/data_quality_report.json` before publishing.

## 3. Publish data

```bash
medical-qa-data publish \
  --dataset-version 2026-08-24 \
  --s3-uri "$(terraform -chdir=infra/terraform output -raw data_s3_uri)"
```

This publishes raw input and the tested processed/training version. SageMaker Processing can also rebuild the training version from the raw S3 prefix as part of the managed pipeline.

## 4. Publish container images

The `Publish SageMaker images` workflow uses GitHub OIDC and expects an `AWS_DEPLOY_ROLE_ARN` repository secret. Provide the ECR repository URLs from Terraform as workflow inputs. Each run uses a unique build-number tag, which works with immutable ECR repositories.

Local alternative:

```bash
PROCESSING_REPO="$(terraform -chdir=infra/terraform output -raw processing_repository_url)"
TRAINING_REPO="$(terraform -chdir=infra/terraform output -raw training_repository_url)"
AWS_REGION="ap-southeast-2"
aws ecr get-login-password --region "$AWS_REGION" | docker login --username AWS --password-stdin "${PROCESSING_REPO%%/*}"
docker build -f containers/processing.Dockerfile -t "$PROCESSING_REPO:build-1" .
docker build -f containers/training.Dockerfile -t "$TRAINING_REPO:build-1" .
docker push "$PROCESSING_REPO:build-1"
docker push "$TRAINING_REPO:build-1"
```

## 5. Create and run the SageMaker Pipeline

Install orchestration dependencies:

```bash
pip install -r requirements-aws.txt
```

Then run the launcher shown in the main README. Without `--execute`, it only creates or updates the pipeline definition. With `--execute`, it also starts an execution.

The steps are:

1. `ValidateAndPrepareMedicalQAData`
2. `FineTuneMedicalQAModel`
3. `EvaluateMedicalQAModel`

Evaluation artifacts are written beneath `artifacts/evaluation/<version>/` and model artifacts beneath `artifacts/models/<version>/`.

## Cost controls

- Start with the default 0.5B model and one epoch.
- Use `ml.m5.xlarge` for data processing.
- Use one `ml.g5.xlarge` training instance and stop failed executions promptly.
- Keep ECR history to ten images per repository.
- Move raw objects to Standard-IA after the configured retention period.
- Destroy experimental infrastructure when it is no longer required; the non-empty S3 bucket is protected from automatic deletion.

## Data boundary

Only public QA datasets belong in this deployment. Do not upload clinical records, MIMIC data, protected health information, or data governed by a separate use agreement without a dedicated compliance design.
