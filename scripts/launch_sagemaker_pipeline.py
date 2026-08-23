from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def build_pipeline(args):
    from sagemaker.estimator import Estimator
    from sagemaker.inputs import TrainingInput
    from sagemaker.processing import ProcessingInput, ProcessingOutput, ScriptProcessor
    from sagemaker.workflow.functions import Join
    from sagemaker.workflow.parameters import ParameterString
    from sagemaker.workflow.pipeline import Pipeline
    from sagemaker.workflow.pipeline_context import PipelineSession
    from sagemaker.workflow.steps import ProcessingStep, TrainingStep

    session = PipelineSession(default_bucket=args.bucket)
    dataset_version = ParameterString("DatasetVersion", default_value=args.dataset_version)
    raw_data_uri = ParameterString("RawDataS3Uri", default_value=args.raw_s3_uri)
    model_name = ParameterString("ModelName", default_value=args.model_name)
    version_dir = Join(on="", values=["v", dataset_version])
    processed_uri = Join(on="/", values=[args.data_s3_uri.rstrip("/"), "processed", version_dir])
    training_uri = Join(on="/", values=[args.data_s3_uri.rstrip("/"), "training", version_dir])

    data_processor = ScriptProcessor(
        image_uri=args.processing_image_uri,
        command=["python3"],
        role=args.role_arn,
        instance_count=1,
        instance_type=args.processing_instance_type,
        sagemaker_session=session,
    )
    process_args = data_processor.run(
        code=str(ROOT / "scripts" / "sagemaker_process.py"),
        inputs=[ProcessingInput(source=raw_data_uri, destination="/opt/ml/processing/input/raw", input_name="raw")],
        outputs=[
            ProcessingOutput(
                source=Join(on="/", values=["/opt/ml/processing/output/processed", version_dir]),
                destination=processed_uri,
                output_name="processed",
            ),
            ProcessingOutput(
                source=Join(on="/", values=["/opt/ml/processing/output/training", version_dir]),
                destination=training_uri,
                output_name="training",
            ),
        ],
        arguments=[
            "--dataset-version",
            dataset_version,
            "--cloudwatch-namespace",
            args.cloudwatch_namespace,
        ],
    )
    process_step = ProcessingStep(name="ValidateAndPrepareMedicalQAData", step_args=process_args)

    estimator = Estimator(
        image_uri=args.training_image_uri,
        role=args.role_arn,
        instance_count=1,
        instance_type=args.training_instance_type,
        output_path=Join(on="/", values=[args.artifacts_s3_uri.rstrip("/"), "models", version_dir]),
        sagemaker_session=session,
        entry_point="sagemaker_train.py",
        source_dir=str(ROOT / "scripts"),
        hyperparameters={
            "model-name": model_name,
            "epochs": args.epochs,
            "batch-size": args.batch_size,
            "learning-rate": args.learning_rate,
        },
    )
    train_args = estimator.fit(
        inputs={
            "training": TrainingInput(
                s3_data=process_step.properties.ProcessingOutputConfig.Outputs["training"].S3Output.S3Uri,
                content_type="application/x-parquet",
            )
        }
    )
    train_step = TrainingStep(name="FineTuneMedicalQAModel", step_args=train_args)

    evaluator = ScriptProcessor(
        image_uri=args.training_image_uri,
        command=["python3"],
        role=args.role_arn,
        instance_count=1,
        instance_type=args.processing_instance_type,
        sagemaker_session=session,
    )
    evaluation_args = evaluator.run(
        code=str(ROOT / "scripts" / "sagemaker_evaluate.py"),
        inputs=[
            ProcessingInput(
                source=train_step.properties.ModelArtifacts.S3ModelArtifacts,
                destination="/opt/ml/processing/input/model",
                input_name="model",
            ),
            ProcessingInput(
                source=process_step.properties.ProcessingOutputConfig.Outputs["training"].S3Output.S3Uri,
                destination="/opt/ml/processing/input/training",
                input_name="training",
            ),
        ],
        outputs=[
            ProcessingOutput(
                source="/opt/ml/processing/output/evaluation",
                destination=Join(
                    on="/",
                    values=[args.artifacts_s3_uri.rstrip("/"), "evaluation", version_dir],
                ),
                output_name="evaluation",
            )
        ],
    )
    evaluation_step = ProcessingStep(name="EvaluateMedicalQAModel", step_args=evaluation_args)
    return Pipeline(
        name=args.pipeline_name,
        parameters=[dataset_version, raw_data_uri, model_name],
        steps=[process_step, train_step, evaluation_step],
        sagemaker_session=session,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Create or run the Medical QA SageMaker Pipeline.")
    parser.add_argument("--pipeline-name", default="medical-qa-training-data")
    parser.add_argument("--role-arn", required=True)
    parser.add_argument("--bucket", required=True)
    parser.add_argument("--raw-s3-uri", required=True)
    parser.add_argument("--data-s3-uri", required=True)
    parser.add_argument("--artifacts-s3-uri", required=True)
    parser.add_argument("--processing-image-uri", required=True)
    parser.add_argument("--training-image-uri", required=True)
    parser.add_argument("--dataset-version", required=True)
    parser.add_argument("--model-name", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--processing-instance-type", default="ml.m5.xlarge")
    parser.add_argument("--training-instance-type", default="ml.g5.xlarge")
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--cloudwatch-namespace", default="MedicalQADataPlatform")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()

    pipeline = build_pipeline(args)
    pipeline.upsert(role_arn=args.role_arn)
    response = {"pipeline_name": args.pipeline_name, "upserted": True, "execution": None}
    if args.execute:
        execution = pipeline.start(
            parameters={
                "DatasetVersion": args.dataset_version,
                "RawDataS3Uri": args.raw_s3_uri,
                "ModelName": args.model_name,
            }
        )
        response["execution"] = execution.arn
    print(json.dumps(response, indent=2))


if __name__ == "__main__":
    main()
