output "data_bucket_name" {
  value = aws_s3_bucket.data.id
}

output "raw_s3_uri" {
  value = "s3://${aws_s3_bucket.data.id}/raw"
}

output "data_s3_uri" {
  value = "s3://${aws_s3_bucket.data.id}"
}

output "artifacts_s3_uri" {
  value = "s3://${aws_s3_bucket.data.id}/artifacts"
}

output "sagemaker_role_arn" {
  value = aws_iam_role.sagemaker.arn
}

output "processing_repository_url" {
  value = aws_ecr_repository.processing.repository_url
}

output "training_repository_url" {
  value = aws_ecr_repository.training.repository_url
}

output "cloudwatch_dashboard_name" {
  value = aws_cloudwatch_dashboard.platform.dashboard_name
}
