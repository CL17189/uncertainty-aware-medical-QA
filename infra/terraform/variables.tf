variable "aws_region" {
  description = "AWS region for the data and SageMaker resources."
  type        = string
  default     = "ap-southeast-2"
}

variable "project_name" {
  description = "Short name used in AWS resource names."
  type        = string
  default     = "medical-qa"
}

variable "environment" {
  description = "Deployment environment."
  type        = string
  default     = "dev"
}

variable "data_bucket_name" {
  description = "Optional globally unique bucket name. A deterministic account-based name is used when null."
  type        = string
  default     = null
}

variable "raw_retention_days" {
  description = "Days before raw objects move to Standard-IA."
  type        = number
  default     = 30
}
