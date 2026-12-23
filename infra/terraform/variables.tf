variable "aws_region" {
  description = "AWS region for $0/mo serverless stack"
  type        = string
  default     = "eu-north-1"
}

variable "project_name" {
  description = "Project prefix for AWS resources"
  type        = string
  default     = "wayframe"
}

variable "lambda_zip_path" {
  description = "Path to packaged Lambda deployment zip (FastAPI + Mangum + ONNX)"
  type        = string
  default     = "../../dist/wayframe-lambda.zip"
}
