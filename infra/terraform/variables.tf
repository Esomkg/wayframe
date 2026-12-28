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

variable "lambda_max_concurrency" {
  description = "Most copies of the API that may run at once (-1 for no cap). A cap limits runaway cost, but AWS refuses one on new accounts, whose total limit is only 10"
  type        = number
  default     = -1
}

variable "lambda_permissions_boundary" {
  description = "ARN of a policy capping what the API role may do. Set by the GitHub deploy, which AWS only lets create the role with it"
  type        = string
  default     = null
}
