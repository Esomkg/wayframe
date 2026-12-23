output "studio_bucket_name" {
  description = "S3 bucket hosting the 3D WebGL Studio static build"
  value       = aws_s3_bucket.studio.bucket
}

output "cloudfront_url" {
  description = "HTTPS CloudFront URL for the 3D WebGL Studio"
  value       = "https://${aws_cloudfront_distribution.studio.domain_name}"
}

output "cloudfront_distribution_id" {
  description = "CloudFront distribution ID for cache invalidation on redeploy"
  value       = aws_cloudfront_distribution.studio.id
}

output "lambda_api_url" {
  description = "Serverless Lambda Function URL for FastAPI + ONNX inference"
  value       = aws_lambda_function_url.api.function_url
}

output "dynamodb_table_name" {
  description = "DynamoDB table storing counterfactual replays and eval logs"
  value       = aws_dynamodb_table.telemetry.name
}
