terraform {
  required_version = ">= 1.5.0"
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.50"
    }
    random = {
      source  = "hashicorp/random"
      version = "~> 3.6"
    }
  }
}

provider "aws" {
  region = var.aws_region
}

resource "random_id" "suffix" {
  byte_length = 4
}

# 1. S3 Bucket for Static 3D WebGL Studio + Scene/ONNX Artifacts (Free Tier: 5 GB)
resource "aws_s3_bucket" "studio" {
  bucket        = "${var.project_name}-studio-${random_id.suffix.hex}"
  force_destroy = true
}

resource "aws_s3_bucket_public_access_block" "studio" {
  bucket                  = aws_s3_bucket.studio.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

# 2. CloudFront OAC + Distribution (Free Tier: 1 TB transfer, 10M requests/mo)
resource "aws_cloudfront_origin_access_control" "studio" {
  name                              = "${var.project_name}-oac-${random_id.suffix.hex}"
  origin_access_control_origin_type = "s3"
  signing_behavior                  = "always"
  signing_protocol                  = "sigv4"
}

resource "aws_cloudfront_distribution" "studio" {
  enabled             = true
  default_root_object = "index.html"
  price_class         = "PriceClass_100"

  origin {
    domain_name              = aws_s3_bucket.studio.bucket_regional_domain_name
    origin_id                = "s3-studio"
    origin_access_control_id = aws_cloudfront_origin_access_control.studio.id
  }

  default_cache_behavior {
    allowed_methods        = ["GET", "HEAD", "OPTIONS"]
    cached_methods         = ["GET", "HEAD"]
    target_origin_id       = "s3-studio"
    viewer_protocol_policy = "redirect-to-https"
    compress               = true

    forwarded_values {
      query_string = false
      cookies {
        forward = "none"
      }
    }
  }

  restrictions {
    geo_restriction {
      restriction_type = "none"
    }
  }

  viewer_certificate {
    cloudfront_default_certificate = true
  }
}

data "aws_iam_policy_document" "studio_s3_policy" {
  statement {
    actions   = ["s3:GetObject"]
    resources = ["${aws_s3_bucket.studio.arn}/*"]
    principals {
      type        = "Service"
      identifiers = ["cloudfront.amazonaws.com"]
    }
    condition {
      test     = "StringEquals"
      variable = "AWS:SourceArn"
      values   = [aws_cloudfront_distribution.studio.arn]
    }
  }
}

resource "aws_s3_bucket_policy" "studio" {
  bucket = aws_s3_bucket.studio.id
  policy = data.aws_iam_policy_document.studio_s3_policy.json
}

# 3. DynamoDB table for counterfactual replays. Provisioned, because the always-free allowance
# (25 read + 25 write units) does not cover on-demand requests. Old replays expire after 30 days.
resource "aws_dynamodb_table" "telemetry" {
  name           = "${var.project_name}-telemetry"
  billing_mode   = "PROVISIONED"
  read_capacity  = 5
  write_capacity = 5
  hash_key       = "pk"
  range_key      = "sk"

  ttl {
    attribute_name = "expires_at"
    enabled        = true
  }

  attribute {
    name = "pk"
    type = "S"
  }

  attribute {
    name = "sk"
    type = "S"
  }
}

# 4. AWS Lambda + Function URL (Free Tier: 1M requests/mo, 400k GB-s, zero API Gateway cost)
data "aws_iam_policy_document" "lambda_assume" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["lambda.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "lambda" {
  name               = "${var.project_name}-lambda-role-${random_id.suffix.hex}"
  assume_role_policy = data.aws_iam_policy_document.lambda_assume.json
}

resource "aws_iam_role_policy_attachment" "lambda_logs" {
  role       = aws_iam_role.lambda.name
  policy_arn = "arn:aws:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole"
}

data "aws_iam_policy_document" "lambda_ddb" {
  statement {
    actions   = ["dynamodb:PutItem", "dynamodb:GetItem", "dynamodb:Query"]
    resources = [aws_dynamodb_table.telemetry.arn]
  }
}

resource "aws_iam_role_policy" "lambda_ddb" {
  name   = "${var.project_name}-ddb-access"
  role   = aws_iam_role.lambda.id
  policy = data.aws_iam_policy_document.lambda_ddb.json
}

resource "aws_cloudwatch_log_group" "lambda" {
  name              = "/aws/lambda/${var.project_name}-api"
  retention_in_days = 7
}

# Private S3 bucket for Lambda deployment zip (bypasses 50 MB direct-upload API limit)
resource "aws_s3_bucket" "lambda_artifacts" {
  bucket        = "${var.project_name}-lambda-${random_id.suffix.hex}"
  force_destroy = true
}

resource "aws_s3_bucket_public_access_block" "lambda_artifacts" {
  bucket                  = aws_s3_bucket.lambda_artifacts.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

resource "aws_s3_object" "lambda_pkg" {
  bucket = aws_s3_bucket.lambda_artifacts.id
  key    = "wayframe-lambda.zip"
  source = var.lambda_zip_path
  # Not etag: S3 uploads a file this size in parts, so its etag never matches the file's MD5
  source_hash = fileexists(var.lambda_zip_path) ? filemd5(var.lambda_zip_path) : null
}

resource "aws_lambda_function" "api" {
  function_name = "${var.project_name}-api"
  role          = aws_iam_role.lambda.arn
  handler       = "wayframe.api.app.handler"
  runtime       = "python3.12" # ONNX Runtime wheels need the newer glibc that 3.12 runs on
  memory_size   = 1769         # the size at which Lambda gives a full CPU core: replanning is all CPU
  timeout       = 30

  # Caps how much a public endpoint can cost. -1 means no cap; see variables.tf
  reserved_concurrent_executions = var.lambda_max_concurrency

  s3_bucket        = aws_s3_bucket.lambda_artifacts.id
  s3_key           = aws_s3_object.lambda_pkg.key
  source_code_hash = fileexists(var.lambda_zip_path) ? filebase64sha256(var.lambda_zip_path) : null

  environment {
    variables = {
      WAYFRAME_DDB_TABLE   = aws_dynamodb_table.telemetry.name
      WAYFRAME_SCENE_CACHE = "/var/task/artifacts/scenes.json.gz"
    }
  }

  depends_on = [aws_cloudwatch_log_group.lambda, aws_s3_object.lambda_pkg]
}

resource "aws_lambda_function_url" "api" {
  function_name      = aws_lambda_function.api.function_name
  authorization_type = "NONE"
  # CORS headers are emitted exclusively by FastAPI CORSMiddleware to avoid duplicate headers
}

# A public function URL needs two permissions since October 2025: one to call the URL, and one to
# invoke the function through it. Without the second, every request returns 403.
resource "aws_lambda_permission" "url_public" {
  statement_id           = "PublicFunctionUrl"
  action                 = "lambda:InvokeFunctionUrl"
  function_name          = aws_lambda_function.api.function_name
  principal              = "*"
  function_url_auth_type = "NONE"
}

# The 5.x AWS provider cannot set InvokedViaFunctionUrl, and leaving it out would let any AWS
# account invoke the function directly. CloudFormation can set it, so this one goes through a stack.
resource "aws_cloudformation_stack" "url_invoke" {
  name = "${var.project_name}-url-invoke-${random_id.suffix.hex}"

  template_body = jsonencode({
    Resources = {
      InvokeViaUrl = {
        Type = "AWS::Lambda::Permission"
        Properties = {
          FunctionName          = aws_lambda_function.api.arn
          Action                = "lambda:InvokeFunction"
          Principal             = "*"
          InvokedViaFunctionUrl = true
        }
      }
    }
  })

  depends_on = [aws_lambda_function_url.api]
}
