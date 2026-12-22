#!/usr/bin/env bash
set -euo pipefail

# Build Lambda ZIP (FastAPI + Mangum + ONNX Runtime), provision $0/mo AWS stack,
# build static 3D WebGL Studio, and sync to S3/CloudFront.

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
DIST_DIR="$ROOT_DIR/dist"
PKG_DIR="$DIST_DIR/lambda_pkg"
ZIP_PATH="$DIST_DIR/wayframe-lambda.zip"

echo "[1/4] Packaging Lambda deployment zip at $ZIP_PATH..."
rm -rf "$PKG_DIR" "$ZIP_PATH"
mkdir -p "$PKG_DIR"
pip install --target "$PKG_DIR" --platform manylinux2014_x86_64 --only-binary=:all: \
  fastapi mangum pydantic numpy scipy onnxruntime boto3 -q
cp -r "$ROOT_DIR/wayframe" "$PKG_DIR/"
mkdir -p "$PKG_DIR/artifacts"
cp "$ROOT_DIR/artifacts/mtr_forecaster.onnx" "$ROOT_DIR/artifacts/eval_report.json" \
   "$ROOT_DIR/artifacts/onnx_parity_report.json" "$PKG_DIR/artifacts/"
(cd "$PKG_DIR" && zip -qr "$ZIP_PATH" .)

echo "[2/4] Provisioning AWS serverless stack via Terraform..."
cd "$ROOT_DIR/infra/terraform"
terraform init -input=false
terraform apply -auto-approve

LAMBDA_URL="$(terraform output -raw lambda_api_url | sed 's:/*$::')"
STUDIO_BUCKET="$(terraform output -raw studio_bucket_name)"
CLOUDFRONT_URL="$(terraform output -raw cloudfront_url)"

echo "[3/4] Building static 3D WebGL Studio pointing to $LAMBDA_URL..."
cd "$ROOT_DIR/web"
npm ci
STATIC_EXPORT=true NEXT_PUBLIC_API_URL="$LAMBDA_URL" npm run build

echo "[4/4] Publishing Studio static build to s3://$STUDIO_BUCKET..."
aws s3 sync out/ "s3://$STUDIO_BUCKET/" --delete

echo "Done! Studio URL: $CLOUDFRONT_URL | API URL: $LAMBDA_URL"
