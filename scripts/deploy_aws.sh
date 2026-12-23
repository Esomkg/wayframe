#!/usr/bin/env bash
set -euo pipefail

# Build Lambda ZIP (FastAPI + Mangum + ONNX Runtime), provision $0/mo AWS stack,
# build static 3D WebGL Studio, and sync to S3/CloudFront.

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
DIST_DIR="$ROOT_DIR/dist"
PKG_DIR="$DIST_DIR/lambda_pkg"
ZIP_PATH="$DIST_DIR/wayframe-lambda.zip"

echo "[1/4] Packaging Lambda deployment zip (Python 3.11 cp311 wheels) at $ZIP_PATH..."
rm -rf "$PKG_DIR" "$ZIP_PATH"
mkdir -p "$PKG_DIR"
pip install --target "$PKG_DIR" \
  --platform manylinux2014_x86_64 \
  --implementation cp \
  --python-version 3.11 \
  --abi cp311 \
  --only-binary=:all: \
  "fastapi>=0.111,<1.0" \
  "mangum>=0.17,<1.0" \
  "pydantic>=2.7,<3.0" \
  "numpy>=1.26,<2.0" \
  "scipy>=1.13,<2.0" \
  "onnxruntime>=1.18,<2.0" \
  "boto3>=1.34,<2.0" -q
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
CLOUDFRONT_DIST_ID="$(terraform output -raw cloudfront_distribution_id)"

echo "[3/4] Building static 3D WebGL Studio pointing to $LAMBDA_URL..."
cd "$ROOT_DIR/web"
npm ci
STATIC_EXPORT=true NEXT_PUBLIC_API_URL="$LAMBDA_URL" npm run build

echo "[4/4] Publishing Studio static build to s3://$STUDIO_BUCKET and invalidating CloudFront..."
aws s3 sync out/_next/static/ "s3://$STUDIO_BUCKET/_next/static/" --cache-control "public,max-age=31536000,immutable"
aws s3 sync out/ "s3://$STUDIO_BUCKET/" --exclude "_next/static/*" --cache-control "no-cache"
aws cloudfront create-invalidation --distribution-id "$CLOUDFRONT_DIST_ID" --paths "/*" >/dev/null

echo "Done! Studio URL: $CLOUDFRONT_URL | API URL: $LAMBDA_URL"
