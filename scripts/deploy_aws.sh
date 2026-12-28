#!/usr/bin/env bash
set -euo pipefail

# Build the Lambda package, provision the AWS stack, then publish the studio to S3/CloudFront.
# Terraform shows its plan and waits for you to type "yes" before it creates anything.
#
# Other actions:
#   plan      show what would change, and change nothing
#   destroy   remove the site, after asking
#
# Set BUNDLE_DIR to a folder holding wayframe-lambda.zip and studio.tar.gz to use those instead of
# building here. scripts/deploy_cloudshell.sh does this.

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
ACTION="${1:-ask}"
case "$ACTION" in
  ask | plan | destroy) ;;
  *) echo "Usage: $0 [plan|destroy]" >&2; exit 2 ;;
esac

# The studio is built before the API address is known, so this stands in for it
API_PLACEHOLDER="https://wayframe-api.invalid"

TOOLS=(terraform aws)
[ -n "${BUNDLE_DIR:-}" ] || TOOLS+=(npm zip)
for tool in "${TOOLS[@]}"; do
  command -v "$tool" >/dev/null || { echo "Missing '$tool': please install it." >&2; exit 1; }
done
aws sts get-caller-identity --query Account --output text >/dev/null || {
  echo "Not signed in to AWS. Run 'aws configure' or 'aws sso login' first." >&2
  exit 1
}

if [ -n "${BUNDLE_DIR:-}" ]; then
  echo "[1/4] Using the prebuilt Lambda package..."
  export TF_VAR_lambda_zip_path="$BUNDLE_DIR/wayframe-lambda.zip"
else
  echo "[1/4] Building the Lambda package..."
  "$ROOT_DIR/scripts/build_lambda.sh"
fi

echo "[2/4] Provisioning AWS with Terraform..."
cd "$ROOT_DIR/infra/terraform"
terraform init -input=false
case "$ACTION" in
  plan) terraform plan -input=false; exit 0 ;;
  destroy) terraform destroy; exit 0 ;;
  ask) terraform apply ;;
esac

LAMBDA_URL="$(terraform output -raw lambda_api_url | sed 's:/*$::')"
STUDIO_BUCKET="$(terraform output -raw studio_bucket_name)"
CLOUDFRONT_URL="$(terraform output -raw cloudfront_url)"
CLOUDFRONT_DIST_ID="$(terraform output -raw cloudfront_distribution_id)"

if [ -n "${BUNDLE_DIR:-}" ]; then
  echo "[3/4] Pointing the prebuilt studio at $LAMBDA_URL..."
  STUDIO_DIR="$(mktemp -d)"
  tar -xzf "$BUNDLE_DIR/studio.tar.gz" -C "$STUDIO_DIR"
  grep -rlF "$API_PLACEHOLDER" "$STUDIO_DIR" | xargs sed -i "s|$API_PLACEHOLDER|$LAMBDA_URL|g"
else
  echo "[3/4] Building static 3D WebGL Studio pointing to $LAMBDA_URL..."
  STUDIO_DIR="$ROOT_DIR/web/out"
  (cd "$ROOT_DIR/web" && npm ci && STATIC_EXPORT=true NEXT_PUBLIC_API_URL="$LAMBDA_URL" npm run build)
fi

echo "[4/4] Publishing Studio static build to s3://$STUDIO_BUCKET and invalidating CloudFront..."
aws s3 sync "$STUDIO_DIR/_next/static/" "s3://$STUDIO_BUCKET/_next/static/" --cache-control "public,max-age=31536000,immutable"
aws s3 sync "$STUDIO_DIR/" "s3://$STUDIO_BUCKET/" --exclude "_next/static/*" --cache-control "no-cache"
aws cloudfront create-invalidation --distribution-id "$CLOUDFRONT_DIST_ID" --paths "/*" >/dev/null

echo "Checking the API..."
for _ in 1 2 3 4 5 6; do
  if curl -fsS --max-time 20 "$LAMBDA_URL/api/health" >/dev/null; then
    API_OK=1
    break
  fi
  sleep 5
done
[ -n "${API_OK:-}" ] || echo "WARNING: the API is not answering yet. See /aws/lambda logs in CloudWatch." >&2

echo "Done! Studio URL: $CLOUDFRONT_URL | API URL: $LAMBDA_URL"
