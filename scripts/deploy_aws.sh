#!/usr/bin/env bash
set -euo pipefail

# Build the Lambda package, provision the AWS stack, then publish the studio to S3/CloudFront.
# Terraform shows its plan and waits for you to type "yes" before it creates anything.
#
# The GitHub workflow passes an action instead, so nobody has to type:
#   plan     show what would change, and change nothing
#   deploy   apply without asking (for use after reading a plan)
#   destroy  remove everything without asking

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
ACTION="${1:-ask}"
case "$ACTION" in
  ask | plan | deploy | destroy) ;;
  *) echo "Usage: $0 [plan|deploy|destroy]" >&2; exit 2 ;;
esac

# Downloaded packages run their own code while building, so do not let them see any sign-in
without_credentials() {
  env -u AWS_ACCESS_KEY_ID -u AWS_SECRET_ACCESS_KEY -u AWS_SESSION_TOKEN \
    -u ACTIONS_ID_TOKEN_REQUEST_TOKEN -u ACTIONS_ID_TOKEN_REQUEST_URL "$@"
}

for tool in terraform aws npm zip; do
  command -v "$tool" >/dev/null || { echo "Missing '$tool': please install it." >&2; exit 1; }
done
aws sts get-caller-identity --query Account --output text >/dev/null || {
  echo "Not signed in to AWS. Run 'aws configure' or 'aws sso login' first." >&2
  exit 1
}

echo "[1/4] Building the Lambda package..."
without_credentials "$ROOT_DIR/scripts/build_lambda.sh"

echo "[2/4] Provisioning AWS with Terraform..."
cd "$ROOT_DIR/infra/terraform"
terraform init -input=false
case "$ACTION" in
  plan) terraform plan -input=false; exit 0 ;;
  destroy) terraform destroy -input=false -auto-approve; exit 0 ;;
  deploy) terraform apply -input=false -auto-approve ;;
  ask) terraform apply ;;
esac

LAMBDA_URL="$(terraform output -raw lambda_api_url | sed 's:/*$::')"
STUDIO_BUCKET="$(terraform output -raw studio_bucket_name)"
CLOUDFRONT_URL="$(terraform output -raw cloudfront_url)"
CLOUDFRONT_DIST_ID="$(terraform output -raw cloudfront_distribution_id)"

echo "[3/4] Building static 3D WebGL Studio pointing to $LAMBDA_URL..."
cd "$ROOT_DIR/web"
without_credentials npm ci
without_credentials env STATIC_EXPORT=true NEXT_PUBLIC_API_URL="$LAMBDA_URL" npm run build

echo "[4/4] Publishing Studio static build to s3://$STUDIO_BUCKET and invalidating CloudFront..."
aws s3 sync out/_next/static/ "s3://$STUDIO_BUCKET/_next/static/" --cache-control "public,max-age=31536000,immutable"
aws s3 sync out/ "s3://$STUDIO_BUCKET/" --exclude "_next/static/*" --cache-control "no-cache"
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
if [ -n "${GITHUB_OUTPUT:-}" ]; then
  echo "studio_url=$CLOUDFRONT_URL" >>"$GITHUB_OUTPUT"
  echo "### Live at $CLOUDFRONT_URL" >>"$GITHUB_STEP_SUMMARY"
fi
