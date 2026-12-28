#!/usr/bin/env bash
set -euo pipefail

# Deploy from AWS CloudShell, in the browser. Usage: deploy_cloudshell.sh [plan|destroy|check]
# With no action it shows Terraform's plan and waits for you to type "yes".
# "check" downloads the tools and validates the Terraform without touching AWS. CI uses it.

ACTION="${1:-ask}"
ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
REGION="${TF_VAR_aws_region:-eu-north-1}"
TERRAFORM_VERSION="1.13.5"
RELEASE_URL="https://github.com/Esomkg/wayframe/releases/download/deploy-bundle"
# CloudShell keeps only 1 GB in the home folder, and Terraform's AWS plugin nearly fills that
WORK_DIR="${TMPDIR:-/tmp}/wayframe-deploy"
export TF_VAR_aws_region="$REGION" TF_DATA_DIR="$WORK_DIR/terraform-data" AWS_PAGER=""

mkdir -p "$WORK_DIR/bin"
export PATH="$WORK_DIR/bin:$PATH"

if ! terraform version 2>/dev/null | grep -F "Terraform v$TERRAFORM_VERSION" >/dev/null; then
  echo "Downloading Terraform $TERRAFORM_VERSION..."
  zip_name="terraform_${TERRAFORM_VERSION}_linux_amd64.zip"
  base="https://releases.hashicorp.com/terraform/$TERRAFORM_VERSION"
  (
    cd "$WORK_DIR"
    curl -fsSLO "$base/$zip_name"
    curl -fsSL "$base/terraform_${TERRAFORM_VERSION}_SHA256SUMS" | grep -F "$zip_name" | sha256sum -c --quiet -
    python3 -m zipfile -e "$zip_name" bin
    chmod +x bin/terraform
    rm "$zip_name"
  )
fi

if [ "$ACTION" = check ]; then
  cd "$ROOT_DIR/infra/terraform"
  terraform init -backend=false -input=false
  terraform validate
  exit 0
fi

if [ -z "${BUNDLE_DIR:-}" ]; then
  echo "Downloading the site that GitHub built..."
  export BUNDLE_DIR="$WORK_DIR/bundle"
  rm -rf "$BUNDLE_DIR"
  mkdir -p "$BUNDLE_DIR"
  for file in SHA256SUMS commit.txt wayframe-lambda.zip studio.tar.gz; do
    curl -fsSL -o "$BUNDLE_DIR/$file" "$RELEASE_URL/$file" || {
      echo "Could not download $file. If main changed in the last few minutes, wait and try again." >&2
      exit 1
    }
  done
  (cd "$BUNDLE_DIR" && sha256sum -c --quiet SHA256SUMS)
  if [ "$(cat "$BUNDLE_DIR/commit.txt")" != "$(git -C "$ROOT_DIR" rev-parse HEAD)" ]; then
    echo "GitHub is still building the latest version. Wait a few minutes, then run this again." >&2
    exit 1
  fi
fi

ACCOUNT_ID="$(aws sts get-caller-identity --query Account --output text)"
STATE_BUCKET="wayframe-tfstate-$ACCOUNT_ID-$REGION"
if ! aws s3api head-bucket --bucket "$STATE_BUCKET" --region "$REGION" >/dev/null 2>&1; then
  echo "Creating a private bucket for Terraform's record: $STATE_BUCKET"
  location=(--create-bucket-configuration "LocationConstraint=$REGION")
  [ "$REGION" != us-east-1 ] || location=()
  aws s3api create-bucket --bucket "$STATE_BUCKET" --region "$REGION" "${location[@]}" >/dev/null || {
    echo "AWS refused. If the message mentions a service control policy, your account does not allow $REGION." >&2
    exit 1
  }
  aws s3api put-bucket-versioning --bucket "$STATE_BUCKET" --region "$REGION" \
    --versioning-configuration Status=Enabled
fi

cat >"$ROOT_DIR/infra/terraform/backend_override.tf" <<EOF
terraform {
  backend "s3" {
    bucket       = "$STATE_BUCKET"
    key          = "wayframe.tfstate"
    region       = "$REGION"
    use_lockfile = true
  }
}
EOF

if [ "$ACTION" = ask ]; then
  "$ROOT_DIR/scripts/deploy_aws.sh"
else
  "$ROOT_DIR/scripts/deploy_aws.sh" "$ACTION"
fi
