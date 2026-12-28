#!/usr/bin/env bash
set -euo pipefail

# One-time AWS setup for deploying from GitHub. Run it in AWS CloudShell from a copy of this repo:
#   ./infra/bootstrap/setup.sh you@example.com

REGION="eu-north-1" # keep in step with AWS_REGION in .github/workflows/deploy.yml
EMAIL="${1:?Usage: $0 you@example.com}"
cd "$(dirname "$0")"

echo "[1/2] Setting up billing alerts for $EMAIL..."
aws cloudformation deploy --region us-east-1 --stack-name wayframe-billing-alert \
  --template-file billing-alert.yaml --parameter-overrides "AlertEmail=$EMAIL" --no-fail-on-empty-changeset

# An account can only trust GitHub once, so reuse that if another project already set it up. Keep it
# in this stack if this stack is what created it, or running setup again would remove it.
CREATE_PROVIDER=true
PROVIDERS="$(aws iam list-open-id-connect-providers --output text)"
if [[ "$PROVIDERS" == *token.actions.githubusercontent.com* ]] &&
  ! aws cloudformation describe-stack-resource --region "$REGION" --stack-name wayframe-deployer \
    --logical-resource-id GitHubProvider >/dev/null 2>&1; then
  CREATE_PROVIDER=false
fi

echo "[2/2] Letting this repository's main branch deploy to $REGION..."
aws cloudformation deploy --region "$REGION" --stack-name wayframe-deployer \
  --template-file github-deploy.yaml --capabilities CAPABILITY_NAMED_IAM \
  --parameter-overrides "CreateGitHubProvider=$CREATE_PROVIDER" --no-fail-on-empty-changeset

echo "Done. Your AWS account ID, for the Deploy form on GitHub:"
aws sts get-caller-identity --query Account --output text
