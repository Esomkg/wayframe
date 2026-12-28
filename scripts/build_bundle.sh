#!/usr/bin/env bash
set -euo pipefail

# Build everything a deploy needs into dist/bundle, without an AWS account. Used by GitHub Actions.

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT_DIR/dist/bundle"
API_PLACEHOLDER="https://wayframe-api.invalid" # replaced by deploy_aws.sh once the address is known

"$ROOT_DIR/scripts/build_lambda.sh"
(cd "$ROOT_DIR/web" && npm ci && STATIC_EXPORT=true NEXT_PUBLIC_API_URL="$API_PLACEHOLDER" npm run build)
grep -rqF "$API_PLACEHOLDER" "$ROOT_DIR/web/out" || { echo "The API address is missing from the studio" >&2; exit 1; }

rm -rf "$OUT"
mkdir -p "$OUT"
cp "$ROOT_DIR/dist/wayframe-lambda.zip" "$OUT/"
tar -czf "$OUT/studio.tar.gz" -C "$ROOT_DIR/web/out" .
git -C "$ROOT_DIR" rev-parse HEAD >"$OUT/commit.txt"
(cd "$OUT" && sha256sum wayframe-lambda.zip studio.tar.gz commit.txt >SHA256SUMS)
ls -lh "$OUT"
