#!/usr/bin/env bash
set -euo pipefail

# Build dist/wayframe-lambda.zip for AWS Lambda (Python 3.12, x86_64). Needs no AWS account.
# Run it in an environment where wayframe's own dependencies are installed.

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
PKG_DIR="$ROOT_DIR/dist/lambda_pkg"
ZIP_PATH="$ROOT_DIR/dist/wayframe-lambda.zip"
MAX_BYTES=262144000 # Lambda's 250 MB limit for the unzipped package
PYTHON="${PYTHON:-python3}"

command -v zip >/dev/null || { echo "Missing 'zip': please install it." >&2; exit 1; }
if ! PYTHONPATH="$ROOT_DIR" "$PYTHON" -c "import numpy, scipy, pydantic, onnxruntime" 2>/dev/null; then
  echo "Building the scenes needs numpy, scipy, pydantic and onnxruntime. Follow the README Quickstart first." >&2
  exit 1
fi

echo "Installing Python 3.12 packages..."
rm -rf "$PKG_DIR" "$ZIP_PATH"
mkdir -p "$PKG_DIR/artifacts"
# boto3 is left out because the Lambda runtime includes it
"$PYTHON" -m pip install --quiet --no-compile --target "$PKG_DIR" \
  --platform manylinux_2_28_x86_64 --platform manylinux_2_27_x86_64 \
  --platform manylinux_2_17_x86_64 --platform manylinux2014_x86_64 \
  --implementation cp --python-version 3.12 --abi cp312 --only-binary=:all: \
  "fastapi>=0.111,<1.0" "mangum>=0.17,<1.0" "pydantic>=2.7,<3.0" \
  "numpy>=1.26,<3.0" "onnxruntime>=1.18,<2.0"

echo "Building the scenes..."
cp -R "$ROOT_DIR/wayframe" "$PKG_DIR/"
cp "$ROOT_DIR"/artifacts/{mtr_forecaster.onnx,eval_report.json,onnx_parity_report.json} "$PKG_DIR/artifacts/"
env -u WAYFRAME_SCENE_CACHE PYTHONPATH="$ROOT_DIR" "$PYTHON" -c \
  "import sys; from wayframe.planner.closed_loop import export_driven_scenes; export_driven_scenes(sys.argv[1])" \
  "$PKG_DIR/artifacts/scenes.json.gz"

find "$PKG_DIR" -type d \( -name __pycache__ -o -name tests -o -name bin \) -prune -exec rm -rf {} +
SIZE="$("$PYTHON" -c "import os,sys; print(sum(os.path.getsize(os.path.join(d,f)) for d,_,fs in os.walk(sys.argv[1]) for f in fs))" "$PKG_DIR")"
echo "Unzipped size: $((SIZE / 1048576)) MB of 250 MB"
if [ "$SIZE" -gt "$MAX_BYTES" ]; then
  echo "Too large for Lambda." >&2
  exit 1
fi
(cd "$PKG_DIR" && zip -qr "$ZIP_PATH" .)
echo "Built $ZIP_PATH"
