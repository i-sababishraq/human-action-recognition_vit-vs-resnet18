#!/usr/bin/env bash
set -euo pipefail
ROOT=$(dirname "$0")/..
cd "$ROOT"

ZIP=submission_har.zip
rm -f "$ZIP"
zip -r "$ZIP" \
  README.md \
  environment.yml requirements.txt \
  train.py eval.py \
  data models utils configs report \
  scripts \
  outputs \
  logs || true

echo "Created $ZIP"
