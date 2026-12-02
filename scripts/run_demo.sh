#!/usr/bin/env bash
# Regenerate the demo question set and grade the bundled sample answers.
# No GPU, no model download. This is just the generate -> grade loop.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src

python3 -m wsp generate --out data/demo/sample_qa.jsonl
echo
python3 -m wsp grade-demo
