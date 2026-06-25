#!/usr/bin/env bash
set -euo pipefail

INPUT="${INPUT:-data/experiments/second_stage_1k_hq/wiki/repair_cards.jsonl}"
OUTPUT_ROOT="${OUTPUT_ROOT:-data/experiments/active_reading_wiki_mvp}"
LIMIT="${LIMIT:-1000}"
MIN_QUALITY="${MIN_QUALITY:-0.85}"
SEED="${SEED:-7}"

if [[ "$OUTPUT_ROOT" == data/eval || "$OUTPUT_ROOT" == data/eval/* ]]; then
  echo "Refusing to write Active Reading Wiki MVP outputs under shared data/eval." >&2
  exit 2
fi

PYTHONUNBUFFERED=1 python3 scripts/build_active_reading_wiki_mvp.py \
  --input "$INPUT" \
  --output-root "$OUTPUT_ROOT" \
  --limit "$LIMIT" \
  --min-quality "$MIN_QUALITY" \
  --seed "$SEED"
