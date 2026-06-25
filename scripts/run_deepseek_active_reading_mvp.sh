#!/usr/bin/env bash
set -euo pipefail

INPUT="${INPUT:-data/experiments/second_stage_1k_hq/wiki/repair_cards.jsonl}"
OUTPUT_ROOT="${OUTPUT_ROOT:-data/experiments/deepseek_active_reading_mvp}"
LIMIT="${LIMIT:-100}"
MIN_QUALITY="${MIN_QUALITY:-0.85}"
SEED="${SEED:-7}"
MODEL="${DEEPSEEK_MODEL:-deepseek-chat}"
BASE_URL="${DEEPSEEK_BASE_URL:-https://api.deepseek.com}"

if [[ "$OUTPUT_ROOT" == data/eval || "$OUTPUT_ROOT" == data/eval/* ]]; then
  echo "Refusing to write DeepSeek Active Reading outputs under shared data/eval." >&2
  exit 2
fi

PYTHONUNBUFFERED=1 python3 scripts/build_deepseek_active_reading_mvp.py \
  --input "$INPUT" \
  --output-root "$OUTPUT_ROOT" \
  --limit "$LIMIT" \
  --min-quality "$MIN_QUALITY" \
  --seed "$SEED" \
  --model "$MODEL" \
  --base-url "$BASE_URL" \
  "$@"
