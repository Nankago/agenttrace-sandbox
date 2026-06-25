#!/usr/bin/env bash
set -euo pipefail

MODEL="${MODEL:-/gfs/space/private/xb/model/Qwen3-30B-A3B}"
DATA="${DATA:-data/experiments/deepseek_active_reading_mvp_real1k/corpus/deepseek_active_reading_corpus.jsonl}"
SWE_INPUT="${SWE_INPUT:-data/eval/swe_lite_fileloc_candidates.jsonl}"
HUMANEVAL="${HUMANEVAL:-data/eval/humaneval/HumanEval.jsonl}"
MBPP="${MBPP:-data/eval/mbpp/MBPP.jsonl}"
LCB_FILE="${LCB_FILE:-data/eval/livecodebench/code_generation_lite/test6.jsonl}"

RUN_NAME="${RUN_NAME:-qwen3_30b_a3b_deepseek_ar_lora_attn_only_devicemap_1k_len1024_s30_lr1e5}"
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs/${RUN_NAME}}"
ADAPTER="${ADAPTER:-${OUTPUT_ROOT}/adapter}"
STAGES="${STAGES:-train swe mbpp lcb}"

require_cuda() {
  python3 - <<'PY'
import sys
try:
    import torch
except Exception as exc:
    raise SystemExit(f"torch import failed: {type(exc).__name__}: {exc}")
if not torch.cuda.is_available():
    raise SystemExit("CUDA is not available. Run this gate in a GPU environment.")
print("CUDA_VISIBLE_DEVICES checked; cuda devices:", torch.cuda.device_count())
PY
}

run_train() {
  if [[ -f "${OUTPUT_ROOT}/done.json" ]]; then
    echo "[train] Found ${OUTPUT_ROOT}/done.json; skipping training."
    return
  fi
  echo "[train] Train 30B-A3B attention-only LoRA on DeepSeek Active Reading corpus"
  PYTHONUNBUFFERED=1 python3 scripts/train_repair_corpus_lora.py \
    --model "$MODEL" \
    --data "$DATA" \
    --output "$OUTPUT_ROOT" \
    --max-length 1024 \
    --epochs 1 \
    --batch-size 1 \
    --grad-accum 4 \
    --lr 1e-5 \
    --max-steps 30 \
    --logging-steps 5 \
    --lora-r 8 \
    --lora-alpha 16 \
    --lora-target-modules q_proj,k_proj,v_proj,o_proj \
    --device-map auto \
    --skip-eval
}

run_swe() {
  if [[ ! -d "$ADAPTER" ]]; then
    echo "[swe] Missing adapter: $ADAPTER" >&2
    exit 2
  fi
  local out="${OUTPUT_ROOT}/eval_swe300_compact/fileloc"
  echo "[swe] Evaluate SWE-300 compact file localization"
  PYTHONUNBUFFERED=1 python3 scripts/run_agentless_swe_lite_fileloc.py \
    --input "$SWE_INPUT" \
    --model "$MODEL" \
    --adapter "$ADAPTER" \
    --output-dir "$out" \
    --limit 300 \
    --max-new-tokens 32 \
    --max-input-tokens 4096 \
    --max-candidate-files 300 \
    --max-issue-chars 3000 \
    --prompt-style compact \
    --device auto
}

run_mbpp() {
  if [[ ! -d "$ADAPTER" ]]; then
    echo "[mbpp] Missing adapter: $ADAPTER" >&2
    exit 2
  fi
  echo "[mbpp] Evaluate MBPP-200 sentinel only"
  PYTHONUNBUFFERED=1 python3 scripts/run_qwen_ab_eval.py \
    --model "$MODEL" \
    --adapter "$ADAPTER" \
    --repair-corpus "$DATA" \
    --humaneval "$HUMANEVAL" \
    --mbpp "$MBPP" \
    --output "${OUTPUT_ROOT}/eval_mbpp200" \
    --max-length 2048 \
    --max-new-tokens 384 \
    --timeout 8 \
    --mbpp-prompt-style chat \
    --humaneval-prompt-style chat \
    --only-model repair_lora \
    --device-map auto \
    --skip-repair-loss \
    --skip-humaneval \
    --mbpp-limit 200
}

run_lcb() {
  if [[ ! -d "$ADAPTER" ]]; then
    echo "[lcb] Missing adapter: $ADAPTER" >&2
    exit 2
  fi
  echo "[lcb] Evaluate LiveCodeBench v6 first 50 sentinel"
  PYTHONUNBUFFERED=1 python3 scripts/run_qwen_lcb_eval.py \
    --model "$MODEL" \
    --adapter "$ADAPTER" \
    --files "$LCB_FILE" \
    --output "${OUTPUT_ROOT}/eval_lcb_v6_50" \
    --limit 50 \
    --max-new-tokens 768 \
    --timeout 12 \
    --prompt-style chat \
    --only-model repair_lora \
    --device-map auto
}

write_summary() {
  echo "[summary] Collect available gate metrics"
  export OUTPUT_ROOT
  python3 - <<'PY'
import json
import os
from pathlib import Path

root = Path(os.environ["OUTPUT_ROOT"])
root.mkdir(parents=True, exist_ok=True)
summary = {"output_root": str(root)}

paths = {
    "swe": root / "eval_swe300_compact" / "fileloc" / "metrics.json",
    "mbpp": root / "eval_mbpp200" / "ab_summary_repair_lora_shard_0_of_1.json",
    "lcb": root / "eval_lcb_v6_50" / "lcb_ab_summary.json",
    "train_done": root / "done.json",
}
for key, path in paths.items():
    if path.exists():
        try:
            summary[key] = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            summary[key] = {"path": str(path), "error": "json_decode_failed"}
    else:
        summary[key] = {"path": str(path), "missing": True}

(root / "gate_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps(summary, ensure_ascii=False, indent=2))
PY
}

NEEDS_CUDA=0
for stage in $STAGES; do
  if [[ "$stage" != "summary" ]]; then
    NEEDS_CUDA=1
  fi
done
if [[ "$NEEDS_CUDA" == "1" ]]; then
  require_cuda
fi

RAN_SUMMARY=0
for stage in $STAGES; do
  case "$stage" in
    train) run_train ;;
    swe) run_swe ;;
    mbpp) run_mbpp ;;
    lcb) run_lcb ;;
    summary) write_summary; RAN_SUMMARY=1 ;;
    *) echo "Unknown stage: $stage" >&2; exit 2 ;;
  esac
done

if [[ "$RAN_SUMMARY" == "0" ]]; then
  write_summary
fi
