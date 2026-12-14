#!/usr/bin/env bash
# LoRA fine-tune on Apple Silicon with mlx-lm. ~16 min for 0.5B, ~40 min for 1.5B on an M3 Pro (on AC power).
# Usage: BASE=Qwen/Qwen2.5-1.5B-Instruct ITERS=1500 scripts/finetune_mlx.sh
set -euo pipefail

BASE="${BASE:-Qwen/Qwen2.5-0.5B-Instruct}"
ITERS="${ITERS:-1000}"
NAME="${NAME:-$(basename "$BASE" | tr '[:upper:]' '[:lower:]')}"
ADAPTER="adapters/${NAME}"

[ -f data/sft/train.jsonl ] || mnorm data

mlx_lm.lora \
  --model "$BASE" \
  --train \
  --data data/sft \
  --adapter-path "$ADAPTER" \
  --iters "$ITERS" \
  --batch-size 8 \
  --num-layers 16 \
  --learning-rate 1e-4 \
  --steps-per-eval 100 \
  --val-batches 25 \
  --mask-prompt \
  --seed 42

echo "Adapter saved to $ADAPTER"
echo "Evaluate: mnorm bench mlx --model $BASE --adapter $ADAPTER --tag ${NAME}-lora"
