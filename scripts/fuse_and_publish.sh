#!/usr/bin/env bash
# Merge the LoRA adapter into the base weights and (optionally) push model + dataset to Hugging Face.
# Run this yourself after reviewing the results; it publishes publicly.
# Usage: HF_USER=your-hf-username scripts/fuse_and_publish.sh [--push]
set -euo pipefail

BASE="${BASE:-Qwen/Qwen2.5-1.5B-Instruct}"
NAME="${NAME:-$(basename "$BASE" | tr '[:upper:]' '[:lower:]')}"
OUT="models/merchant-normalizer-${NAME}"

# Publish the checkpoint chosen by `mnorm sweep` on valid_unseen, not the last one.
ADAPTER="${ADAPTER:-adapters/${NAME}-best}"
mlx_lm.fuse --model "$BASE" --adapter-path "$ADAPTER" --save-path "$OUT"
cp MODEL_CARD.md "$OUT/README.md"
echo "Fused model in $OUT (loadable with transformers)."

if [[ "${1:-}" == "--push" ]]; then
  : "${HF_USER:?set HF_USER to your Hugging Face username}"
  hf upload "${HF_USER}/merchant-normalizer-${NAME}" "$OUT" .
  mkdir -p build/dataset && cp data/{train,valid,valid_unseen,test_seen,test_unseen,hard_cases}.jsonl build/dataset/
  cp DATASET_CARD.md build/dataset/README.md
  hf upload "${HF_USER}/synthetic-card-descriptors" build/dataset . --repo-type dataset
fi
