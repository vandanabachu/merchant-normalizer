#!/usr/bin/env bash
# Full v2 experiment: baseline, then for each base model: LoRA train -> pick checkpoint
# on valid_unseen -> score that checkpoint once on the test splits.
# Usage: scripts/run_experiments.sh 2>&1 | tee experiments.log
set -euo pipefail
source .venv/bin/activate
export HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=120

MODELS=(${MODELS:-Qwen/Qwen2.5-0.5B-Instruct Qwen/Qwen2.5-1.5B-Instruct})
ITERS="${ITERS:-1000}"

mnorm data
mnorm bench baseline --tag baseline

# Fetch all base models up front (network is the flaky part; fail early, not after an hour).
for M in "${MODELS[@]}"; do
  for i in 1 2 3; do hf download "$M" && break || { echo "retry $i for $M"; sleep 10; }; done
done
export HF_HUB_OFFLINE=1

for M in "${MODELS[@]}"; do
  NAME="$(basename "$M" | tr '[:upper:]' '[:lower:]')"
  echo "=== $M: train $ITERS iters $(date +%T) ==="
  BASE="$M" ITERS="$ITERS" scripts/finetune_mlx.sh
  echo "=== $M: zero-shot $(date +%T) ==="
  mnorm bench mlx --model "$M" --tag "${NAME}-zeroshot"
  echo "=== $M: checkpoint sweep on valid_unseen $(date +%T) ==="
  mnorm sweep --model "$M" --adapter "adapters/$NAME"
  echo "=== $M: final ($ITERS iters) and selected checkpoint on test $(date +%T) ==="
  mnorm bench mlx --model "$M" --adapter "adapters/$NAME" --tag "${NAME}-lora-final"
  mnorm bench mlx --model "$M" --adapter "adapters/${NAME}-best" --tag "${NAME}-lora-best"
done
echo "=== done $(date +%T) ==="
mnorm table
