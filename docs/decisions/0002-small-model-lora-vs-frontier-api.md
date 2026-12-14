# ADR 0002: Small model + LoRA, with a frontier model as the reference

**Status:** accepted

## Context
Descriptor normalization is high-volume (millions of rows a month for a mid-size card program), latency-sensitive (it runs in the transaction feed) and narrow. A frontier model will probably be the most accurate. The question is whether the difference is worth the cost, latency and data-sharing.

## Decision
- Fine-tune **Qwen2.5-0.5B-Instruct** with LoRA (rank via mlx-lm defaults, 16 layers, prompt tokens masked from the loss). It's small enough to train on a laptop in minutes and run on a CPU in production. Its Apache-2.0 license allows republishing the weights.
- Train on Apple Silicon with **mlx-lm**: no GPU rental, and the fused output is standard safetensors that `transformers` can load.
- Benchmark **Claude Opus 5.5 at low effort** with the *same* prompt and parser as the reference point, and record cost per 1,000 descriptors from token usage.
- Scale up (1.5B, 3B) only if the 0.5B model misses a target on `test_unseen`.

## Consequences
- The headline comparison is a trade-off table, not a leaderboard: accuracy vs p50 latency vs $/1k.
- The frontier model gets no constrained decoding (structured outputs), so its JSON-validity number is comparable with the small model's. A production deployment would turn constrained decoding on.
- Merchant names learned only through fine-tuning don't transfer to new merchants. Accuracy on `test_unseen` depends on what the base model already knows about brands.

## Alternatives considered
- **Embeddings + nearest neighbour:** cheap and fast, but it can't produce a name for a merchant missing from the index. Worth adding as a second baseline.
- **Encoder classifier for category plus separate span extraction:** probably more accurate on category, but it's two models and it can't canonicalize names (`WHOLEFDS` → `Whole Foods Market`).
