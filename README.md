# merchant-normalizer

**Turn `SQ *BLUE BOTTLE COFF #0412*8KQ2 SAN FRANCISCO CA` into `{"merchant": "Blue Bottle Coffee", "category": "coffee"}` with a 1.5B-parameter model fine-tuned and served on a laptop.**

Every expense tool, bank app and finance team has this problem. Card descriptors are truncated to ~25 characters, wrapped in processor prefixes (`SQ *`, `PAYPAL *`, `TST*`), padded with reference codes, store numbers, phone numbers and cities, and they don't say which product a big brand charged you for: `GOOGLE *ADS` and `GOOGLE *GSUITE` belong in different budget lines.

This repo asks a specific question: **how far does a small fine-tuned model go against rules and against a frontier LLM, on accuracy, latency and cost, and where does it break?**

## Results

`test_unseen` contains only merchants that never appear in training. It measures generalization, and it's the headline number. `test_seen` mostly measures memorization. **Both** means merchant name and category are both correct.

| Model | Seen merchants | **Unseen merchants** | Hard cases (35) | Valid JSON (unseen) | p50 latency (M3 Pro) |
|---|---|---|---|---|---|
| Rules + fuzzy lookup | 98.6% | 5.6% | 42.9% | 100% | <1 ms |
| Qwen2.5-0.5B, no fine-tune | 0.9% | 0.8% | 0.0% | 16.7% | 128 ms |
| Qwen2.5-0.5B + LoRA (iter 400) | 88.8% | 27.3% | 65.7% | 97.7% | 218 ms |
| Qwen2.5-1.5B, no fine-tune | 30.8% | 32.4% | 28.6% | 46.1% | 586 ms |
| **Qwen2.5-1.5B + LoRA (iter 900)** | **97.4%** | **54.9%** | **80.0%** | 98.7% | 603 ms |
| Claude Opus 5.5 (low effort) | – | – | – | – | – |

n = 854 seen / 395 unseen (27 merchants). The full metrics (exact vs fuzzy merchant match, category macro-F1, accuracy by noise type, p95) come from `mnorm table` and `results/*/summary.json`.

### What I learned

**1. Validation loss pointed the wrong way.** The standard `valid` split shares merchants with train. Its loss kept falling until iteration 1000, while accuracy on unseen merchants peaked and then dropped by half. The model was memorizing a closed list of merchants and snapping new ones onto the nearest known one (`DOORDASH` → "Dunkin'", `TIM HORTONS` → "Talabat").

**2. So I select checkpoints on held-out merchants.** `valid_unseen` is a second set of 12 merchants that appear in neither train nor test. `mnorm sweep` scores every checkpoint on it and keeps the best one. Its choice held up on the test set:

| | picked on valid_unseen | last checkpoint (1000) |
|---|---|---|
| 0.5B, unseen merchants | 27.3% (iter 400) | 18.7% |
| 1.5B, unseen merchants | 54.9% (iter 900) | 50.1% |

The cost is real for 0.5B: the early checkpoint is worse on seen merchants (88.8% vs 98.7%) and on hard cases. At 1.5B that tradeoff mostly goes away. With only 12 selection merchants, the per-checkpoint curve is noisy (the 1.5B model ranges from 19% to 41%), so treat the selected iteration as approximate.

**3. Model size helps more than training longer.** Going from 0.5B to 1.5B doubled unseen-merchant accuracy, and category accuracy went from 41% to 74%. The 0.5B model doesn't know enough brands to place one it was never shown. No amount of fine-tuning adds that.

**4. Fine-tuning is mostly about the output contract.** Without fine-tuning, 1.5B returns valid JSON in only 46% of cases. After LoRA it's 99–100%, and hard-case accuracy goes from 29% to 80% (Uber vs Uber Eats, Google Ads vs Workspace, Emirates vs Emirates Palace).

**What's still wrong:** some misses are naming conventions rather than errors (`Lulu` vs `Lulu Hypermarket`, `AWS` vs `Amazon Web Services`). Some are garbled reconstructions of abbreviated input (`TIM HRTNS` → "Tim Hounsts"). The rest are still category confusions on brands the model doesn't know.

## How it works

```
catalog.py ──► generator.py ──► data/{train,valid,valid_unseen,test_seen,test_unseen}.jsonl
 (136 merchants,  (tagged noise:      + data/hard_cases.jsonl (35 hand-written)
  22 categories)   prefix, ref code,  + data/sft/*.jsonl (chat format)
                   truncation, …)            │
                                             ▼
             ┌────────────── predictors.py ──────────────┐
             │ RuleBaseline │ MLX LoRA │ HF │ Claude API  │   one prompt, one parser
             └───────────────────────┬────────────────────┘
                                     ▼
                     evaluate.py: exact / fuzzy / category F1 / both,
                     sliced by noise type, latency p50/p95, $ per 1k
```

Design choices worth reading: [`docs/decisions/`](docs/decisions/).

- **Split by merchant, not by row** ([ADR 0001](docs/decisions/0001-synthetic-data-and-merchant-holdout.md)). Random row splits leak merchants into the test set and flatter every model.
- **Checkpoints are picked on a separate set of held-out merchants** (`valid_unseen`), never on the test set.
- **Every noise transform is tagged**, so errors can be sliced: "92% overall, 61% on truncated descriptors".
- **Same prompt, same parser, same sample for every model** ([ADR 0003](docs/decisions/0003-output-contract-and-metrics.md)). A malformed reply counts as a wrong answer; it doesn't crash the run.
- **Small model first, frontier model as the reference point** ([ADR 0002](docs/decisions/0002-small-model-lora-vs-frontier-api.md)).

## Quickstart

```bash
make setup && source .venv/bin/activate
make data            # deterministic synthetic splits
make baseline        # rules baseline -> results/baseline/
make test
```

Fine-tune on Apple Silicon (M-series, 16 GB+ is enough for 0.5B–1.5B; **plug in**, because macOS throttles the GPU on battery):

```bash
uv pip install -e ".[mlx]"
scripts/run_experiments.sh 2>&1 | tee experiments.log   # everything: ~2 h for 0.5B + 1.5B on an M3 Pro
```

Or one step at a time:

```bash
BASE=Qwen/Qwen2.5-1.5B-Instruct scripts/finetune_mlx.sh        # LoRA, checkpoint every 100 iters (~40 min)
mnorm sweep --model Qwen/Qwen2.5-1.5B-Instruct --adapter adapters/qwen2.5-1.5b-instruct   # -> ...-best/
mnorm bench mlx --model Qwen/Qwen2.5-1.5B-Instruct --adapter adapters/qwen2.5-1.5b-instruct-best --tag 1.5b-best
mnorm predict "PAYPAL *NETFLIX.COM 4029357733" --using mlx \
  --model Qwen/Qwen2.5-1.5B-Instruct --adapter adapters/qwen2.5-1.5b-instruct-best
```

Frontier reference (paid API; `ant auth login` or set `ANTHROPIC_API_KEY`):

```bash
uv pip install -e ".[claude]"
mnorm bench claude --model claude-opus-5-5 --limit 200     # also try claude-haiku-5-5
mnorm table
```

## Repo map

| Path | What |
|---|---|
| `src/mnorm/catalog.py` | Merchants, stems, the closed category taxonomy |
| `src/mnorm/generator.py` | Noise transforms, merchant hold-out, leakage guard |
| `src/mnorm/prompt.py` | The output contract: system prompt + tolerant parser |
| `src/mnorm/baseline.py` | Regex cleanup + fuzzy lookup baseline |
| `src/mnorm/predictors.py` | MLX, transformers and Claude predictors |
| `src/mnorm/evaluate.py` | Metrics, error dumps, markdown table |
| `src/mnorm/cli.py` | `mnorm data / bench / sweep / table / predict` |
| `scripts/` | Experiment runner, LoRA fine-tune, fuse, publish to Hugging Face |
| `data/hard_cases.jsonl` | 35 hand-written adversarial descriptors |

## Limitations

- Synthetic data. The noise model is based on public knowledge of how descriptors look, not on a real transaction feed. Results on real data will be lower. See [DATASET_CARD.md](DATASET_CARD.md).
- Some held-out labels need world knowledge (`LULU EXPRESS` → `Lulu Hypermarket`). A model can only get those right if pretraining taught it the brand. That's deliberate, and the fuzzy-match metric shows how much of the gap it explains.
- One description per row: no amount, MCC or date. Real systems would use MCC as a strong category prior.

## What's next

- [ ] Decide merchant aliases (`AWS` ≡ `Amazon Web Services`) up front, before scoring, and report both strict and alias-aware numbers
- [ ] More `valid_unseen` merchants, so checkpoint selection is less noisy
- [ ] Claude reference row (same prompt, same 200-row sample)
- [ ] Add MCC as an optional input and measure how much it lifts category accuracy
- [ ] Confidence score + abstain ("unknown merchant") so you can route low-confidence rows to a human
- [ ] Quantize to 4-bit and measure the accuracy/latency trade
- [ ] A small real-world check set, labelled by hand from your own statements (never committed)

## License

MIT for the code. The fine-tuned weights inherit the base model's license (Qwen2.5-0.5B/1.5B-Instruct: Apache 2.0).
