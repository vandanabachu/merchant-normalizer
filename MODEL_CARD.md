---
license: apache-2.0
base_model: Qwen/Qwen2.5-1.5B-Instruct
language: [en]
library_name: transformers
tags: [fintech, transactions, merchant-normalization, lora, mlx]
datasets: [vandanabachu/synthetic-card-descriptors]
pipeline_tag: text-generation
---

# merchant-normalizer (Qwen2.5-1.5B + LoRA)

Turns a raw card transaction descriptor into a clean merchant name and one of 22 spend categories.

```
in : PAYPAL *NETFLIX.COM 4029357733
out: {"merchant": "Netflix", "category": "streaming_media"}
```

## Usage

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
repo = "vandanabachu/merchant-normalizer-qwen2.5-1.5b-instruct"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo)
# Use the exact system prompt from src/mnorm/prompt.py in the GitHub repo.
```

## Training
- LoRA with mlx-lm on an Apple M3 Pro: 16 layers, learning rate 1e-4, batch 8, prompt tokens masked. It ran for 1000 iterations with a checkpoint every 100. **The released weights are the iteration-900 checkpoint**, chosen on a separate set of 12 held-out merchants (`valid_unseen`), never on the test set.
- Data: 3,654 synthetic training descriptors over 97 merchants. 39 more merchants are held out entirely: 12 for checkpoint selection and 27 for testing.

## Evaluation
`test_unseen` contains only merchants never seen in training or checkpoint selection. "Both" means merchant name and category are both correct.

| Split | n | Merchant exact | Category acc | Both | Valid JSON | p50 latency (M3 Pro, MLX) |
|---|---|---|---|---|---|---|
| test_seen | 854 | 97.4% | 97.7% | 97.4% | 100% | 626 ms |
| test_unseen | 395 | 57.7% | 74.2% | **54.9%** | 98.7% | 603 ms |
| hard_cases | 35 | 80.0% | 85.7% | 80.0% | 100% | 609 ms |

For reference on `test_unseen`, the same base model without fine-tuning scores 32.4%, a rules + fuzzy-lookup baseline scores 5.6%, and the 0.5B version of this model scores 27.3%.

## Limitations
Trained only on synthetic data. Accuracy on merchants it wasn't trained on (55%) is far below accuracy on trained ones (97%). Beyond the catalog, it only knows merchants the base model learned in pretraining. Some misses are naming conventions (`Lulu` vs `Lulu Hypermarket`) rather than wrong merchants. It isn't intended for any decision that affects a person (credit, fraud, eligibility).
