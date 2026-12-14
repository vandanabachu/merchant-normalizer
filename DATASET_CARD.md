---
license: mit
language: [en]
task_categories: [text-classification, text-generation]
tags: [fintech, synthetic, transactions]
size_categories: [1K<n<10K]
---

# synthetic-card-descriptors

Synthetic card transaction descriptors labelled with a canonical merchant name and a spend category. It contains no real transactions or personal data.

| Split | Rows | Merchants |
|---|---|---|
| train | 3,654 | 97 |
| valid | 416 | 97 |
| valid_unseen | 178 | 12 (never in train or test; for checkpoint selection) |
| test_seen | 854 | 97 (new descriptors) |
| test_unseen | 395 | 27 (never in train) |
| hard_cases | 35 | hand-written |

Fields: `descriptor`, `merchant`, `category`, `region`, `noise` (list of transforms applied), `split`, `id`.

**How it was made:** a public catalog of well-known brands with typical descriptor stems, plus tagged noise transforms (processor prefix, reference code, store number, 25-character truncation, location, phone, abbreviation, typo, case). Generated deterministically with seed 42. See `generator.py` in the GitHub repo.

**Known gaps:** the noise model is an approximation. There are no MCCs, amounts or non-Latin scripts. Some held-out labels need brand knowledge (`LULU EXPRESS` → `Lulu Hypermarket`).
