# ADR 0003: One output contract, one scorer

**Status:** accepted

## Decision
- Every predictor returns `{"merchant": str, "category": one of 22}`. The system prompt and parser live in one module (`prompt.py`) and are shared by training data, local inference and the API.
- The parser never raises. JSON wrapped in chatter is recovered but marked `valid_json = false`. An unknown category becomes `other`. Empty output scores as wrong.
- Metrics:
  - **merchant_exact**: match after case and punctuation normalization (`Trader Joe's` = `TRADER JOES`)
  - **merchant_fuzzy**: similarity ≥ 0.85. This is reported separately and never replaces exact match.
  - **category_acc** and **macro-F1**: macro, because rare categories matter to finance users
  - **both**: exact merchant *and* correct category. This is the headline number.
  - **latency p50/p95** and **$ per 1k descriptors**
- When a run uses `--limit`, every model is scored on the same fixed random sample (seed 0).

## Why
Most LLM comparisons quietly differ in prompt, parsing leniency or test sample. Fixing all three makes the numbers comparable, and a reviewer can check each choice in one file.
