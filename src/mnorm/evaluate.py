"""Scoring. Every predictor is scored the same way on the same splits.

Metrics
- merchant_exact: name matches after case/punctuation normalization
- merchant_fuzzy: normalized similarity >= 0.85 (forgives "Whole Foods" vs "Whole Foods Market")
- category_acc / category_macro_f1 over the closed taxonomy
- both: exact merchant AND correct category (the number a finance user cares about)
- valid_json: share of replies that parsed cleanly with a legal category
- latency p50/p95 (ms) and cost per 1k descriptors when the predictor reports it
"""

from __future__ import annotations

import difflib
import re
import statistics
from collections import Counter, defaultdict

from .catalog import CATEGORIES


def norm_name(s: str) -> str:
    s = s.casefold().replace("&", "and")
    return re.sub(r"[^a-z0-9]", "", s)


def fuzzy_match(a: str, b: str, threshold: float = 0.85) -> bool:
    na, nb = norm_name(a), norm_name(b)
    if not na or not nb:
        return False
    return na == nb or difflib.SequenceMatcher(None, na, nb).ratio() >= threshold


def macro_f1(gold: list[str], pred: list[str]) -> float:
    f1s = []
    for c in CATEGORIES:
        tp = sum(g == c and p == c for g, p in zip(gold, pred))
        fp = sum(g != c and p == c for g, p in zip(gold, pred))
        fn = sum(g == c and p != c for g, p in zip(gold, pred))
        if tp + fp + fn == 0:
            continue  # category absent from this split and never predicted
        f1s.append(2 * tp / (2 * tp + fp + fn))
    return sum(f1s) / len(f1s) if f1s else 0.0


def _pct(xs: list[float], q: float) -> float | None:
    if not xs:
        return None
    xs = sorted(xs)
    return xs[min(len(xs) - 1, round(q * (len(xs) - 1)))]


def score(gold_rows: list[dict], preds: list[dict]) -> dict:
    assert len(gold_rows) == len(preds), "prediction count mismatch"
    n = len(gold_rows)
    exact = [norm_name(g["merchant"]) == norm_name(p["merchant"]) for g, p in zip(gold_rows, preds)]
    fuzzy = [fuzzy_match(g["merchant"], p["merchant"]) for g, p in zip(gold_rows, preds)]
    cat_ok = [g["category"] == p["category"] for g, p in zip(gold_rows, preds)]

    by_noise: dict[str, list[bool]] = defaultdict(list)
    for g, e, c in zip(gold_rows, exact, cat_ok):
        for tag in g.get("noise", []):
            by_noise[tag].append(e and c)

    confusions = Counter(
        (g["category"], p["category"]) for g, p in zip(gold_rows, preds) if g["category"] != p["category"]
    )
    latencies = [p["latency_ms"] for p in preds if p.get("latency_ms") is not None]
    costs = [p["cost_usd"] for p in preds if p.get("cost_usd") is not None]

    return {
        "n": n,
        "merchant_exact": sum(exact) / n,
        "merchant_fuzzy": sum(fuzzy) / n,
        "category_acc": sum(cat_ok) / n,
        "category_macro_f1": macro_f1([g["category"] for g in gold_rows], [p["category"] for p in preds]),
        "both": sum(e and c for e, c in zip(exact, cat_ok)) / n,
        "valid_json": sum(bool(p.get("valid_json", True)) for p in preds) / n,
        "latency_p50_ms": statistics.median(latencies) if latencies else None,
        "latency_p95_ms": _pct(latencies, 0.95),
        "cost_per_1k_usd": (sum(costs) / len(costs) * 1000) if costs else None,
        "both_by_noise": {k: round(sum(v) / len(v), 4) for k, v in sorted(by_noise.items())},
        "top_category_confusions": [
            {"gold": g, "pred": p, "count": c} for (g, p), c in confusions.most_common(10)
        ],
    }


def errors(gold_rows: list[dict], preds: list[dict]) -> list[dict]:
    out = []
    for g, p in zip(gold_rows, preds):
        if norm_name(g["merchant"]) != norm_name(p["merchant"]) or g["category"] != p["category"]:
            out.append({"id": g.get("id"), "descriptor": g["descriptor"],
                        "gold": {"merchant": g["merchant"], "category": g["category"]},
                        "pred": {"merchant": p["merchant"], "category": p["category"]},
                        "noise": g.get("noise", [])})
    return out


def _fmt(v, pct=True):
    if v is None:
        return "–"
    return f"{v * 100:.1f}%" if pct else f"{v:.1f}" if v >= 1 else f"{v:.3f}"


def markdown_table(results: dict[str, dict[str, dict]]) -> str:
    """results[predictor][split] -> score dict."""
    head = "| Model | Split | n | Merchant (exact) | Merchant (fuzzy) | Category acc | Category F1 | Both | Valid JSON | p50 ms | $ / 1k |\n"
    head += "|---|---|---|---|---|---|---|---|---|---|---|\n"
    rows = []
    for model, splits in results.items():
        for split, s in splits.items():
            rows.append(
                f"| {model} | {split} | {s['n']} | {_fmt(s['merchant_exact'])} | {_fmt(s['merchant_fuzzy'])} | "
                f"{_fmt(s['category_acc'])} | {_fmt(s['category_macro_f1'])} | {_fmt(s['both'])} | "
                f"{_fmt(s['valid_json'])} | {_fmt(s['latency_p50_ms'], False)} | {_fmt(s['cost_per_1k_usd'], False)} |"
            )
    return head + "\n".join(rows) + "\n"
