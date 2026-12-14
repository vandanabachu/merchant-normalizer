"""Synthetic card-descriptor generator.

Real descriptors are noisy in a small number of well-known ways. Each one is
modelled as a separate, tagged transform so the evaluation can be sliced by
noise type ("the model is 98% on processor prefixes but 71% on truncation").

Splits are made by *merchant*, not by row: `test_unseen` only contains
merchants the model never saw in training. That is the split that tells you
whether the model learned to normalize or just memorized a lookup table.

`valid_unseen` is a second, disjoint set of held-out merchants used only for
model selection (which checkpoint, how many iterations). Choosing checkpoints
on `test_unseen` would quietly turn the test set into a validation set.
"""

from __future__ import annotations

import json
import random
import string
from collections import defaultdict
from pathlib import Path

from .catalog import CATALOG, CATEGORIES, Merchant
from .prompt import build_messages

# Prefixes payment facilitators / aggregators put in front of the merchant name.
PROCESSOR_PREFIXES = ["SQ *", "TST* ", "PAYPAL *", "PP*", "SP * ", "IZ *", "CKO*", "PAYTABS*", "STRIPE* "]
PREFIX_FRIENDLY = {"restaurants", "coffee", "retail", "groceries", "ecommerce", "software_saas", "office_supplies"}

LOCATIONS = {
    "AE": (["DUBAI", "ABU DHABI", "SHARJAH", "AJMAN", "AL AIN"], ["AE", "ARE"]),
    "US": (["SAN FRANCISCO CA", "NEW YORK NY", "SEATTLE WA", "AUSTIN TX", "CHICAGO IL"], ["US", "USA"]),
    "UK": (["LONDON", "MANCHESTER", "EDINBURGH", "BRISTOL"], ["GB", "GBR"]),
    "GL": (["DUBLIN", "AMSTERDAM", "SINGAPORE", "LUXEMBOURG", "SAN JOSE CA"], ["IE", "NL", "SG", "LU", "US"]),
}

NAME_FIELD_LIMIT = 25  # card networks typically cap the merchant-name field around 22-25 chars

SPLIT_SIZES = {"train": 40, "valid": 5, "test_seen": 10}  # rows per seen merchant
UNSEEN_ROWS = 15  # rows per held-out merchant
UNSEEN_FRACTION = 0.2
VALID_UNSEEN_MIN_REMAINING = 5  # only borrow a selection merchant from categories that can spare one


def _ref_code(rng: random.Random) -> str:
    n = rng.randint(6, 10)
    return "*" + "".join(rng.choices(string.ascii_uppercase + string.digits, k=n))


def _abbreviate(text: str, rng: random.Random) -> str:
    """Drop inner vowels from one long word: STARBUCKS -> STRBCKS."""
    words = text.split(" ")
    idx = [i for i, w in enumerate(words) if len(w) >= 6 and w.isalpha()]
    if not idx:
        return text
    i = rng.choice(idx)
    w = words[i]
    words[i] = w[0] + "".join(ch for ch in w[1:-1] if ch not in "AEIOU") + w[-1]
    return " ".join(words)


def _typo(text: str, rng: random.Random) -> str:
    words = text.split(" ")
    idx = [i for i, w in enumerate(words) if len(w) >= 5 and w.isalpha()]
    if not idx:
        return text
    i = rng.choice(idx)
    w = list(words[i])
    j = rng.randint(1, len(w) - 2)
    if rng.random() < 0.5:
        w[j], w[j + 1] = w[j + 1], w[j]  # transposition
    else:
        del w[j]  # dropped character
    words[i] = "".join(w)
    return " ".join(words)


def make_descriptor(m: Merchant, rng: random.Random) -> tuple[str, list[str]]:
    tags: list[str] = []
    name = rng.choice(m.stems)

    if "*" not in name and m.category in PREFIX_FRIENDLY and rng.random() < 0.3:
        name = rng.choice(PROCESSOR_PREFIXES) + name
        tags.append("processor_prefix")
    if rng.random() < 0.15:
        new = _abbreviate(name, rng)
        if new != name:
            name, tags = new, tags + ["abbreviation"]
    if rng.random() < 0.08:
        new = _typo(name, rng)
        if new != name:
            name, tags = new, tags + ["typo"]
    if rng.random() < 0.3:
        name += rng.choice([" #", " ", "#"]) + str(rng.randint(10, 99999)).zfill(rng.choice([3, 4, 5]))
        tags.append("store_number")
    if rng.random() < 0.35:
        name += _ref_code(rng)
        tags.append("ref_code")
    if rng.random() < 0.08:
        name = name.replace(" ", "")
        tags.append("no_spaces")
    if len(name) > NAME_FIELD_LIMIT:
        name = name[:NAME_FIELD_LIMIT].rstrip()
        tags.append("truncated")

    r = rng.random()
    if r < 0.6:
        cities, countries = LOCATIONS[m.region if m.region != "GL" else rng.choice(list(LOCATIONS))]
        suffix = rng.choice(cities) + (" " + rng.choice(countries) if rng.random() < 0.7 else "")
        tags.append("location")
    elif r < 0.7:
        suffix = f"{rng.randint(800, 899)}-{rng.randint(100, 999)}-{rng.randint(1000, 9999)}"
        tags.append("phone")
    else:
        suffix = ""

    desc = f"{name}{' ' * rng.choice([1, 1, 2, 3])}{suffix}".strip() if suffix else name
    if rng.random() < 0.1:
        desc = desc.title() if rng.random() < 0.5 else desc.lower()
        tags.append("mixed_case")
    if not tags:
        tags.append("clean")
    return desc, tags


def split_merchants(seed: int) -> tuple[list[Merchant], list[Merchant], list[Merchant]]:
    """Return (seen, valid_unseen, test_unseen) merchant lists.

    test_unseen: ~20% of merchants per category (at least one where possible).
    valid_unseen: one more merchant from each category that still has
    VALID_UNSEEN_MIN_REMAINING+ merchants after that. Drawn with its own RNG so
    the test_unseen merchants do not move when this rule changes.
    """
    rng = random.Random(seed)
    vrng = random.Random(seed + 1000)
    by_cat: dict[str, list[Merchant]] = defaultdict(list)
    for m in CATALOG:
        by_cat[m.category].append(m)
    seen, valid_unseen, test_unseen = [], [], []
    for cat in CATEGORIES:
        ms = sorted(by_cat.get(cat, []), key=lambda m: m.name)
        rng.shuffle(ms)
        k = max(1, round(len(ms) * UNSEEN_FRACTION)) if len(ms) >= 3 else 0
        test_unseen += ms[:k]
        rest = ms[k:]
        if len(rest) >= VALID_UNSEEN_MIN_REMAINING:
            j = vrng.randrange(len(rest))
            valid_unseen.append(rest.pop(j))
        seen += rest
    return seen, valid_unseen, test_unseen


def _rows(merchants: list[Merchant], n: int, rng: random.Random, split: str) -> list[dict]:
    out = []
    for m in merchants:
        for _ in range(n):
            desc, tags = make_descriptor(m, rng)
            out.append({"descriptor": desc, "merchant": m.name, "category": m.category,
                        "region": m.region, "noise": tags, "split": split})
    return out


def generate(seed: int = 42) -> dict[str, list[dict]]:
    seen, valid_unseen, test_unseen = split_merchants(seed)
    # One RNG per split, so adding or resizing a split never reshuffles the others.
    def rng_for(i: int) -> random.Random:
        return random.Random(seed * 100 + i)

    splits = {name: _rows(seen, n, rng_for(i), name) for i, (name, n) in enumerate(SPLIT_SIZES.items())}
    splits["valid_unseen"] = _rows(valid_unseen, UNSEEN_ROWS, rng_for(10), "valid_unseen")
    splits["test_unseen"] = _rows(test_unseen, UNSEEN_ROWS, rng_for(11), "test_unseen")

    # Leakage guard: an eval descriptor must never appear verbatim in train.
    train_strings = {r["descriptor"].upper() for r in splits["train"]}
    for name in ("valid", "valid_unseen", "test_seen", "test_unseen"):
        splits[name] = [r for r in splits[name] if r["descriptor"].upper() not in train_strings]
    # Dedupe within each split as well.
    for name, rows in splits.items():
        seen_desc, deduped = set(), []
        for r in rows:
            if r["descriptor"] not in seen_desc:
                seen_desc.add(r["descriptor"])
                deduped.append(r)
        for i, r in enumerate(deduped):
            r["id"] = f"{name}-{i:05d}"
        splits[name] = deduped
    return splits


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def write_all(out_dir: Path, seed: int = 42) -> dict[str, int]:
    splits = generate(seed)
    for name, rows in splits.items():
        write_jsonl(out_dir / f"{name}.jsonl", rows)
    # Chat-format SFT files (mlx-lm / TRL both accept {"messages": [...]})
    for name in ("train", "valid"):
        sft = [{"messages": build_messages(r["descriptor"], answer={"merchant": r["merchant"], "category": r["category"]})}
               for r in splits[name]]
        write_jsonl(out_dir / "sft" / f"{name}.jsonl", sft)
    return {k: len(v) for k, v in splits.items()}
