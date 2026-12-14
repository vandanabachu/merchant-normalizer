"""Rule-based baseline: regex cleanup + fuzzy lookup against training data.

This is roughly what most teams ship first. It gets the same knowledge the
fine-tuned model gets (the training split only) so the comparison is fair.
Expect it to do well on seen merchants and poorly on unseen ones.
"""

from __future__ import annotations

import difflib
import re
import time
from collections import Counter, defaultdict

PREFIX_RE = re.compile(r"^(SQ|TST|PAYPAL|PP|SP|IZ|CKO|PAYTABS|STRIPE|DD)\s?\*\s?")
REF_RE = re.compile(r"\*[A-Z0-9]{4,}")
STORE_RE = re.compile(r"#?\s?\d{2,}")
PHONE_RE = re.compile(r"\b\d{3}-\d{3}-\d{4}\b")
COUNTRY_RE = re.compile(r"\s(AE|ARE|US|USA|GB|GBR|IE|NL|SG|LU)$")
CITIES = ["SAN FRANCISCO CA", "NEW YORK NY", "SEATTLE WA", "AUSTIN TX", "CHICAGO IL", "SAN JOSE CA",
          "ABU DHABI", "AL AIN", "DUBAI", "SHARJAH", "AJMAN", "LONDON", "MANCHESTER", "EDINBURGH",
          "BRISTOL", "DUBLIN", "AMSTERDAM", "SINGAPORE", "LUXEMBOURG"]

KEYWORD_CATEGORIES = [
    (r"COFFEE|CAFE|ESPRESSO|ROAST", "coffee"),
    (r"HOTEL|INN\b|RESORT|SUITES", "lodging"),
    (r"AIRWAYS|AIRLINE|\bAIR\b|AVIATION", "airlines"),
    (r"PHARM|CLINIC|HOSPITAL|MEDIC", "pharmacy_health"),
    (r"MARKET|GROCER|HYPER|SUPERMKT|FOODS", "groceries"),
    (r"PETROL|FUEL|\bOIL\b|STATION", "fuel"),
    (r"TAXI|RIDE|TRIP", "ride_hailing"),
    (r"EATS|DELIVER|FOOD", "food_delivery"),
    (r"TELECOM|WIRELESS|WRLS|MOBILE", "telecom"),
    (r"ELECTRIC|WATER|GAS\b|COOLING|POWER", "utilities"),
    (r"\bADS\b|ADVERTIS", "advertising"),
    (r"CLOUD|HOSTING|COMPUTE", "cloud_infra"),
    (r"SOFTWARE|\.IO\b|\.APP\b|LABS|SUBSCR", "software_saas"),
    (r"RESTAURANT|GRILL|BURGER|PIZZA|KITCHEN|FALAFEL", "restaurants"),
    (r"GOV|MUNICIPAL|AUTHORITY|\bAUTH\b|MINISTRY", "government"),
    (r"\.COM", "ecommerce"),
]


def clean(descriptor: str) -> str:
    s = descriptor.upper().strip()
    s = PHONE_RE.sub(" ", s)
    s = PREFIX_RE.sub("", s)
    s = REF_RE.sub(" ", s)
    s = re.sub(r"\s+", " ", s).strip()
    s = COUNTRY_RE.sub("", s)
    for city in CITIES:
        if s.endswith(" " + city):
            s = s[: -len(city)].strip()
            break
    s = STORE_RE.sub(" ", s)
    s = re.sub(r"[*#]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def guess_category(text: str) -> str:
    for pattern, cat in KEYWORD_CATEGORIES:
        if re.search(pattern, text):
            return cat
    return "other"


class RuleBaseline:
    name = "baseline"

    def __init__(self, train_rows: list[dict], cutoff: float = 0.8):
        votes: dict[str, Counter] = defaultdict(Counter)
        self.category: dict[str, str] = {}
        for r in train_rows:
            votes[clean(r["descriptor"])][r["merchant"]] += 1
            votes[clean(r["merchant"])][r["merchant"]] += 1
            self.category[r["merchant"]] = r["category"]
        self.lookup = {k: c.most_common(1)[0][0] for k, c in votes.items() if k}
        self.keys = list(self.lookup)
        self.cutoff = cutoff

    def predict_one(self, descriptor: str) -> dict:
        key = clean(descriptor)
        merchant = self.lookup.get(key)
        if merchant is None:
            close = difflib.get_close_matches(key, self.keys, n=1, cutoff=self.cutoff)
            merchant = self.lookup[close[0]] if close else None
        if merchant is not None:
            return {"merchant": merchant, "category": self.category[merchant], "valid_json": True}
        return {"merchant": key.title(), "category": guess_category(key), "valid_json": True}

    def predict(self, descriptors: list[str]) -> list[dict]:
        out = []
        for d in descriptors:
            t0 = time.perf_counter()
            pred = self.predict_one(d)
            pred["latency_ms"] = (time.perf_counter() - t0) * 1000
            out.append(pred)
        return out
