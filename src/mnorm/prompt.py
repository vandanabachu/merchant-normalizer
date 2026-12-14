"""The output contract shared by every predictor: one prompt, one parser."""

from __future__ import annotations

import json
import re

from .catalog import CATEGORIES

SYSTEM_PROMPT = (
    "You normalize raw card transaction descriptors.\n"
    'Reply with JSON only: {"merchant": "<clean brand name>", "category": "<category>"}.\n'
    "Remove payment-processor prefixes, reference codes, store numbers, phone numbers and locations. "
    "Use the brand's usual spelling and capitalization.\n"
    f"category must be exactly one of: {', '.join(CATEGORIES)}."
)

_JSON_OBJ = re.compile(r"\{.*?\}", re.DOTALL)


def build_messages(descriptor: str, answer: dict | None = None) -> list[dict]:
    msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": descriptor},
    ]
    if answer is not None:
        msgs.append({"role": "assistant", "content": json.dumps(answer, ensure_ascii=False)})
    return msgs


def parse_output(text: str) -> dict:
    """Parse a model reply. Never raises: a malformed reply is a scored failure, not a crash."""
    valid_json = True
    data: dict = {}
    try:
        data = json.loads(text.strip())
    except (json.JSONDecodeError, ValueError):
        match = _JSON_OBJ.search(text or "")
        try:
            data = json.loads(match.group(0)) if match else {}
        except json.JSONDecodeError:
            data = {}
        valid_json = False  # recovered (or not) from surrounding junk
    if not isinstance(data, dict):
        data, valid_json = {}, False
    merchant = str(data.get("merchant", "") or "").strip()
    category = str(data.get("category", "") or "").strip()
    valid_category = category in CATEGORIES
    return {
        "merchant": merchant,
        "category": category if valid_category else "other",
        "valid_json": valid_json and bool(merchant) and valid_category,
    }
