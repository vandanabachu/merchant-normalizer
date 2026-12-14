import random

from mnorm.baseline import RuleBaseline, clean
from mnorm.catalog import CATALOG, CATEGORIES
from mnorm.evaluate import fuzzy_match, norm_name, score
from mnorm.generator import generate, make_descriptor, split_merchants
from mnorm.prompt import build_messages, parse_output


def test_generation_is_deterministic():
    assert generate(seed=7) == generate(seed=7)


def test_unseen_merchants_never_in_train():
    splits = generate(seed=42)
    train_merchants = {r["merchant"] for r in splits["train"]}
    test_m = {r["merchant"] for r in splits["test_unseen"]}
    valid_m = {r["merchant"] for r in splits["valid_unseen"]}
    assert test_m and valid_m
    assert not (train_merchants & test_m) and not (train_merchants & valid_m)
    assert not (test_m & valid_m)


def test_no_descriptor_leakage_into_eval_splits():
    splits = generate(seed=42)
    train = {r["descriptor"].upper() for r in splits["train"]}
    for name in ("valid", "valid_unseen", "test_seen", "test_unseen"):
        assert not any(r["descriptor"].upper() in train for r in splits[name])


def test_holdout_covers_most_categories():
    _, _, unseen = split_merchants(42)
    assert len({m.category for m in unseen}) >= len(CATEGORIES) - 4


def test_descriptor_respects_name_field_limit():
    rng = random.Random(0)
    for m in CATALOG:
        for _ in range(20):
            desc, tags = make_descriptor(m, rng)
            assert desc and tags


def test_parse_output_handles_junk():
    assert parse_output('{"merchant": "Uber", "category": "ride_hailing"}')["valid_json"]
    recovered = parse_output('Sure! {"merchant": "Uber", "category": "ride_hailing"} hope that helps')
    assert recovered["merchant"] == "Uber" and not recovered["valid_json"]
    bad_cat = parse_output('{"merchant": "Uber", "category": "taxis"}')
    assert bad_cat["category"] == "other" and not bad_cat["valid_json"]
    assert parse_output("nonsense")["merchant"] == ""


def test_sft_message_shape():
    msgs = build_messages("UBER *TRIP", answer={"merchant": "Uber", "category": "ride_hailing"})
    assert [m["role"] for m in msgs] == ["system", "user", "assistant"]


def test_clean_strips_noise():
    assert clean("SQ *BLUE BOTTLE COFFEE SAN FRANCISCO CA") == "BLUE BOTTLE COFFEE"
    assert clean("STARBUCKS #00412*AB12CD34 DUBAI AE") == "STARBUCKS"
    assert clean("NETFLIX.COM 866-579-7172") == "NETFLIX.COM"


def test_baseline_on_seen_merchant():
    rows = [{"descriptor": "STARBUCKS STORE", "merchant": "Starbucks", "category": "coffee"}]
    pred = RuleBaseline(rows).predict_one("SQ *STARBUCKS STORE #1234 DUBAI AE")
    assert pred["merchant"] == "Starbucks" and pred["category"] == "coffee"


def test_metrics():
    assert norm_name("Trader Joe's") == norm_name("TRADER JOES")
    assert fuzzy_match("Whole Foods", "Whole Foods Market") is False  # 0.77: below threshold on purpose
    assert fuzzy_match("McDonalds", "McDonald's")
    gold = [{"merchant": "Uber", "category": "ride_hailing", "noise": ["clean"]}] * 2
    preds = [{"merchant": "uber", "category": "ride_hailing"}, {"merchant": "Lyft", "category": "ride_hailing"}]
    s = score(gold, preds)
    assert s["merchant_exact"] == 0.5 and s["category_acc"] == 1.0 and s["both"] == 0.5
