"""mnorm CLI.

  mnorm data                                   # generate splits + SFT files into data/
  mnorm bench baseline                         # score the rule baseline
  mnorm bench mlx --model Qwen/Qwen2.5-0.5B-Instruct --adapter adapters/qwen05b
  mnorm bench hf --model <you>/merchant-normalizer-qwen2.5-0.5b
  mnorm bench claude --model claude-opus-5-5 --limit 200
  mnorm sweep --model Qwen/Qwen2.5-1.5B-Instruct --adapter adapters/qwen2.5-1.5b-instruct
                                               # score every checkpoint on valid_unseen, keep the best
  mnorm table                                  # print every saved result as one markdown table
  mnorm predict "SQ *BLUE BOTTLE COFFEE SAN FRANCISCO CA" [--using mlx --model ... --adapter ...]
"""

from __future__ import annotations

import argparse
import json
import random
import re
import shutil
import tempfile
from pathlib import Path

from .evaluate import errors, markdown_table, score
from .generator import write_all

DATA = Path("data")
RESULTS = Path("results")
DEFAULT_SPLITS = ["test_seen", "test_unseen", "hard_cases"]


def read_jsonl(path: Path) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def make_predictor(args):
    if args.predictor == "baseline":
        from .baseline import RuleBaseline
        return RuleBaseline(read_jsonl(DATA / "train.jsonl"))
    if args.predictor == "mlx":
        from .predictors import MLXPredictor
        return MLXPredictor(args.model, adapter_path=args.adapter)
    if args.predictor == "hf":
        from .predictors import HFPredictor
        return HFPredictor(args.model)
    if args.predictor == "claude":
        from .predictors import ClaudePredictor
        return ClaudePredictor(args.model or "claude-opus-5-5", effort=args.effort)
    raise SystemExit(f"unknown predictor {args.predictor}")


def cmd_data(args):
    counts = write_all(DATA, seed=args.seed)
    print(json.dumps(counts, indent=2))


def cmd_bench(args):
    predictor = make_predictor(args)
    tag = args.tag or predictor.name.replace("/", "_").replace(" ", "_").replace(":", "_")
    out_dir = RESULTS / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    for split in args.splits:
        rows = read_jsonl(DATA / f"{split}.jsonl")
        if args.limit and len(rows) > args.limit:
            rows = random.Random(0).sample(rows, args.limit)  # same sample for every model
        preds = predictor.predict([r["descriptor"] for r in rows])
        s = score(rows, preds)
        summary[split] = s
        with (out_dir / f"{split}.errors.jsonl").open("w") as f:
            for e in errors(rows, preds):
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
    (out_dir / "summary.json").write_text(json.dumps({"model": predictor.name, "splits": summary}, indent=2))
    print(markdown_table({predictor.name: summary}))


def cmd_sweep(args):
    """Model selection on valid_unseen only: test splits are never looked at here."""
    from .predictors import MLXPredictor

    adapter_dir = Path(args.adapter)
    ckpts = sorted((int(re.match(r"(\d+)_", p.name).group(1)), p)
                   for p in adapter_dir.glob("[0-9]*_adapters.safetensors"))
    if not ckpts:
        raise SystemExit(f"no NNNNNNN_adapters.safetensors checkpoints in {adapter_dir}")
    rows = read_jsonl(DATA / f"{args.split}.jsonl")
    curve = []
    for it, path in ckpts:
        with tempfile.TemporaryDirectory() as tmp:
            shutil.copy(adapter_dir / "adapter_config.json", tmp)
            (Path(tmp) / "adapters.safetensors").symlink_to(path.resolve())
            s = score(rows, MLXPredictor(args.model, adapter_path=tmp).predict([r["descriptor"] for r in rows]))
        curve.append({"iter": it, "both": s["both"], "merchant_exact": s["merchant_exact"],
                      "category_acc": s["category_acc"], "valid_json": s["valid_json"]})
        print(f"iter {it:>5}  both={s['both']:.3f}  exact={s['merchant_exact']:.3f}  cat={s['category_acc']:.3f}",
              flush=True)
    best = max(curve, key=lambda c: (c["both"], -c["iter"]))  # ties go to the earlier checkpoint
    best_dir = adapter_dir.parent / f"{adapter_dir.name}-best"
    best_dir.mkdir(exist_ok=True)
    shutil.copy(adapter_dir / "adapter_config.json", best_dir)
    shutil.copy(adapter_dir / f"{best['iter']:07d}_adapters.safetensors", best_dir / "adapters.safetensors")
    out = RESULTS / f"sweep-{adapter_dir.name}.json"
    RESULTS.mkdir(exist_ok=True)
    out.write_text(json.dumps({"model": args.model, "split": args.split, "best_iter": best["iter"],
                               "curve": curve}, indent=2))
    print(f"best: iter {best['iter']} (both={best['both']:.3f} on {args.split}) -> {best_dir}; curve in {out}")


def cmd_table(args):
    results = {}
    for p in sorted(RESULTS.glob("*/summary.json")):
        d = json.loads(p.read_text())
        results[p.parent.name] = d["splits"]  # keyed by tag: two checkpoints of one model stay apart
    print(markdown_table(results))


def cmd_predict(args):
    predictor = make_predictor(args)
    for d, p in zip(args.descriptors, predictor.predict(args.descriptors)):
        print(json.dumps({"descriptor": d, "merchant": p["merchant"], "category": p["category"]}, ensure_ascii=False))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="mnorm")
    sub = ap.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("data")
    d.add_argument("--seed", type=int, default=42)
    d.set_defaults(fn=cmd_data)

    choices = ["baseline", "mlx", "hf", "claude"]

    def add_model_args(p):
        p.add_argument("--model")
        p.add_argument("--adapter")
        p.add_argument("--effort", default="low")

    b = sub.add_parser("bench")
    b.add_argument("predictor", choices=choices)
    add_model_args(b)
    b.add_argument("--splits", nargs="+", default=DEFAULT_SPLITS)
    b.add_argument("--limit", type=int, help="score a fixed random sample per split (cost control)")
    b.add_argument("--tag", help="results folder name")
    b.set_defaults(fn=cmd_bench)

    sw = sub.add_parser("sweep", help="pick a checkpoint on valid_unseen")
    sw.add_argument("--model", required=True)
    sw.add_argument("--adapter", required=True, help="adapter dir holding NNNNNNN_adapters.safetensors files")
    sw.add_argument("--split", default="valid_unseen")
    sw.set_defaults(fn=cmd_sweep)

    t = sub.add_parser("table")
    t.set_defaults(fn=cmd_table)

    pr = sub.add_parser("predict")
    pr.add_argument("descriptors", nargs="+")
    pr.add_argument("--using", dest="predictor", choices=choices, default="baseline")
    add_model_args(pr)
    pr.set_defaults(fn=cmd_predict)

    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
