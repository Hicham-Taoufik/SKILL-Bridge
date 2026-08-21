#!/usr/bin/env python3
"""Score any prediction JSONL with combined micro F1 + bootstrap CI."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from f1_common import extract_gold_from_assistant, extract_pred_from_raw_json, load_jsonl, micro_f1  # noqa: E402


def build_pairs(pred_path: Path, gold_path: Path):
    preds = load_jsonl(pred_path)
    golds = load_jsonl(gold_path)
    by_id = {int(p["row_id"]): p for p in preds}
    n = len(golds)
    pairs = []
    meta = []
    for rid in range(n):
        p = by_id[rid]
        g = golds[rid]
        assistant = next(m["content"] for m in g["messages"] if m["role"] == "assistant")
        gold = extract_gold_from_assistant(assistant)["combined"]
        pred_sets = extract_pred_from_raw_json(p.get("raw_json"))
        pred = pred_sets["combined"] if pred_sets else set()
        pairs.append((pred, gold))
        meta.append(
            {
                "row_id": rid,
                "language": p.get("language") or (p.get("meta") or {}).get("language"),
                "input_type": p.get("input_type") or (p.get("meta") or {}).get("input_type"),
                "schema_ok": bool((p.get("structural") or {}).get("schema_ok")),
            }
        )
    return pairs, meta


def bootstrap_micro_f1(pairs, rng, B: int):
    n = len(pairs)
    point = micro_f1(pairs)
    scores = np.empty(B, dtype=np.float64)
    for b in range(B):
        idx = rng.integers(0, n, size=n)
        sample = [pairs[i] for i in idx]
        scores[b] = micro_f1(sample)["f1"]
    lo, hi = np.quantile(scores, [0.025, 0.975])
    return {
        "point": {k: round(v, 6) if isinstance(v, float) else v for k, v in point.items()},
        "bootstrap": {
            "B": B,
            "mean": round(float(scores.mean()), 6),
            "std": round(float(scores.std(ddof=1)), 6),
            "ci95": [round(float(lo), 6), round(float(hi), 6)],
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--gold", default=str(ROOT / "data" / "ucb_profiles_v2_test.jsonl"))
    ap.add_argument("--name", default="model")
    ap.add_argument("--B", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    pairs, meta = build_pairs(Path(args.pred), Path(args.gold))
    point = micro_f1(pairs)
    schema_ok = sum(1 for m in meta if m["schema_ok"])
    rng = np.random.default_rng(args.seed)
    boot = bootstrap_micro_f1(pairs, rng, args.B)

    report = {
        "name": args.name,
        "pred": args.pred,
        "n": len(pairs),
        "schema_pct": round(100.0 * schema_ok / len(meta), 2),
        "micro_f1": round(point["f1"], 6),
        "precision": round(point["precision"], 6),
        "recall": round(point["recall"], 6),
        "bootstrap": boot["bootstrap"],
    }
    print(json.dumps(report, indent=2))
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
