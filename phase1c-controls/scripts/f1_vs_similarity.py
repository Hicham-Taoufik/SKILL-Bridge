#!/usr/bin/env python3
"""F1 vs similarity-to-nearest-train-concept curve (Phase 1c)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent / "phase1b-eval" / "scripts"))
from f1_common import (  # noqa: E402
    extract_gold_from_assistant,
    extract_pred_from_raw_json,
    load_jsonl,
    micro_f1,
)

EMPTY = "EMPTY_OR_UNMATCHED"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--pred",
        type=Path,
        default=Path(
            "/home/aphelionx1/SKILL-Bridge/phase1b-eval/predictions/phase1b_rp112.jsonl"
        ),
    )
    ap.add_argument(
        "--gold",
        type=Path,
        default=Path(
            "/home/aphelionx1/SKILL-Bridge/phase1b-eval/data/ucb_profiles_v2_concept_disjoint_test.jsonl"
        ),
    )
    ap.add_argument(
        "--sims",
        type=Path,
        default=ROOT / "baselines" / "test_to_train_concept_maxsim.npy",
    )
    ap.add_argument("--out", type=Path, default=ROOT / "reports" / "f1_vs_train_similarity.md")
    ap.add_argument("--bins", type=int, default=5)
    args = ap.parse_args()

    preds = {int(p["row_id"]): p for p in load_jsonl(args.pred)}
    golds = load_jsonl(args.gold)
    sims = np.load(args.sims)

    pairs = []
    sim_list = []
    si = 0
    for rid, g in enumerate(golds):
        meta = g.get("meta") or {}
        if meta.get("concept_id") == EMPTY:
            continue
        assistant = next(m["content"] for m in g["messages"] if m["role"] == "assistant")
        gold = extract_gold_from_assistant(assistant)["combined"]
        pred_sets = extract_pred_from_raw_json(preds[rid].get("raw_json"))
        pred = pred_sets["combined"] if pred_sets else set()
        pairs.append((pred, gold))
        sim_list.append(float(sims[si]))
        si += 1
    sim_list = np.array(sim_list)
    assert len(sim_list) == len(pairs) == len(sims)

    qs = np.quantile(sim_list, np.linspace(0, 1, args.bins + 1))
    # unique edges
    edges = np.unique(qs)
    if len(edges) < 2:
        edges = np.array([sim_list.min(), sim_list.max() + 1e-6])

    lines = [
        "# F1 vs nearest-train-concept similarity",
        "",
        "Similarity = max cosine (multilingual-e5-base) between test query and mean train-concept embedding.",
        "",
        "| Bin | sim range | n | micro-F1 | mean sim |",
        "|-----|-----------|--:|---------:|---------:|",
    ]
    table = []
    for b in range(len(edges) - 1):
        lo, hi = edges[b], edges[b + 1]
        if b < len(edges) - 2:
            mask = (sim_list >= lo) & (sim_list < hi)
        else:
            mask = (sim_list >= lo) & (sim_list <= hi)
        idx = np.where(mask)[0]
        if len(idx) == 0:
            continue
        f1 = micro_f1([pairs[i] for i in idx])["f1"]
        row = {
            "bin": b,
            "sim_lo": float(lo),
            "sim_hi": float(hi),
            "n": int(len(idx)),
            "micro_f1": round(f1, 6),
            "mean_sim": round(float(sim_list[idx].mean()), 6),
        }
        table.append(row)
        lines.append(
            f"| {b} | [{lo:.3f}, {hi:.3f}] | {len(idx)} | {f1:.3f} | {sim_list[idx].mean():.3f} |"
        )
    lines += ["", f"Overall n={len(pairs)}, overall F1={micro_f1(pairs)['f1']:.3f}", ""]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines), encoding="utf-8")
    (args.out.with_suffix(".json")).write_text(json.dumps(table, indent=2), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
