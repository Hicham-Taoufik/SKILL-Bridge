#!/usr/bin/env python3
"""Score Phase 1c train-sample and zero-shot preds with cluster bootstrap."""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT.parent / "phase1b-eval" / "scripts"))
from f1_common import (  # noqa: E402
    extract_gold_from_assistant,
    extract_pred_from_raw_json,
    load_jsonl,
    micro_f1,
)

EMPTY = "EMPTY_OR_UNMATCHED"


def bootstrap_cluster(pairs, concept_ids, seed=42, B=1000):
    by_c = defaultdict(list)
    for i, c in enumerate(concept_ids):
        by_c[c].append(i)
    clusters = list(by_c.keys())
    n_c = len(clusters)
    point = micro_f1(pairs)
    rng = np.random.default_rng(seed)
    scores = np.empty(B)
    for b in range(B):
        chosen = [clusters[i] for i in rng.integers(0, n_c, size=n_c)]
        sample = []
        for c in chosen:
            sample.extend(pairs[i] for i in by_c[c])
        scores[b] = micro_f1(sample)["f1"]
    lo, hi = np.quantile(scores, [0.025, 0.975])
    return {
        "n_scored": len(pairs),
        "n_clusters": n_c,
        "schema_pct": None,
        "micro_f1": round(point["f1"], 6),
        "precision": round(point["precision"], 6),
        "recall": round(point["recall"], 6),
        "bootstrap_cluster": {
            "B": B,
            "mean": round(float(scores.mean()), 6),
            "std": round(float(scores.std(ddof=1)), 6),
            "ci95": [round(float(lo), 6), round(float(hi), 6)],
        },
    }


def score(pred_path: Path, gold_path: Path, exclude_empty: bool = True):
    preds = {int(p["row_id"]): p for p in load_jsonl(pred_path)}
    golds = load_jsonl(gold_path)
    pairs = []
    concepts = []
    schema_ok = 0
    n_all = 0
    for rid, g in enumerate(golds):
        meta = g.get("meta") or {}
        p = preds[rid]
        n_all += 1
        if bool((p.get("structural") or {}).get("schema_ok")):
            schema_ok += 1
        if exclude_empty and meta.get("concept_id") == EMPTY:
            continue
        assistant = next(m["content"] for m in g["messages"] if m["role"] == "assistant")
        gold = extract_gold_from_assistant(assistant)["combined"]
        pred_sets = extract_pred_from_raw_json(p.get("raw_json"))
        pred = pred_sets["combined"] if pred_sets else set()
        pairs.append((pred, gold))
        concepts.append(meta.get("concept_id") or f"row:{rid}")
    out = bootstrap_cluster(pairs, concepts)
    out["schema_pct"] = round(100.0 * schema_ok / n_all, 2) if n_all else 0.0
    out["n_all_rows"] = n_all
    out["pred"] = str(pred_path)
    out["gold"] = str(gold_path)
    return out


def main() -> None:
    reports = ROOT / "reports"
    reports.mkdir(parents=True, exist_ok=True)

    train_score = score(
        ROOT / "predictions" / "train_sample_rp112.jsonl",
        ROOT / "data" / "train_sample_1000.jsonl",
        exclude_empty=True,
    )
    zs_score = score(
        ROOT / "predictions" / "zeroshot_qwen35_4b_rp112.jsonl",
        Path(
            "/home/aphelionx1/SKILL-Bridge/phase1b-eval/data/ucb_profiles_v2_concept_disjoint_test.jsonl"
        ),
        exclude_empty=True,
    )
    out = {
        "train_sample_rp112": train_score,
        "zeroshot_qwen35_4b_rp112": zs_score,
        "phase1b_test_locked_reference": {
            "n_scored": 1287,
            "schema_pct": 87.86,
            "micro_f1": 0.302069,
            "bootstrap_cluster_ci95": [0.282649, 0.321776],
        },
    }
    (reports / "phase1c_slice_scores.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
