#!/usr/bin/env python3
"""Score Phase-1b preds: schema%, micro-F1, row+cluster bootstrap, leakage, R1."""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from f1_common import (  # noqa: E402
    extract_gold_from_assistant,
    extract_pred_from_raw_json,
    load_jsonl,
    micro_f1,
    normalize_label,
    norm_set,
)

EMPTY_ID = "EMPTY_OR_UNMATCHED"
ESCO_DB = Path("/home/aphelionx1/finetune/esco/esco_index/esco.db")


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s or "")
    return re.sub(r"\s+", " ", s.strip().lower())


def bootstrap_micro_f1(pairs, rng, B: int):
    n = len(pairs)
    point = micro_f1(pairs)
    scores = np.empty(B, dtype=np.float64)
    for b in range(B):
        idx = rng.integers(0, n, size=n)
        scores[b] = micro_f1([pairs[i] for i in idx])["f1"]
    lo, hi = np.quantile(scores, [0.025, 0.975])
    return {
        "point": {k: (round(v, 6) if isinstance(v, float) else v) for k, v in point.items()},
        "bootstrap": {
            "B": B,
            "mean": round(float(scores.mean()), 6),
            "std": round(float(scores.std(ddof=1)), 6),
            "ci95": [round(float(lo), 6), round(float(hi), 6)],
        },
    }


def cluster_bootstrap_micro_f1(pairs, concept_ids, rng, B: int):
    """Resample by concept id (all rows of a concept stay together)."""
    by_c: dict[str, list[int]] = defaultdict(list)
    for i, c in enumerate(concept_ids):
        by_c[c].append(i)
    clusters = list(by_c.keys())
    n_c = len(clusters)
    point = micro_f1(pairs)
    scores = np.empty(B, dtype=np.float64)
    for b in range(B):
        chosen = [clusters[i] for i in rng.integers(0, n_c, size=n_c)]
        sample = []
        for c in chosen:
            sample.extend(pairs[i] for i in by_c[c])
        scores[b] = micro_f1(sample)["f1"]
    lo, hi = np.quantile(scores, [0.025, 0.975])
    return {
        "point": {k: (round(v, 6) if isinstance(v, float) else v) for k, v in point.items()},
        "bootstrap_cluster": {
            "B": B,
            "n_clusters": n_c,
            "mean": round(float(scores.mean()), 6),
            "std": round(float(scores.std(ddof=1)), 6),
            "ci95": [round(float(lo), 6), round(float(hi), 6)],
        },
    }


def fingerprint(skills) -> frozenset[str]:
    return frozenset(norm_set(skills))


def leakage_report(train_path: Path, test_path: Path) -> dict[str, Any]:
    train = load_jsonl(train_path)
    test = load_jsonl(test_path)
    train_texts = set()
    train_fps = set()
    for r in train:
        user = next(m["content"] for m in r["messages"] if m["role"] == "user")
        # text after "text:"
        t = ""
        mode = False
        for line in user.splitlines():
            if line.startswith("text:"):
                mode = True
                t = line.split(":", 1)[1].lstrip()
            elif mode:
                t += "\n" + line
        train_texts.add(norm(t))
        asst = next(m["content"] for m in r["messages"] if m["role"] == "assistant")
        g = json.loads(asst)
        train_fps.add(fingerprint((g.get("essential_skills") or []) + (g.get("optional_skills") or [])))

    n = 0
    n_text = 0
    n_fp = 0
    n_fp_nonempty = 0
    n_nonempty = 0
    for r in test:
        meta = r.get("meta") or {}
        user = next(m["content"] for m in r["messages"] if m["role"] == "user")
        t = ""
        mode = False
        for line in user.splitlines():
            if line.startswith("text:"):
                mode = True
                t = line.split(":", 1)[1].lstrip()
            elif mode:
                t += "\n" + line
        asst = next(m["content"] for m in r["messages"] if m["role"] == "assistant")
        g = json.loads(asst)
        fp = fingerprint((g.get("essential_skills") or []) + (g.get("optional_skills") or []))
        n += 1
        if norm(t) in train_texts:
            n_text += 1
        if fp in train_fps:
            n_fp += 1
        if meta.get("concept_id") != EMPTY_ID and fp:
            n_nonempty += 1
            if fp in train_fps:
                n_fp_nonempty += 1
    return {
        "n_train": len(train),
        "n_test": n,
        "exact_text_overlap": {"n": n_text, "pct": round(100.0 * n_text / n, 2) if n else 0.0},
        "skill_fingerprint_overlap_all": {
            "n": n_fp,
            "pct": round(100.0 * n_fp / n, 2) if n else 0.0,
        },
        "skill_fingerprint_overlap_nonempty_concepts": {
            "n": n_fp_nonempty,
            "n_nonempty": n_nonempty,
            "pct": round(100.0 * n_fp_nonempty / n_nonempty, 2) if n_nonempty else 0.0,
        },
    }


def build_r1_preds(test_path: Path, out_path: Path) -> dict[str, Any]:
    con = sqlite3.connect(str(ESCO_DB))
    skill_en = {
        uri: lab
        for uri, lab in con.execute(
            "SELECT concept_uri, preferred_label FROM skills WHERE lang='en'"
        )
    }
    occ_ess: dict[str, list[str]] = defaultdict(list)
    occ_opt: dict[str, list[str]] = defaultdict(list)
    for oui, sui, rel in con.execute(
        "SELECT occupation_uri, skill_uri, relation_type FROM occ_skill"
    ):
        lab = skill_en.get(sui)
        if not lab:
            continue
        if rel == "essential":
            occ_ess[oui].append(lab)
        else:
            occ_opt[oui].append(lab)

    golds = load_jsonl(test_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_match = 0
    with out_path.open("w", encoding="utf-8") as f:
        for i, g in enumerate(golds):
            meta = g.get("meta") or {}
            uri = meta.get("occupation_uri")
            asst = json.loads(next(m["content"] for m in g["messages"] if m["role"] == "assistant"))
            lang = asst.get("language") or meta.get("language")
            itype = asst.get("input_type") or meta.get("input_type")
            title = asst.get("resolved_title") or ""
            matched = bool(uri) and uri in occ_ess or (uri in occ_opt)
            if uri and (uri in occ_ess or uri in occ_opt):
                matched = True
                n_match += 1
                ess = occ_ess.get(uri, [])
                opt = occ_opt.get(uri, [])
            else:
                matched = False
                ess, opt = [], []
            raw = {
                "language": lang,
                "input_type": itype,
                "resolved_title": title,
                "essential_skills": ess,
                "optional_skills": opt,
                "skill_categories": {"digital": [], "transversal": [], "green": []},
                "related_occupations": [],
                "metrics": {"essential_count": len(ess), "optional_count": len(opt)},
                "needs_review": not matched,
            }
            rec = {
                "row_id": i,
                "input_type": itype,
                "language": lang,
                "meta": meta,
                "concept_id": meta.get("concept_id"),
                "occupation_uri": uri,
                "matched": matched,
                "raw_json": json.dumps(raw, ensure_ascii=False),
                "structural": {
                    "parse_ok": True,
                    "schema_ok": True,
                    "count_consistent": True,
                    "no_forbidden_uri": True,
                    "issues": [],
                },
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return {"n": len(golds), "matched": n_match, "pred": str(out_path)}


def score_pred(pred_path: Path, gold_path: Path, exclude_empty: bool, B: int, seed: int):
    preds = load_jsonl(pred_path)
    golds = load_jsonl(gold_path)
    by_id = {int(p["row_id"]): p for p in preds}
    pairs = []
    concepts = []
    schema_ok = 0
    n_all = 0
    for rid, g in enumerate(golds):
        meta = g.get("meta") or {}
        cid = meta.get("concept_id")
        p = by_id[rid]
        n_all += 1
        if bool((p.get("structural") or {}).get("schema_ok")):
            schema_ok += 1
        if exclude_empty and cid == EMPTY_ID:
            continue
        assistant = next(m["content"] for m in g["messages"] if m["role"] == "assistant")
        gold = extract_gold_from_assistant(assistant)["combined"]
        pred_sets = extract_pred_from_raw_json(p.get("raw_json"))
        pred = pred_sets["combined"] if pred_sets else set()
        pairs.append((pred, gold))
        concepts.append(cid or f"row:{rid}")
    rng = np.random.default_rng(seed)
    row_boot = bootstrap_micro_f1(pairs, rng, B)
    rng2 = np.random.default_rng(seed + 1)
    cl_boot = cluster_bootstrap_micro_f1(pairs, concepts, rng2, B)
    return {
        "n_scored": len(pairs),
        "n_all_rows": n_all,
        "exclude_empty": exclude_empty,
        "schema_pct_all_rows": round(100.0 * schema_ok / n_all, 2) if n_all else 0.0,
        "micro_f1": row_boot["point"]["f1"],
        "precision": row_boot["point"]["precision"],
        "recall": row_boot["point"]["recall"],
        "bootstrap_row": row_boot["bootstrap"],
        "bootstrap_cluster": cl_boot["bootstrap_cluster"],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", type=Path, required=True)
    ap.add_argument("--gold", type=Path, required=True)
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--name", default="phase1b")
    ap.add_argument("--B", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "reports")
    ap.add_argument("--write-r1", action="store_true")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    leak = leakage_report(args.train, args.gold)
    (args.out_dir / f"leakage_{args.name}.json").write_text(
        json.dumps(leak, indent=2), encoding="utf-8"
    )

    primary = score_pred(args.pred, args.gold, exclude_empty=True, B=args.B, seed=args.seed)
    overall = score_pred(args.pred, args.gold, exclude_empty=False, B=args.B, seed=args.seed)
    report = {
        "name": args.name,
        "pred": str(args.pred),
        "gold": str(args.gold),
        "note": "Primary metrics exclude EMPTY_OR_UNMATCHED; schema_pct is over all test rows.",
        "primary_nonempty_concepts": primary,
        "overall_including_empty": overall,
        "leakage": leak,
    }

    if args.write_r1:
        r1_pred = ROOT / "predictions" / f"r1_lookup_{args.gold.stem}.jsonl"
        r1_meta = build_r1_preds(args.gold, r1_pred)
        r1_score = score_pred(r1_pred, args.gold, exclude_empty=True, B=args.B, seed=args.seed)
        report["r1"] = {
            "label": "shared-source ontology lookup (circular vs synthetic gold)",
            "meta": r1_meta,
            "score_nonempty": r1_score,
            "schema_pct_note": "R1 emits schema-valid JSON by construction (100%)",
        }

    out = args.out_dir / f"score_{args.name}.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
