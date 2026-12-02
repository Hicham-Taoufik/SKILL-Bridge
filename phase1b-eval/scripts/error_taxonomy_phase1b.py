#!/usr/bin/env python3
"""Error taxonomy on frozen Phase-1b predictions (no extra decode).

Predicted / missed labels:
  (a) gold label
  (b) valid ESCO label from the same occupation skill set (wrong bucket / cap)
  (c) valid ESCO label from a different occupation
  (d) near-miss string of a valid label
  (e) not an ESCO label
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
import unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from f1_common import extract_gold_from_assistant, extract_pred_from_raw_json, load_jsonl  # noqa: E402

ESCO_DB = Path("/home/aphelionx1/finetune/esco/esco_index/esco.db")
EMPTY_ID = "EMPTY_OR_UNMATCHED"


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s or "")
    return re.sub(r"\s+", " ", s.strip().lower())


def near_miss(a: str, candidates: set[str]) -> bool:
    """Cheap near-miss: substring or edit-ish token overlap."""
    if not a:
        return False
    for c in candidates:
        if not c:
            continue
        if a in c or c in a:
            if abs(len(a) - len(c)) <= max(3, len(c) // 5):
                return True
        # token jaccard
        ta, tc = set(a.split()), set(c.split())
        if not ta or not tc:
            continue
        j = len(ta & tc) / len(ta | tc)
        if j >= 0.7 and a != c:
            return True
    return False


def load_esco_sets(db: Path):
    con = sqlite3.connect(str(db))
    all_labels: set[str] = set()
    for lab in con.execute("SELECT preferred_label FROM skills"):
        all_labels.add(norm(lab[0]))
    for lab in con.execute("SELECT alt_labels_raw FROM skills"):
        for a in (lab[0] or "").split("\n"):
            if a.strip():
                all_labels.add(norm(a))
    skill_en = {
        uri: lab
        for uri, lab in con.execute(
            "SELECT concept_uri, preferred_label FROM skills WHERE lang='en'"
        )
    }
    occ_skills: dict[str, set[str]] = {}
    tmp: dict[str, set[str]] = {}
    for oui, sui, _rel in con.execute(
        "SELECT occupation_uri, skill_uri, relation_type FROM occ_skill"
    ):
        lab = skill_en.get(sui)
        if lab:
            tmp.setdefault(oui, set()).add(norm(lab))
    occ_skills = tmp
    return all_labels, occ_skills


def classify_label(
    lab: str,
    gold: set[str],
    occ_set: set[str],
    all_labels: set[str],
) -> str:
    n = norm(lab)
    if n in gold:
        return "a_gold"
    if n in occ_set:
        return "b_same_occupation_esco"
    if n in all_labels:
        return "c_other_occupation_esco"
    if near_miss(n, gold | occ_set | all_labels):
        return "d_near_miss"
    return "e_not_esco"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", type=Path, required=True)
    ap.add_argument("--gold", type=Path, required=True)
    ap.add_argument("--name", default="phase1b")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "reports" / "error_taxonomy")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    all_labels, occ_skills = load_esco_sets(ESCO_DB)
    preds = {int(p["row_id"]): p for p in load_jsonl(args.pred)}
    golds = load_jsonl(args.gold)

    pred_buckets = Counter()
    miss_buckets = Counter()
    n_rows = 0
    examples = {k: [] for k in ["a_gold", "b_same_occupation_esco", "c_other_occupation_esco", "d_near_miss", "e_not_esco"]}

    for rid, g in enumerate(golds):
        meta = g.get("meta") or {}
        if meta.get("concept_id") == EMPTY_ID:
            continue
        n_rows += 1
        uri = meta.get("occupation_uri")
        occ_set = occ_skills.get(uri, set()) if uri else set()
        assistant = next(m["content"] for m in g["messages"] if m["role"] == "assistant")
        gold = extract_gold_from_assistant(assistant)["combined"]
        p = preds[rid]
        pred_sets = extract_pred_from_raw_json(p.get("raw_json"))
        pred = pred_sets["combined"] if pred_sets else set()

        for lab in pred:
            b = classify_label(lab, gold, occ_set, all_labels)
            pred_buckets[b] += 1
            if len(examples[b]) < 8:
                examples[b].append({"row_id": rid, "label": lab, "side": "pred"})

        for lab in gold - pred:
            # missed gold: still useful to say if gold itself is in occ set etc.
            if lab in occ_set:
                miss_buckets["missed_gold_in_occ_set"] += 1
            elif lab in all_labels:
                miss_buckets["missed_gold_other_esco"] += 1
            else:
                miss_buckets["missed_gold_not_in_esco_en"] += 1
            if near_miss(lab, pred):
                miss_buckets["missed_gold_near_pred"] += 1

    report = {
        "name": args.name,
        "n_rows_nonempty": n_rows,
        "pred_label_buckets": dict(pred_buckets),
        "pred_label_bucket_pct": {
            k: round(100.0 * v / max(1, sum(pred_buckets.values())), 2)
            for k, v in pred_buckets.items()
        },
        "missed_gold_buckets": dict(miss_buckets),
        "examples": examples,
        "definitions": {
            "a_gold": "exact normalized match to gold essential∪optional",
            "b_same_occupation_esco": "EN ESCO preferred label in gold occupation skill set, not in gold row (cap/bucket)",
            "c_other_occupation_esco": "valid ESCO skill label not in this occupation set",
            "d_near_miss": "near-string of a gold/occ/ESCO label",
            "e_not_esco": "not found as ESCO skill preferred/alt label",
        },
    }
    jp = args.out_dir / f"error_taxonomy_{args.name}.json"
    mp = args.out_dir / f"error_taxonomy_{args.name}.md"
    jp.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = [
        f"# Error taxonomy — {args.name}",
        "",
        f"Rows (non-empty concepts): **{n_rows}**",
        "",
        "## Predicted labels",
        "",
        "| Bucket | Count | % |",
        "|--------|------:|--:|",
    ]
    total = sum(pred_buckets.values()) or 1
    for k in [
        "a_gold",
        "b_same_occupation_esco",
        "c_other_occupation_esco",
        "d_near_miss",
        "e_not_esco",
    ]:
        v = pred_buckets.get(k, 0)
        lines.append(f"| {k} | {v} | {100.0*v/total:.2f} |")
    lines += ["", "## Missed gold", "", "```json", json.dumps(dict(miss_buckets), indent=2), "```", ""]
    mp.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(report["pred_label_buckets"], indent=2))
    print("Wrote", jp, mp)


if __name__ == "__main__":
    main()
