#!/usr/bin/env python3
"""Phase 1c enhanced error + near-miss taxonomy on frozen Phase 1b preds."""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent / "phase1b-eval" / "scripts"))
from f1_common import (  # noqa: E402
    extract_gold_from_assistant,
    extract_pred_from_raw_json,
    load_jsonl,
    micro_f1,
    normalize_label,
)

ESCO_DB = Path("/home/aphelionx1/finetune/esco/esco_index/esco.db")
EMPTY = "EMPTY_OR_UNMATCHED"


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s or "")
    s = s.lower().strip()
    s = re.sub(r"[^\w\s/+-]", " ", s, flags=re.UNICODE)
    return re.sub(r"\s+", " ", s).strip()


def edit_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if abs(len(a) - len(b)) > 2:
        return 99
    # classic DP bounded
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            ins = cur[j - 1] + 1
            delete = prev[j] + 1
            sub = prev[j - 1] + (ca != cb)
            cur.append(min(ins, delete, sub))
        prev = cur
        if min(prev) > 2:
            return 99
    return prev[-1]


def load_esco(db: Path):
    con = sqlite3.connect(str(db))
    pref = {}
    alt_to_prefs: dict[str, set[str]] = defaultdict(set)
    all_labels: set[str] = set()
    for uri, lab, alt in con.execute(
        "SELECT concept_uri, preferred_label, alt_labels_raw FROM skills WHERE lang='en'"
    ):
        pn = norm(lab)
        pref[uri] = pn
        all_labels.add(pn)
        for a in (alt or "").split("\n"):
            an = norm(a)
            if an:
                all_labels.add(an)
                alt_to_prefs[an].add(pn)

    skill_en = {
        uri: lab
        for uri, lab in con.execute(
            "SELECT concept_uri, preferred_label FROM skills WHERE lang='en'"
        )
    }
    occ_ess: dict[str, set[str]] = defaultdict(set)
    occ_opt: dict[str, set[str]] = defaultdict(set)
    occ_all: dict[str, set[str]] = defaultdict(set)
    for oui, sui, rel in con.execute(
        "SELECT occupation_uri, skill_uri, relation_type FROM occ_skill"
    ):
        lab = skill_en.get(sui)
        if not lab:
            continue
        n = norm(lab)
        occ_all[oui].add(n)
        if rel == "essential":
            occ_ess[oui].add(n)
        else:
            occ_opt[oui].add(n)
    return all_labels, alt_to_prefs, occ_all, occ_ess, occ_opt


def soft_match(lab: str, gold: set[str], alt_to_prefs: dict[str, set[str]]) -> bool:
    n = norm(lab)
    if n in gold:
        return True
    # alt maps to a preferred that is in gold
    for pref in alt_to_prefs.get(n, ()):
        if pref in gold:
            return True
    # preferred gold has alt equal to n? already covered via alt_to_prefs if we indexed alts
    # edit distance <=2 to any gold
    for g in gold:
        if edit_distance(n, g) <= 2:
            return True
    return False


def classify_pred(
    lab: str,
    gold: set[str],
    gold_ess: set[str],
    gold_opt: set[str],
    occ_all: set[str],
    all_labels: set[str],
    alt_to_prefs: dict[str, set[str]],
) -> str:
    n = norm(lab)
    if n in gold:
        # wrong bucket if predicted somehow only as swap? for predicted labels that match gold exact:
        return "a_exact_gold"
    # optional↔essential swap: in gold but wait - if in gold it's already a.
    # For pred that matches gold ess or opt under wrong field - handled at set level as exact gold in combined.
    # Bucket b: pred label is in gold_ess while appearing only in pred optional or vice versa —
    # with combined scoring we treat exact gold as a. Keep b for labels in gold set of the OTHER
    # field when we have field info — but combined already counts as gold. Use:
    # b = label equals a gold label from the other field? Actually user asked:
    # (b) gold optional↔essential swap (valid gold label, wrong bucket)
    # So if we score fields separately: skip for combined; still detect if pred has label in gold_opt
    # and also in pred_ess only etc. Done later at row level. For label-level on combined FP:
    if n in gold_ess or n in gold_opt:
        return "a_exact_gold"
    if n in occ_all:
        return "c_same_occupation_capped"
    # alt / near miss of gold or same-occ
    targets = gold | occ_all
    if n in alt_to_prefs and (alt_to_prefs[n] & targets):
        return "e_alt_or_edit_near"
    for t in targets:
        if edit_distance(n, t) <= 2:
            return "e_alt_or_edit_near"
        if n in t or t in n:
            if abs(len(n) - len(t)) <= max(3, len(t) // 5):
                return "e_alt_or_edit_near"
    if n in all_labels or n in alt_to_prefs:
        return "d_other_occupation_esco"
    return "f_not_esco"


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
    ap.add_argument("--out-dir", type=Path, default=ROOT / "reports")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    all_labels, alt_to_prefs, occ_all_map, occ_ess_map, occ_opt_map = load_esco(ESCO_DB)
    preds = {int(p["row_id"]): p for p in load_jsonl(args.pred)}
    golds = load_jsonl(args.gold)

    pred_buckets = Counter()
    miss_buckets = Counter()
    field_swap_rows = 0
    soft_pairs = []
    exact_pairs = []
    concepts = []
    n_rows = 0

    for rid, g in enumerate(golds):
        meta = g.get("meta") or {}
        if meta.get("concept_id") == EMPTY:
            continue
        n_rows += 1
        uri = meta.get("occupation_uri")
        occ_all = occ_all_map.get(uri, set()) if uri else set()
        assistant = next(m["content"] for m in g["messages"] if m["role"] == "assistant")
        gold_full = extract_gold_from_assistant(assistant)
        gold = gold_full["combined"]
        gold_ess, gold_opt = gold_full["essential"], gold_full["optional"]
        p = preds[rid]
        pred_sets = extract_pred_from_raw_json(p.get("raw_json"))
        pred = pred_sets["combined"] if pred_sets else set()
        pred_ess = pred_sets["essential"] if pred_sets else set()
        pred_opt = pred_sets["optional"] if pred_sets else set()

        # field swap: gold opt appears in pred ess (and not pred opt), or vice versa
        if (gold_opt & pred_ess - pred_opt) or (gold_ess & pred_opt - pred_ess):
            field_swap_rows += 1
            for lab in (gold_opt & pred_ess - pred_opt) | (gold_ess & pred_opt - pred_ess):
                pred_buckets["b_field_swap"] += 1

        for lab in pred:
            b = classify_pred(
                lab, gold, gold_ess, gold_opt, occ_all, all_labels, alt_to_prefs
            )
            if b == "a_exact_gold":
                # already counted field-swap separately when applicable
                pass
            pred_buckets[b] += 1

        for lab in gold - pred:
            nlab = norm(lab) if False else lab
            # missed
            if soft_match(lab, pred, alt_to_prefs):
                miss_buckets["missed_soft_near_pred"] += 1
            if lab in occ_all:
                miss_buckets["missed_in_same_occ_set"] += 1
            elif lab in all_labels:
                miss_buckets["missed_other_esco"] += 1
            else:
                # maybe alt of something in pred
                if any(edit_distance(lab, p_) <= 2 for p_ in pred):
                    miss_buckets["missed_edit_near_pred"] += 1
                else:
                    miss_buckets["missed_other"] += 1

        exact_pairs.append((pred, gold))
        soft_pred = set()
        for lab in pred:
            if soft_match(lab, gold, alt_to_prefs):
                # count as matching the gold items it soft-matches
                soft_pred.add(lab)
            else:
                soft_pred.add(lab)  # still a pred token for FP accounting via custom?
        # Soft F1: expand gold with alts? Better: pred label is TP if soft_match to gold
        soft_tp_pred = {lab for lab in pred if soft_match(lab, gold, alt_to_prefs)}
        soft_fn_gold = {lab for lab in gold if not soft_match(lab, pred, alt_to_prefs)}
        # reconstruct sets for micro: use matched gold covers
        matched_gold = set()
        for lab in pred:
            if lab in gold:
                matched_gold.add(lab)
                continue
            for g_lab in gold:
                if soft_match(lab, {g_lab}, alt_to_prefs):
                    matched_gold.add(g_lab)
                    break
        soft_pairs.append((matched_gold | (pred & gold), gold))  # crude
        # cleaner soft pairs: treat pred as gold-normalized hits
        soft_pred_as_gold = set()
        fp_soft = 0
        for lab in pred:
            hit = False
            if lab in gold:
                soft_pred_as_gold.add(lab)
                hit = True
            else:
                for g_lab in gold:
                    if soft_match(lab, {g_lab}, alt_to_prefs):
                        soft_pred_as_gold.add(g_lab)
                        hit = True
                        break
            if not hit:
                fp_soft += 1
        # Represent as (pred_set, gold) where pred_set includes soft-mapped gold labels + unique FP markers
        pred_for_soft = set(soft_pred_as_gold)
        for j, lab in enumerate(pred):
            if lab not in gold and not soft_match(lab, gold, alt_to_prefs):
                pred_for_soft.add(f"__fp_{rid}_{j}")
        soft_pairs[-1] = (pred_for_soft, gold)
        concepts.append(meta.get("concept_id") or f"row:{rid}")

    exact = micro_f1(exact_pairs)
    soft = micro_f1(soft_pairs)
    total_pred = sum(pred_buckets.values()) or 1
    report = {
        "source_pred": str(args.pred),
        "n_rows_nonempty": n_rows,
        "locked_exact_micro_f1_reference": 0.302,
        "exact_micro_f1_recomputed": round(exact["f1"], 6),
        "soft_alt_edit_micro_f1": round(soft["f1"], 6),
        "soft_note": "TP if pred matches gold exactly OR via EN altLabel OR edit distance ≤2; does NOT replace locked exact F1",
        "field_swap_rows": field_swap_rows,
        "pred_label_buckets": dict(pred_buckets),
        "pred_label_bucket_pct": {
            k: round(100.0 * v / total_pred, 2) for k, v in pred_buckets.items()
        },
        "missed_gold_buckets": dict(miss_buckets),
        "definitions": {
            "a_exact_gold": "normalized exact match to gold essential∪optional",
            "b_field_swap": "gold label present but essential↔optional swapped in pred fields",
            "c_same_occupation_capped": "EN preferred label in occupation's full ESCO skill set, not in gold row",
            "d_other_occupation_esco": "valid ESCO skill label (pref/alt) outside this occupation set",
            "e_alt_or_edit_near": "altLabel of gold/same-occ OR edit distance ≤2 / close substring",
            "f_not_esco": "not in ESCO EN preferred/alt inventory",
        },
    }
    jp = args.out_dir / "phase1b_error_taxonomy.json"
    mp = args.out_dir / "phase1b_error_taxonomy.md"
    jp.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = [
        "# Phase 1b error + near-miss taxonomy (Phase 1c)",
        "",
        f"Rows: **{n_rows}** | Locked exact F1 reference: **0.302** | Soft (alt/edit) F1: **{soft['f1']:.3f}**",
        "",
        "## Predicted labels",
        "",
        "| Bucket | Count | % |",
        "|--------|------:|--:|",
    ]
    for k in [
        "a_exact_gold",
        "b_field_swap",
        "c_same_occupation_capped",
        "d_other_occupation_esco",
        "e_alt_or_edit_near",
        "f_not_esco",
    ]:
        v = pred_buckets.get(k, 0)
        lines.append(f"| {k} | {v} | {100.0 * v / total_pred:.2f} |")
    lines += [
        "",
        f"Field-swap rows: **{field_swap_rows}**",
        "",
        "## Missed gold",
        "",
        "```json",
        json.dumps(dict(miss_buckets), indent=2),
        "```",
        "",
    ]
    mp.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({k: report[k] for k in report if k != "definitions"}, indent=2))


if __name__ == "__main__":
    main()
