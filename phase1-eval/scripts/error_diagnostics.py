#!/usr/bin/env python3
"""Phase B1 — error diagnostics on frozen SKILL-Bridge 990 preds (no decode).

Classifies syntax vs schema vs count vs semantic (incl. optional-skill collapse).
"""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from f1_common import (  # noqa: E402
    extract_gold_from_assistant,
    extract_pred_from_raw_json,
    load_jsonl,
    set_counts,
)

PRED = ROOT / "predictions" / "structural_990.jsonl"
GOLD = ROOT / "inputs" / "ucb_profiles_v2_test.jsonl"
if not GOLD.exists():
    GOLD = ROOT / "data" / "ucb_profiles_v2_test.jsonl"
OUT = ROOT / "reports" / "error_diagnostics"


def syntax_bucket(issues: list[str]) -> str:
    blob = " ".join(issues)
    if any("json_parse" in i for i in issues):
        if "Extra data" in blob:
            return "syntax_extra_data"
        if "Unterminated" in blob or "Expecting" in blob:
            return "syntax_truncated_or_malformed"
        if "control character" in blob.lower() or "Invalid control" in blob:
            return "syntax_control_char"
        return "syntax_other_parse"
    return "ok_parse"


def main() -> None:
    preds = load_jsonl(PRED)
    golds = load_jsonl(GOLD)
    by_id = {int(p["row_id"]): p for p in preds}

    rows = []
    buckets = Counter()
    opt_stats = Counter()
    lang_bucket = defaultdict(Counter)
    type_bucket = defaultdict(Counter)

    ess_tp = ess_fp = ess_fn = 0
    opt_tp = opt_fp = opt_fn = 0
    opt_in_ess = 0
    opt_gold_n = opt_pred_n = 0
    empty_opt_when_gold = 0
    trunc_long = 0

    for rid, g in enumerate(golds):
        p = by_id[rid]
        st = p.get("structural") or {}
        issues = list(st.get("issues") or [])
        parse_ok = bool(st.get("parse_ok"))
        schema_ok = bool(st.get("schema_ok"))
        count_ok = bool(st.get("count_consistent"))
        completion = p.get("completion") or ""
        n_comp = len(completion)

        assistant = next(m["content"] for m in g["messages"] if m["role"] == "assistant")
        gold = extract_gold_from_assistant(assistant)
        pred_sets = extract_pred_from_raw_json(p.get("raw_json"))
        pred_ess = pred_sets["essential"] if pred_sets else set()
        pred_opt = pred_sets["optional"] if pred_sets else set()
        gold_ess, gold_opt = gold["essential"], gold["optional"]

        syn = syntax_bucket(issues)
        if not parse_ok:
            bucket = syn if syn != "ok_parse" else "syntax_other_parse"
        elif not schema_ok:
            bucket = "schema_invalid"
        elif not count_ok:
            bucket = "count_mismatch"
        else:
            bucket = "structurally_ok"

        # semantic on rows with a parsed object
        tp_e, fp_e, fn_e = set_counts(pred_ess, gold_ess)
        tp_o, fp_o, fn_o = set_counts(pred_opt, gold_opt)
        ess_tp += tp_e
        ess_fp += fp_e
        ess_fn += fn_e
        opt_tp += tp_o
        opt_fp += fp_o
        opt_fn += fn_o
        leaked = len(gold_opt & pred_ess - pred_opt)
        if leaked:
            opt_in_ess += 1
            opt_stats["gold_optional_also_in_pred_essential"] += 1
        if gold_opt and not pred_opt and pred_ess:
            empty_opt_when_gold += 1
            opt_stats["pred_optional_empty_but_gold_optional"] += 1
        opt_gold_n += len(gold_opt)
        opt_pred_n += len(pred_opt)

        if n_comp >= 3500 or any("Extra data" in i and "column 1" not in i for i in issues):
            if n_comp >= 2800:
                trunc_long += 1

        likely_trunc = (not parse_ok) and (
            n_comp >= 2500
            or any("Unterminated" in i or "Expecting ','" in i or "Expecting \"" in i for i in issues)
        )

        lang = p.get("language") or golds[rid].get("meta", {}).get("language")
        itype = p.get("input_type")
        buckets[bucket] += 1
        lang_bucket[lang][bucket] += 1
        type_bucket[itype][bucket] += 1

        rows.append(
            {
                "row_id": rid,
                "language": lang,
                "input_type": itype,
                "bucket": bucket,
                "parse_ok": parse_ok,
                "schema_ok": schema_ok,
                "count_ok": count_ok,
                "issues": " | ".join(issues)[:300],
                "completion_chars": n_comp,
                "likely_truncation": likely_trunc,
                "n_gold_ess": len(gold_ess),
                "n_pred_ess": len(pred_ess),
                "n_gold_opt": len(gold_opt),
                "n_pred_opt": len(pred_opt),
                "ess_tp": tp_e,
                "ess_fp": fp_e,
                "ess_fn": fn_e,
                "opt_tp": tp_o,
                "opt_fp": fp_o,
                "opt_fn": fn_o,
                "gold_opt_in_pred_ess": leaked,
            }
        )

    def f1(tp, fp, fn):
        p = tp / (tp + fp) if (tp + fp) else 0.0
        r = tp / (tp + fn) if (tp + fn) else 0.0
        return (2 * p * r / (p + r)) if (p + r) else 0.0

    n = len(rows)
    n_json_fail = sum(1 for r in rows if not r["parse_ok"])
    n_schema_fail = sum(1 for r in rows if r["parse_ok"] and not r["schema_ok"])
    n_count = sum(1 for r in rows if r["schema_ok"] and not r["count_ok"])
    n_trunc = sum(1 for r in rows if r["likely_truncation"])

    summary = {
        "n": n,
        "json_parse_fail": n_json_fail,
        "json_parse_fail_note": "semantic eval treats these as empty pred (91 in locked report)",
        "schema_fail_among_parsed": n_schema_fail,
        "count_mismatch_among_schema_ok": n_count,
        "likely_truncation": n_trunc,
        "buckets": dict(buckets),
        "optional_collapse": {
            "essential_micro_f1": round(f1(ess_tp, ess_fp, ess_fn), 4),
            "optional_micro_f1": round(f1(opt_tp, opt_fp, opt_fn), 4),
            "rows_gold_optional_leaked_into_pred_essential": opt_in_ess,
            "rows_pred_optional_empty_but_gold_has_optional": empty_opt_when_gold,
            "mean_gold_optional_labels": round(opt_gold_n / n, 2),
            "mean_pred_optional_labels": round(opt_pred_n / n, 2),
        },
        "by_language": {k: dict(v) for k, v in lang_bucket.items()},
        "by_input_type": {k: dict(v) for k, v in type_bucket.items()},
    }

    OUT.mkdir(parents=True, exist_ok=True)
    csv_path = OUT / "error_diagnostics_990.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    (OUT / "error_diagnostics_990.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print("wrote", csv_path)


if __name__ == "__main__":
    main()
