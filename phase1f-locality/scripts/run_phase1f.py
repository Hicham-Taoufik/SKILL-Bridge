#!/usr/bin/env python3
"""Phase 1f — soft kNN-20 & train-sample same-minor rates (CPU; no retrain)."""

from __future__ import annotations

import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent / "phase1b-eval" / "scripts"))
sys.path.insert(0, str(ROOT.parent / "phase1d-taxonomy" / "scripts"))
sys.path.insert(0, str(ROOT.parent / "phase1e-null-knn" / "scripts"))

from f1_common import load_jsonl, normalize_label  # noqa: E402
from run_phase1d import (  # noqa: E402
    EMPTY,
    PHASE1B_TEST,
    TRAIN_SAMPLE_GOLD,
    TRAIN_SAMPLE_PRED,
    classify_label,
    isco_distance,
    load_esco,
    norm,
    pick_witness,
    pred_multiset_from_raw,
)
from run_phase1e import (  # noqa: E402
    ESCO_DB,
    build_freq_bins,
    dist_summary,
    run_null,
    sample_freq_matched,
    skill_occ_freq,
)

SOFT_KNN20 = Path(
    "/home/aphelionx1/SKILL-Bridge/phase1e-null-knn/baselines/soft_knn_k20_preds.jsonl"
)
PHASE1_TRAIN = Path(
    "/home/aphelionx1/SKILL-Bridge/phase1-eval/data/ucb_profiles_v2_train.jsonl"
)
PHASE1_TEST = Path(
    "/home/aphelionx1/SKILL-Bridge/phase1-eval/data/ucb_profiles_v2_test.jsonl"
)
LM_TEST_REF = {
    "same_minor": 60.10,
    "same_major": 28.38,
    "unrelated": 10.82,
    "unknown": 0.70,
    "n_d": 24814,
    "null_same_minor": 18.71,
}


def collect_d_from_skill_preds(
    gold_rows: list[dict],
    pred_by_row: dict[int, dict],
    esco: dict,
    *,
    exclude_empty: bool,
    name: str,
) -> tuple[list[dict], dict[str, Any]]:
    items: list[dict] = []
    n_rows = n_d = n_unmapped = n_gt10 = 0
    wit_counts: list[int] = []
    for rid, g in enumerate(gold_rows):
        meta = g.get("meta") or {}
        if exclude_empty and meta.get("concept_id") == EMPTY:
            continue
        if rid not in pred_by_row:
            continue
        n_rows += 1
        uri = meta.get("occupation_uri")
        occ_all = esco["occ_all"].get(uri, set()) if uri else set()
        assistant = next(m["content"] for m in g["messages"] if m["role"] == "assistant")
        data = json.loads(assistant)
        gold_ess = {norm(x) for x in (data.get("essential_skills") or []) if isinstance(x, str)}
        gold_opt = {norm(x) for x in (data.get("optional_skills") or []) if isinstance(x, str)}
        for lab in pred_by_row[rid].get("pred_skills") or []:
            nlab = norm(lab)
            if not nlab:
                continue
            b = classify_label(nlab, "combined", gold_ess, gold_opt, occ_all, esco)
            if b != "d_other_occupation_esco":
                continue
            n_d += 1
            witnesses = sorted(
                esco["skill_to_occs"].get(nlab, set()) - ({uri} if uri else set())
            )
            if not witnesses:
                witnesses = sorted(esco["skill_to_occs"].get(nlab, set()))
            n_wit = len(witnesses)
            wit_counts.append(n_wit)
            if n_wit > 10:
                n_gt10 += 1
            wit = pick_witness(nlab, uri, esco["skill_to_occs"], esco["occ_isco"])
            dist = isco_distance(uri, wit, esco["occ_isco"])
            if dist == "unknown" or not wit:
                n_unmapped += 1
            items.append(
                {
                    "row_id": rid,
                    "label": nlab,
                    "query_uri": uri,
                    "witness_uri": wit,
                    "isco_distance": dist,
                    "n_witnesses": n_wit,
                }
            )
    meta_out = {
        "name": name,
        "n_rows": n_rows,
        "n_d_tokens": n_d,
        "n_unmapped": n_unmapped,
        "pct_d_with_gt10_witnesses": round(100.0 * n_gt10 / max(n_d, 1), 2),
        "witness_count_mean": round(float(np.mean(wit_counts)), 2) if wit_counts else 0.0,
        "witness_count_median": int(np.median(wit_counts)) if wit_counts else 0,
        "multi_witness_rule": (
            "Closest ISCO among all witnessing occupations vs the fixed query occupation "
            "(same_minor > same_major > unrelated; tie-break by URI)."
        ),
    }
    return items, meta_out


def collect_d_from_lm_raw(
    gold_rows: list[dict],
    pred_by_row: dict[int, dict],
    esco: dict,
    *,
    exclude_empty: bool,
    name: str,
) -> tuple[list[dict], dict[str, Any]]:
    items: list[dict] = []
    n_rows = n_d = n_unmapped = n_gt10 = 0
    wit_counts: list[int] = []
    for rid, g in enumerate(gold_rows):
        meta = g.get("meta") or {}
        if exclude_empty and meta.get("concept_id") == EMPTY:
            continue
        if rid not in pred_by_row:
            continue
        n_rows += 1
        uri = meta.get("occupation_uri")
        occ_all = esco["occ_all"].get(uri, set()) if uri else set()
        assistant = next(m["content"] for m in g["messages"] if m["role"] == "assistant")
        data = json.loads(assistant)
        gold_ess = {norm(x) for x in (data.get("essential_skills") or []) if isinstance(x, str)}
        gold_opt = {norm(x) for x in (data.get("optional_skills") or []) if isinstance(x, str)}
        for nlab, field in pred_multiset_from_raw(pred_by_row[rid].get("raw_json")):
            b = classify_label(nlab, field, gold_ess, gold_opt, occ_all, esco)
            if b != "d_other_occupation_esco":
                continue
            n_d += 1
            witnesses = sorted(
                esco["skill_to_occs"].get(nlab, set()) - ({uri} if uri else set())
            )
            if not witnesses:
                witnesses = sorted(esco["skill_to_occs"].get(nlab, set()))
            n_wit = len(witnesses)
            wit_counts.append(n_wit)
            if n_wit > 10:
                n_gt10 += 1
            wit = pick_witness(nlab, uri, esco["skill_to_occs"], esco["occ_isco"])
            dist = isco_distance(uri, wit, esco["occ_isco"])
            if dist == "unknown" or not wit:
                n_unmapped += 1
            items.append(
                {
                    "row_id": rid,
                    "label": nlab,
                    "query_uri": uri,
                    "witness_uri": wit,
                    "isco_distance": dist,
                    "n_witnesses": n_wit,
                }
            )
    meta_out = {
        "name": name,
        "n_rows": n_rows,
        "n_d_tokens": n_d,
        "n_unmapped": n_unmapped,
        "pct_d_with_gt10_witnesses": round(100.0 * n_gt10 / max(n_d, 1), 2),
        "witness_count_mean": round(float(np.mean(wit_counts)), 2) if wit_counts else 0.0,
        "witness_count_median": int(np.median(wit_counts)) if wit_counts else 0,
        "multi_witness_rule": (
            "Closest ISCO among all witnessing occupations vs the fixed query occupation."
        ),
    }
    return items, meta_out


def fingerprint_denom_check() -> dict[str, Any]:
    def fingerprint(ess, opt):
        return frozenset(
            normalize_label(x)
            for x in (ess or []) + (opt or [])
            if isinstance(x, str) and normalize_label(x)
        )

    train = load_jsonl(PHASE1_TRAIN)
    test = load_jsonl(PHASE1_TEST)
    train_fps = set()
    for r in train:
        g = json.loads(next(m["content"] for m in r["messages"] if m["role"] == "assistant"))
        train_fps.add(fingerprint(g.get("essential_skills"), g.get("optional_skills")))

    n = n_all = n_empty_overlap = n_nonempty_overlap = n_nonempty_rows = 0
    for r in test:
        g = json.loads(next(m["content"] for m in r["messages"] if m["role"] == "assistant"))
        fp = fingerprint(g.get("essential_skills"), g.get("optional_skills"))
        n += 1
        if fp:
            n_nonempty_rows += 1
        if fp in train_fps:
            n_all += 1
            if not fp:
                n_empty_overlap += 1
            else:
                n_nonempty_overlap += 1

    return {
        "n_test": n,
        "fingerprint_all_including_empty": {
            "n": n_all,
            "N": n,
            "pct": round(100.0 * n_all / n, 2),
            "definition": (
                "938/990: test rows whose skill-set fingerprint (frozenset of normalized "
                "essential∪optional, including the empty set) exactly matches ≥1 train row — "
                "i.e. all-row overlap including empty↔empty."
            ),
        },
        "fingerprint_nonempty_over_all_test": {
            "n": n_nonempty_overlap,
            "N": n,
            "pct": round(100.0 * n_nonempty_overlap / n, 2),
            "definition": (
                "890/990: nonempty-matching fingerprint among all 990 test rows "
                "(empty↔empty matches excluded from the numerator only; denominator stays 990)."
            ),
        },
        "fingerprint_nonempty_over_nonempty_gold": {
            "n": n_nonempty_overlap,
            "N": n_nonempty_rows,
            "pct": round(100.0 * n_nonempty_overlap / n_nonempty_rows, 2),
            "definition": (
                "890/942: same nonempty matches but denominator = nonempty-gold test rows only "
                "(not the Phase-1 leakage headline figure)."
            ),
        },
        "empty_empty_overlaps": n_empty_overlap,
        "sentence_938": (
            "`938/990` is the all-row fingerprint overlap including empty↔empty matches "
            f"({n_all}/{n} recomputed)."
        ),
        "sentence_890": (
            "`890/990` is the count of nonempty fingerprint matches over all 990 test rows "
            "(empty↔empty excluded from the numerator; not restricted to nonempty-gold denom)."
        ),
    }


def decide_flag(knn_sm: float, train_sm: float, lm_sm: float = 60.10) -> tuple[str, str]:
    """
    CL_SUBMIT — soft kNN same-minor clearly ≪ 60% AND train same-minor clearly lower
    DROP_SOFT_CLAIM — soft kNN ≈ 60%
    HELD_OUT_WEAK — train ≈ test same-minor
    UNCLEAR
    """
    why = (
        f"LM test same-minor={lm_sm:.2f}%; soft kNN-20={knn_sm:.2f}%; "
        f"LM train sample={train_sm:.2f}%"
    )
    knn_near_lm = abs(knn_sm - lm_sm) <= 8 or knn_sm >= lm_sm - 5
    train_near_test = abs(train_sm - lm_sm) <= 8
    knn_clearly_lower = knn_sm <= lm_sm - 15
    train_clearly_lower = train_sm <= lm_sm - 10

    if knn_near_lm and knn_sm >= 50:
        return "DROP_SOFT_CLAIM", why
    if train_near_test and not train_clearly_lower:
        # train≈test dominates even if knn lower
        if knn_clearly_lower:
            return "HELD_OUT_WEAK", why + "; soft kNN lower but train≈test locality"
        return "HELD_OUT_WEAK", why
    if knn_clearly_lower and train_clearly_lower:
        return "CL_SUBMIT", why
    if knn_clearly_lower and not train_clearly_lower:
        return "HELD_OUT_WEAK", why
    if not knn_clearly_lower and train_clearly_lower:
        return "DROP_SOFT_CLAIM", why
    return "UNCLEAR", why


def main() -> None:
    print("Loading ESCO…", flush=True)
    esco = load_esco(ESCO_DB)

    print("Soft kNN-20 (d) ISCO…", flush=True)
    test_gold = load_jsonl(PHASE1B_TEST)
    knn_preds = {int(p["row_id"]): p for p in load_jsonl(SOFT_KNN20)}
    knn_items, knn_meta = collect_d_from_skill_preds(
        test_gold, knn_preds, esco, exclude_empty=True, name="soft_knn_k20"
    )
    knn_dist = dist_summary(knn_items)
    print(json.dumps({"meta": knn_meta, "dist": knn_dist}, indent=2), flush=True)

    print("Null for soft kNN-20 (d)…", flush=True)
    knn_null = run_null(knn_items, esco, seed=42, draws=5)
    print(
        json.dumps(
            {
                "same_minor_mean": knn_null["same_minor_mean"],
                "same_minor_std": knn_null["same_minor_std"],
                "pooled_pct": knn_null["pooled_pct"],
            },
            indent=2,
        ),
        flush=True,
    )

    print("LM train sample (d) ISCO…", flush=True)
    train_gold = load_jsonl(TRAIN_SAMPLE_GOLD)
    train_preds = {int(p["row_id"]): p for p in load_jsonl(TRAIN_SAMPLE_PRED)}
    tr_items, tr_meta = collect_d_from_lm_raw(
        train_gold, train_preds, esco, exclude_empty=True, name="lm_train_sample"
    )
    tr_dist = dist_summary(tr_items)
    print(json.dumps({"meta": tr_meta, "dist": tr_dist}, indent=2), flush=True)

    print("Fingerprint denom check…", flush=True)
    fp = fingerprint_denom_check()
    print(json.dumps(fp, indent=2), flush=True)

    flag, why = decide_flag(knn_dist["pct"]["same_minor"], tr_dist["pct"]["same_minor"])
    locked_at = datetime.now(timezone.utc).isoformat()

    reports = ROOT / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    (ROOT / "locks").mkdir(parents=True, exist_ok=True)

    payload = {
        "name": "PHASE1F_LOCALITY",
        "locked_at_utc": locked_at,
        "status": "LOCKED_PHASE1F_ONLY — no train/decode",
        "lm_test_ref_phase1e": LM_TEST_REF,
        "soft_knn_k20_bucket_d_isco": {
            "meta": knn_meta,
            "dist": knn_dist,
            "null": {
                "same_minor_mean": knn_null["same_minor_mean"],
                "same_minor_std": knn_null["same_minor_std"],
                "pooled_pct": knn_null["pooled_pct"],
            },
        },
        "lm_train_sample_bucket_d_isco": {"meta": tr_meta, "dist": tr_dist},
        "fingerprint_denom": fp,
        "story_flag": flag,
        "story_why": why,
    }
    (ROOT / "locks" / "PHASE1F_LOCALITY_LOCKED.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    (reports / "locality_summary.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )

    results = f"""# RESULTS_FOR_PAPER — SKILL-Bridge Phase 1f (locality rates)

No retrain / no re-decode. Uses Phase 1e soft kNN-20 preds + Phase 1c train LM sample.

## Same-minor rates (bucket d; closest-ISCO witness rule)

| System | n_(d) | same_minor % (n) | same_major % | unrelated % | unknown % |
|--------|------:|-----------------:|-------------:|------------:|----------:|
| LM Phase1b test (1e) | {LM_TEST_REF['n_d']} | **{LM_TEST_REF['same_minor']:.2f}** ({int(round(LM_TEST_REF['n_d']*LM_TEST_REF['same_minor']/100))}) | {LM_TEST_REF['same_major']:.2f} | {LM_TEST_REF['unrelated']:.2f} | {LM_TEST_REF['unknown']:.2f} |
| Soft kNN-20 | {knn_meta['n_d_tokens']} | **{knn_dist['pct']['same_minor']:.2f}** ({knn_dist['counts']['same_minor']}) | {knn_dist['pct']['same_major']:.2f} | {knn_dist['pct']['unrelated']:.2f} | {knn_dist['pct']['unknown']:.2f} |
| LM train sample | {tr_meta['n_d_tokens']} | **{tr_dist['pct']['same_minor']:.2f}** ({tr_dist['counts']['same_minor']}) | {tr_dist['pct']['same_major']:.2f} | {tr_dist['pct']['unrelated']:.2f} | {tr_dist['pct']['unknown']:.2f} |

Freq-matched null (Phase 1e LM): same_minor **{LM_TEST_REF['null_same_minor']:.2f}%**.  
Soft kNN-20 freq-matched null: same_minor **{knn_null['same_minor_mean']:.2f} ± {knn_null['same_minor_std']:.2f}%**.

- Soft kNN-20 − LM same-minor: **{knn_dist['pct']['same_minor'] - LM_TEST_REF['same_minor']:.2f}** pp  
- Train − LM test same-minor: **{tr_dist['pct']['same_minor'] - LM_TEST_REF['same_minor']:.2f}** pp  
- Soft kNN-20 − its null: **{knn_dist['pct']['same_minor'] - knn_null['same_minor_mean']:.2f}** pp

## Fingerprint denominators (Phase 1 frozen split)

- {fp['sentence_938']}
- {fp['sentence_890']}

## Decision note

{why}

Locked at: {locked_at}

{flag}
"""
    (ROOT / "RESULTS_FOR_PAPER.md").write_text(results, encoding="utf-8")
    print(json.dumps({"flag": flag, "why": why}, indent=2))
    print("Wrote", ROOT / "RESULTS_FOR_PAPER.md")


if __name__ == "__main__":
    main()
