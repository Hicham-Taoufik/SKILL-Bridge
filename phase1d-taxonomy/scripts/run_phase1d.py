#!/usr/bin/env python3
"""Phase 1d — taxonomy reference points on frozen predictions (no train/decode)."""

from __future__ import annotations

import json
import re
import sqlite3
import sys
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent / "phase1b-eval" / "scripts"))
from f1_common import (  # noqa: E402
    extract_gold_from_assistant,
    load_jsonl,
    micro_f1,
    normalize_label,
    prf,
)

ESCO_DB = Path("/home/aphelionx1/finetune/esco/esco_index/esco.db")
EMPTY = "EMPTY_OR_UNMATCHED"

PHASE1B_TEST = Path(
    "/home/aphelionx1/SKILL-Bridge/phase1b-eval/data/ucb_profiles_v2_concept_disjoint_test.jsonl"
)
PHASE1B_TRAIN = Path(
    "/home/aphelionx1/SKILL-Bridge/phase1b-eval/data/ucb_profiles_v2_concept_disjoint_train.jsonl"
)
LM_TEST_PRED = Path(
    "/home/aphelionx1/SKILL-Bridge/phase1b-eval/predictions/phase1b_rp112.jsonl"
)
KNN_PRED = Path(
    "/home/aphelionx1/SKILL-Bridge/phase1c-controls/baselines/knn_preds_1nn.jsonl"
)
TRAIN_SAMPLE_GOLD = Path(
    "/home/aphelionx1/SKILL-Bridge/phase1c-controls/data/train_sample_1000.jsonl"
)
TRAIN_SAMPLE_PRED = Path(
    "/home/aphelionx1/SKILL-Bridge/phase1c-controls/predictions/train_sample_rp112.jsonl"
)
PHASE1_TRAIN = Path(
    "/home/aphelionx1/SKILL-Bridge/phase1-eval/data/ucb_profiles_v2_train.jsonl"
)
PHASE1_TEST = Path(
    "/home/aphelionx1/SKILL-Bridge/phase1-eval/data/ucb_profiles_v2_test.jsonl"
)
PHASE1_VAL = Path("/home/aphelionx1/finetune/esco_ucb/data/ucb_profiles_v2_val.jsonl")

BUCKETS = [
    "a_exact_gold",
    "b_field_swap",
    "c_same_occupation_capped",
    "d_other_occupation_esco",
    "e_alt_or_edit_near",
    "f_not_esco",
]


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
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(
                min(cur[j - 1] + 1, prev[j] + 1, prev[j - 1] + (ca != cb))
            )
        prev = cur
        if min(prev) > 2:
            return 99
    return prev[-1]


def load_esco(db: Path):
    con = sqlite3.connect(str(db))
    pref_labels: set[str] = set()
    alt_to_prefs: dict[str, set[str]] = defaultdict(set)
    all_labels: set[str] = set()
    skill_uri_by_pref: dict[str, str] = {}
    for uri, lab, alt in con.execute(
        "SELECT concept_uri, preferred_label, alt_labels_raw FROM skills WHERE lang='en'"
    ):
        pn = norm(lab)
        pref_labels.add(pn)
        all_labels.add(pn)
        skill_uri_by_pref[pn] = uri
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
    occ_all: dict[str, set[str]] = defaultdict(set)
    skill_to_occs: dict[str, set[str]] = defaultdict(set)
    for oui, sui, _rel in con.execute(
        "SELECT occupation_uri, skill_uri, relation_type FROM occ_skill"
    ):
        lab = skill_en.get(sui)
        if not lab:
            continue
        n = norm(lab)
        occ_all[oui].add(n)
        skill_to_occs[n].add(oui)

    occ_isco: dict[str, str] = {}
    occ_title: dict[str, str] = {}
    label_to_uri: dict[str, set[str]] = defaultdict(set)
    for uri, pref, isco, alt in con.execute(
        "SELECT concept_uri, preferred_label, isco_group, alt_labels_raw FROM occupations WHERE lang='en'"
    ):
        occ_isco[uri] = (isco or "").strip()
        occ_title[uri] = pref
        for lab in [pref] + (alt or "").split("\n"):
            n = norm(lab)
            if n:
                label_to_uri[n].add(uri)
    # multilingual labels for resolve
    for uri, _lang, pref, alt in con.execute(
        "SELECT concept_uri, lang, preferred_label, alt_labels_raw FROM occupations"
    ):
        for lab in [pref] + (alt or "").split("\n"):
            n = norm(lab)
            if n:
                label_to_uri[n].add(uri)

    return {
        "pref_labels": pref_labels,
        "alt_to_prefs": alt_to_prefs,
        "all_labels": all_labels,
        "occ_all": occ_all,
        "skill_to_occs": skill_to_occs,
        "occ_isco": occ_isco,
        "occ_title": occ_title,
        "label_to_uri": label_to_uri,
    }


def classify_label(
    n: str,
    field: str,
    gold_ess: set[str],
    gold_opt: set[str],
    occ_all: set[str],
    esco: dict,
) -> str:
    """First-match a→f on a single predicted multiset token."""
    gold = gold_ess | gold_opt
    in_ess = n in gold_ess
    in_opt = n in gold_opt
    if field == "essential":
        if in_ess:
            return "a_exact_gold"
        if in_opt:
            return "b_field_swap"
    elif field == "optional":
        if in_opt:
            return "a_exact_gold"
        if in_ess:
            return "b_field_swap"
    else:  # combined / unknown field (kNN)
        if n in gold:
            return "a_exact_gold"

    # (c) preferred in target occupation uncapped, absent from capped gold
    if n in occ_all and n not in gold and n in esco["pref_labels"]:
        return "c_same_occupation_capped"

    # (d) ESCO preferred attested for ≥1 other occupation
    if n in esco["pref_labels"] and esco["skill_to_occs"].get(n):
        # if only attested on this occ, still "other" is false — but then it would be in occ_all
        # and already handled as (c) if not gold. If preferred but not linked to any occ: fall through.
        other = esco["skill_to_occs"][n]
        # attested somewhere; if this occ has it we'd have hit (c). So remaining preferreds are other-occ.
        return "d_other_occupation_esco"

    # preferred label not linked via occ_skill but still ESCO preferred
    if n in esco["pref_labels"]:
        return "d_other_occupation_esco"

    # (e) near-string / alternativeLabel of gold or same-occupation label
    targets = gold | occ_all
    prefs_hit = esco["alt_to_prefs"].get(n, set())
    if prefs_hit & targets:
        return "e_alt_or_edit_near"
    for t in targets:
        if edit_distance(n, t) <= 2:
            return "e_alt_or_edit_near"
        if n and t and (n in t or t in n) and abs(len(n) - len(t)) <= max(3, len(t) // 5):
            return "e_alt_or_edit_near"

    # remaining ESCO alts of other skills → keep mass accounted (still ESCO inventory)
    if n in esco["all_labels"] or n in esco["alt_to_prefs"]:
        return "d_other_occupation_esco"

    return "f_not_esco"


def pred_multiset_from_raw(raw_json: str | None) -> list[tuple[str, str]]:
    """Return list of (norm_label, field) preserving duplicates."""
    if not raw_json:
        return []
    try:
        data = json.loads(raw_json)
    except Exception:
        return []
    if not isinstance(data, dict):
        return []
    out: list[tuple[str, str]] = []
    for field, key in (("essential", "essential_skills"), ("optional", "optional_skills")):
        for x in data.get(key) or []:
            if isinstance(x, str):
                n = norm(x)
                if n:
                    out.append((n, field))
    return out


def pred_multiset_from_skill_list(skills: list[str] | None) -> list[tuple[str, str]]:
    out = []
    for x in skills or []:
        if isinstance(x, str):
            n = norm(x)
            if n:
                out.append((n, "combined"))
    return out


def set_from_multiset(items: list[tuple[str, str]]) -> set[str]:
    return {n for n, _ in items}


def isco_distance(query_uri: str | None, wit_uri: str | None, occ_isco: dict[str, str]) -> str:
    if not query_uri or not wit_uri:
        return "unknown"
    a = occ_isco.get(query_uri, "")
    b = occ_isco.get(wit_uri, "")
    if not a or not b:
        return "unknown"
    if a == b or (len(a) >= 3 and len(b) >= 3 and a[:3] == b[:3]):
        return "same_minor"
    if a[0] == b[0]:
        return "same_major"
    return "unrelated"


def pick_witness(
    label: str,
    query_uri: str | None,
    skill_to_occs: dict[str, set[str]],
    occ_isco: dict[str, str],
) -> str | None:
    occs = sorted(skill_to_occs.get(label, set()) - ({query_uri} if query_uri else set()))
    if not occs:
        occs = sorted(skill_to_occs.get(label, set()))
    if not occs:
        return None
    # prefer nearest ISCO then stable URI
    def key(u: str):
        dist = isco_distance(query_uri, u, occ_isco)
        rank = {"same_minor": 0, "same_major": 1, "unrelated": 2, "unknown": 3}[dist]
        return (rank, u)

    return sorted(occs, key=key)[0]


def score_exact(pairs: list[tuple[set[str], set[str]]]) -> dict[str, float]:
    return micro_f1(pairs)


def score_credit_c(
    rows: list[dict[str, Any]],
) -> dict[str, float]:
    """Asymmetric: (c)-eligible / gold labels count as TP; FN vs original gold."""
    tp = fp = fn = 0
    for r in rows:
        pred = r["pred_set"]
        gold = r["gold"]
        credit = gold | r["occ_all"]  # uncapped inventory credited
        tp += len(pred & credit)
        fp += len(pred - credit)
        fn += len(gold - pred)
    return prf(tp, fp, fn)


def analyze_system(
    name: str,
    gold_rows: list[dict],
    pred_by_row: dict[int, Any],
    esco: dict,
    knn_by_row: dict[int, dict] | None = None,
    exclude_empty: bool = True,
    pred_mode: str = "raw_json",
) -> dict[str, Any]:
    buckets = Counter()
    pairs_exact: list[tuple[set[str], set[str]]] = []
    credit_rows: list[dict] = []
    d_items: list[dict] = []
    n_rows = 0
    n_pred_tokens = 0
    n_pred_unique = 0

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
        gold_full = extract_gold_from_assistant(assistant)
        # re-norm with local norm for consistency with taxonomy
        gold_ess = {norm(x) for x in gold_full["essential"]}
        gold_opt = {norm(x) for x in gold_full["optional"]}
        # extract_gold already normalized via normalize_label; re-norm is fine
        gold_ess = {norm(x) for x in (json.loads(assistant).get("essential_skills") or []) if isinstance(x, str)}
        gold_opt = {norm(x) for x in (json.loads(assistant).get("optional_skills") or []) if isinstance(x, str)}
        gold = gold_ess | gold_opt

        pref = pred_by_row[rid]
        if pred_mode == "raw_json":
            items = pred_multiset_from_raw(pref.get("raw_json"))
        else:
            items = pred_multiset_from_skill_list(pref.get("pred_skills"))

        pred_set = set_from_multiset(items)
        n_pred_tokens += len(items)
        n_pred_unique += len(pred_set)
        pairs_exact.append((pred_set, gold))
        credit_rows.append({"pred_set": pred_set, "gold": gold, "occ_all": occ_all})

        nn_gold: set[str] = set()
        if knn_by_row and rid in knn_by_row:
            nn = knn_by_row[rid]
            nn_gold = {norm(x) for x in (nn.get("pred_skills") or []) if isinstance(x, str)}

        for nlab, field in items:
            b = classify_label(nlab, field, gold_ess, gold_opt, occ_all, esco)
            buckets[b] += 1
            if b == "d_other_occupation_esco":
                wit = pick_witness(nlab, uri, esco["skill_to_occs"], esco["occ_isco"])
                dist = isco_distance(uri, wit, esco["occ_isco"])
                d_items.append(
                    {
                        "row_id": rid,
                        "label": nlab,
                        "query_uri": uri,
                        "query_title": esco["occ_title"].get(uri or "", ""),
                        "witness_uri": wit,
                        "witness_title": esco["occ_title"].get(wit or "", ""),
                        "isco_distance": dist,
                        "in_nn_train_concept_gold": bool(nn_gold and nlab in nn_gold),
                        "concept_id": meta.get("concept_id"),
                    }
                )

    total = sum(buckets.values()) or 1
    exact = score_exact(pairs_exact)
    credit_c = score_credit_c(credit_rows)
    out = {
        "name": name,
        "n_rows": n_rows,
        "n_pred_tokens_multiset": n_pred_tokens,
        "n_pred_unique_labels_sum": n_pred_unique,
        "multiset_vs_set_note": (
            "Taxonomy denominator counts every predicted essential∪optional token after "
            "normalisation (multiset). Exact F1 scorer uses sets per row (duplicates collapse)."
        ),
        "buckets": {k: int(buckets.get(k, 0)) for k in BUCKETS},
        "bucket_pct": {
            k: round(100.0 * buckets.get(k, 0) / total, 2) for k in BUCKETS
        },
        "bucket_pct_sum": round(100.0 * sum(buckets.get(k, 0) for k in BUCKETS) / total, 2),
        "exact_f1": {
            "precision": round(exact["precision"], 6),
            "recall": round(exact["recall"], 6),
            "f1": round(exact["f1"], 6),
            "tp": exact["tp"],
            "fp": exact["fp"],
            "fn": exact["fn"],
        },
        "f1_if_c_credited_as_tp": {
            "precision": round(credit_c["precision"], 6),
            "recall": round(credit_c["recall"], 6),
            "f1": round(credit_c["f1"], 6),
            "tp": credit_c["tp"],
            "fp": credit_c["fp"],
            "fn": credit_c["fn"],
            "note": "Pred labels in gold∪uncapped occupation inventory count as TP; FN vs capped gold only.",
        },
        "b_treated_as_tp_in_exact_f1": True,
        "b_note": (
            "Essential∪optional exact F1 is field-agnostic: a gold label predicted in the "
            "opposite essential/optional field is still a TP (bucket b)."
        ),
        "d_items": d_items,
    }
    return out


def summarize_d(d_items: list[dict]) -> dict[str, Any]:
    n = len(d_items) or 1
    dist = Counter(x["isco_distance"] for x in d_items)
    in_nn = sum(1 for x in d_items if x["in_nn_train_concept_gold"])
    return {
        "n_d_tokens": len(d_items),
        "isco_distance_pct": {
            k: round(100.0 * dist.get(k, 0) / n, 2)
            for k in ["same_minor", "same_major", "unrelated", "unknown"]
        },
        "isco_distance_counts": {k: int(dist.get(k, 0)) for k in ["same_minor", "same_major", "unrelated", "unknown"]},
        "in_1nn_train_concept_gold_pct": round(100.0 * in_nn / n, 2),
        "in_1nn_train_concept_gold_n": in_nn,
    }


def resolve_uri(title: str, gold_skills: set[str], esco: dict) -> tuple[str | None, str]:
    label_to_uri = esco["label_to_uri"]
    occ_skills = esco["occ_all"]
    candidates = label_to_uri.get(norm(title), set())
    if not candidates:
        left = title.split("/")[0].strip()
        candidates = label_to_uri.get(norm(left), set())
    if not candidates:
        return None, "unmatched_label"
    if len(candidates) == 1:
        return next(iter(candidates)), "unique_label"
    scored = []
    for u in candidates:
        os_ = occ_skills.get(u, set())
        scored.append((len(gold_skills & os_), len(gold_skills ^ os_), u))
    scored.sort(key=lambda x: (-x[0], x[1], x[2]))
    if scored[0][0] == 0:
        return None, "ambiguous_no_skill_overlap"
    if len(scored) > 1 and scored[0][0] == scored[1][0] and scored[0][1] == scored[1][1]:
        return None, "ambiguous_tie"
    return scored[0][2], "disambiguated_by_skill_fingerprint"


def fingerprint_skills(ess, opt) -> frozenset[str]:
    return frozenset(
        normalize_label(x)
        for x in (ess or []) + (opt or [])
        if isinstance(x, str) and normalize_label(x)
    )


def phase1_nonempty_fingerprint() -> dict[str, Any]:
    train = load_jsonl(PHASE1_TRAIN)
    test = load_jsonl(PHASE1_TEST)
    train_fps = set()
    for r in train:
        g = json.loads(next(m["content"] for m in r["messages"] if m["role"] == "assistant"))
        train_fps.add(fingerprint_skills(g.get("essential_skills"), g.get("optional_skills")))
    n = n_fp = n_empty_overlap = n_nonempty_overlap = 0
    for r in test:
        g = json.loads(next(m["content"] for m in r["messages"] if m["role"] == "assistant"))
        fp = fingerprint_skills(g.get("essential_skills"), g.get("optional_skills"))
        n += 1
        hit = fp in train_fps
        if hit:
            n_fp += 1
            if not fp:
                n_empty_overlap += 1
            else:
                n_nonempty_overlap += 1
    # Phase-1 leakage diagnostic: nonempty overlaps over all test rows (exclude empty↔empty from count)
    return {
        "definition": (
            "Phase 1 leakage diagnostic nonempty: count of test rows whose nonempty skill "
            "fingerprint matches ≥1 train row, denominator = all test rows (empty↔empty "
            "matches excluded from numerator). Matches phase1-eval/reports/leakage_990_report.json diagnostics."
        ),
        "n_train": len(train),
        "n_test": n,
        "fingerprint_overlap_all": {"n": n_fp, "pct": round(100.0 * n_fp / n, 2)},
        "fingerprint_overlap_empty_skills": n_empty_overlap,
        "fingerprint_overlap_nonempty": {
            "n": n_nonempty_overlap,
            "N": n,
            "pct": round(100.0 * n_nonempty_overlap / n, 2),
        },
        "phase1b_style_nonempty_concepts_note": (
            "Phase 1b nonempty uses concept_id!=EMPTY and nonempty fp over nonempty denom; "
            "Phase 1 hash-split rows lack concept_id in meta, so this report uses the Phase 1 "
            "leakage diagnostic (890/990 ≈ 89.9%)."
        ),
    }


def validation_pool_note(esco: dict) -> dict[str, Any]:
    val = load_jsonl(PHASE1_VAL)
    testb = load_jsonl(PHASE1B_TEST)
    test_concepts = {
        (r.get("meta") or {}).get("concept_id")
        for r in testb
        if (r.get("meta") or {}).get("concept_id") not in (None, EMPTY)
    }
    val_concepts = set()
    n_val_rows_resolved = 0
    n_val_rows_empty = 0
    n_val_rows_unmatched = 0
    for r in val:
        g = json.loads(next(m["content"] for m in r["messages"] if m["role"] == "assistant"))
        ess = g.get("essential_skills") or []
        opt = g.get("optional_skills") or []
        empty = bool(g.get("needs_review")) or (not ess and not opt)
        title = (g.get("resolved_title") or "").strip()
        gold = {norm(x) for x in ess + opt if isinstance(x, str)}
        if empty:
            n_val_rows_empty += 1
            continue
        uri, _meth = resolve_uri(title, gold, esco)
        if uri:
            val_concepts.add(uri)
            n_val_rows_resolved += 1
        else:
            n_val_rows_unmatched += 1
    overlap = sorted(val_concepts & test_concepts)
    # checkpoint selection evidence
    phase1b_trainer = Path(
        "/home/aphelionx1/finetune/checkpoints/skill_bridge_phase1b_concept_disjoint/"
        "checkpoint-964/trainer_state.json"
    )
    monitored = "train loss / mean_token_accuracy only (no eval_* logs; best_metric=null)"
    selected_via_val = False
    if phase1b_trainer.exists():
        st = json.loads(phase1b_trainer.read_text())
        selected_via_val = bool(st.get("best_metric") is not None or st.get("best_model_checkpoint"))
        evals = [x for x in st.get("log_history", []) if any(k.startswith("eval") for k in x)]
        if evals:
            selected_via_val = True
            monitored = "eval metrics present in trainer_state"
    return {
        "n_validation_rows": len(val),
        "n_val_rows_resolved": n_val_rows_resolved,
        "n_val_rows_empty": n_val_rows_empty,
        "n_val_rows_unmatched": n_val_rows_unmatched,
        "n_val_unique_concepts_resolved": len(val_concepts),
        "n_phase1b_test_concepts": len(test_concepts),
        "shared_concept_ids_with_phase1b_test": len(overlap),
        "shared_concept_ids_list_head": overlap[:20],
        "any_shared": len(overlap) > 0,
        "checkpoint_selected_using_validation_metrics_that_could_leak_test_concepts": selected_via_val,
        "what_was_monitored": monitored,
        "note": (
            "Phase 1b QLoRA used concept-disjoint train only, no validation split in SFTConfig "
            "(eval_strategy unset / no eval dataset). Final adapter is last/save_steps checkpoint, "
            "not chosen by validation skill F1. Phase 1 original 1025-row val has no concept_id in "
            "meta; concepts resolved here with the same title+skill-fingerprint rules as Phase 1b. "
            "Shared-concept count is concept-id overlap (not row overlap); Phase 1b training did not "
            "use this val pool for model selection."
        ),
    }


def pick_example(lm: dict, esco: dict, gold_rows: list[dict]) -> dict[str, Any]:
    # Prefer a row with ≥5 (d) labels and a clear witness occupation different from query
    by_row: dict[int, list[dict]] = defaultdict(list)
    for item in lm["d_items"]:
        by_row[item["row_id"]].append(item)
    candidates = []
    for rid, items in by_row.items():
        if len(items) < 5:
            continue
        # distinct witnesses
        wits = {x["witness_uri"] for x in items if x["witness_uri"]}
        if not wits:
            continue
        candidates.append((len(items), rid, items))
    candidates.sort(reverse=True)
    if not candidates:
        raise SystemExit("No suitable (d) example row found")
    _n, rid, items = candidates[0]
    g = gold_rows[rid]
    meta = g.get("meta") or {}
    uri = meta.get("occupation_uri")
    title = esco["occ_title"].get(uri or "", meta.get("concept_id"))
    # take up to 10 labels with witnesses
    emitted = []
    for x in items[:10]:
        emitted.append(
            {
                "skill": x["label"],
                "bucket": "d_other_occupation_esco",
                "witness_occupation_uri": x["witness_uri"],
                "witness_occupation_title": x["witness_title"],
                "isco_distance": x["isco_distance"],
            }
        )
    return {
        "row_id": rid,
        "held_out_occupation_uri": uri,
        "held_out_occupation_title": title,
        "concept_id": meta.get("concept_id"),
        "language": meta.get("language"),
        "input_type": meta.get("input_type"),
        "n_bucket_d_on_row": len(items),
        "emitted_bucket_d_skills": emitted,
        "note": "Frozen Phase 1b rp=1.12 prediction; skills classified as bucket (d).",
    }


def story_flag(systems: dict[str, dict], d_summary_lm: dict, d_summary_knn: dict) -> tuple[str, str, str]:
    lm_d = systems["lm_phase1b_test"]["bucket_pct"]["d_other_occupation_esco"]
    knn_d = systems["knn1"]["bucket_pct"]["d_other_occupation_esco"]
    tr_d = systems["lm_train_sample"]["bucket_pct"]["d_other_occupation_esco"]
    nn_pct = d_summary_lm["in_1nn_train_concept_gold_pct"]
    same_minor = d_summary_lm["isco_distance_pct"]["same_minor"]

    why_parts = [
        f"LM test (d)={lm_d}%",
        f"kNN (d)={knn_d}%",
        f"train LM (d)={tr_d}%",
        f"LM (d) in 1-NN gold={nn_pct}%",
        f"LM (d) same ISCO minor={same_minor}%",
    ]
    # Distinguish: train≈test high (d) is GLOBAL; ISCO/1-NN locality upgrades to SOFT_NN
    # when same-minor or 1-NN share is large. Retriever-like only if LM (d)≈kNN (d).
    if abs(lm_d - knn_d) <= 8:
        flag = "RETRIEVER_LIKE"
    elif nn_pct >= 35 or same_minor >= 50:
        flag = "SOFT_NN_BORROWING"
    elif tr_d + 15 <= lm_d and lm_d + 8 <= knn_d:
        flag = "HELD_OUT_SPECIFIC"
    elif tr_d >= 40 and lm_d >= 40 and abs(tr_d - lm_d) <= 15:
        flag = "GLOBAL_EMISSION"
    elif lm_d + 10 <= knn_d and tr_d + 10 <= lm_d:
        flag = "HELD_OUT_SPECIFIC"
    else:
        flag = "GLOBAL_EMISSION" if (tr_d >= 40 and lm_d >= 40) else "RETRIEVER_LIKE"

    venue = (
        "CL_SQUIB_AFTER_REFRAME"
        if flag in {"HELD_OUT_SPECIFIC", "SOFT_NN_BORROWING"}
        else "FINDINGS_OR_WORKSHOP"
    )
    return flag, venue, "; ".join(why_parts)


def write_outputs(
    systems: dict[str, dict],
    d_lm: dict,
    d_knn: dict,
    fp: dict,
    val: dict,
    example: dict,
    flag: str,
    venue: str,
    why: str,
) -> None:
    reports = ROOT / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    (ROOT / "examples").mkdir(parents=True, exist_ok=True)
    (ROOT / "locks").mkdir(parents=True, exist_ok=True)

    # strip d_items from saved system blobs (keep summaries)
    systems_pub = {}
    for k, v in systems.items():
        systems_pub[k] = {kk: vv for kk, vv in v.items() if kk != "d_items"}

    table = {
        "systems": ["lm_phase1b_test", "knn1", "lm_train_sample"],
        "buckets": BUCKETS,
        "counts": {
            s: systems[s]["buckets"] for s in ["lm_phase1b_test", "knn1", "lm_train_sample"]
        },
        "pct": {
            s: systems[s]["bucket_pct"] for s in ["lm_phase1b_test", "knn1", "lm_train_sample"]
        },
        "notes": {
            "b_as_tp": True,
            "scoring_b": systems["lm_phase1b_test"]["b_note"],
            "multiset_vs_set": systems["lm_phase1b_test"]["multiset_vs_set_note"],
        },
    }

    tax_json = {
        "name": "PHASE1D_TAXONOMY_6x3",
        "table": table,
        "systems": systems_pub,
        "f1_if_c_credited": {
            s: systems[s]["f1_if_c_credited_as_tp"]
            for s in ["lm_phase1b_test", "knn1", "lm_train_sample"]
        },
    }
    (reports / "taxonomy_6x3.json").write_text(
        json.dumps(tax_json, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    def pct_cell(sys, b):
        c = systems[sys]["buckets"][b]
        p = systems[sys]["bucket_pct"][b]
        return f"{p:.2f}% ({c})"

    lines = [
        "# Phase 1d — 6×3 predicted-label taxonomy",
        "",
        "Denominator = multiset of predicted essential∪optional labels after normalisation. First match wins: a→f.",
        "",
        "| Bucket | LM Phase1b test | kNN-1 | LM train sample |",
        "|--------|----------------:|------:|----------------:|",
    ]
    labels = {
        "a_exact_gold": "(a) exact gold",
        "b_field_swap": "(b) field swap",
        "c_same_occupation_capped": "(c) same-occ uncapped",
        "d_other_occupation_esco": "(d) other-occ ESCO",
        "e_alt_or_edit_near": "(e) alt / near",
        "f_not_esco": "(f) not ESCO",
    }
    for b in BUCKETS:
        lines.append(
            f"| {labels[b]} | {pct_cell('lm_phase1b_test', b)} | {pct_cell('knn1', b)} | {pct_cell('lm_train_sample', b)} |"
        )
    lines += [
        "",
        f"| **Total tokens** | {systems['lm_phase1b_test']['n_pred_tokens_multiset']} | {systems['knn1']['n_pred_tokens_multiset']} | {systems['lm_train_sample']['n_pred_tokens_multiset']} |",
        "",
        "## Exact F1 (recomputed; locked Phase1b/1c unchanged)",
        "",
        "| System | P | R | F1 | F1 if (c) as TP |",
        "|--------|--:|--:|---:|----------------:|",
    ]
    for s, label in [
        ("lm_phase1b_test", "LM Phase1b test"),
        ("knn1", "kNN-1"),
        ("lm_train_sample", "LM train sample"),
    ]:
        e = systems[s]["exact_f1"]
        c = systems[s]["f1_if_c_credited_as_tp"]
        lines.append(
            f"| {label} | {e['precision']:.3f} | {e['recall']:.3f} | {e['f1']:.3f} | {c['f1']:.3f} |"
        )
    lines += [
        "",
        "## Scoring notes",
        "",
        f"- Bucket (b) treated as TP under essential∪optional F1: **yes** — {systems['lm_phase1b_test']['b_note']}",
        f"- Multiset vs set: {systems['lm_phase1b_test']['multiset_vs_set_note']}",
        "",
    ]
    (reports / "taxonomy_6x3.md").write_text("\n".join(lines), encoding="utf-8")

    d_report = {
        "lm_phase1b_test": d_lm,
        "knn1": d_knn,
    }
    (reports / "bucket_d_breakdown.json").write_text(
        json.dumps(d_report, indent=2), encoding="utf-8"
    )
    d_md = [
        "# Bucket (d) breakdown",
        "",
        "## LM Phase1b test",
        "",
        f"- (d) tokens: **{d_lm['n_d_tokens']}**",
        f"- In 1-NN train concept gold: **{d_lm['in_1nn_train_concept_gold_pct']}%** ({d_lm['in_1nn_train_concept_gold_n']})",
        f"- ISCO distance: same_minor **{d_lm['isco_distance_pct']['same_minor']}%**, same_major **{d_lm['isco_distance_pct']['same_major']}%**, unrelated **{d_lm['isco_distance_pct']['unrelated']}%**, unknown **{d_lm['isco_distance_pct']['unknown']}%**",
        "",
        "## kNN-1",
        "",
        f"- (d) tokens: **{d_knn['n_d_tokens']}**",
        f"- In 1-NN train concept gold: **{d_knn['in_1nn_train_concept_gold_pct']}%** ({d_knn['in_1nn_train_concept_gold_n']}) — by construction ≈100% of copied neighbour skills that are (d) vs query gold/occ",
        f"- ISCO distance: same_minor **{d_knn['isco_distance_pct']['same_minor']}%**, same_major **{d_knn['isco_distance_pct']['same_major']}%**, unrelated **{d_knn['isco_distance_pct']['unrelated']}%**, unknown **{d_knn['isco_distance_pct']['unknown']}%**",
        "",
    ]
    (reports / "bucket_d_breakdown.md").write_text("\n".join(d_md), encoding="utf-8")

    (reports / "phase1_nonempty_fingerprint.json").write_text(
        json.dumps(fp, indent=2) + "\n", encoding="utf-8"
    )
    (reports / "validation_pool_note.md").write_text(
        "\n".join(
            [
                "# Validation pool check",
                "",
                f"- Validation rows: **{val['n_validation_rows']}** (Phase 1 `ucb_profiles_v2_val.jsonl`).",
                f"- Val rows resolved to a concept: **{val['n_val_rows_resolved']}** "
                f"(empty {val['n_val_rows_empty']}, unmatched {val['n_val_rows_unmatched']}); "
                f"unique concepts: **{val['n_val_unique_concepts_resolved']}**.",
                f"- Shared concept ids with Phase 1b test: **{val['shared_concept_ids_with_phase1b_test']}** → **{'YES' if val['any_shared'] else 'NO'}**.",
                f"- Checkpoint selected using validation metrics that could leak test concepts: **{'YES' if val['checkpoint_selected_using_validation_metrics_that_could_leak_test_concepts'] else 'NO'}**.",
                f"- Monitored: {val['what_was_monitored']}.",
                "",
                val["note"],
                "",
            ]
        ),
        encoding="utf-8",
    )
    (ROOT / "examples" / "phase1b_wrong_occ_example.json").write_text(
        json.dumps(example, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    locked_at = datetime.now(timezone.utc).isoformat()
    lock = {
        "name": "PHASE1D_TAXONOMY",
        "locked_at_utc": locked_at,
        "status": "LOCKED_PHASE1D_ONLY — does not change Phase 1 / 1b / 1c F1 numbers",
        "phase1b_reference_unchanged": {
            "test_rp112_micro_f1": 0.302069,
            "fingerprint_overlap_nonempty_pct_phase1b": 0.23,
        },
        "phase1c_reference_unchanged": {
            "knn1_micro_f1": 0.181227,
            "train_sample_micro_f1": 0.388298,
        },
        "taxonomy_6x3": table,
        "bucket_d": d_report,
        "phase1_nonempty_fingerprint": fp["fingerprint_overlap_nonempty"],
        "validation_pool": {
            "any_shared_with_phase1b_test": val["any_shared"],
            "n_shared": val["shared_concept_ids_with_phase1b_test"],
            "checkpoint_selected_on_val_metrics": val[
                "checkpoint_selected_using_validation_metrics_that_could_leak_test_concepts"
            ],
        },
        "example": str(ROOT / "examples" / "phase1b_wrong_occ_example.json"),
        "story_flag": flag,
        "story_why": why,
        "venue_hint": venue,
    }
    (ROOT / "locks" / "PHASE1D_TAXONOMY_LOCKED.json").write_text(
        json.dumps(lock, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    lm = systems["lm_phase1b_test"]
    knn = systems["knn1"]
    tr = systems["lm_train_sample"]
    results = f"""# RESULTS_FOR_PAPER — SKILL-Bridge Phase 1d (taxonomy reference points)

No training / no re-decode. Phase 1 / 1b / 1c locked F1 numbers unchanged.

## 6×3 predicted-label taxonomy (% of multiset mass)

| Bucket | LM test | kNN-1 | LM train |
|--------|--------:|------:|---------:|
| (a) exact gold | {lm['bucket_pct']['a_exact_gold']:.2f} | {knn['bucket_pct']['a_exact_gold']:.2f} | {tr['bucket_pct']['a_exact_gold']:.2f} |
| (b) field swap | {lm['bucket_pct']['b_field_swap']:.2f} | {knn['bucket_pct']['b_field_swap']:.2f} | {tr['bucket_pct']['b_field_swap']:.2f} |
| (c) same-occ uncapped | {lm['bucket_pct']['c_same_occupation_capped']:.2f} | {knn['bucket_pct']['c_same_occupation_capped']:.2f} | {tr['bucket_pct']['c_same_occupation_capped']:.2f} |
| (d) other-occ ESCO | {lm['bucket_pct']['d_other_occupation_esco']:.2f} | {knn['bucket_pct']['d_other_occupation_esco']:.2f} | {tr['bucket_pct']['d_other_occupation_esco']:.2f} |
| (e) alt / near | {lm['bucket_pct']['e_alt_or_edit_near']:.2f} | {knn['bucket_pct']['e_alt_or_edit_near']:.2f} | {tr['bucket_pct']['e_alt_or_edit_near']:.2f} |
| (f) not ESCO | {lm['bucket_pct']['f_not_esco']:.2f} | {knn['bucket_pct']['f_not_esco']:.2f} | {tr['bucket_pct']['f_not_esco']:.2f} |

## Exact P/R/F1 (recomputed) and (c)-credited F1

| System | P | R | F1 | F1 if (c) TP |
|--------|--:|--:|---:|-------------:|
| LM test | {lm['exact_f1']['precision']:.3f} | {lm['exact_f1']['recall']:.3f} | {lm['exact_f1']['f1']:.3f} | {lm['f1_if_c_credited_as_tp']['f1']:.3f} |
| kNN-1 | {knn['exact_f1']['precision']:.3f} | {knn['exact_f1']['recall']:.3f} | {knn['exact_f1']['f1']:.3f} | {knn['f1_if_c_credited_as_tp']['f1']:.3f} |
| LM train | {tr['exact_f1']['precision']:.3f} | {tr['exact_f1']['recall']:.3f} | {tr['exact_f1']['f1']:.3f} | {tr['f1_if_c_credited_as_tp']['f1']:.3f} |

- Bucket (b) is TP under essential∪optional F1: **yes**.
- Taxonomy uses **multisets**; scorer uses **sets**.

## Bucket (d) summary (LM test)

- Mass in 1-NN train concept gold: **{d_lm['in_1nn_train_concept_gold_pct']}%**
- ISCO: same minor **{d_lm['isco_distance_pct']['same_minor']}%** · same major **{d_lm['isco_distance_pct']['same_major']}%** · unrelated **{d_lm['isco_distance_pct']['unrelated']}%**

## Phase 1 nonempty fingerprint

- **{fp['fingerprint_overlap_nonempty']['n']}/{fp['fingerprint_overlap_nonempty']['N']} = {fp['fingerprint_overlap_nonempty']['pct']}%** (excludes empty↔empty from the 94.8% all-row figure)

## Validation pool

- Shared concepts with Phase 1b test: **{'YES ('+str(val['shared_concept_ids_with_phase1b_test'])+')' if val['any_shared'] else 'NO'}**
- Checkpoint selected on val metrics that could leak test concepts: **{'YES' if val['checkpoint_selected_using_validation_metrics_that_could_leak_test_concepts'] else 'NO'}** ({val['what_was_monitored']})

## Venue hint: **{venue}**

Why: {why}

Locked at: {locked_at}

{flag}
"""
    (ROOT / "RESULTS_FOR_PAPER.md").write_text(results, encoding="utf-8")


def main() -> None:
    print("Loading ESCO…", flush=True)
    esco = load_esco(ESCO_DB)
    print("Loading gold/preds…", flush=True)
    test_gold = load_jsonl(PHASE1B_TEST)
    train_sample_gold = load_jsonl(TRAIN_SAMPLE_GOLD)
    lm_preds = {int(p["row_id"]): p for p in load_jsonl(LM_TEST_PRED)}
    knn_preds = {int(p["row_id"]): p for p in load_jsonl(KNN_PRED)}
    train_preds = {int(p["row_id"]): p for p in load_jsonl(TRAIN_SAMPLE_PRED)}

    print("Taxonomy LM test…", flush=True)
    lm = analyze_system(
        "lm_phase1b_test",
        test_gold,
        lm_preds,
        esco,
        knn_by_row=knn_preds,
        exclude_empty=True,
        pred_mode="raw_json",
    )
    print("Taxonomy kNN-1…", flush=True)
    knn = analyze_system(
        "knn1",
        test_gold,
        knn_preds,
        esco,
        knn_by_row=knn_preds,
        exclude_empty=True,
        pred_mode="skills",
    )
    print("Taxonomy train sample…", flush=True)
    tr = analyze_system(
        "lm_train_sample",
        train_sample_gold,
        train_preds,
        esco,
        knn_by_row=None,
        exclude_empty=True,
        pred_mode="raw_json",
    )

    systems = {"lm_phase1b_test": lm, "knn1": knn, "lm_train_sample": tr}
    d_lm = summarize_d(lm["d_items"])
    d_knn = summarize_d(knn["d_items"])
    print("Phase1 fingerprint + validation…", flush=True)
    fp = phase1_nonempty_fingerprint()
    val = validation_pool_note(esco)
    example = pick_example(lm, esco, test_gold)
    flag, venue, why = story_flag(systems, d_lm, d_knn)
    write_outputs(systems, d_lm, d_knn, fp, val, example, flag, venue, why)
    print(json.dumps({
        "story_flag": flag,
        "venue_hint": venue,
        "lm_d_pct": lm["bucket_pct"]["d_other_occupation_esco"],
        "knn_d_pct": knn["bucket_pct"]["d_other_occupation_esco"],
        "train_d_pct": tr["bucket_pct"]["d_other_occupation_esco"],
        "lm_f1": lm["exact_f1"]["f1"],
        "fingerprint_nonempty": fp["fingerprint_overlap_nonempty"],
        "val_shared": val["shared_concept_ids_with_phase1b_test"],
    }, indent=2))
    print("Wrote", ROOT / "RESULTS_FOR_PAPER.md")


if __name__ == "__main__":
    main()
