#!/usr/bin/env python3
"""Phase 1e — ISCO neighbourhood null + soft kNN-k (CPU only; no train/decode)."""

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

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent / "phase1b-eval" / "scripts"))
sys.path.insert(0, str(ROOT.parent / "phase1d-taxonomy" / "scripts"))

from f1_common import extract_gold_from_assistant, load_jsonl, micro_f1  # noqa: E402

# Reuse Phase 1d taxonomy helpers
from run_phase1d import (  # noqa: E402
    BUCKETS,
    EMPTY,
    KNN_PRED,
    LM_TEST_PRED,
    PHASE1B_TEST,
    PHASE1B_TRAIN,
    analyze_system,
    classify_label,
    isco_distance,
    load_esco,
    norm,
    pick_witness,
    pred_multiset_from_raw,
    set_from_multiset,
)

ESCO_DB = Path("/home/aphelionx1/finetune/esco/esco_index/esco.db")
CACHE = ROOT / "cache"
SEED = 42
NULL_DRAWS = 5  # per (d) token; report mean over draws


def skill_occ_freq(esco: dict) -> dict[str, int]:
    return {lab: len(occs) for lab, occs in esco["skill_to_occs"].items()}


def build_freq_bins(freq: dict[str, int]) -> dict[int, list[str]]:
    """Bin by occupation-attestation count (exact freq key)."""
    bins: dict[int, list[str]] = defaultdict(list)
    for lab, f in freq.items():
        if f > 0:
            bins[f].append(lab)
    for f in bins:
        bins[f].sort()
    return bins


def sample_freq_matched(
    lab: str,
    freq: dict[str, int],
    bins: dict[int, list[str]],
    rng: np.random.Generator,
) -> str | None:
    f = freq.get(lab, 0)
    if f <= 0:
        # fall back to nearest nonempty bin
        keys = sorted(bins)
        if not keys:
            return None
        f = keys[len(keys) // 2]
    # try exact freq, then expand ±1, ±2, ...
    for delta in range(0, 50):
        cands: list[str] = []
        for ff in {f - delta, f + delta} if delta else {f}:
            if ff in bins:
                cands.extend(bins[ff])
        cands = [c for c in cands if c != lab]
        if cands:
            return str(cands[int(rng.integers(0, len(cands)))])
    return None


def collect_d_items_lm(esco: dict) -> tuple[list[dict], dict[str, Any]]:
    """Rebuild LM (d) items with witness metadata (same rules as Phase 1d)."""
    golds = load_jsonl(PHASE1B_TEST)
    preds = {int(p["row_id"]): p for p in load_jsonl(LM_TEST_PRED)}
    items: list[dict] = []
    n_rows = 0
    n_d = 0
    n_unmapped = 0
    n_multi_gt10 = 0
    witness_counts = []
    for rid, g in enumerate(golds):
        meta = g.get("meta") or {}
        if meta.get("concept_id") == EMPTY:
            continue
        if rid not in preds:
            continue
        n_rows += 1
        uri = meta.get("occupation_uri")
        occ_all = esco["occ_all"].get(uri, set()) if uri else set()
        assistant = next(m["content"] for m in g["messages"] if m["role"] == "assistant")
        gold_ess = {
            norm(x)
            for x in (json.loads(assistant).get("essential_skills") or [])
            if isinstance(x, str)
        }
        gold_opt = {
            norm(x)
            for x in (json.loads(assistant).get("optional_skills") or [])
            if isinstance(x, str)
        }
        for nlab, field in pred_multiset_from_raw(preds[rid].get("raw_json")):
            b = classify_label(nlab, field, gold_ess, gold_opt, occ_all, esco)
            if b != "d_other_occupation_esco":
                continue
            n_d += 1
            witnesses = sorted(esco["skill_to_occs"].get(nlab, set()) - ({uri} if uri else set()))
            if not witnesses:
                witnesses = sorted(esco["skill_to_occs"].get(nlab, set()))
            n_wit = len(witnesses)
            witness_counts.append(n_wit)
            if n_wit > 10:
                n_multi_gt10 += 1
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
    meta = {
        "n_rows_scored": n_rows,
        "n_d_tokens": n_d,
        "denominator": "multiset of LM predicted essential∪optional tokens classified as bucket (d) on Phase1b nonempty test rows",
        "n_unmapped": n_unmapped,
        "pct_d_with_gt10_witnesses": round(100.0 * n_multi_gt10 / max(n_d, 1), 2),
        "multi_witness_rule": (
            "Closest ISCO among all witnessing occupations vs the fixed query occupation "
            "(same_minor > same_major > unrelated; tie-break by URI)."
        ),
        "witness_count_mean": round(float(np.mean(witness_counts)), 2) if witness_counts else 0.0,
        "witness_count_median": int(np.median(witness_counts)) if witness_counts else 0,
    }
    return items, meta


def collect_d_items_knn(esco: dict) -> tuple[list[dict], dict[str, Any]]:
    golds = load_jsonl(PHASE1B_TEST)
    knn = {int(p["row_id"]): p for p in load_jsonl(KNN_PRED)}
    items: list[dict] = []
    n_d = n_unmapped = n_multi_gt10 = 0
    witness_counts = []
    for rid, g in enumerate(golds):
        meta = g.get("meta") or {}
        if meta.get("concept_id") == EMPTY:
            continue
        if rid not in knn:
            continue
        uri = meta.get("occupation_uri")
        occ_all = esco["occ_all"].get(uri, set()) if uri else set()
        assistant = next(m["content"] for m in g["messages"] if m["role"] == "assistant")
        gold_ess = {
            norm(x)
            for x in (json.loads(assistant).get("essential_skills") or [])
            if isinstance(x, str)
        }
        gold_opt = {
            norm(x)
            for x in (json.loads(assistant).get("optional_skills") or [])
            if isinstance(x, str)
        }
        for lab in knn[rid].get("pred_skills") or []:
            nlab = norm(lab)
            if not nlab:
                continue
            b = classify_label(nlab, "combined", gold_ess, gold_opt, occ_all, esco)
            if b != "d_other_occupation_esco":
                continue
            n_d += 1
            witnesses = sorted(esco["skill_to_occs"].get(nlab, set()) - ({uri} if uri else set()))
            if not witnesses:
                witnesses = sorted(esco["skill_to_occs"].get(nlab, set()))
            n_wit = len(witnesses)
            witness_counts.append(n_wit)
            if n_wit > 10:
                n_multi_gt10 += 1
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
    meta = {
        "n_d_tokens": n_d,
        "denominator": "kNN-1 predicted skill tokens classified as bucket (d) on Phase1b nonempty test",
        "n_unmapped": n_unmapped,
        "pct_d_with_gt10_witnesses": round(100.0 * n_multi_gt10 / max(n_d, 1), 2),
        "multi_witness_rule": (
            "Closest ISCO among all witnessing occupations vs the fixed query occupation."
        ),
        "witness_count_mean": round(float(np.mean(witness_counts)), 2) if witness_counts else 0.0,
        "witness_count_median": int(np.median(witness_counts)) if witness_counts else 0,
    }
    return items, meta


def dist_summary(items: list[dict]) -> dict[str, Any]:
    c = Counter(x["isco_distance"] for x in items)
    n = len(items) or 1
    keys = ["same_minor", "same_major", "unrelated", "unknown"]
    return {
        "n": len(items),
        "counts": {k: int(c.get(k, 0)) for k in keys},
        "pct": {k: round(100.0 * c.get(k, 0) / n, 2) for k in keys},
    }


def run_null(lm_items: list[dict], esco: dict, seed: int = SEED, draws: int = NULL_DRAWS) -> dict:
    freq = skill_occ_freq(esco)
    bins = build_freq_bins(freq)
    rng = np.random.default_rng(seed)
    # accumulate counts across draws
    total = Counter()
    n_fail = 0
    n_trials = 0
    per_draw = []
    for d in range(draws):
        c = Counter()
        for it in lm_items:
            n_trials += 1
            q = it["query_uri"]
            null_lab = sample_freq_matched(it["label"], freq, bins, rng)
            if not null_lab:
                n_fail += 1
                c["unknown"] += 1
                continue
            wit = pick_witness(null_lab, q, esco["skill_to_occs"], esco["occ_isco"])
            dist = isco_distance(q, wit, esco["occ_isco"])
            c[dist] += 1
        per_draw.append(dist_summary([{"isco_distance": k} for k, v in c.items() for _ in range(v)]))
        total.update(c)
    n = sum(total.values()) or 1
    keys = ["same_minor", "same_major", "unrelated", "unknown"]
    mean_pct = {k: round(100.0 * total.get(k, 0) / n, 2) for k in keys}
    # also per-draw mean/std of same_minor
    sm = [p["pct"]["same_minor"] for p in per_draw]
    return {
        "seed": seed,
        "draws_per_token": draws,
        "n_lm_d_tokens": len(lm_items),
        "n_null_trials": n_trials,
        "n_sample_fail": n_fail,
        "frequency_match": "exact occupation-attestation count, expanding ±delta until nonempty bin; exclude self",
        "witness_rule": "same as LM: closest ISCO among witnesses of the sampled skill vs fixed query occupation",
        "pooled_counts": {k: int(total.get(k, 0)) for k in keys},
        "pooled_pct": mean_pct,
        "same_minor_pct_per_draw": sm,
        "same_minor_mean": round(float(np.mean(sm)), 2),
        "same_minor_std": round(float(np.std(sm, ddof=1)), 2) if len(sm) > 1 else 0.0,
    }


def parse_user_text(user_content: str) -> tuple[str, str, str]:
    input_type = language = ""
    text_lines: list[str] = []
    mode = None
    for line in user_content.splitlines():
        if line.startswith("input_type:"):
            input_type = line.split(":", 1)[1].strip()
            mode = None
        elif line.startswith("language:"):
            language = line.split(":", 1)[1].strip()
            mode = None
        elif line.startswith("text:"):
            mode = "text"
            rest = line.split(":", 1)[1].lstrip()
            if rest:
                text_lines.append(rest)
        elif mode == "text":
            text_lines.append(line)
    return input_type, language, "\n".join(text_lines).strip()


def row_query(obj: dict) -> str:
    user = next(m["content"] for m in obj["messages"] if m["role"] == "user")
    itype, lang, text = parse_user_text(user)
    meta = obj.get("meta") or {}
    itype = itype or meta.get("input_type") or ""
    lang = lang or meta.get("language") or ""
    return f"query: input_type={itype}; language={lang}; text={text}"


def row_passage(obj: dict) -> str:
    user = next(m["content"] for m in obj["messages"] if m["role"] == "user")
    itype, lang, text = parse_user_text(user)
    meta = obj.get("meta") or {}
    itype = itype or meta.get("input_type") or ""
    lang = lang or meta.get("language") or ""
    return f"passage: input_type={itype}; language={lang}; text={text}"


def gold_combined(obj: dict) -> set[str]:
    asst = next(m["content"] for m in obj["messages"] if m["role"] == "assistant")
    return {norm(x) for x in extract_gold_from_assistant(asst)["combined"]}


def lm_pred_set_sizes() -> dict[int, int]:
    preds = {int(p["row_id"]): p for p in load_jsonl(LM_TEST_PRED)}
    sizes = {}
    for rid, p in preds.items():
        s = set_from_multiset(pred_multiset_from_raw(p.get("raw_json")))
        sizes[rid] = len(s)
    return sizes


def encode_or_load(model, texts: list[str], path: Path, batch_size: int = 64) -> np.ndarray:
    if path.exists():
        arr = np.load(path)
        if arr.shape[0] == len(texts):
            print(f"Loaded cache {path} {arr.shape}", flush=True)
            return arr
    print(f"Encoding {len(texts)} → {path} …", flush=True)
    emb = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    np.save(path, emb)
    return np.asarray(emb)


def run_soft_knn(esco: dict, ks=(5, 10, 20)) -> dict[str, Any]:
    from sentence_transformers import SentenceTransformer

    CACHE.mkdir(parents=True, exist_ok=True)
    model_name = "intfloat/multilingual-e5-base"
    model = SentenceTransformer(model_name)

    train_all = load_jsonl(PHASE1B_TRAIN)
    test_all = load_jsonl(PHASE1B_TEST)
    lm_sizes = lm_pred_set_sizes()
    scored_sizes = [
        lm_sizes[i]
        for i, obj in enumerate(test_all)
        if (obj.get("meta") or {}).get("concept_id") != EMPTY and i in lm_sizes
    ]
    median_len = int(np.median(scored_sizes)) if scored_sizes else 20

    train_idx = []
    train_passages = []
    train_skills = []
    for i, obj in enumerate(train_all):
        meta = obj.get("meta") or {}
        if meta.get("concept_id") == EMPTY:
            continue
        train_idx.append(i)
        train_passages.append(row_passage(obj))
        train_skills.append(gold_combined(obj))

    test_meta = []
    test_queries = []
    for i, obj in enumerate(test_all):
        meta = obj.get("meta") or {}
        if meta.get("concept_id") == EMPTY:
            continue
        test_queries.append(row_query(obj))
        N = lm_sizes.get(i, median_len)
        if N <= 0:
            N = median_len
        test_meta.append(
            {
                "row_id": i,
                "concept_id": meta.get("concept_id"),
                "occupation_uri": meta.get("occupation_uri"),
                "gold": gold_combined(obj),
                "N": N,
                "obj": obj,
            }
        )

    train_emb = encode_or_load(model, train_passages, CACHE / "train_e5.npy")
    test_emb = encode_or_load(model, test_queries, CACHE / "test_e5.npy")

    print("Computing similarities…", flush=True)
    # chunked matmul to limit peak RAM
    knn_indices = np.empty((len(test_emb), max(ks)), dtype=np.int32)
    chunk = 256
    for start in range(0, len(test_emb), chunk):
        end = min(start + chunk, len(test_emb))
        sims = test_emb[start:end] @ train_emb.T
        # top-maxk
        # argpartition then sort
        kmax = max(ks)
        part = np.argpartition(-sims, kth=min(kmax, sims.shape[1] - 1), axis=1)[:, :kmax]
        row_idx = np.arange(end - start)[:, None]
        top_sims = sims[row_idx, part]
        order = np.argsort(-top_sims, axis=1)
        knn_indices[start:end] = part[row_idx, order]

    results = {}
    length_policy = (
        f"Per-row N = |LM predicted skill set| on that test row (rp=1.12); "
        f"fallback median={median_len} if empty pred."
    )

    for k in ks:
        print(f"Scoring soft kNN k={k}…", flush=True)
        pairs = []
        pred_rows = []
        for ti, tm in enumerate(test_meta):
            idxs = knn_indices[ti, :k]
            votes: Counter[str] = Counter()
            for j in idxs:
                votes.update(train_skills[int(j)])
            # top-N by vote then alpha
            ranked = sorted(votes.items(), key=lambda x: (-x[1], x[0]))
            N = tm["N"]
            pred = {lab for lab, _ in ranked[:N]}
            pairs.append((pred, tm["gold"]))
            # store as knn-style pred for taxonomy
            pred_rows.append(
                {
                    "row_id": tm["row_id"],
                    "concept_id": tm["concept_id"],
                    "pred_skills": sorted(pred),
                    "mode": f"soft_knn_k{k}",
                    "N": N,
                    "k": k,
                }
            )
        score = micro_f1(pairs)
        # taxonomy via analyze_system
        pred_by = {int(p["row_id"]): p for p in pred_rows}
        tax = analyze_system(
            f"soft_knn_k{k}",
            test_all,
            pred_by,
            esco,
            knn_by_row=None,
            exclude_empty=True,
            pred_mode="skills",
        )
        out_path = ROOT / "baselines" / f"soft_knn_k{k}_preds.jsonl"
        out_path.write_text(
            "\n".join(json.dumps(x, ensure_ascii=False) for x in pred_rows) + "\n",
            encoding="utf-8",
        )
        results[f"k{k}"] = {
            "k": k,
            "n_scored": len(pairs),
            "length_policy": length_policy,
            "median_lm_set_size": median_len,
            "exact_f1": {
                "precision": round(score["precision"], 6),
                "recall": round(score["recall"], 6),
                "f1": round(score["f1"], 6),
                "tp": score["tp"],
                "fp": score["fp"],
                "fn": score["fn"],
            },
            "taxonomy_bucket_pct": tax["bucket_pct"],
            "taxonomy_buckets": tax["buckets"],
            "pred_path": str(out_path),
        }
        # drop heavy
        del tax
    return {
        "embedder": model_name,
        "length_policy": length_policy,
        "median_lm_set_size": median_len,
        "n_train_indexed": len(train_passages),
        "n_test_scored": len(test_meta),
        "by_k": results,
    }


def decide_flag(lm_sm: float, null_sm: float, lm_f1: float, best_knn_f1: float) -> tuple[str, str]:
    """
    CL_SUBMIT — LM same-minor ≫ null AND LM F1 clearly > best kNN-k
    REFRAME_SOFT_KNN — kNN-k ≈ LM (~0.30)
    CLAIM_DEAD — same-minor ≈ null
    UNCLEAR
    """
    sm_gap = lm_sm - null_sm
    f1_gap = lm_f1 - best_knn_f1
    why = f"LM same-minor={lm_sm:.2f} null={null_sm:.2f} (Δ={sm_gap:.2f}); LM F1={lm_f1:.3f} best kNN-k F1={best_knn_f1:.3f} (Δ={f1_gap:.3f})"

    if abs(sm_gap) < 5:
        return "CLAIM_DEAD", why
    if abs(lm_f1 - best_knn_f1) <= 0.02:
        return "REFRAME_SOFT_KNN", why
    if sm_gap >= 10 and f1_gap >= 0.03:
        return "CL_SUBMIT", why
    if sm_gap >= 10 and f1_gap < 0.03:
        return "REFRAME_SOFT_KNN" if best_knn_f1 >= 0.25 else "UNCLEAR", why
    if sm_gap < 5:
        return "CLAIM_DEAD", why
    return "UNCLEAR", why


def write_reports(
    lm_meta: dict,
    lm_dist: dict,
    null: dict,
    knn1_meta: dict,
    knn1_dist: dict,
    soft: dict,
    flag: str,
    why: str,
    lm_f1: float,
) -> None:
    reports = ROOT / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    (ROOT / "locks").mkdir(parents=True, exist_ok=True)

    # isco_null_vs_lm.md
    lines = [
        "# ISCO null vs LM (bucket d)",
        "",
        f"**Denominator (LM):** {lm_meta['denominator']} — n={lm_meta['n_d_tokens']}.",
        f"**Unmapped (LM):** {lm_meta['n_unmapped']} ({100.0*lm_meta['n_unmapped']/max(lm_meta['n_d_tokens'],1):.2f}%).",
        f"**Multi-witness rule:** {lm_meta['multi_witness_rule']}",
        f"**% of (d) with >10 witnesses:** {lm_meta['pct_d_with_gt10_witnesses']}% "
        f"(mean witnesses={lm_meta['witness_count_mean']}, median={lm_meta['witness_count_median']}).",
        "",
        f"Null: {null['draws_per_token']} frequency-matched draws/token; {null['frequency_match']}.",
        "",
        "| Distance | LM % (n) | Null pooled % |",
        "|----------|---------:|--------------:|",
    ]
    for k in ["same_minor", "same_major", "unrelated", "unknown"]:
        lines.append(
            f"| {k} | {lm_dist['pct'][k]:.2f} ({lm_dist['counts'][k]}) | {null['pooled_pct'][k]:.2f} |"
        )
    lines += [
        "",
        f"Null same-minor mean±std over draws: **{null['same_minor_mean']} ± {null['same_minor_std']}** "
        f"(per-draw: {null['same_minor_pct_per_draw']}).",
        f"LM − null same-minor: **{lm_dist['pct']['same_minor'] - null['same_minor_mean']:.2f}** pp.",
        "",
    ]
    (reports / "isco_null_vs_lm.md").write_text("\n".join(lines), encoding="utf-8")
    (reports / "isco_null_vs_lm.json").write_text(
        json.dumps(
            {"lm_meta": lm_meta, "lm_dist": lm_dist, "null": null},
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # knn1_bucket_d_isco.md
    knn_lines = [
        "# kNN-1 bucket (d) ISCO breakdown",
        "",
        f"**Denominator:** {knn1_meta['denominator']} — n={knn1_meta['n_d_tokens']}.",
        f"**Unmapped:** {knn1_meta['n_unmapped']}.",
        f"**Multi-witness rule:** {knn1_meta['multi_witness_rule']}",
        f"**% of (d) with >10 witnesses:** {knn1_meta['pct_d_with_gt10_witnesses']}% "
        f"(mean={knn1_meta['witness_count_mean']}, median={knn1_meta['witness_count_median']}).",
        "",
        "| Distance | % | n |",
        "|----------|--:|--:|",
    ]
    for k in ["same_minor", "same_major", "unrelated", "unknown"]:
        knn_lines.append(
            f"| {k} | {knn1_dist['pct'][k]:.2f} | {knn1_dist['counts'][k]} |"
        )
    knn_lines.append("")
    (reports / "knn1_bucket_d_isco.md").write_text("\n".join(knn_lines), encoding="utf-8")
    (reports / "knn1_bucket_d_isco.json").write_text(
        json.dumps({"meta": knn1_meta, "dist": knn1_dist}, indent=2) + "\n",
        encoding="utf-8",
    )

    # knn_k_scores.md
    kk = soft["by_k"]
    knn_md = [
        "# Soft kNN-k baselines (length-matched)",
        "",
        f"Embedder: `{soft['embedder']}`",
        f"Length policy: {soft['length_policy']}",
        f"n_test={soft['n_test_scored']}, n_train={soft['n_train_indexed']}, median LM set size={soft['median_lm_set_size']}",
        "",
        "| k | P | R | micro-F1 | (a)% | (d)% |",
        "|--:|--:|--:|---------:|-----:|-----:|",
    ]
    for key in ["k5", "k10", "k20"]:
        r = kk[key]
        e = r["exact_f1"]
        bp = r["taxonomy_bucket_pct"]
        knn_md.append(
            f"| {r['k']} | {e['precision']:.3f} | {e['recall']:.3f} | {e['f1']:.3f} | "
            f"{bp['a_exact_gold']:.2f} | {bp['d_other_occupation_esco']:.2f} |"
        )
    knn_md += [
        "",
        f"Locked LM Phase1b test F1 (reference): **{lm_f1:.3f}**",
        "",
        "## Full 6-bucket % by k",
        "",
    ]
    for key in ["k5", "k10", "k20"]:
        r = kk[key]
        knn_md.append(f"### k={r['k']}")
        knn_md.append("")
        knn_md.append("| Bucket | % | n |")
        knn_md.append("|--------|--:|--:|")
        for b in BUCKETS:
            knn_md.append(
                f"| {b} | {r['taxonomy_bucket_pct'][b]:.2f} | {r['taxonomy_buckets'][b]} |"
            )
        knn_md.append("")
    (reports / "knn_k_scores.md").write_text("\n".join(knn_md), encoding="utf-8")
    (reports / "knn_k_scores.json").write_text(json.dumps(soft, indent=2) + "\n", encoding="utf-8")

    best_k = max(kk, key=lambda x: kk[x]["exact_f1"]["f1"])
    best_f1 = kk[best_k]["exact_f1"]["f1"]
    locked_at = datetime.now(timezone.utc).isoformat()

    lock = {
        "name": "PHASE1E_NULL_KNN",
        "locked_at_utc": locked_at,
        "status": "LOCKED_PHASE1E_ONLY — no train/decode; Phase 1/1b/1c/1d F1 unchanged",
        "isco_null": {
            "lm": {"meta": lm_meta, "dist": lm_dist},
            "null": null,
            "lm_minus_null_same_minor_pp": round(
                lm_dist["pct"]["same_minor"] - null["same_minor_mean"], 2
            ),
        },
        "knn1_bucket_d_isco": {"meta": knn1_meta, "dist": knn1_dist},
        "soft_knn": soft,
        "lm_f1_reference": lm_f1,
        "best_soft_knn": {"key": best_k, "f1": best_f1},
        "story_flag": flag,
        "story_why": why,
    }
    (ROOT / "locks" / "PHASE1E_NULL_KNN_LOCKED.json").write_text(
        json.dumps(lock, indent=2) + "\n", encoding="utf-8"
    )

    results = f"""# RESULTS_FOR_PAPER — SKILL-Bridge Phase 1e (ISCO null + soft kNN)

No train / no re-decode. Prior locked F1 numbers unchanged.

## Table 3 — ISCO neighbourhood of bucket (d)

Denominator: LM (d) multiset tokens on Phase1b nonempty test (**n={lm_meta['n_d_tokens']}**).  
Unmapped: **{lm_meta['n_unmapped']}**. Rule: closest ISCO among all witnesses vs fixed query occupation.  
(d) with >10 witnesses: **{lm_meta['pct_d_with_gt10_witnesses']}%**.

| Distance | LM % (n) | Freq-matched null % | kNN-1 (d) % (n) |
|----------|---------:|--------------------:|----------------:|
| same_minor | {lm_dist['pct']['same_minor']:.2f} ({lm_dist['counts']['same_minor']}) | {null['same_minor_mean']:.2f} ± {null['same_minor_std']:.2f} | {knn1_dist['pct']['same_minor']:.2f} ({knn1_dist['counts']['same_minor']}) |
| same_major | {lm_dist['pct']['same_major']:.2f} ({lm_dist['counts']['same_major']}) | {null['pooled_pct']['same_major']:.2f} | {knn1_dist['pct']['same_major']:.2f} ({knn1_dist['counts']['same_major']}) |
| unrelated | {lm_dist['pct']['unrelated']:.2f} ({lm_dist['counts']['unrelated']}) | {null['pooled_pct']['unrelated']:.2f} | {knn1_dist['pct']['unrelated']:.2f} ({knn1_dist['counts']['unrelated']}) |
| unknown | {lm_dist['pct']['unknown']:.2f} ({lm_dist['counts']['unknown']}) | {null['pooled_pct']['unknown']:.2f} | {knn1_dist['pct']['unknown']:.2f} ({knn1_dist['counts']['unknown']}) |

LM − null same-minor: **{lm_dist['pct']['same_minor'] - null['same_minor_mean']:.2f}** pp.

## Soft kNN-k (e5, length-matched to per-row LM |pred|)

| k | micro-F1 | P | R |
|--:|---------:|--:|--:|
| 5 | {kk['k5']['exact_f1']['f1']:.3f} | {kk['k5']['exact_f1']['precision']:.3f} | {kk['k5']['exact_f1']['recall']:.3f} |
| 10 | {kk['k10']['exact_f1']['f1']:.3f} | {kk['k10']['exact_f1']['precision']:.3f} | {kk['k10']['exact_f1']['recall']:.3f} |
| 20 | {kk['k20']['exact_f1']['f1']:.3f} | {kk['k20']['exact_f1']['precision']:.3f} | {kk['k20']['exact_f1']['recall']:.3f} |

LM Phase1b test F1 (locked): **{lm_f1:.3f}**. Best soft kNN: **{best_k}** F1={best_f1:.3f}.

Length policy: {soft['length_policy']}

Why: {why}

Locked at: {locked_at}

{flag}
"""
    (ROOT / "RESULTS_FOR_PAPER.md").write_text(results, encoding="utf-8")


def main() -> None:
    print("Loading ESCO…", flush=True)
    esco = load_esco(ESCO_DB)

    print("Collecting LM (d) items…", flush=True)
    lm_items, lm_meta = collect_d_items_lm(esco)
    lm_dist = dist_summary(lm_items)
    print(json.dumps({"lm_meta": lm_meta, "lm_dist": lm_dist}, indent=2), flush=True)

    print("Running frequency-matched null…", flush=True)
    null = run_null(lm_items, esco)
    print(json.dumps({k: null[k] for k in null if k != "pooled_counts"}, indent=2), flush=True)

    print("Collecting kNN-1 (d) ISCO…", flush=True)
    knn1_items, knn1_meta = collect_d_items_knn(esco)
    knn1_dist = dist_summary(knn1_items)
    print(json.dumps({"knn1_meta": knn1_meta, "knn1_dist": knn1_dist}, indent=2), flush=True)

    print("Soft kNN-k…", flush=True)
    soft = run_soft_knn(esco)

    lm_f1 = 0.302069  # locked Phase1b rp112
    best_k = max(soft["by_k"], key=lambda x: soft["by_k"][x]["exact_f1"]["f1"])
    best_f1 = soft["by_k"][best_k]["exact_f1"]["f1"]
    flag, why = decide_flag(
        lm_dist["pct"]["same_minor"],
        null["same_minor_mean"],
        lm_f1,
        best_f1,
    )
    write_reports(lm_meta, lm_dist, null, knn1_meta, knn1_dist, soft, flag, why, lm_f1)
    print(json.dumps({"flag": flag, "why": why, "best_knn": best_k, "best_f1": best_f1}, indent=2))
    print("Wrote", ROOT / "RESULTS_FOR_PAPER.md")


if __name__ == "__main__":
    main()
