#!/usr/bin/env python3
"""Write Phase 1c lock + RESULTS_FOR_PAPER.md."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def fmt_ci(f1, ci):
    return f"{f1:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]"


def main() -> None:
    slices = json.loads((ROOT / "reports" / "phase1c_slice_scores.json").read_text())
    knn = json.loads((ROOT / "baselines" / "knn_score.json").read_text())
    tax = json.loads((ROOT / "reports" / "phase1b_error_taxonomy.json").read_text())
    train_m = json.loads((ROOT / "data" / "train_sample_1000_manifest.json").read_text())

    tr = slices["train_sample_rp112"]
    zs = slices["zeroshot_qwen35_4b_rp112"]
    knn1 = knn["knn1"]
    knnc = knn["knn_concept"]

    train_f1 = tr["micro_f1"]
    test_f1 = 0.302069

    if abs(train_f1 - test_f1) < 0.08 and train_f1 < 0.45:
        verdict = "UNDERFIT"
        venue = "CL_SQUIB_PLAUSIBLE_AFTER_REFRAME"
        verdict_why = (
            f"Train sample F1 ({train_f1:.3f}) ≈ test F1 ({test_f1:.3f}); "
            "model does not appear to store the occupation→skill table."
        )
    elif train_f1 >= 0.75 and test_f1 < 0.45:
        verdict = "SURFACE_MEM"
        venue = "CL_SQUIB_PLAUSIBLE_AFTER_REFRAME"
        verdict_why = (
            f"Train F1 high ({train_f1:.3f}) while held-out concept test stays ~{test_f1:.3f}; "
            "surface memorisation with weak concept transfer."
        )
    elif 0.45 <= train_f1 < 0.75:
        verdict = "PARTIAL"
        venue = "ARR_OR_WORKSHOP"
        verdict_why = (
            f"Train F1 mid-range ({train_f1:.3f}) vs test {test_f1:.3f}; partial store."
        )
    else:
        verdict = "UNCLEAR"
        venue = "ARR_OR_WORKSHOP"
        verdict_why = (
            f"Train={train_f1:.3f}, test={test_f1:.3f}; pattern not cleanly underfitting or memorising."
        )

    lock = {
        "name": "PHASE1C_CONTROLS",
        "locked_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "LOCKED_PHASE1C_ONLY — does not change Phase 1 or Phase 1b numbers",
        "phase1b_reference_unchanged": {
            "test_rp112_micro_f1": 0.302069,
            "test_rp100_micro_f1": 0.310848,
            "r1_micro_f1": 0.941978,
            "fingerprint_overlap_nonempty_pct": 0.23,
            "schema_pct_rp112": 87.86,
        },
        "train_sample": {
            "manifest": train_m,
            "pred": str(ROOT / "predictions" / "train_sample_rp112.jsonl"),
            "score": tr,
            "decode": {
                "adapter": "/home/aphelionx1/finetune/checkpoints/skill_bridge_phase1b_concept_disjoint",
                "repetition_penalty": 1.12,
                "max_new_tokens": 1536,
                "enable_thinking": False,
                "json_prefix": True,
            },
        },
        "knn_over_train": knn,
        "zeroshot": zs,
        "error_taxonomy": {
            "path": str(ROOT / "reports" / "phase1b_error_taxonomy.json"),
            "soft_alt_edit_micro_f1": tax.get("soft_alt_edit_micro_f1"),
            "pred_label_bucket_pct": tax.get("pred_label_bucket_pct"),
            "field_swap_rows": tax.get("field_swap_rows"),
        },
        "story_verdict": verdict,
        "story_verdict_why": verdict_why,
        "venue_hint": venue,
    }
    (ROOT / "locks").mkdir(parents=True, exist_ok=True)
    (ROOT / "locks" / "PHASE1C_CONTROLS_LOCKED.json").write_text(
        json.dumps(lock, indent=2), encoding="utf-8"
    )

    paper = f"""# RESULTS_FOR_PAPER — SKILL-Bridge Phase 1c (Tier-1 controls)

No new finetune. Phase 1 / Phase 1b locked numbers unchanged.

| System / slice | n | schema% | micro-F1 [CI] | notes |
|----------------|--:|--------:|--------------:|-------|
| Phase1b test LM (locked) | 1287 | 87.9 | 0.302 [0.283, 0.322] | reference |
| Phase1b train LM sample | {tr['n_scored']} | {tr['schema_pct']} | {fmt_ci(tr['micro_f1'], tr['bootstrap_cluster']['ci95'])} | memorisation probe |
| kNN-1 over train | {knn['n_test_scored']} | — | {fmt_ci(knn1['micro_f1'], knn1['bootstrap_cluster']['ci95'])} | non-circular floor |
| kNN-concept over train | {knn['n_test_scored']} | — | {fmt_ci(knnc['micro_f1'], knnc['bootstrap_cluster']['ci95'])} | concept centroid |
| Zero-shot Qwen3.5-4B | {zs['n_scored']} | {zs['schema_pct']} | {fmt_ci(zs['micro_f1'], zs['bootstrap_cluster']['ci95'])} | untuned prior |
| R1 lookup | 1287 | 100* | 0.942 [0.929, 0.954] | circular ceiling |

\\* R1 emits schema-valid JSON by construction.

## Soft-match sensitivity (does not replace locked exact F1)
- Soft (altLabel / edit≤2) micro-F1 on Phase1b test preds: **{tax.get('soft_alt_edit_micro_f1')}**
- Pred-label mix (primary): see `reports/phase1b_error_taxonomy.md`

## Story verdict: **{verdict}**
{verdict_why}

## Venue hint: **{venue}**

## Recommendation
"""
    if verdict in ("UNDERFIT", "SURFACE_MEM"):
        paper += (
            "Reframe the Squib around Phase 1 **leakage that does not inflate** "
            "(hash-split FP 94.7% with F1 0.324) plus Phase 1b confirmation that "
            "held-out occupations stay ~0.30 — not a retrieval bakeoff against R1.\n"
        )
    else:
        paper += (
            "Story is not sharp enough for a clean Squib reframe; prefer an ARR/workshop "
            "checklist paper on concept-disjoint evaluation + controls "
            f"(train={train_f1:.3f}, kNN={knn1['micro_f1']:.3f}, zs={zs['micro_f1']:.3f}).\n"
        )

    paper += f"\nLocked at: {lock['locked_at_utc']}\n"
    (ROOT / "RESULTS_FOR_PAPER.md").write_text(paper, encoding="utf-8")
    print(paper)


if __name__ == "__main__":
    main()
