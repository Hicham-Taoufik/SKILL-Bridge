#!/usr/bin/env python3
"""Write Phase-1b lock files + RESULTS_FOR_PAPER.md from scored reports."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    split = json.loads((ROOT / "data" / "split_manifest.json").read_text())
    train_cfg = json.loads((ROOT / "runs" / "train_config.json").read_text())
    s112 = json.loads((ROOT / "reports" / "score_phase1b_rp112.json").read_text())
    s100 = json.loads((ROOT / "reports" / "score_phase1b_rp100.json").read_text())
    r1 = s112.get("r1") or {}
    r1_score = (r1.get("score_nonempty") or {})
    leak = s112.get("leakage") or {}

    p112 = s112["primary_nonempty_concepts"]
    p100 = s100["primary_nonempty_concepts"]

    def fmt_ci(block):
        boot = block.get("bootstrap_cluster") or block.get("bootstrap_row") or {}
        ci = boot.get("ci95") or [None, None]
        return f"{block['micro_f1']:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]"

    # Prefer cluster CI in table
    def table_f1(block):
        ci = (block.get("bootstrap_cluster") or {}).get("ci95") or [0, 0]
        return f"{block['micro_f1']:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]"

    fp_pct = (leak.get("skill_fingerprint_overlap_nonempty_concepts") or {}).get("pct")
    n_test = split["test"]["n_rows"]
    n_primary = p112["n_scored"]

    lock = {
        "name": "PHASE1B_CONCEPT_DISJOINT",
        "locked_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "LOCKED_PHASE1B_ONLY — does not replace Phase 1 Zenodo numbers",
        "split": {
            "seed": split["seed"],
            "test_concept_frac": split["test_concept_frac"],
            "empty_policy": split["empty_policy"],
            "n_full_rows": split["n_full_rows"],
            "n_concepts_train": split["n_concepts_train"],
            "n_concepts_test": split["n_concepts_test"],
            "concept_leakage_nonempty": split["concept_leakage_nonempty"],
            "train_rows": split["train"]["n_rows"],
            "test_rows": split["test"]["n_rows"],
            "paths": split["paths"],
        },
        "train": train_cfg,
        "adapter_path": train_cfg["ckpt_dir"],
        "decode": {
            "temperature": 0.0,
            "do_sample": False,
            "max_new_tokens": 1536,
            "enable_thinking": False,
            "json_prefix": True,
            "primary_repetition_penalty": 1.12,
            "ablation_repetition_penalty": 1.0,
        },
        "primary_rp112": {
            "n_test_rows": n_test,
            "n_scored_nonempty": n_primary,
            "schema_pct_all_rows": p112["schema_pct_all_rows"],
            "micro_f1": p112["micro_f1"],
            "bootstrap_row": p112["bootstrap_row"],
            "bootstrap_cluster": p112["bootstrap_cluster"],
            "pred": s112["pred"],
        },
        "ablation_rp100": {
            "n_scored_nonempty": p100["n_scored"],
            "schema_pct_all_rows": p100["schema_pct_all_rows"],
            "micro_f1": p100["micro_f1"],
            "bootstrap_row": p100["bootstrap_row"],
            "bootstrap_cluster": p100["bootstrap_cluster"],
            "pred": s100["pred"],
        },
        "r1_shared_source": {
            "schema_pct_note": "100% by construction",
            "micro_f1": r1_score.get("micro_f1"),
            "bootstrap_cluster": r1_score.get("bootstrap_cluster"),
            "label": "circular vs synthetic gold",
        },
        "leakage": leak,
        "phase1_reference_only": {
            "n": 990,
            "schema_pct": 90.0,
            "micro_f1": 0.324,
            "fingerprint_overlap_pct": 94.7,
            "note": "hash split; NOT replaced by Phase 1b",
        },
    }

    (ROOT / "locks").mkdir(parents=True, exist_ok=True)
    (ROOT / "locks" / "PHASE1B_CONCEPT_DISJOINT_LOCKED.json").write_text(
        json.dumps(lock, indent=2), encoding="utf-8"
    )

    md = f"""# PHASE1B_CONCEPT_DISJOINT_LOCKED

**Status:** Phase 1b numbers only. Does **not** replace Phase 1 / Zenodo (90.0% / 0.324 / 94.7%).

## Split
- seed={split['seed']}, test_concept_frac={split['test_concept_frac']}
- concepts train/test/total nonempty: {split['n_concepts_train']} / {split['n_concepts_test']} / {split['n_concepts_total_nonempty']}
- concept leakage (nonempty): **{split['concept_leakage_nonempty']}**
- rows train/test: {split['train']['n_rows']} / {split['test']['n_rows']}
- empty policy: {split['empty_policy']}

## Train
- run: `{train_cfg['run_name']}`
- adapter: `{train_cfg['ckpt_dir']}`
- micro={train_cfg['per_device_train_batch_size']} × accum={train_cfg['gradient_accumulation_steps']} × gpu={train_cfg['n_gpu']} → effective **{train_cfg['effective_batch']}**
- LoRA r={train_cfg['lora_r']} α={train_cfg['lora_alpha']}, epochs={train_cfg['max_epochs']}, lr={train_cfg['lr']}

## Decode
- greedy, max_new_tokens=1536, enable_thinking=false, json_prefix=true
- primary rp=1.12; ablation rp=1.0

## Headline (primary = nonempty concepts only)

| Setting | n_rows (n_scored) | schema% | micro-F1 [cluster CI] | fingerprint overlap | notes |
|---------|-------------------:|--------:|----------------------:|--------------------:|-------|
| Phase1 locked (hash split) | 990 | 90.0 | 0.324 | 94.7% | reference only |
| Phase1b concept-disjoint rp=1.12 | {n_test} ({n_primary}) | {p112['schema_pct_all_rows']} | {table_f1(p112)} | {fp_pct}% | primary |
| Phase1b concept-disjoint rp=1.0 | {n_test} ({p100['n_scored']}) | {p100['schema_pct_all_rows']} | {table_f1(p100)} | {fp_pct}% | ablation |
| R1 on Phase1b test | {n_test} ({r1_score.get('n_scored')}) | 100* | {table_f1(r1_score) if r1_score else 'n/a'} | — | shared-source |

Locked at: {lock['locked_at_utc']}
"""
    (ROOT / "locks" / "PHASE1B_CONCEPT_DISJOINT_LOCKED.md").write_text(md, encoding="utf-8")

    paper = f"""# RESULTS_FOR_PAPER — SKILL-Bridge Phase 1b (concept-disjoint)

Phase 1b is a **separate** evaluation. It does not replace the locked Phase 1 hash-split numbers (Zenodo: schema 90.0%, micro-F1 0.324, fingerprint 94.7%).

| Setting | n | schema% | micro-F1 [CI] | fingerprint overlap | notes |
|---------|--:|--------:|--------------:|--------------------:|-------|
| Phase1 locked (hash split) | 990 | 90.0 | 0.324 | 94.7% | reference only |
| Phase1b concept-disjoint rp=1.12 | {n_test} (scored {n_primary}) | {p112['schema_pct_all_rows']} | {table_f1(p112)} | {fp_pct}% | primary |
| Phase1b concept-disjoint rp=1.0 | {n_test} (scored {p100['n_scored']}) | {p100['schema_pct_all_rows']} | {table_f1(p100)} | {fp_pct}% | ablation |
| R1 on Phase1b test | {n_test} (scored {r1_score.get('n_scored')}) | 100* | {table_f1(r1_score) if r1_score else 'n/a'} | — | shared-source |

\\* R1 emits schema-valid JSON by construction.

**Reading:** concept leakage across train/test = 0 by construction. Fingerprint overlap on nonempty concepts = {fp_pct}%. Micro-F1 uses exact match after normalize on essential∪optional; CI is **concept-cluster** bootstrap (B=1000, seed=42). Empty/unmatched bucket excluded from primary F1.

**Paths:** `SKILL-Bridge/phase1b-eval/` (split, preds, scores, locks). Adapter: `{train_cfg['ckpt_dir']}`.
"""
    (ROOT / "RESULTS_FOR_PAPER.md").write_text(paper, encoding="utf-8")
    print(paper)


if __name__ == "__main__":
    main()
