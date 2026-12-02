# RESULTS_FOR_PAPER — SKILL-Bridge Phase 1b (concept-disjoint)

Phase 1b is a **separate** evaluation. It does not replace the locked Phase 1 hash-split numbers (Zenodo: schema 90.0%, micro-F1 0.324, fingerprint 94.7%).

| Setting | n | schema% | micro-F1 [CI] | fingerprint overlap | notes |
|---------|--:|--------:|--------------:|--------------------:|-------|
| Phase1 locked (hash split) | 990 | 90.0 | 0.324 | 94.7% | reference only |
| Phase1b concept-disjoint rp=1.12 | 1400 (scored 1287) | 87.86 | 0.302 [0.283, 0.322] | 0.23% | primary |
| Phase1b concept-disjoint rp=1.0 | 1400 (scored 1287) | 88.0 | 0.311 [0.290, 0.332] | 0.23% | ablation |
| R1 on Phase1b test | 1400 (scored 1287) | 100* | 0.942 [0.929, 0.954] | — | shared-source |

\* R1 emits schema-valid JSON by construction.

**Reading:** concept leakage across train/test = 0 by construction. Fingerprint overlap on nonempty concepts = 0.23%. Micro-F1 uses exact match after normalize on essential∪optional; CI is **concept-cluster** bootstrap (B=1000, seed=42). Empty/unmatched bucket excluded from primary F1.

**Paths:** `SKILL-Bridge/phase1b-eval/` (split, preds, scores, locks). Adapter: `/home/aphelionx1/finetune/checkpoints/skill_bridge_phase1b_concept_disjoint`.
