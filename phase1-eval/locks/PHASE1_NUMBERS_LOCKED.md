# Phase 1 numbers (locked — 21 Aug 2026)

Source of truth for Paper 1 and Phase A3 reproduce. Do not “improve” these by re-decoding.

**Split:** `ucb_profiles_v2_test.jsonl` only, **n=990**. Gold = synthetic ESCO-templated JSON.  
**F1:** exact match after normalize; combined essential∪optional. Bootstrap B=1000, seed 42.

| Item | Locked value |
|------|----------------|
| Schema valid | **90.0%** (891/990) |
| SKILL-Bridge combined micro F1 | **0.324 [0.311, 0.339]** |
| R1 ESCO occupation→skills F1 | **0.929 [0.919, 0.939]** |
| R2 mE5-base k=45 F1 | **0.097 [0.092, 0.102]** |
| Leakage fingerprint (skill-set) | **94.8%** |
| Leakage exact/near text | **15.2%** |
| EN / FR / AR F1 | 0.342 / 0.313 / 0.318 |
| Δ vs Qwen3.5-4B 3-shot | **+0.317 [0.302, 0.330]** |
| QLoRA r=32 F1 | 0.295 [0.283, 0.309] |
| Essential / optional F1 | 0.352 / 0.159 |

**90.7%** = trainer `mean_token_accuracy`, **not** skill F1. Never call it skill accuracy.

**R1 0.929** is the ontology prior on this leaky split. SKILL-Bridge does **not** beat lookup here.

Artifacts: `reports/structural_990_report.*`, `semantic_f1_990_report.*`, `leakage_990_report.*`, `nlp_baselines_990.md`, `bootstrap_f1_ci_990.*`.
