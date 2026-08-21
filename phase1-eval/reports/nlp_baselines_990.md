# NLP baselines pack — Phase 1 (990 v2 synthetic)

**Updated:** 2026-08-20 (QLoRA r=32 eval complete)

## Headline table (combined micro F1, exact normalize)

| Method | Schema % | Micro F1 [95% CI] | Notes |
|--------|---------:|-------------------|-------|
| **R1 ESCO occupation→skills** | 100* | **0.929 [0.919, 0.939]** | Ontology prior |
| **SKILL-Bridge (QLoRA r=64)** | **90.0** | **0.324 [0.311, 0.339]** | Generative JSON |
| QLoRA r=32 (same recipe) | 89.8 | **0.295 [0.283, 0.309]** | Rank ablation |
| R2 dense retrieve (mE5-base, k=45) | 100* | 0.097 [0.092, 0.102] | Top-k EN skills |
| Qwen3.5-4B 3-shot / 0-shot | 5.9 / 0.0 | 0.007 / 0.000 | Untuned same family |
| Qwen3-4B 3-shot / 0-shot | 39.0 / 0.0 | 0.011 / 0.000 | Other 4B family |

\*Schema 100% by construction.

**Δ SKILL-Bridge − r=32:** +0.029 F1; 95% CIs do not overlap → r=64 is a small but stable gain, not noise.

**Δ SKILL-Bridge − best untuned Qwen3.5 (3-shot):** +0.317 [0.302, 0.330].

## PEFT ablation (r=32 vs r=64)

Same data, 2 epochs, 1016 steps, 4-bit NF4, assistant-only loss, α=2r.

| | r=64 | r=32 |
|--|------|------|
| Train wall clock | 5 h 39 m | 5 h 31 m |
| Mean train loss | 0.702 | 0.833 |
| Late token acc | ~90.7% | ~87.4% |
| Schema % (990) | 90.0 | 89.8 |
| Micro F1 [95% CI] | **0.324 [0.311, 0.339]** | **0.295 [0.283, 0.309]** |

Paper wording: 4-bit QLoRA r=64 is an efficiency/quality choice, not magic. Schema is essentially tied; skill-set F1 is modestly higher at r=64.

## Artifacts

- r=32 adapter: `~/finetune/checkpoints/esco_ucb_profiles_qlora_v2_r32`
- r=32 merged: `~/finetune/checkpoints/skill_bridge_r32_merged`
- Predictions: `predictions/baseline_qlora_r32_zero_shot_990.jsonl`
- Score: `reports/score_qlora_r32.json`

## Honest limitation

These numbers are on **leaky synthetic** gold. R1 (0.93) still dominates. Authentic vacancy gold (Phase 2) remains required for OOD claims.
