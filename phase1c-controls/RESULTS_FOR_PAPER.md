# RESULTS_FOR_PAPER — SKILL-Bridge Phase 1c (Tier-1 controls)

No new finetune. Phase 1 / Phase 1b locked numbers unchanged.

| System / slice | n | schema% | micro-F1 [CI] | notes |
|----------------|--:|--------:|--------------:|-------|
| Phase1b test LM (locked) | 1287 | 87.9 | 0.302 [0.283, 0.322] | reference |
| Phase1b train LM sample | 1000 | 88.8 | 0.388 [0.371, 0.406] | memorisation probe |
| kNN-1 over train | 1287 | — | 0.181 [0.165, 0.199] | non-circular floor |
| kNN-concept over train | 1287 | — | 0.144 [0.130, 0.159] | concept centroid |
| Zero-shot Qwen3.5-4B | 1287 | 0.0 | 0.000 [0.000, 0.000] | untuned prior |
| R1 lookup | 1287 | 100* | 0.942 [0.929, 0.954] | circular ceiling |

\* R1 emits schema-valid JSON by construction.

## Soft-match sensitivity (does not replace locked exact F1)
- Soft (altLabel / edit≤2) micro-F1 on Phase1b test preds: **0.304595**
- Pred-label mix (primary): see `reports/phase1b_error_taxonomy.md`

## Story verdict: **UNCLEAR**
Train=0.388, test=0.302; pattern not cleanly underfitting or memorising.

## Venue hint: **ARR_OR_WORKSHOP**

## Recommendation
Story is not sharp enough for a clean Squib reframe; prefer an ARR/workshop checklist paper on concept-disjoint evaluation + controls (train=0.388, kNN=0.181, zs=0.000).

Locked at: 2026-12-01T12:20:02.639558+00:00
