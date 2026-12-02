# PHASE1B_CONCEPT_DISJOINT_LOCKED

**Status:** Phase 1b numbers only. Does **not** replace Phase 1 / Zenodo (90.0% / 0.324 / 94.7%).

## Split
- seed=42, test_concept_frac=0.15
- concepts train/test/total nonempty: 2578 / 455 / 3033
- concept leakage (nonempty): **0**
- rows train/test: 7707 / 1400
- empty policy: EMPTY_OR_UNMATCHED may appear in BOTH train and test (split by hash of input text at test_concept_frac). Primary Phase-1b F1 MUST exclude EMPTY_OR_UNMATCHED rows.

## Train
- run: `skill-bridge-phase1b-concept-disjoint`
- adapter: `/home/aphelionx1/finetune/checkpoints/skill_bridge_phase1b_concept_disjoint`
- micro=2 × accum=8 × gpu=1 → effective **16**
- LoRA r=64 α=128, epochs=2, lr=0.0001

## Decode
- greedy, max_new_tokens=1536, enable_thinking=false, json_prefix=true
- primary rp=1.12; ablation rp=1.0

## Headline (primary = nonempty concepts only)

| Setting | n_rows (n_scored) | schema% | micro-F1 [cluster CI] | fingerprint overlap | notes |
|---------|-------------------:|--------:|----------------------:|--------------------:|-------|
| Phase1 locked (hash split) | 990 | 90.0 | 0.324 | 94.7% | reference only |
| Phase1b concept-disjoint rp=1.12 | 1400 (1287) | 87.86 | 0.302 [0.283, 0.322] | 0.23% | primary |
| Phase1b concept-disjoint rp=1.0 | 1400 (1287) | 88.0 | 0.311 [0.290, 0.332] | 0.23% | ablation |
| R1 on Phase1b test | 1400 (1287) | 100* | 0.942 [0.929, 0.954] | — | shared-source |

Locked at: 2026-12-01T03:20:56.126965+00:00
