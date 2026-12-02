# Validation pool check

- Validation rows: **1025** (Phase 1 `ucb_profiles_v2_val.jsonl`).
- Val rows resolved to a concept: **970** (empty 55, unmatched 0); unique concepts: **856**.
- Shared concept ids with Phase 1b test: **134** → **YES**.
- Checkpoint selected using validation metrics that could leak test concepts: **NO**.
- Monitored: train loss / mean_token_accuracy only (no eval_* logs; best_metric=null).

Phase 1b QLoRA used concept-disjoint train only, no validation split in SFTConfig (eval_strategy unset / no eval dataset). Final adapter is last/save_steps checkpoint, not chosen by validation skill F1. Phase 1 original 1025-row val has no concept_id in meta; concepts resolved here with the same title+skill-fingerprint rules as Phase 1b. Shared-concept count is concept-id overlap (not row overlap); Phase 1b training did not use this val pool for model selection.
