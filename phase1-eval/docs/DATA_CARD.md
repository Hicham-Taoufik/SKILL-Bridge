# Data card — ucb_profiles v2 (Phase 1)

| | |
|--|--|
| Task | Title/occupation/degree/module → ESCO **skill labels** (JSON, no URIs) |
| Gold | **Synthetic** ESCO-templated ProfileOutput |
| Train / val / test | 8117 / 1025 / 990 |
| Languages | EN, FR, AR |
| Leakage | **94.8%** test skill-set fingerprints overlap train; **15.2%** exact/near text |

**Do not** treat test F1 as authentic vacancy extraction. Val split is not in this pack (not required for locked 990 scores).

Phase 2 authentic USAJOBS gold is **not** included (empty skills / humans later).
