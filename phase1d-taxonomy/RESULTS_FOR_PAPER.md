# RESULTS_FOR_PAPER — SKILL-Bridge Phase 1d (taxonomy reference points)

No training / no re-decode. Phase 1 / 1b / 1c locked F1 numbers unchanged.

## 6×3 predicted-label taxonomy (% of multiset mass)

| Bucket | LM test | kNN-1 | LM train |
|--------|--------:|------:|---------:|
| (a) exact gold | 24.92 | 18.03 | 34.35 |
| (b) field swap | 6.52 | 0.00 | 6.90 |
| (c) same-occ uncapped | 1.63 | 0.82 | 1.63 |
| (d) other-occ ESCO | 56.34 | 81.15 | 48.24 |
| (e) alt / near | 0.17 | 0.00 | 0.21 |
| (f) not ESCO | 10.42 | 0.00 | 8.67 |

## Exact P/R/F1 (recomputed) and (c)-credited F1

| System | P | R | F1 | F1 if (c) TP |
|--------|--:|--:|---:|-------------:|
| LM test | 0.314 | 0.291 | 0.302 | 0.315 |
| kNN-1 | 0.180 | 0.182 | 0.181 | 0.189 |
| LM train | 0.412 | 0.367 | 0.388 | 0.401 |

- Bucket (b) is TP under essential∪optional F1: **yes**.
- Taxonomy uses **multisets**; scorer uses **sets**.

## Bucket (d) summary (LM test)

- Mass in 1-NN train concept gold: **10.32%**
- ISCO: same minor **60.1%** · same major **28.38%** · unrelated **10.82%**

## Phase 1 nonempty fingerprint

- **890/990 = 89.9%** (excludes empty↔empty from the 94.8% all-row figure)

## Validation pool

- Shared concepts with Phase 1b test: **YES (134)**
- Checkpoint selected on val metrics that could leak test concepts: **NO** (train loss / mean_token_accuracy only (no eval_* logs; best_metric=null))

## Venue hint: **CL_SQUIB_AFTER_REFRAME**

Why: LM test (d)=56.34%; kNN (d)=81.15%; train LM (d)=48.24%; LM (d) in 1-NN gold=10.32%; LM (d) same ISCO minor=60.1%

Locked at: 2026-12-01T12:52:08.590407+00:00

SOFT_NN_BORROWING
