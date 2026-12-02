# RESULTS_FOR_PAPER — SKILL-Bridge Phase 1e (ISCO null + soft kNN)

No train / no re-decode. Prior locked F1 numbers unchanged.

## Table 3 — ISCO neighbourhood of bucket (d)

Denominator: LM (d) multiset tokens on Phase1b nonempty test (**n=24814**).  
Unmapped: **174**. Rule: closest ISCO among all witnesses vs fixed query occupation.  
(d) with >10 witnesses: **81.26%**.

| Distance | LM % (n) | Freq-matched null % | kNN-1 (d) % (n) |
|----------|---------:|--------------------:|----------------:|
| same_minor | 60.10 (14914) | 18.71 ± 0.17 | 37.14 (14490) |
| same_major | 28.38 (7042) | 47.79 | 37.44 (14609) |
| unrelated | 10.82 (2684) | 33.50 | 25.42 (9920) |
| unknown | 0.70 (174) | 0.00 | 0.00 (0) |

LM − null same-minor: **41.39** pp.

## Soft kNN-k (e5, length-matched to per-row LM |pred|)

| k | micro-F1 | P | R |
|--:|---------:|--:|--:|
| 5 | 0.177 | 0.176 | 0.178 |
| 10 | 0.196 | 0.194 | 0.197 |
| 20 | 0.199 | 0.198 | 0.200 |

LM Phase1b test F1 (locked): **0.302**. Best soft kNN: **k20** F1=0.199.

Length policy: Per-row N = |LM predicted skill set| on that test row (rp=1.12); fallback median=35 if empty pred.

Why: LM same-minor=60.10 null=18.71 (Δ=41.39); LM F1=0.302 best kNN-k F1=0.199 (Δ=0.103)

Locked at: 2026-12-01T20:59:13.971873+00:00

CL_SUBMIT
