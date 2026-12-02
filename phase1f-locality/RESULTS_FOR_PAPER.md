# RESULTS_FOR_PAPER — SKILL-Bridge Phase 1f (locality rates)

No retrain / no re-decode. Uses Phase 1e soft kNN-20 preds + Phase 1c train LM sample.

## Same-minor rates (bucket d; closest-ISCO witness rule)

| System | n_(d) | same_minor % (n) | same_major % | unrelated % | unknown % |
|--------|------:|-----------------:|-------------:|------------:|----------:|
| LM Phase1b test (1e) | 24814 | **60.10** (14913) | 28.38 | 10.82 | 0.70 |
| Soft kNN-20 | 38214 | **42.07** (16078) | 42.36 | 15.56 | 0.00 |
| LM train sample | 15965 | **63.44** (10128) | 25.57 | 10.32 | 0.68 |

Freq-matched null (Phase 1e LM): same_minor **18.71%**.  
Soft kNN-20 freq-matched null: same_minor **24.86 ± 0.12%**.

- Soft kNN-20 − LM same-minor: **-18.03** pp  
- Train − LM test same-minor: **3.34** pp  
- Soft kNN-20 − its null: **17.21** pp

## Fingerprint denominators (Phase 1 frozen split)

- `938/990` is the all-row fingerprint overlap including empty↔empty matches (938/990 recomputed).
- `890/990` is the count of nonempty fingerprint matches over all 990 test rows (empty↔empty excluded from the numerator; not restricted to nonempty-gold denom).

## Decision note

LM test same-minor=60.10%; soft kNN-20=42.07%; LM train sample=63.44%; soft kNN lower but train≈test locality

Locked at: 2026-12-01T21:32:32.514744+00:00

HELD_OUT_WEAK
