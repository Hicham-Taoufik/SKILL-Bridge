# Secret scan (Phase A2) — 21 Aug 2026

Scanned `release/` for tokens, PEM keys, `RECRUITER_KEY`, `*_KEY.jsonl`, `.env`.

**Result:** clean. Phase 2 recruiter keys were not copied.

False positives: ESCO occupation strings containing “secret” (e.g. secretary of state).
