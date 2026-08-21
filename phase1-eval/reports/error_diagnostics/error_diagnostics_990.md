# Error diagnostics (B1) — n=990 frozen SKILL-Bridge preds

JSON parse fail **91** (locked empty-pred count). Breakdown: extra-data 84 · truncated/malformed 5 · control char 2. Schema-invalid after parse: **8** (all `degree`). Count mismatch with schema_ok: **190**. Fully structurally OK: **701**.

Optional micro F1 **0.1588** vs essential **0.3522**. Gold optional labels appear in predicted essential on **541** rows. Mean |optional|: gold 15.73 vs pred 18.85 (mis-partition, not empty optional).

CSV: `error_diagnostics_990.csv`.
