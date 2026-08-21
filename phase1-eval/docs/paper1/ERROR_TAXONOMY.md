# Error taxonomy (Phase B2) — paste into Paper 1 Results/Analysis

**Source:** frozen SKILL-Bridge preds, n=990. Script: `scripts/error_diagnostics.py`.  
**Locked F1 unchanged.** This section is the analytic contribution, not a new score.

## Three failure families

On 990 rows the model is not “mostly wrong JSON.” Structural mass is **count drift and extra tokens**, not collapse of the schema:

| Family | n | % of 990 | What it is |
|--------|--:|--------:|------------|
| **Syntax** | **91** | 9.2 | Invalid JSON → empty pred in F1 (locked “91 empty”) |
| of which extra data after a first object | 84 | 8.5 | Second JSON / trailing junk (`Extra data`) |
| of which truncated / malformed | 5 | 0.5 | Unterminated string / missing delimiter |
| of which control characters | 2 | 0.2 | Illegal chars in strings |
| **Schema** (JSON parses, Pydantic fails) | **8** | 0.8 | Mostly empty `resolved_title`; **all 8 are `degree`** |
| **Count mismatch** (schema_ok, `metrics.*_count` ≠ list length) | **190** | 19.2 | JSON is valid; bookkeeping fields lie |
| **Structurally OK** | **701** | 70.8 | Parse + schema + counts |

Syntax is **not** primarily truncation at 1536 tokens (only 5 likely truncations). The dominant syntax bug is **failure to stop after one object** (84/91). Degree prompts concentrate the rare truncations and all 8 schema fails (long ESCO lists).

## Semantic: optional-skill collapse

Exact-set F1 on the same 990 (failed parse = empty):

| Slice | Micro F1 |
|-------|----------|
| Essential | **0.352** |
| Optional | **0.159** |
| Combined (locked primary) | **0.324** |

Optional is not “forgotten lists”: mean predicted optional labels **18.9** vs gold **15.7**. The error is **partitioning**. On **541/990** rows, at least one gold *optional* label appears in the model’s *essential* list. Combined F1 therefore mixes a moderately recovered essential set with a scrambled optional set. Reporting essential-only 0.352 without optional 0.159 would overstate skill-set fidelity.

Among parse_ok (n=899), combined F1 rises only to 0.339 — most of the 0.324 gap vs R1 (0.929) is **wrong labels on valid JSON**, not the 91 parse fails.

## Paper wording (use this)

> Schema validity (90.0%) overstates usable structure: 19.2% of rows have inconsistent count fields, and 8.5% emit extra JSON after a well-formed prefix. Skill-set error is concentrated in **optional** skills (F1 0.159 vs 0.352 essential), including systematic promotion of gold optional labels into essential. JSON syntax failures (9.2%) are mostly **stop-token / single-object** failures, not length truncation.

Do **not** call 90.7% skill accuracy. Do **not** treat `needs_review` as calibrated.
