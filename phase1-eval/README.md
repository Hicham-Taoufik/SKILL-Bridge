# SKILL-Bridge Phase 1 — evaluation release

Frozen **synthetic** v2 test (n=990). Not authentic job-ad gold. Not a hiring system.

## Reproduce locked headlines (no GPU)

```bash
python3 scripts/reproduce_locked.py
# or: bash reproduce.sh
```

Must match `locks/PHASE1_NUMBERS_LOCKED.md`:

| Item | Value |
|------|-------|
| Schema | **90.0%** |
| SKILL-Bridge micro F1 | **0.324** |
| R1 ESCO lookup F1 | **0.929** |
| R2 dense F1 | **0.097** |
| Skill-set fingerprint leakage | **94.8%** |

This **re-scores frozen predictions**. It does not re-decode Qwen. Re-decoding is not the lock.

**SKILL-Bridge does not beat ESCO lookup (R1 0.929) on this leaky split.**  
**90.7% is trainer token accuracy, not skill F1.**

## Pack contents

| Path | What |
|------|------|
| `data/` | v2 train (leakage) + test gold ChatML |
| `predictions/` | SKILL-Bridge, R1, R2 JSONL |
| `scripts/` | F1 + reproduce |
| `prompts/` | UCB system prompt + 3-shot exemplars |
| `configs/decode_protocol.json` | temp=0, JSON-prefix, 1536 tokens |
| `locks/` | Paper 1 numbers |
| `docs/MODEL_CARD.md` | Honest Hub card draft (not auto-pushed) |

Weights: Hub [`hicham-taoufik/SKILL-Bridge`](https://huggingface.co/hicham-taoufik/SKILL-Bridge) or local merge (not in this tarball).

## Excluded on purpose

Recruiter keys, Phase 2 worksheets, credentials, model shards, GPU decode logs.

## License

Code: Apache-2.0. ESCO labels: EU ESCO. Gold is author-generated synthetic JSON.
