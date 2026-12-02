# SKILL-Bridge Phase 1b — concept-disjoint evaluation

Separate from locked Phase 1 (Zenodo 90.0% / 0.324 / 94.7%). Do not overwrite Phase 1 artifacts.

## Goal

Retrain and re-decode when whole occupations are held out across languages and input types.

## Layout

- `data/` — concept map, concept-disjoint train/test, split manifest
- `scripts/` — split, train, decode, score, taxonomy, lock
- `predictions/` — rp=1.12, rp=1.0, R1 lookup
- `reports/` — scores, leakage, error taxonomy
- `locks/PHASE1B_CONCEPT_DISJOINT_LOCKED.*` — Phase 1b lock only
- `RESULTS_FOR_PAPER.md` — paper table

## Reproduce

```bash
# 1) split (seed=42)
python3 scripts/build_concept_disjoint_split.py

# 2) train (same hparams as Phase 1)
export ESCO_TRAIN_JSONL=$PWD/data/ucb_profiles_v2_concept_disjoint_train.jsonl
export ESCO_CKPT_DIR=/home/aphelionx1/finetune/checkpoints/skill_bridge_phase1b_concept_disjoint
export ESCO_RUN_NAME=skill-bridge-phase1b-concept-disjoint
/home/aphelionx1/venv-vllm-cu130/bin/python -u scripts/train_phase1b_qlora.py

# 3) decode + score + lock
bash scripts/run_phase1b_after_train.sh
```

## Empty policy

`EMPTY_OR_UNMATCHED` may appear in both splits. Primary F1 excludes that bucket.
