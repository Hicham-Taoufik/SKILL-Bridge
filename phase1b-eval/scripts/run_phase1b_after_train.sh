#!/usr/bin/env bash
# Wait for Phase-1b training marker, then decode (rp=1.12 + 1.0), score, taxonomy, lock.
set -euo pipefail
ROOT=/home/aphelionx1/SKILL-Bridge/phase1b-eval
CKPT=/home/aphelionx1/finetune/checkpoints/skill_bridge_phase1b_concept_disjoint
PY=/home/aphelionx1/venv-vllm-cu130/bin/python
TEST=$ROOT/data/ucb_profiles_v2_concept_disjoint_test.jsonl
TRAIN=$ROOT/data/ucb_profiles_v2_concept_disjoint_train.jsonl
MARKER=$CKPT/training_complete.marker
LOG=$ROOT/runs/posttrain_$(date -u +%Y%m%dT%H%M%SZ).log
exec > >(tee -a "$LOG") 2>&1

echo "Waiting for $MARKER ..."
while [[ ! -f "$MARKER" ]]; do sleep 60; done
echo "Training complete at $(date -u)"
cat "$MARKER"

PRED112=$ROOT/predictions/phase1b_rp112.jsonl
PRED100=$ROOT/predictions/phase1b_rp100.jsonl

echo "=== Decode rp=1.12 ==="
$PY -u $ROOT/scripts/decode_phase1b.py \
  --test "$TEST" \
  --base-model Qwen/Qwen3.5-4B \
  --adapter "$CKPT" \
  --repetition-penalty 1.12 \
  --out "$PRED112"

echo "=== Decode rp=1.0 ==="
$PY -u $ROOT/scripts/decode_phase1b.py \
  --test "$TEST" \
  --base-model Qwen/Qwen3.5-4B \
  --adapter "$CKPT" \
  --repetition-penalty 1.0 \
  --out "$PRED100"

echo "=== Score rp=1.12 ==="
$PY -u $ROOT/scripts/score_phase1b.py \
  --pred "$PRED112" --gold "$TEST" --train "$TRAIN" \
  --name phase1b_rp112 --write-r1 --out-dir "$ROOT/reports"

echo "=== Score rp=1.0 ==="
$PY -u $ROOT/scripts/score_phase1b.py \
  --pred "$PRED100" --gold "$TEST" --train "$TRAIN" \
  --name phase1b_rp100 --out-dir "$ROOT/reports"

echo "=== Error taxonomy ==="
$PY -u $ROOT/scripts/error_taxonomy_phase1b.py \
  --pred "$PRED112" --gold "$TEST" --name phase1b_rp112
$PY -u $ROOT/scripts/error_taxonomy_phase1b.py \
  --pred "$PRED100" --gold "$TEST" --name phase1b_rp100

echo "=== Lock + RESULTS_FOR_PAPER ==="
$PY -u $ROOT/scripts/write_phase1b_lock.py

echo "DONE $(date -u)"
