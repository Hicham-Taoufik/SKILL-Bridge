#!/usr/bin/env bash
# After train-sample decode finishes: zero-shot decode → score → curve → lock.
set -euo pipefail
ROOT=/home/aphelionx1/SKILL-Bridge/phase1c-controls
P1B=/home/aphelionx1/SKILL-Bridge/phase1b-eval
PY=/home/aphelionx1/venv-vllm-cu130/bin/python
TRAIN_PRED=$ROOT/predictions/train_sample_rp112.jsonl
ZS_PRED=$ROOT/predictions/zeroshot_qwen35_4b_rp112.jsonl
TEST=$P1B/data/ucb_profiles_v2_concept_disjoint_test.jsonl
LOG=$ROOT/runs/phase1c_post_$(date -u +%Y%m%dT%H%M%SZ).log
exec > >(tee -a "$LOG") 2>&1

echo "Waiting for train decode $TRAIN_PRED (1000 rows)..."
while true; do
  if [[ -f "$TRAIN_PRED" ]]; then
    n=$(wc -l < "$TRAIN_PRED")
    if [[ "$n" -ge 1000 ]]; then break; fi
  fi
  sleep 60
done
echo "Train decode complete: $(wc -l < "$TRAIN_PRED") rows"

echo "=== Zero-shot Qwen3.5-4B on Phase1b test ==="
$PY -u $ROOT/scripts/decode_phase1b.py \
  --test "$TEST" \
  --base-model Qwen/Qwen3.5-4B \
  --repetition-penalty 1.12 \
  --out "$ZS_PRED"

echo "=== Score train sample + zero-shot ==="
$PY -u $ROOT/scripts/score_phase1c_slices.py

echo "=== Similarity curve (needs knn sims) ==="
# wait for knn sims if needed
while [[ ! -f $ROOT/baselines/test_to_train_concept_maxsim.npy ]]; do sleep 30; done
$PY -u $ROOT/scripts/f1_vs_similarity.py

echo "=== Lock + RESULTS ==="
$PY -u $ROOT/scripts/write_phase1c_lock.py
echo "DONE $(date -u)"
