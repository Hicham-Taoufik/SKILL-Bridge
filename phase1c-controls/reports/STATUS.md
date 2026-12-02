# Phase 1c status

## Done
- Train sample N=1000 stratified (seed=42)
- kNN-over-train (me5-base): knn1 F1=0.181 [0.165, 0.199]; knn-concept F1=0.144
- Error taxonomy on frozen Phase1b rp=1.12 preds: soft F1=0.305 vs exact 0.302; many other-occupation ESCO preds
- F1 vs train-similarity curve written

## Running
- Train-sample decode with Phase1b adapter (rp=1.12)
- Watcher will then run zero-shot Qwen3.5-4B on 1287 test rows → score → lock

## Unchanged
- Phase 1 / Phase 1b locks untouched
