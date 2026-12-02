# Phase 1b status

## Done
- Concept map + concept-disjoint split (seed=42, 15% concepts)
- Concept leakage nonempty = **0**
- Pretrain leakage: fingerprint overlap nonempty = **0.23%** (3/1287 rows; one rental occupation whose capped skill set matches other rental occupations in train)
- Exact text overlap = 11.36% (mostly template-ish / empty-adjacent; not concept leakage)
- R1 shared-source on Phase1b test (nonempty): micro-F1 **0.942** [cluster CI 0.929, 0.954], schema 100% by construction
- QLoRA training launched: `skill-bridge-phase1b-concept-disjoint` → `/home/aphelionx1/finetune/checkpoints/skill_bridge_phase1b_concept_disjoint` (964 steps, ~5–6 h)
- Post-train watcher waiting to decode rp=1.12 + rp=1.0, score, taxonomy, lock

## Not done yet
- Model decode / schema% / micro-F1 for Phase1b
- Error taxonomy on frozen preds
- `locks/PHASE1B_CONCEPT_DISJOINT_LOCKED.*` and final `RESULTS_FOR_PAPER.md`

## Phase 1 untouched
Locked Phase 1 artifacts and Zenodo numbers were not modified.
