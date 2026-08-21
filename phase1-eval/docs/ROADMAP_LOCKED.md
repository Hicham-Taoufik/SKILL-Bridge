# SKILL-Bridge roadmap (locked — 21 Aug 2026)

**Goal:** honest Paper 1 (Squib/workshop) + path to Q1 Article (Paper 2) after authentic gold.  
**Hiring:** paused until Phase E.  
**Venue:** Cambridge *Natural Language Processing* (Open Equity / Morocco). Article only for Paper 2.

---

## North star

| Paper | Vehicle | Evidence required |
|-------|---------|-------------------|
| **Paper 1** | Squib (or LNCS if already the same story) | Synthetic Phase 1 + leakage + error analysis + public artifacts |
| **Paper 2** | Cambridge **Article** (Q1 path) | Dual-annotated authentic job text; start **EN** (USAJOBS); FR/AR later for trilingual claim |

Do **not** submit a Cambridge Article on synthetic-only results. Do **not** claim trilingual authentic from EN federal ads.

---

## Phase A — Reproduce & release (Week 1) ← start here

**Owner:** you + DGX `SKILL-Bridge-phase1`

| # | Task | Done when |
|---|------|-----------|
| A1 | Create `release/` (code, prompts, schema, eval, preds, configs, locks) | Folder exists; no secrets |
| A2 | Secret scan; exclude `RECRUITER_KEY`, `*_KEY.jsonl`, credentials | Clean |
| A3 | One-command reproduce: schema **90.0%**, F1 **0.324**, R1 **0.929**, R2 **0.097**, fingerprint **94.8%** | Matches `PHASE1_NUMBERS_LOCKED.md` |
| A4 | GitHub repo (private → public) + HF model/data cards (honest limits) | Links work |
| A5 | Zenodo snapshot + DOI (or draft DOI) | Cite-ready |

**Exit:** “Available on request” removed from manuscript for Phase 1 code/preds.

---

## Phase B — Science density for Paper 1 (Week 2)

**Status: PASS (21 Aug 2026).** Pasted into Cambridge `results.tex` / `discussion.tex` / `related.tex`.

**LNCS submit status: UNKNOWN — fill on the laptop** (`docs/paper1/LNCS_SUBMIT_STATUS.md`).

| # | Task | Done when |
|---|------|-----------|
| B1 | `error_diagnostics.py`: 91 JSON fails, count fails, optional-skill collapse | CSV/report |
| B2 | Write **error taxonomy** section (syntax vs semantic vs truncation) | In draft |
| B3 | Elevate **leakage paradox** (94.8% fingerprint) into Discussion, not only Limitations | In draft |
| B4 | Related work: ≥15–25 real cites (JSON/schema LLMs, PEFT IE, ESCO/skill extraction) | Bibliography not 2 self-cites |
| B5 | Confirm **LNCS overlap**: if same tables forthcoming → Squib needs new analysis *or* skip Squib | Written note |

**Exit:** Paper 1 has a real analytic contribution beyond tables.

---

## Phase C — Manuscript surgery (Week 3)

| # | Task | Done when |
|---|------|-----------|
| C1 | Split trees: `paper1-squib/` vs `paper2-article/` (protocols only) | Two clear folders |
| C2 | Set `manuscript=squib` (or Squib designation); target **~5–7k** words, not 8–12k Article | Header + length |
| C3 | Remigrate to official **`CUP-JNL-NLP`** | Compiles |
| C4 | Paper 2 stubs (empty Results): annotation, URI, sampling, evaluation, provenance | TeX stubs exist |
| C5 | Required statements: COI, funding, data availability (with DOI), ethics, AI disclosure | Present |

**Exit:** Squib PDF compile-ready; Paper 2 structure ready for gold later.

---

## Phase D — Submit or park Paper 1 (Week 4)

| # | Task | Done when |
|---|------|-----------|
| D1 | Final PDF check vs locked numbers | No drift |
| D2 | ORCID, ScholarOne account, Open Equity eligibility check (Morocco affiliation) | Ready |
| D3 | **Either** submit Squib **or** park as arXiv/tech report if LNCS already covers it | Decision logged |
| D4 | Do **not** submit as Article | Confirmed |

**Exit:** Paper 1 closed or under review.

---

## Phase E — Resume annotators (Week 5+, after A–C at least)

| # | Task | Done when |
|---|------|-----------|
| E1 | Freeze guidelines + URI policy + sampling + IAA script fixtures | Versioned docs |
| E2 | Upwork: screen with `PACKET.md` + `skills_test_10.jsonl` only | ≥2 pass (≥0.55 MUST) |
| E3 | A → `en_pilot_20` only; B → `en_pilot_20` only | No cross-files / no keys / no 150 yet |
| E4 | IAA ≥ **0.60** on pilot → else revise guidelines and re-pilot | Gate passed |
| E5 | Dual-annotate remaining → adjudicate → **locked EN gold** | Gold non-empty |
| E6 | Score SKILL-Bridge + R1/R2 + LM baselines on EN gold | Tables filled |

**Exit:** First authentic F1 exists (EN federal only — caveat in paper).

---

## Phase F — Paper 2 Q1 Article (after E)

| # | Task | Done when |
|---|------|-----------|
| F1 | Fill Paper 2 Results with authentic EN metrics + CIs + error taxonomy | No placeholders |
| F2 | Claim = **EN authentic transfer** (not trilingual yet) | Abstract matches evidence |
| F3 | Grow to **8–12k** with real tables/figures (not filler) | Article length justified |
| F4 | FR/AR authentic collection + dual gold | Only then restore Phase 0 trilingual claim |
| F5 | Submit Cambridge **Article** (or LRE if resource-primary) | Submitted |

---

## Parallel rules (always)

- Never invent gold with an LLM as annotator A/B.  
- Never put recruiter keys on the Cambridge PC or in GitHub.  
- Never score empty `skills: []`.  
- Never call 90.7% skill accuracy.  
- Never claim SKILL-Bridge beats ESCO lookup on the leaky synthetic split.

---

## Checkpoint calendar (suggested)

| When | You should be at |
|------|------------------|
| End Week 1 | Phase A done |
| End Week 2 | Phase B done |
| End Week 3 | Phase C done |
| End Week 4 | Phase D decision |
| Week 5+ | Phase E hiring |
| After EN gold | Phase F Article |

---

## Start tomorrow morning

1. SSH `spark-ebdf` → `SKILL-Bridge-phase1` → create `release/`  
2. Reproduce locked metrics  
3. Tell Cursor: “execute Phase A”

Do not start Upwork or Article expansion until Phase A is green.
