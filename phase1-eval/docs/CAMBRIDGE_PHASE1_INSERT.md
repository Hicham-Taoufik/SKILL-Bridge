# Cambridge draft insert — SKILL-Bridge Phase 1 (copy-paste)

**Status:** Numbers frozen on disk 2026-08-20. Synthetic v2 test only.  
**Do not** claim authentic job-ad extraction or concept-disjoint test.

Use **3 decimals** for F1; **1 decimal** for percentages unless a count is needed.

---

## 1. Claims you can make

1. QLoRA SFT on Qwen3.5-4B produces **valid ESCO-style JSON** on a held-out synthetic split: schema validity **90.0%** (891/990) vs **5.9%** (3-shot) / **0%** (0-shot) for the untuned base.
2. Combined skill-set micro F1 (exact match after normalize) is **0.324**, 95% bootstrap CI **[0.311, 0.339]** (B=1000, row resampling).
3. Untuned instruct LMs fail this task: Qwen3.5-4B 3-shot F1 **0.007 [0.003, 0.013]**; Qwen3-4B 3-shot F1 **0.011 [0.007, 0.016]**. Δ vs best same-family 3-shot: **+0.317 [0.302, 0.330]**.
4. A **classic ESCO occupation→skills lookup** (string-match occupation label in the query, emit graph skills) reaches F1 **0.929 [0.919, 0.939]**. SKILL-Bridge does **not** beat the ontology prior on this split.
5. Dense retrieve-then-rank over the EN ESCO skill inventory (multilingual-e5-base, k=45) is weak: F1 **0.097 [0.092, 0.102]**.
6. LoRA rank 64 vs 32 (same recipe): schema **90.0% vs 89.8%**; F1 **0.324 [0.311, 0.339] vs 0.295 [0.283, 0.309]**. CIs do not overlap; r=64 is a small, stable gain.

## 2. Claims you must not make

- Test is concept-disjoint or OOD vs train (skill-set fingerprint overlap **94.8%**).
- 90.7% is skill F1 or schema (it is **training token accuracy**).
- 49/55 is the paper structural result (superseded by 990).
- SKILL-Bridge extracts skills from **real vacancies** (gold is ESCO-templated synthetic JSON).
- SKILL-Bridge is a better skill extractor than ESCO lookup on this benchmark.
- Production / hiring-decision quality.

---

## 3. Suggested one-paragraph contribution

SKILL-Bridge is a QLoRA fine-tune of Qwen3.5-4B that maps multilingual labour-market queries (job title, target occupation, degree, module; EN/FR/AR) to ESCO v1.2.1 **skill labels** as constrained JSON. On a 990-row synthetic held-out split, it emits schema-valid JSON in 90.0% of cases and reaches combined skill-set micro F1 0.324 [0.311, 0.339], versus 0.007 [0.003, 0.013] for 3-shot Qwen3.5-4B and 0.011 [0.007, 0.016] for 3-shot Qwen3-4B. A non-generative ESCO occupation–skill lookup, however, scores 0.929 [0.919, 0.939], because gold largely replays ESCO occupation profiles. We therefore report 990 F1 as an **upper bound** on in-domain structured generation, not as evidence of reading authentic job ads.

---

## 4. Methods (lock these sentences)

**Data.** ChatML corpus v2: **10,132** profiles; train/val/test **8,117 / 1,025 / 990**. Languages EN, FR, AR. Input types: `job_title`, `target_occupation`, `degree`, `module`. Gold is synthetic ESCO-templated `ProfileOutput` JSON (**labels only, no URIs**). Skill labels in gold are **English** even for FR/AR prompts.

**Model.** Base: `Qwen/Qwen3.5-4B`. QLoRA SFT (4-bit NF4, double quant, bf16 compute), LoRA **r=64, α=128**, dropout 0.05, targets q/k/v/o/gate/up/down. 2 epochs, **1,016** steps, per-device batch 2, grad accum 8 (effective **16**), LR 1e−4 cosine, warmup ratio 0.03, seq length 6,144, assistant-only loss, `enable_thinking=False`. Weights: merged bf16 `hicham-taoufik/SKILL-Bridge`.

**Decode (all generative systems unless noted).** Temperature 0, `do_sample=False`, repetition penalty 1.12, JSON-prefix continuation, HF/run_skill_bridge system prompt. SKILL-Bridge, r=32, and Qwen3-4B: `max_new_tokens=1536`. Base Qwen3.5-4B 3-shot used **1024** + stop-on-valid-JSON (document as a minor protocol difference; incomplete gens count as parse fail).

**Metrics.** Structural: JSON parse, Pydantic schema, count consistency, no URIs. Semantic: set F1 on essential ∪ optional after lowercase/strip/collapse-ws; failed parse → empty pred. Primary = **combined micro F1**. Uncertainty: **1,000** bootstrap resamples of rows; percentile 95% CI. Paired Δ uses the same resample indices.

**Baselines.**  
(R1) Exact/substring match of occupation preferredLabel in the user text (language-specific ESCO occupations CSV) → `occupationSkillRelations` essential∪optional (EN skill labels). Unmatched → empty set. Schema 100% by construction.  
(R2) `intfloat/multilingual-e5-base`; retrieve top-k EN `preferredLabel`s from 13,939 skills; k=45 tuned on a 400-row val subsample. All retrieved labels placed in `essential_skills`.  
(LLM) Untuned Qwen3.5-4B 0/3-shot; Qwen3-4B 0/3-shot (same prompt family).  
(PEFT) Repeat QLoRA recipe with **r=32, α=64**.

**Leakage audit.** Exact/near text (token Jaccard ≥ 0.9), same `resolved_title`, identical normalized skill-set fingerprint vs train.

---

## 5. Results tables (paste)

### Table A — Main comparison (n=990)

| Method | Schema valid (%) | Combined micro F1 [95% CI] |
|--------|------------------:|----------------------------|
| ESCO occupation→skills lookup (R1) | 100† | 0.929 [0.919, 0.939] |
| SKILL-Bridge (QLoRA r=64) | **90.0** | **0.324 [0.311, 0.339]** |
| QLoRA r=32 (same recipe) | 89.8 | 0.295 [0.283, 0.309] |
| Dense retrieve top-k (R2, mE5, k=45) | 100† | 0.097 [0.092, 0.102] |
| Qwen3.5-4B 3-shot | 5.9 | 0.007 [0.003, 0.013] |
| Qwen3.5-4B 0-shot | 0.0 | 0.000 [0.000, 0.000] |
| Qwen3-4B 3-shot | 39.0 | 0.011 [0.007, 0.016] |
| Qwen3-4B 0-shot | 0.0 | 0.000 [0.000, 0.000] |

† Deterministic JSON from the ontology/retriever, not learned schema.

Caption: Combined skill-set F1 is exact match after normalize (essential ∪ optional). Bootstrap B=1000. Lookup R1 is an ESCO prior, not a neural extractor.

### Table B — SKILL-Bridge structural (n=990)

| Check | Rate |
|-------|------|
| Valid JSON | 90.8% (899/990) |
| Valid schema | 90.0% (891/990) |
| Count fields consistent | 71.6% (709/990) |
| No forbidden URIs | 100% |

Schema by language: AR 91.0 · EN 89.2 · FR 89.7.

### Table C — SKILL-Bridge semantic F1 (full 990)

| Scope | Micro F1 | Macro F1 | P | R |
|-------|----------|----------|---|---|
| Combined (primary) | **0.324** | 0.347 | 0.318 | 0.331 |
| Essential only | 0.352 | 0.346 | — | — |
| Optional only | 0.159 | 0.238 | — | — |
| Schema-OK only (n=891) | 0.340 | 0.380 | 0.318 | 0.366 |

**By language (combined micro F1 [95% CI]):**  
EN n=315: **0.342 [0.317, 0.367]** · FR n=319: **0.313 [0.286, 0.338]** · AR n=356: **0.318 [0.294, 0.342]**

**By input type (combined micro F1):**  
job_title 0.332 (n=377) · target_occupation 0.340 (n=358) · degree 0.313 (n=134) · module 0.269 (n=121)

**Focus slice (job_title ∪ target_occupation, n=735):** micro F1 **0.337 [0.320, 0.354]** — optional headline if you want occupation-shaped queries only.

### Table D — Leakage (train 8,117 ↔ test 990)

| Check | % of test |
|-------|-----------|
| Exact or near-duplicate text | 15.2 |
| Same resolved_title string | 15.2 |
| Same skill-set fingerprint | **94.8** |

Many fingerprint hits are **cross-lingual reuse of the same ESCO occupation profile**.

### Table E — PEFT rank ablation (training)

| | r=64 | r=32 |
|--|------|------|
| Wall clock | 5 h 39 m (20,340 s) | 5 h 31 m (19,860 s) |
| Mean train loss | 0.702 | 0.833 |
| Late-step loss | 0.395 | 0.554 |
| Late token acc | 90.7% | 87.4% |

---

## 6. Suggested Results prose

On the 990-row synthetic test set, SKILL-Bridge produces parseable JSON in 90.8% of cases and schema-valid `ProfileOutput` in 90.0%. Count-field consistency lags (71.6%). Combined skill-set micro F1 is 0.324 (precision 0.318, recall 0.331), 95% CI [0.311, 0.339]. Optional-skill F1 is weak (0.159). Language gaps are modest (EN 0.342, FR 0.313, AR 0.318).

Untuned Qwen3.5-4B does not learn the schema (0-shot 0%; 3-shot 5.9%) and skill F1 is near zero (0.000 / 0.007). Qwen3-4B 3-shot raises schema to 39.0% but F1 remains 0.011 [0.007, 0.016], so the failure is not specific to Qwen3.5.

The strongest baseline is ESCO occupation lookup (F1 0.929 [0.919, 0.939], match rate 95.2%). Gold skill sets largely copy `occupationSkillRelations`. Dense retrieval over the skill inventory (F1 0.097) does not recover that graph. Thus the 990-row score measures **in-domain structured generation under a leaky ESCO prior**, not occupancy of a new extraction SOTA.

Reducing LoRA rank from 64 to 32 keeps schema almost unchanged (89.8%) but lowers F1 to 0.295 [0.283, 0.309]. Token-level training accuracy (90.7% at r=64) is **not** skill F1.

---

## 7. Suggested Limitations (paste almost as-is)

This evaluation uses **synthetic ESCO-templated gold**, not dual-annotated vacancies. Train/test skill-set fingerprints overlap on 94.8% of test rows (often the same ESCO profile in another language); 15.2% of test prompts are exact or near text duplicates of train. Reported F1 is therefore an **upper bound**. Matching is exact string F1 after light normalize; we do not score ESCO URI linking, synonyms, or hierarchy. Optional-skill F1 is low. Base Qwen3.5-4B 3-shot used a slightly smaller decode budget (1024 vs 1536). We do not claim generalization to authentic job advertisements; that is left to a future dual-annotated benchmark.

---

## 8. Clarify in a footnote or “metrics glossary”

- **90.7%** = trainer `mean_token_accuracy` near the end of SFT, not F1.  
- **49/55 (89.1% JSON)** = early smoke set; **do not cite** as the structural result.  
- **Empty pred on parse fail** = 91/990 empty skill sets in the primary F1.  
- Gold skill strings are English; FR/AR evaluation is **cross-lingual prompt → EN labels**.

---

## 9. Optional Discussion punchlines (pick 2–3)

- Beating the base LM is necessary and we do it; beating ESCO lookup on this split is the wrong claim.
- Contribution: compact multilingual structured generation of ESCO **labels** under a known ontology, deployable as merged 4B weights.
- Authentic vacancy gold with IAA remains the condition for a non-conditional extraction paper.

---

## 10. Bibliography hooks (you already have the story)

Cite ESCO v1.2.1; Qwen3.5; QLoRA (Dettmers et al.); PEFT LoRA; skill-extraction literature (SkillSpan / JobBERT etc.) as **related work**, not as numbers we beat (we did not eval on those corpora).

---

Source artifacts on DGX: `SKILL-Bridge-phase1/reports/{nlp_baselines_990,bootstrap_f1_ci_990,semantic_f1_990_report,structural_990_report,leakage_990_report,score_qlora_r32}.md|json` and `exports/phase1_for_paper/`.
