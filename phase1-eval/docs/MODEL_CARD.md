---
license: apache-2.0
language:
  - en
  - fr
  - ar
tags:
  - esco
  - labor-market
  - skills
  - structured-output
  - json
  - multilingual
  - qwen
  - text-generation
  - fine-tuned
pipeline_tag: text-generation
library_name: transformers
base_model: Qwen/Qwen3.5-4B
datasets:
  - custom
model-index:
  - name: SKILL-Bridge
    results:
      - task:
          type: text-generation
          name: ESCO structured skill profiling (synthetic v2 test)
        dataset:
          name: ucb_profiles_v2_test (990)
          type: custom
        metrics:
          - type: json_validity_rate
            value: 90.8
            name: Valid JSON (990)
          - type: schema_validity_rate
            value: 90.0
            name: Valid ProfileOutput schema (990)
          - type: skill_set_micro_f1
            value: 0.324
            name: Combined skill-set micro F1 (exact normalize)
---

# SKILL-Bridge

> **Approved for Hub push (21 Aug 2026)** — after `gh auth` / Zenodo, replace the live README with this file.  
> Aligns with Phase 1 locked metrics (reproduced from frozen predictions).

**SKILL-Bridge** maps labour-market queries (job titles, hiring profiles, degree tracks, academic modules) to **ESCO v1.2.1 human-readable skill labels** in a **single JSON object** (no URIs, no markdown, no chain-of-thought).

- **Hub:** [hicham-taoufik/SKILL-Bridge](https://huggingface.co/hicham-taoufik/SKILL-Bridge)  
- **Weights:** Full merge of a QLoRA adapter into [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) (~7.9 GB, 2 shards). No PEFT at inference.

This release is a **research / integration checkpoint**. Metrics below are on **synthetic** gold. They are **not** authentic job-ad benchmarks and should not be read as production accuracy.

---

## Intended use

- Structured skill-profile extraction for analytics, curriculum mapping, and RAG / workflow prototypes that need parseable JSON.
- Multilingual inputs: **English, French, Arabic**.

**Not intended for:** automated hiring decisions without human review; compliance-critical ESCO linking without official concept resolution; open-ended chat.

---

## Model details

| Property | Value |
|----------|--------|
| Type | Causal LM (decoder-only), merged bf16 |
| Base | Qwen/Qwen3.5-4B |
| Fine-tuning | QLoRA SFT (4-bit NF4, rank 64, α=128), then merge |
| Languages | en, fr, ar (+ mixed) |
| Ontology | ESCO v1.2.1 **labels only** (no `conceptUri` / URIs) |
| Output | One JSON object (`ProfileOutput` / UCB schema) |

**Input types:** `target_occupation` · `job_title` · `degree` · `module`

---

## Training data

| Split | N |
|-------|---|
| Train | 8,117 |
| Validation | 1,025 |
| Test | 990 |
| **Total** | **10,132** |

ChatML rows: system (ESCO advisor) → user (`input_type` / `language` / `text`) → assistant (schema JSON). Includes negative / messy rows for robustness. Gold is **synthetic / ESCO-templated**.

---

## Training procedure

| Hyperparameter | Value |
|----------------|--------|
| Method | QLoRA SFT → merge |
| Epochs / steps | 2 / 1,016 |
| Seq length | 6,144 |
| LR | 1e−4 (cosine) |
| Batch | per-device 2; effective 4 (grad accum) |
| Optimizer | AdamW 8-bit |
| Loss | Assistant tokens only |
| Corpus seed | 42 (synthesis) |
| Training seed | Not logged in available launcher metadata |
| Thinking | Disabled |

**Trainer logs (end of run):** step loss ≈ **0.395**; `mean_token_accuracy` ≈ **90.7%**.

### Clarifying “90.7%”

That figure is **next-token / training token accuracy** from the trainer — **not** skill F1 and **not** schema validity.

---

## Evaluation (Phase 1 — primary)

**Protocol:** temperature 0, `do_sample=False`, HF system prompt, **JSON-prefix** continuation, `max_new_tokens=1536`, `repetition_penalty=1.12`, `enable_thinking=False`.

**Set:** all **990** v2 test rows vs synthetic gold.

### Structural

| Check | Rate |
|-------|------|
| Valid JSON | **90.8%** (899/990) |
| Valid schema | **90.0%** (891/990) |
| Count fields consistent | 71.6% |
| No forbidden URIs | 100% |

### Semantic skill-set F1

Exact string match after normalize (lower + strip + collapse whitespace). Primary: **combined** essential ∪ optional.

| | Micro F1 | Macro F1 |
|--|----------|----------|
| Full 990 | **0.324** | 0.347 |
| EN / FR / AR (micro) | 0.342 / 0.313 / 0.318 | — |

### vs base Qwen3.5-4B (same prompt family)

| Model | Schema % | Combined micro F1 |
|-------|----------|-------------------|
| **SKILL-Bridge** | **90.0** | **0.324** |
| Base zero-shot | 0.0 | 0.000 |
| Base 3-shot | 5.9 | 0.007 |

Base **3-shot** used the same prompt/JSON-prefix family with `max_new_tokens=1024` and stop-on-valid-JSON (incomplete gens → parse fail). SKILL-Bridge and zero-shot structural/F1 figures above used `max_new_tokens=1536`.

Fine-tuning improves structured validity and synthetic F1 substantially over untuned instruct LMs on this split.

### Non-generative baselines (same 990)

| System | Combined micro F1 |
|--------|-------------------|
| ESCO occupation→skills lookup (R1) | **0.929** |
| Dense retrieve-then-rank mE5 (R2) | 0.097 |
| **SKILL-Bridge** | **0.324** |

SKILL-Bridge does **not** beat R1 on this split: gold largely replays ESCO `occupationSkillRelations`. Beating the base LM is the correct comparison; beating dictionary lookup is not.

### Train↔test leakage (important)

On the 990 test rows vs 8,117 train:

- Exact or near-duplicate **input text:** ~**15.2%**
- Identical **skill-set fingerprint:** **94.8%** (938/990; ESCO profile reuse, often cross-lingual)

Report F1 as an **optimistically biased in-domain synthetic estimate** (not authentic vacancy performance). Do **not** claim a concept-disjoint or OOD test set.

### Legacy smoke number (“49/55”)

An earlier **55-prompt** check reported **49/55** valid JSON (**89.1%**). Prefer the **990-row** rates above for any updated paper or card claims.

---

## Output schema (summary)

```json
{
  "language": "fr",
  "input_type": "job_title",
  "resolved_title": "…",
  "essential_skills": ["…"],
  "optional_skills": ["…"],
  "skill_categories": {"digital": [], "transversal": [], "green": []},
  "related_occupations": ["…"],
  "metrics": {"essential_count": 0, "optional_count": 0},
  "needs_review": false
}
```

Labels only — no ESCO URIs. Cap historically ~30 essential + 30 optional in training data.

---

## Usage

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "hicham-taoufik/SKILL-Bridge"
tokenizer = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
)
model.eval()

user_content = (
    "input_type: job_title\n"
    "language: fr\n"
    "text: Nous recrutons un chef de projet informatique."
)
messages = [
    {
        "role": "system",
        "content": (
            "You are an ESCO v1.2.1 labor-market skill advisor. "
            "Given a job title, hiring profile, degree track, or academic module, "
            "return required skills as human-readable labels only. "
            "Never output URIs, UUIDs, esco_id, conceptUri, or http links. "
            "Output one valid JSON object only — no markdown, no thinking, no commentary."
        ),
    },
    {"role": "user", "content": user_content},
    {"role": "assistant", "content": '{"language":"fr","input_type":"job_title"'},
]
prompt = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=False,
    continue_final_message=True,
    chat_template_kwargs={"enable_thinking": False},
)
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
with torch.inference_mode():
    out = model.generate(
        **inputs,
        max_new_tokens=1536,
        do_sample=False,
        temperature=0.0,
        repetition_penalty=1.12,
    )
print(tokenizer.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

Recommended serve settings: `temperature=0`, `enable_thinking=false`, timeout ≥ 300 s for long degree prompts.

---

## Limitations

- Synthetic evaluation only in Phase 1; authentic job-ad quality is unknown.
- Labels approximate ESCO wording; resolve to official concepts for compliance use.
- Long outputs may truncate or break JSON (~9% parse failures on 990).
- Material train/test text and skill-profile overlap — see leakage section.
- Languages outside EN/FR/AR not evaluated.

---

## Ethical considerations

Advisory tool for labour-market analytics and guidance — **not** a substitute for human review in hiring. The Boolean `needs_review` field is **not** a calibrated confidence or abstention signal; do not use it for automated routing.

---

## License

- **Weights:** Apache 2.0  
- **Base (Qwen3.5-4B):** Qwen license terms  
- **ESCO labels:** ESCO reuse policy  

---

## Citation

```bibtex
@misc{skillbridge2026,
  title        = {SKILL-Bridge: Multilingual ESCO Skill Profiling with Structured JSON Output},
  author       = {Taoufik, Hicham},
  year         = {2026},
  publisher    = {Hugging Face},
  howpublished = {\url{https://huggingface.co/hicham-taoufik/SKILL-Bridge}},
  note         = {Phase 1 metrics on synthetic ucb\_profiles\_v2\_test (990)}
}
```

---

## Acknowledgements

Built on Qwen3.5-4B (Alibaba Cloud). Taxonomy: European Commission ESCO. Training/eval hardware: NVIDIA DGX Spark (GB10).
