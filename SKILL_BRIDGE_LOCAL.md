# SKILL-Bridge — Run locally

Model: [hicham-taoufik/SKILL-Bridge](https://huggingface.co/hicham-taoufik/SKILL-Bridge)  
Base: Qwen3.5-4B (merged QLoRA, ~7.9 GB bf16)

---

## What you need

| Requirement | Minimum | Recommended |
|-------------|---------|-------------|
| GPU VRAM | — | **≥ 8 GB** (CUDA) |
| RAM (CPU fallback) | 16 GB | 32 GB |
| Disk | ~10 GB free | for model cache |
| Python | 3.10+ | 3.11 |
| OS | Windows / Linux | Linux on DGX |

**Your current PC:** CUDA not detected — you can pull the model but inference on CPU will be **very slow**. Use DGX or a GPU machine for real use.

---

## Step 1 — Install dependencies

```powershell
cd c:\Users\hicha\Desktop\llm
pip install -r requirements_infer.txt
```

If `transformers` fails on jinja2:
```powershell
pip install --force-reinstall jinja2>=3.1.0
pip install --upgrade transformers accelerate
```

---

## Step 2 — Hugging Face login (if needed)

Public model — login usually **not required**. If download fails:

```powershell
pip install huggingface_hub
huggingface-cli login
```

Paste your HF token from https://huggingface.co/settings/tokens

---

## Step 3 — Pull the model (first run downloads ~8 GB)

The script downloads automatically on first run. To pre-download only:

```powershell
huggingface-cli download hicham-taoufik/SKILL-Bridge --local-dir ./models/SKILL-Bridge
```

Cache default: `C:\Users\hicha\.cache\huggingface\hub\`

---

## Step 4 — Gradio web UI (recommended)

```powershell
$env:HF_HOME="D:\hf_cache"
D:\esco-venv\Scripts\pip.exe install gradio
cd c:\Users\hicha\Desktop\llm
D:\esco-venv\Scripts\python.exe skill_bridge_app.py --4bit --model D:\models\SKILL-Bridge
```

Open **http://127.0.0.1:7860** in your browser. First load takes ~4 minutes on 6 GB VRAM; later requests are faster.

Options:
- `--port 7861` — different port
- `--share` — temporary public Gradio link

---

## Step 5 — Run inference (CLI)

**Default smoke test (French career goal):**
```powershell
python run_skill_bridge.py
```

**Employer job posting:**
```powershell
python run_skill_bridge.py --input-type job_title --language fr --text "Nous recrutons un chef de projet informatique. Listez les compétences essentielles et optionnelles."
```

**English degree track:**
```powershell
python run_skill_bridge.py --input-type degree --language en --text "Bachelor in Computer Science preparing for software developer roles."
```

**Arabic module:**
```powershell
python run_skill_bridge.py --input-type module --language ar --text "مادة: قواعد البيانات — مسار مهندس برمجيات"
```

**Force CPU (slow):**
```powershell
python run_skill_bridge.py --device cpu
```

---

## Step 6 — Run on DGX (recommended)

```bash
cd /home/aphelionx1/finetune/esco_ucb   # or copy run_skill_bridge.py there
pip install torch transformers accelerate safetensors huggingface_hub
python run_skill_bridge.py --input-type target_occupation --language fr \
  --text "Je souhaite devenir analyste de données. Quelles compétences sont requises ?"
```

---

## Step 7 — Optional: vLLM server (production)

```bash
pip install vllm
vllm serve hicham-taoufik/SKILL-Bridge --dtype bfloat16 --max-model-len 6144
```

```bash
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "hicham-taoufik/SKILL-Bridge",
    "messages": [
      {"role": "system", "content": "You are an ESCO v1.2.1 labor-market skill advisor..."},
      {"role": "user", "content": "input_type: job_title\nlanguage: fr\ntext: Nous recrutons un data analyst."}
    ],
    "temperature": 0,
    "max_tokens": 1536
  }'
```

---

## Expected output shape

```json
{
  "language": "fr",
  "input_type": "target_occupation",
  "resolved_title": "analyste de données",
  "essential_skills": ["..."],
  "optional_skills": ["..."],
  "skill_categories": { "digital": [], "transversal": [], "green": [] },
  "related_occupations": ["..."],
  "metrics": { "essential_count": 19, "optional_count": 12 },
  "needs_review": false
}
```

No URIs in output — add them later with `esco_index/esco.db` fuzzy match if needed.

---

## Troubleshooting

| Issue | Fix |
|-------|-----|
| CUDA OOM | Close other GPU apps; use bf16; reduce `--max-new-tokens 1024` |
| CPU too slow | Use DGX or GPU laptop |
| Invalid JSON | Increase `--max-new-tokens 2048`; use JSON-prefix mode (script already does) |
| `enable_thinking` errors | Upgrade `transformers`; script sets `enable_thinking=False` |
| Download slow | `huggingface-cli download` with good network; or copy cache from DGX |

---

## Files in this repo

| File | Role |
|------|------|
| `skill_bridge_app.py` | Gradio web UI |
| `run_skill_bridge.py` | CLI inference script |
| `requirements_infer.txt` | Python deps |
| `esco_schema_ucb.py` | Output schema validation (optional post-check) |
