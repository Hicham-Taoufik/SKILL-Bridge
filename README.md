---
title: SKILL-Bridge
sdk: gradio
app_file: app.py
pinned: false
---

# SKILL-Bridge

Gradio Space for multilingual ESCO v1.2.1 skill profiling.

## Computational Linguistics Squib — evaluation artifacts

Public concept-disjoint Phase 1 materials (no login required):

| Path | Role |
|------|------|
| [`phase1-eval/`](./phase1-eval/) | Frozen synthetic-990 text-hash split (Zenodo companion) |
| [`phase1b-eval/`](./phase1b-eval/) | Concept-disjoint re-eval (locks, predictions, reports) |
| [`phase1c-controls/`](./phase1c-controls/) | Tier-1 controls (train-row, kNN, zero-shot, taxonomy) |
| [`phase1d-taxonomy/`](./phase1d-taxonomy/) | Error-taxonomy reference points |
| [`phase1e-null-knn/`](./phase1e-null-knn/) | ISCO null + soft kNN scorers / predictions |
| [`phase1f-locality/`](./phase1f-locality/) | Locality-rate summaries |

**OJS cover-letter line (paste as-is):**  
Concept-disjoint materials: https://github.com/Hicham-Taoufik/SKILL-Bridge (`phase1b-eval` … `phase1f-locality`)

Do **not** add “contact author if private” — this repository is public.

## What Hugging Face pieces mean

- Models: where the trained weights live. This app downloads `hicham-taoufik/SKILL-Bridge`.
- Spaces: hosted apps. Your Gradio UI runs there.
- Tokens: used for private or gated assets, or for authenticated actions like creating repos.
- Variables: non-secret config like `MODEL_ID` and `USE_4BIT`.
- Secrets: private values like `HF_TOKEN`.

## Recommended Space settings

- Hardware: CPU is acceptable only when using a remote Inference Endpoint; otherwise use NVIDIA T4 Small or better
- Python: default Space runtime is fine
- Secrets: set `HF_TOKEN` only if the model is private or gated
- Variables:
  - `MODEL_ID=hicham-taoufik/SKILL-Bridge`
  - `USE_4BIT=true`
  - `HF_INFERENCE_ENDPOINT_URL=https://...` to use a dedicated Hugging Face Inference Endpoint instead of loading the model inside the Space

## Important GPU point

- The code already uses GPU automatically when `torch.cuda.is_available()` is true.
- A Space cannot turn on GPU by code alone.
- GPU is a Space hardware setting, not a Python setting.
- If the Space runs on `CPU Basic`, this model will be too slow for normal use.
- A remote Hugging Face Inference Endpoint avoids that local model-loading path inside the Space.

## Inference Endpoint mode

- Set `HF_INFERENCE_ENDPOINT_URL` in the Space variables to your dedicated endpoint URL.
- Set `HF_TOKEN` as a Space secret if the endpoint requires authentication.
- In this mode, the Space becomes a frontend only and sends requests to the remote endpoint.
- This removes the long `Preparing model...` delay caused by local weight loading in the Space.

## How to enable GPU on the Space

1. Open the Space page.
2. Open `Settings`.
3. Find `Hardware`.
4. Choose `NVIDIA T4 Small` or a larger GPU.
5. Save.
6. Wait for the Space to restart.
7. Reopen the app and check that the runtime banner shows a CUDA GPU instead of CPU fallback.

## What I can do and what Hugging Face controls

- I can prepare the app code, dependencies, and Space entrypoint.
- I can push updates to the Space repo.
- I can make the app show whether GPU is actually available.
- I cannot create GPU hardware out of a CPU Space from code alone.
- If the account does not have GPU access or billing enabled, the hardware switch must be handled in Hugging Face account settings.

## How to use the Space

1. Open the Space.
2. Pick `input_type`.
3. Pick `language`.
4. Paste a job title, hiring profile, degree description, or module description.
5. Click `Generate skill profile`.
6. Read the summary, the skill tabs, and the raw JSON output.

## How to use Hugging Face locally

1. Install dependencies from `requirements.txt` or `requirements_infer.txt`.
2. Run `huggingface-cli login` only if the model is private or gated.
3. Start the app with `python skill_bridge_app.py`.
4. Or run direct inference with `python run_skill_bridge.py --4bit`.

## Notes

- The UI starts immediately and loads the model on the first generation request.
- On CPU Spaces, inference will be very slow and may be impractical for this model size.
- If your model repo is private or gated, add a write/read token as a Space secret named `HF_TOKEN`.