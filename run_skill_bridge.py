"""
Run hicham-taoufik/SKILL-Bridge locally (Use Case B — labels-only JSON).

Usage:
  pip install -r requirements_infer.txt
  huggingface-cli login          # only if the repo is private/gated
  python run_skill_bridge.py
  python run_skill_bridge.py --input-type job_title --language fr --text "Nous recrutons un data analyst."
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys

import requests
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "hicham-taoufik/SKILL-Bridge"
LOCAL_MODEL_DEFAULT = r"D:\models\SKILL-Bridge"

SYSTEM_PROMPT = (
    "You are an ESCO v1.2.1 labor-market skill advisor. "
    "Given a job title, hiring profile, degree track, or academic module, "
    "return required skills as human-readable labels only. "
    "Never output URIs, UUIDs, esco_id, conceptUri, or http links. "
    "Output one valid JSON object only — no markdown, no thinking, no commentary."
)

JSON_PREFIX = '{"language":'
_TOKENIZER_CACHE: dict[str, object] = {}


def build_user_content(input_type: str, language: str, text: str) -> str:
    return f"input_type: {input_type}\nlanguage: {language}\ntext: {text}"


def load_tokenizer(model_id: str):
    tokenizer = _TOKENIZER_CACHE.get(model_id)
    if tokenizer is None:
        tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        _TOKENIZER_CACHE[model_id] = tokenizer
    return tokenizer


def build_prompt(tokenizer, input_type: str, language: str, text: str) -> str:
    user_content = build_user_content(input_type, language, text)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
        {"role": "assistant", "content": JSON_PREFIX + f'"{language}","input_type":"{input_type}"'},
    ]

    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
        continue_final_message=True,
        chat_template_kwargs={"enable_thinking": False},
    )


def parse_json_response(raw: str, language: str, input_type: str) -> dict:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    if not text.startswith("{"):
        text = JSON_PREFIX + text
    return json.loads(text)


def load_model(model_id: str, device: str | None = None, use_4bit: bool = False):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Loading {model_id} on {device}" + (" (4-bit)" if use_4bit else "") + "...")

    tokenizer = load_tokenizer(model_id)

    load_kwargs: dict = {"trust_remote_code": True}
    if use_4bit and device == "cuda":
        from transformers import BitsAndBytesConfig

        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )
        load_kwargs["device_map"] = "auto"
    elif device == "cuda":
        load_kwargs["torch_dtype"] = torch.bfloat16
        load_kwargs["device_map"] = "auto"
    else:
        load_kwargs["torch_dtype"] = torch.float32

    model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
    if device == "cpu" and not use_4bit:
        model = model.to(device)
    model.eval()
    return tokenizer, model, device


def generate_profile(
    tokenizer,
    model,
    device: str,
    input_type: str,
    language: str,
    text: str,
    max_new_tokens: int = 1536,
) -> dict:
    prompt = build_prompt(tokenizer, input_type, language, text)

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=0.0,
            repetition_penalty=1.12,
        )

    new_tokens = output_ids[0, inputs["input_ids"].shape[1] :]
    completion = tokenizer.decode(new_tokens, skip_special_tokens=True)
    full_json = JSON_PREFIX + f'"{language}","input_type":"{input_type}"' + completion
    return parse_json_response(full_json, language, input_type)


def generate_profile_via_endpoint(
    endpoint_url: str,
    endpoint_token: str | None,
    model_id: str,
    input_type: str,
    language: str,
    text: str,
    max_new_tokens: int = 1536,
    timeout: float = 600.0,
) -> dict:
    tokenizer = load_tokenizer(model_id)
    prompt = build_prompt(tokenizer, input_type, language, text)
    prefix = JSON_PREFIX + f'"{language}","input_type":"{input_type}"'

    headers = {"Content-Type": "application/json"}
    if endpoint_token:
        headers["Authorization"] = f"Bearer {endpoint_token}"

    payload = {
        "inputs": prompt,
        "parameters": {
            "max_new_tokens": max_new_tokens,
            "do_sample": False,
            "temperature": 0.0,
            "repetition_penalty": 1.12,
            "return_full_text": False,
        },
        "options": {
            "wait_for_model": True,
            "use_cache": True,
        },
    }

    response = requests.post(endpoint_url, headers=headers, json=payload, timeout=timeout)
    response.raise_for_status()
    data = response.json()

    if isinstance(data, list) and data:
        completion = data[0].get("generated_text", "")
    elif isinstance(data, dict) and "generated_text" in data:
        completion = data.get("generated_text", "")
    elif isinstance(data, dict) and "error" in data:
        raise RuntimeError(f"Inference endpoint error: {data['error']}")
    else:
        raise RuntimeError(f"Unexpected inference endpoint response: {data}")

    if completion.startswith(prompt):
        completion = completion[len(prompt) :]

    return parse_json_response(prefix + completion, language, input_type)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SKILL-Bridge locally")
    parser.add_argument("--model", default=None, help="HF id or local path (default: D:\\models\\SKILL-Bridge if exists)")
    parser.add_argument("--input-type", default="target_occupation",
                        choices=["target_occupation", "job_title", "degree", "module"])
    parser.add_argument("--language", default="fr", choices=["en", "fr", "ar", "mixed"])
    parser.add_argument("--text", default="Je souhaite devenir analyste de données. Quelles compétences sont requises ?")
    parser.add_argument("--max-new-tokens", type=int, default=1536)
    parser.add_argument("--device", default=None, choices=["cuda", "cpu"])
    parser.add_argument("--4bit", dest="use_4bit", action="store_true",
                        help="4-bit quantization (recommended for 6GB VRAM)")
    parser.add_argument("--endpoint-url", default=None, help="Hugging Face Inference Endpoint URL")
    args = parser.parse_args()

    from pathlib import Path

    if args.model is None:
        args.model = LOCAL_MODEL_DEFAULT if Path(LOCAL_MODEL_DEFAULT).joinpath("config.json").exists() else MODEL_ID

    if torch.cuda.is_available():
        vram_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"GPU: {torch.cuda.get_device_name(0)} ({vram_gb:.1f} GB VRAM)")
        if vram_gb < 8 and not args.use_4bit:
            print("Auto-enabling --4bit for ≤8GB VRAM")
            args.use_4bit = True
    elif args.device != "cpu":
        print("Warning: CUDA not available — install PyTorch with CUDA.", file=sys.stderr)

    if args.endpoint_url:
        result = generate_profile_via_endpoint(
            args.endpoint_url,
            os.getenv("HF_TOKEN"),
            args.model,
            args.input_type,
            args.language,
            args.text,
            max_new_tokens=args.max_new_tokens,
        )
    else:
        tokenizer, model, device = load_model(args.model, args.device, use_4bit=args.use_4bit)
        result = generate_profile(
            tokenizer, model, device,
            args.input_type, args.language, args.text,
            max_new_tokens=args.max_new_tokens,
        )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
