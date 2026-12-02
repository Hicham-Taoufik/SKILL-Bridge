#!/usr/bin/env python3
"""Decode Phase-1b concept-disjoint test with Phase-1 protocol (configurable rp)."""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from esco_schema_ucb import ProfileOutputUCB, _contains_uri  # noqa: E402

SYSTEM_PROMPT = (
    "You are an ESCO v1.2.1 labor-market skill advisor. "
    "Given a job title, hiring profile, degree track, or academic module, "
    "return required skills as human-readable labels only. "
    "Never output URIs, UUIDs, esco_id, conceptUri, or http links. "
    "Output one valid JSON object only — no markdown, no thinking, no commentary."
)
JSON_PREFIX = '{"language":'


def parse_user_headers(user_content: str) -> tuple[str, str, str]:
    input_type = language = ""
    text_lines: list[str] = []
    mode = None
    for line in user_content.splitlines():
        if line.startswith("input_type:"):
            input_type = line.split(":", 1)[1].strip()
            mode = None
        elif line.startswith("language:"):
            language = line.split(":", 1)[1].strip()
            mode = None
        elif line.startswith("text:"):
            mode = "text"
            rest = line.split(":", 1)[1].lstrip()
            if rest:
                text_lines.append(rest)
        elif mode == "text":
            text_lines.append(line)
    return input_type, language, "\n".join(text_lines).strip()


def build_prompt(tokenizer, input_type: str, language: str, text: str) -> str:
    user_content = f"input_type: {input_type}\nlanguage: {language}\ntext: {text}"
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
        {
            "role": "assistant",
            "content": JSON_PREFIX + f'"{language}","input_type":"{input_type}"',
        },
    ]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
        continue_final_message=True,
        chat_template_kwargs={"enable_thinking": False},
    )


def reassemble_json(completion: str, language: str, input_type: str) -> str:
    text = completion.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    if not text.startswith("{"):
        text = JSON_PREFIX + f'"{language}","input_type":"{input_type}"' + text
    return text


def structural_score(raw_json: str) -> dict[str, Any]:
    out: dict[str, Any] = {
        "parse_ok": False,
        "schema_ok": False,
        "count_consistent": False,
        "no_forbidden_uri": False,
        "issues": [],
    }
    if _contains_uri(raw_json):
        out["issues"].append("forbidden_uri_in_raw")
    else:
        out["no_forbidden_uri"] = True
    try:
        data = json.loads(raw_json)
        out["parse_ok"] = True
    except Exception as exc:
        out["issues"].append(f"json_parse: {exc}")
        return out
    try:
        profile = ProfileOutputUCB.model_validate(data)
        out["schema_ok"] = True
    except Exception as exc:
        out["issues"].append(f"schema: {exc}")
        return out
    count_ok = (
        profile.metrics.essential_count == len(profile.essential_skills)
        and profile.metrics.optional_count == len(profile.optional_skills)
    )
    out["count_consistent"] = count_ok
    if not count_ok:
        out["issues"].append("count_mismatch")
    for label in (
        profile.essential_skills + profile.optional_skills + profile.related_occupations
    ):
        if _contains_uri(label):
            out["no_forbidden_uri"] = False
            out["issues"].append(f"uri_in_label:{label[:40]}")
            break
    return out


def load_rows(path: Path) -> list[dict[str, Any]]:
    rows = []
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        obj = json.loads(line)
        user = next(m for m in obj["messages"] if m["role"] == "user")
        input_type, language, text = parse_user_headers(user["content"])
        meta = obj.get("meta") or {}
        rows.append(
            {
                "row_id": i,
                "input_type": input_type or meta.get("input_type"),
                "language": language or meta.get("language"),
                "text": text,
                "meta": meta,
                "user_content": user["content"],
                "concept_id": meta.get("concept_id"),
            }
        )
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", type=Path, required=True)
    ap.add_argument("--base-model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--adapter", type=Path, default=None)
    ap.add_argument("--merged", type=Path, default=None)
    ap.add_argument("--repetition-penalty", type=float, default=1.12)
    ap.add_argument("--max-new-tokens", type=int, default=1536)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    rows = load_rows(args.test)
    if args.limit > 0:
        rows = rows[: args.limit]

    print(
        f"Decode n={len(rows)} rp={args.repetition_penalty} "
        f"adapter={args.adapter} merged={args.merged}",
        flush=True,
    )

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        str(args.merged or args.base_model), trust_remote_code=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if args.merged:
        model = AutoModelForCausalLM.from_pretrained(
            str(args.merged),
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            args.base_model,
            quantization_config=bnb,
            device_map="auto",
            trust_remote_code=True,
        )
        if args.adapter:
            model = PeftModel.from_pretrained(model, str(args.adapter))
    model.eval()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with args.out.open("w", encoding="utf-8") as fout:
        for i, row in enumerate(rows):
            prompt = build_prompt(
                tokenizer, row["input_type"], row["language"], row["text"]
            )
            inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
            with torch.inference_mode():
                out_ids = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    repetition_penalty=args.repetition_penalty,
                    pad_token_id=tokenizer.pad_token_id,
                )
            gen = out_ids[0, inputs["input_ids"].shape[1] :]
            completion = tokenizer.decode(gen, skip_special_tokens=True)
            raw_json = reassemble_json(completion, row["language"], row["input_type"])
            structural = structural_score(raw_json)
            rec = {
                "row_id": row["row_id"],
                "input_type": row["input_type"],
                "language": row["language"],
                "text": row["text"],
                "meta": row["meta"],
                "concept_id": row["concept_id"],
                "user_content": row["user_content"],
                "completion": completion,
                "raw_json": raw_json,
                "structural": structural,
                "decode": {
                    "temperature": 0.0,
                    "do_sample": False,
                    "max_new_tokens": args.max_new_tokens,
                    "repetition_penalty": args.repetition_penalty,
                    "enable_thinking": False,
                    "json_prefix": True,
                },
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            if (i + 1) % 10 == 0 or i == 0:
                elapsed = time.time() - t0
                print(
                    f"[{i+1}/{len(rows)}] schema_ok={structural['schema_ok']} "
                    f"elapsed_s={elapsed:.1f}",
                    flush=True,
                )
    print(f"Wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
