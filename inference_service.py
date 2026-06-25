"""Shared inference backend for the SKILL-Bridge web server."""

from __future__ import annotations

import json
import re
import threading
import time
from pathlib import Path
from typing import Callable

import torch
from pydantic import ValidationError

from esco_schema_ucb import ProfileOutputUCB
from run_skill_bridge import (
    LOCAL_MODEL_DEFAULT,
    MODEL_ID,
    generate_profile,
    generate_profile_via_endpoint,
    load_model,
)
from stitch_theme import DETAIL_LEVEL_MAP, LANGUAGE_CODE, LANGUAGE_STITCH

_model_bundle: dict | None = None
_load_lock = threading.Lock()
_gen_lock = threading.Lock()
_last_gen_seconds: float | None = None


def resolve_model_path(model_arg: str | None) -> str:
    if model_arg:
        return model_arg
    if Path(LOCAL_MODEL_DEFAULT).joinpath("config.json").exists():
        return LOCAL_MODEL_DEFAULT
    return MODEL_ID


def should_use_4bit(use_4bit_flag: bool) -> bool:
    if use_4bit_flag:
        return True
    if torch.cuda.is_available():
        vram_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
        return vram_gb < 8
    return False


def resolve_language(language: str) -> str:
    if language in LANGUAGE_STITCH:
        return language
    return LANGUAGE_CODE.get(language, language)


def resolve_detail_tokens(detail_level: str) -> int:
    return DETAIL_LEVEL_MAP.get(detail_level, 1024)


def using_endpoint(endpoint_url: str | None) -> bool:
    return bool(endpoint_url)


def get_model_bundle(
    model_path: str,
    use_4bit: bool,
    endpoint_url: str | None = None,
    endpoint_token: str | None = None,
) -> dict:
    global _model_bundle
    if _model_bundle is not None:
        return _model_bundle

    with _load_lock:
        if _model_bundle is not None:
            return _model_bundle
        if using_endpoint(endpoint_url):
            _model_bundle = {
                "backend": "endpoint",
                "model_path": model_path,
                "endpoint_url": endpoint_url,
                "endpoint_token": endpoint_token,
            }
            return _model_bundle
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Loading {model_path} on {device}" + (" (4-bit)" if use_4bit else "") + "...", flush=True)
        tokenizer, model, device = load_model(model_path, device=device, use_4bit=use_4bit)
        _model_bundle = {
            "backend": "local",
            "tokenizer": tokenizer,
            "model": model,
            "device": device,
            "model_path": model_path,
        }
        print("Model loaded.", flush=True)
        return _model_bundle


def preload(model_path: str, use_4bit: bool, endpoint_url: str | None, endpoint_token: str | None) -> None:
    if not using_endpoint(endpoint_url):
        get_model_bundle(model_path, use_4bit, endpoint_url, endpoint_token)


def device_status(use_4bit: bool, endpoint_url: str | None) -> dict:
    if using_endpoint(endpoint_url):
        return {
            "ready": True,
            "mode": "endpoint",
            "message": "Connected to remote inference endpoint",
        }
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
        quant = "4-bit" if use_4bit else "full precision"
        return {
            "ready": _model_bundle is not None,
            "mode": "local",
            "gpu": name,
            "vram_gb": round(vram, 1),
            "quantization": quant,
            "message": f"Ready on GPU · {name} · {vram:.1f} GB · {quant}",
        }
    return {
        "ready": _model_bundle is not None,
        "mode": "cpu",
        "message": "No GPU detected — generation will be very slow",
    }


def normalize_result(result: dict) -> dict:
    out = dict(result)
    if not out.get("resolved_title") and out.get("canonical_title"):
        out["resolved_title"] = out["canonical_title"]
    return out


def contains_uri(text: str) -> bool:
    return bool(re.search(r"https?://|conceptUri|esco_id|/occupation/|/skill/", text, re.I))


def validate_output(result: dict) -> tuple[bool, list[str]]:
    errors: list[str] = []
    normalized = normalize_result(result)
    raw = json.dumps(normalized, ensure_ascii=False)

    if contains_uri(raw):
        errors.append("Output contains URIs or ESCO identifiers")

    try:
        profile = ProfileOutputUCB.model_validate(normalized)
    except ValidationError as exc:
        return False, [f"Schema: {exc.errors()[0]['msg']}"]

    if profile.metrics.essential_count != len(profile.essential_skills):
        errors.append("Essential skill count mismatch")
    if profile.metrics.optional_count != len(profile.optional_skills):
        errors.append("Optional skill count mismatch")

    return len(errors) == 0, errors


def estimate_eta_seconds(max_new_tokens: int, use_4bit: bool, endpoint_url: str | None) -> float:
    global _last_gen_seconds
    if _last_gen_seconds and _last_gen_seconds > 0:
        scaled = _last_gen_seconds * (max_new_tokens / 1024)
        return max(30.0, min(scaled * 1.15, 300.0))
    if using_endpoint(endpoint_url):
        return 12.0 + max_new_tokens * 0.03
    if not torch.cuda.is_available():
        return 600.0 + max_new_tokens * 0.25
    if torch.cuda.is_available():
        vram_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
        if vram_gb <= 6.5 and use_4bit:
            return 25.0 + max_new_tokens * 0.065
        if use_4bit:
            return 20.0 + max_new_tokens * 0.04
    return 15.0 + max_new_tokens * 0.02


ProgressCallback = Callable[[float, float, str], None]


def run_profile_generation(
    *,
    input_type: str,
    language: str,
    text: str,
    max_new_tokens: int,
    model_path: str,
    use_4bit: bool,
    endpoint_url: str | None,
    endpoint_token: str | None,
    on_progress: ProgressCallback | None = None,
) -> tuple[dict, float, bool, list[str]]:
    global _last_gen_seconds

    text = (text or "").strip()
    if not text:
        raise ValueError("Please enter source text describing a role, posting, degree, or module.")

    if not _gen_lock.acquire(blocking=False):
        raise RuntimeError("Another profile is being generated. Please wait.")

    try:
        eta = estimate_eta_seconds(max_new_tokens, use_4bit, endpoint_url)
        bundle = get_model_bundle(model_path, use_4bit, endpoint_url, endpoint_token)

        if on_progress:
            on_progress(0, eta, "Starting analysis…")

        out: dict = {}
        err: dict = {}

        def worker() -> None:
            try:
                if bundle.get("backend") == "endpoint":
                    out["result"] = generate_profile_via_endpoint(
                        bundle["endpoint_url"],
                        bundle.get("endpoint_token"),
                        bundle["model_path"],
                        input_type,
                        language,
                        text,
                        max_new_tokens=max_new_tokens,
                    )
                else:
                    out["result"] = generate_profile(
                        bundle["tokenizer"],
                        bundle["model"],
                        bundle["device"],
                        input_type,
                        language,
                        text,
                        max_new_tokens=max_new_tokens,
                    )
            except Exception as exc:
                err["exc"] = exc

        start = time.perf_counter()
        thread = threading.Thread(target=worker, daemon=True)
        thread.start()

        tick = 0
        while thread.is_alive():
            elapsed = time.perf_counter() - start
            tick += 1
            if tick <= 2:
                stage = "Reading your description"
            elif tick <= 5:
                stage = "Identifying essential skills"
            elif tick <= 10:
                stage = "Finding optional skills and related roles"
            else:
                stage = "Finalizing your profile"
            if on_progress:
                on_progress(elapsed, eta, stage)
            time.sleep(1.0)

        thread.join()
        elapsed = time.perf_counter() - start

        if err.get("exc"):
            raise err["exc"]

        _last_gen_seconds = elapsed
        result = normalize_result(out["result"])
        schema_ok, errors = validate_output(result)
        return result, elapsed, schema_ok, errors
    finally:
        _gen_lock.release()
