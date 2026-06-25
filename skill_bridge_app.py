"""
Gradio UI for hicham-taoufik/SKILL-Bridge — ESCO v1.2.1 skill profiling (UCB schema).

Usage:
  python skill_bridge_app.py --4bit --model D:\\models\\SKILL-Bridge
"""

from __future__ import annotations

import argparse
import json
import os
import re
import tempfile
import threading
import time
from pathlib import Path

import gradio as gr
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
from stitch_theme import (
    DETAIL_LEVEL_MAP,
    INPUT_TYPE_STITCH,
    LANGUAGE_CODE,
    LANGUAGE_STITCH,
    stitch_css,
    stitch_empty_state,
    stitch_footer,
    stitch_form_intro,
    stitch_head_html,
    stitch_loading_state,
    stitch_nav,
    stitch_results_html,
)

HF_MODEL_URL = "https://huggingface.co/hicham-taoufik/SKILL-Bridge"

ASSETS_DIR = Path(__file__).resolve().parent / "assets"
BACKGROUND_IMAGE = ASSETS_DIR / "app_background.png"

INPUT_TYPE_OPTIONS = [(label, key) for key, label in INPUT_TYPE_STITCH.items()]
LANGUAGE_OPTIONS = list(LANGUAGE_STITCH.values())
DETAIL_LEVEL_OPTIONS = list(DETAIL_LEVEL_MAP.keys())

TEXT_PLACEHOLDERS = {
    "target_occupation": "Describe your career aspiration, paste a job posting, or outline course objectives here...",
    "job_title": "Paste a job posting or hiring profile. List responsibilities and requirements...",
    "degree": "Describe the degree programme and target career outcomes...",
    "module": "Describe the course module, learning objectives, and career track...",
}

PERSONA_EXAMPLES = [
    {
        "label": "Student",
        "input_type": "degree",
        "language": "English",
        "text": "Bachelor in Computer Science preparing for software developer roles.",
    },
    {
        "label": "Recruiter",
        "input_type": "job_title",
        "language": "French",
        "text": "Nous recrutons un chef de projet informatique. Listez les compétences essentielles et optionnelles.",
    },
    {
        "label": "Teacher",
        "input_type": "module",
        "language": "Arabic",
        "text": "مادة: قواعد البيانات — مسار مهندس برمجيات",
    },
    {
        "label": "Career Changer",
        "input_type": "target_occupation",
        "language": "French",
        "text": "Je souhaite devenir analyste de données. Quelles compétences sont requises ?",
    },
]

_model_bundle: dict | None = None
_load_lock = threading.Lock()
_last_gen_seconds: float | None = None


def using_inference_endpoint(endpoint_url: str | None) -> bool:
    return bool(endpoint_url)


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


def get_model_bundle(model_path: str, use_4bit: bool, endpoint_url: str | None = None, endpoint_token: str | None = None) -> dict:
    global _model_bundle
    if _model_bundle is not None:
        return _model_bundle

    with _load_lock:
        if _model_bundle is not None:
            return _model_bundle
        if using_inference_endpoint(endpoint_url):
            _model_bundle = {
                "backend": "endpoint",
                "model_path": model_path,
                "endpoint_url": endpoint_url,
                "endpoint_token": endpoint_token,
                "use_4bit": use_4bit,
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
            "use_4bit": use_4bit,
        }
        print("Model loaded.", flush=True)
        return _model_bundle


def device_info() -> str:
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
        return f"{name} · {vram:.1f} GB VRAM"
    return "CPU only (expect very slow inference)"


def runtime_status(use_4bit: bool, endpoint_url: str | None = None) -> str:
    if using_inference_endpoint(endpoint_url):
        return "Connected to remote inference endpoint"
    if torch.cuda.is_available():
        quant = "4-bit" if use_4bit else "full precision"
        return f"Ready on GPU · {device_info()} · {quant}"
    return "No GPU detected — generation will be very slow on CPU"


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
    if len(profile.essential_skills) > 30:
        errors.append("Too many essential skills (max 30)")
    if len(profile.optional_skills) > 30:
        errors.append("Too many optional skills (max 30)")

    return len(errors) == 0, errors


def estimate_eta_seconds(max_new_tokens: int, use_4bit: bool, endpoint_url: str | None = None) -> float:
    if BACKGROUND_IMAGE.exists():
        return f"/file={BACKGROUND_IMAGE.resolve().as_posix()}"
    return None


def background_image_url() -> str | None:
    if BACKGROUND_IMAGE.exists():
        return f"/file={BACKGROUND_IMAGE.resolve().as_posix()}"
    return None


def build_app_css() -> str:
    return stitch_css(background_image_url())


def resolve_language(language: str) -> str:
    if language in LANGUAGE_STITCH:
        return language
    return LANGUAGE_CODE.get(language, language)


def resolve_detail_tokens(detail_level: str) -> int:
    return DETAIL_LEVEL_MAP.get(detail_level, 1024)


def skills_plaintext(items: list[str]) -> str:
    return "\n".join(items) if items else ""


def estimate_eta_seconds(max_new_tokens: int, use_4bit: bool, endpoint_url: str | None = None) -> float:
    global _last_gen_seconds
    if _last_gen_seconds and _last_gen_seconds > 0:
        scaled = _last_gen_seconds * (max_new_tokens / 1024)
        return max(30.0, min(scaled * 1.15, 300.0))
    if using_inference_endpoint(endpoint_url):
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


def eta_range_label(max_new_tokens: int, use_4bit: bool, endpoint_url: str | None = None) -> str:
    eta = estimate_eta_seconds(max_new_tokens, use_4bit, endpoint_url)
    low = max(15, int(eta * 0.7))
    high = int(eta * 1.5)
    return f"~{low}–{high} seconds"


def progress_bar(pct: float, width: int = 24) -> str:
    pct = max(0.0, min(1.0, pct))
    filled = int(round(pct * width))
    return f"`{'█' * filled}{'░' * (width - filled)}` {pct * 100:.0f}%"


def format_live_status(
    elapsed: float,
    eta: float,
    stage: str,
    *,
    done: bool = False,
    actual: float | None = None,
) -> str:
    if done and actual is not None:
        return (
            f"**Done in {actual:.0f} seconds** — your profile is ready in the panel on the right."
        )

    remaining = max(0.0, eta - elapsed)
    pct = min(0.92, elapsed / eta) if eta > 0 else 0.1
    overdue = elapsed > eta * 1.25

    note = (
        "**Still working…** Complex profiles can take a bit longer. Please keep this tab open."
        if overdue
        else "**Analyzing your profile…** This usually takes about 1–2 minutes."
    )

    return (
        f"{note}\n\n"
        f"| | |\n| --- | --- |\n"
        f"| **Step** | {stage} |\n"
        f"| **Elapsed** | **{elapsed:.0f} s** |\n"
        f"| **Estimated total** | **~{eta:.0f} s** |\n"
        f"| **Remaining** | **~{remaining:.0f} s** |\n\n"
        f"{progress_bar(pct)}"
    )


def preview_eta_status(max_new_tokens: int, use_4bit: bool, endpoint_url: str | None = None) -> str:
    label = eta_range_label(int(max_new_tokens), use_4bit, endpoint_url)
    if using_inference_endpoint(endpoint_url):
        return f"Ready. Click **Generate profile** — expected wait: **{label}**."
    if not torch.cuda.is_available():
        return "No GPU detected. Generation may take many minutes on CPU."
    return f"Ready. Click **Generate profile** — expected wait: **{label}** on your GPU."


def _pending_outputs(elapsed: float, eta: float, stage: str, status_md: str) -> tuple:
    return (
        stitch_loading_state(elapsed, eta, stage),
        "",
        "",
        "",
        None,
        status_md,
    )


def _empty_outputs(use_4bit: bool, endpoint_url: str | None) -> tuple:
    return (
        stitch_empty_state(),
        "",
        "",
        "",
        None,
        preview_eta_status(1024, use_4bit, endpoint_url),
    )


def _run_generation_thread(
    bundle: dict,
    input_type: str,
    language: str,
    text: str,
    max_new_tokens: int,
    out: dict,
    err: dict,
) -> None:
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


def run_inference(
    input_type: str,
    language: str,
    text: str,
    max_new_tokens: int,
    model_path: str,
    use_4bit: bool,
    endpoint_url: str | None = None,
    endpoint_token: str | None = None,
    progress=gr.Progress(track_tqdm=False),
):
    text = (text or "").strip()
    if not text:
        raise gr.Error("Please describe a role, job posting, degree programme, or course module.")

    max_new_tokens = int(max_new_tokens)
    eta = estimate_eta_seconds(max_new_tokens, use_4bit, endpoint_url)

    progress(0.02, desc="Preparing…")
    bundle = get_model_bundle(model_path, use_4bit, endpoint_url, endpoint_token)

    yield _pending_outputs(
        0,
        eta,
        "Connecting to server…" if using_inference_endpoint(endpoint_url) else "Reading your description",
        format_live_status(
            0,
            eta,
            "Connecting to server…" if using_inference_endpoint(endpoint_url) else "Starting analysis…",
        ),
    )

    out: dict = {}
    err: dict = {}
    worker = threading.Thread(
        target=_run_generation_thread,
        args=(bundle, input_type, language, text, max_new_tokens, out, err),
        daemon=True,
    )
    start = time.perf_counter()
    worker.start()

    tick = 0
    while worker.is_alive():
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
        status_md = format_live_status(elapsed, eta, stage)
        progress(min(0.9, elapsed / eta) if eta else 0.5, desc=f"{elapsed:.0f}s / ~{eta:.0f}s")
        yield _pending_outputs(elapsed, eta, stage, status_md)
        time.sleep(1.0)

    worker.join()
    gen_elapsed = time.perf_counter() - start

    if err.get("exc"):
        exc = err["exc"]
        if isinstance(exc, json.JSONDecodeError):
            raise gr.Error(f"The model returned invalid data. Please try again. ({exc})") from exc
        if isinstance(exc, torch.cuda.OutOfMemoryError):
            raise gr.Error("GPU out of memory — close other apps and try again with a lower detail level.") from exc
        raise gr.Error(f"Generation failed: {exc}") from exc

    global _last_gen_seconds
    _last_gen_seconds = gen_elapsed

    yield _pending_outputs(gen_elapsed, eta, "Checking profile quality…", format_live_status(gen_elapsed, eta, "Checking profile quality…"))

    result = normalize_result(out["result"])
    schema_ok, errors = validate_output(result)

    essential = result.get("essential_skills") or []
    optional = result.get("optional_skills") or []

    json_str = json.dumps(result, ensure_ascii=False, indent=2)
    dl_path = Path(tempfile.gettempdir()) / "skill_bridge_profile.json"
    dl_path.write_text(json_str, encoding="utf-8")

    progress(1.0, desc=f"Done in {gen_elapsed:.0f}s")
    yield (
        stitch_results_html(result, gen_elapsed, schema_ok, errors),
        skills_plaintext(essential),
        skills_plaintext(optional),
        json_str,
        str(dl_path),
        format_live_status(gen_elapsed, eta, "", done=True, actual=gen_elapsed),
    )


def build_ui(
    model_path: str,
    use_4bit: bool,
    endpoint_url: str | None = None,
    endpoint_token: str | None = None,
) -> gr.Blocks:
    with gr.Blocks(title="SKILL-Bridge") as demo:
        gr.HTML(stitch_nav())

        with gr.Row():
            with gr.Column(scale=5):
                gr.HTML(stitch_form_intro())
                with gr.Group(elem_classes=["stitch-card"]):
                    gr.HTML('<label class="stitch-label">Quick Start Presets</label>')
                    persona_btns: list[gr.Button] = []
                    with gr.Row(elem_classes=["stitch-preset-row"]):
                        for persona in PERSONA_EXAMPLES:
                            persona_btns.append(gr.Button(persona["label"], size="sm"))

                    gr.HTML('<label class="stitch-label-plain">Analysis Target</label>')
                    input_type = gr.Radio(
                        choices=INPUT_TYPE_OPTIONS,
                        value="target_occupation",
                        label=None,
                        show_label=False,
                    )

                    with gr.Row():
                        language = gr.Dropdown(
                            choices=LANGUAGE_OPTIONS,
                            value="French",
                            label="Source Language",
                        )
                        detail_level = gr.Dropdown(
                            choices=DETAIL_LEVEL_OPTIONS,
                            value="Standard",
                            label="Extraction Detail",
                        )

                    text = gr.Textbox(
                        label="Source Text",
                        placeholder=TEXT_PLACEHOLDERS["target_occupation"],
                        lines=8,
                        value="Je souhaite devenir analyste de données. Quelles compétences sont requises ?",
                    )

                    with gr.Row():
                        run_btn = gr.Button("Generate Profile", variant="primary", scale=2, elem_classes=["stitch-generate-btn"])
                        clear_btn = gr.Button("Clear", scale=1)

                    gen_status = gr.Markdown(preview_eta_status(1024, use_4bit, endpoint_url))

            with gr.Column(scale=6, elem_classes=["stitch-right-col"]):
                right_panel = gr.HTML(stitch_empty_state())
                with gr.Accordion("Copy skill lists", open=False):
                    essential_copy = gr.Textbox(label="Essential skills", buttons=["copy"], lines=4, interactive=False)
                    optional_copy = gr.Textbox(label="Optional skills", buttons=["copy"], lines=4, interactive=False)
                with gr.Accordion("Export JSON", open=False):
                    json_out = gr.Code(language="json", label="Structured output")
                    json_download = gr.DownloadButton("Export JSON", variant="secondary")

        gr.HTML(stitch_footer(HF_MODEL_URL))

        def on_input_type_change(choice: str):
            return gr.update(placeholder=TEXT_PLACEHOLDERS.get(choice, TEXT_PLACEHOLDERS["target_occupation"]))

        input_type.change(on_input_type_change, inputs=[input_type], outputs=[text])

        def on_detail_change(detail: str) -> str:
            tokens = resolve_detail_tokens(detail)
            return preview_eta_status(tokens, use_4bit, endpoint_url)

        detail_level.change(on_detail_change, inputs=[detail_level], outputs=[gen_status])

        def run_with_config(
            input_type: str,
            language_label: str,
            text: str,
            detail: str,
            progress=gr.Progress(track_tqdm=False),
        ):
            yield from run_inference(
                input_type,
                resolve_language(language_label),
                text,
                resolve_detail_tokens(detail),
                model_path,
                use_4bit,
                endpoint_url=endpoint_url,
                endpoint_token=endpoint_token,
                progress=progress,
            )

        outputs = [right_panel, essential_copy, optional_copy, json_out, json_download, gen_status]

        run_btn.click(
            fn=run_with_config,
            inputs=[input_type, language, text, detail_level],
            outputs=outputs,
            show_progress="full",
        )

        clear_btn.click(
            lambda: _empty_outputs(use_4bit, endpoint_url),
            outputs=outputs,
        )

        for btn, persona in zip(persona_btns, PERSONA_EXAMPLES):
            btn.click(
                lambda p=persona: (p["input_type"], p["language"], p["text"]),
                outputs=[input_type, language, text],
            )

    return demo


def patch_gradio_localhost_check() -> None:
    """Gradio probes localhost with HEAD; that often fails on Windows (proxy/405)."""
    import warnings

    import httpx
    import gradio.networking as networking

    def url_ok(url: str) -> bool:
        for method in ("head", "get"):
            try:
                for _ in range(8):
                    with warnings.catch_warnings():
                        warnings.filterwarnings("ignore")
                        request = httpx.head if method == "head" else httpx.get
                        response = request(
                            url,
                            timeout=5,
                            verify=False,
                            follow_redirects=True,
                        )
                    if response.status_code in (200, 401, 302, 303, 307, 405):
                        return True
                    time.sleep(0.5)
            except Exception:
                continue
        # Server already passed startup-events; don't block the user on a flaky probe.
        return True

    networking.url_ok = url_ok

    bypass = "localhost,127.0.0.1,0.0.0.0"
    for key in ("NO_PROXY", "no_proxy"):
        current = os.environ.get(key, "")
        if "localhost" not in current.lower():
            os.environ[key] = f"{current},{bypass}".strip(",")


def main() -> None:
    patch_gradio_localhost_check()

    parser = argparse.ArgumentParser(description="SKILL-Bridge Gradio app")
    parser.add_argument("--model", default=None, help="HF id or local path")
    parser.add_argument("--4bit", dest="use_4bit", action="store_true", help="Force 4-bit quantization")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7862)
    parser.add_argument("--share", action="store_true", help="Create a public Gradio link")
    parser.add_argument("--endpoint-url", default=None, help="Hugging Face Inference Endpoint URL")
    args = parser.parse_args()

    model_path = resolve_model_path(args.model)
    use_4bit = should_use_4bit(args.use_4bit)
    endpoint_url = args.endpoint_url
    endpoint_token = os.getenv("HF_TOKEN")

    print("=" * 60, flush=True)
    print("SKILL-Bridge — initializing inference backend", flush=True)
    if endpoint_url:
        print(f"Using Hugging Face Inference Endpoint: {endpoint_url}", flush=True)
    else:
        print("Using local model backend", flush=True)
        print("Preloading model (~4 min on 6 GB VRAM)…", flush=True)
    print("=" * 60, flush=True)

    if not endpoint_url:
        get_model_bundle(model_path, use_4bit)

    demo = build_ui(model_path, use_4bit, endpoint_url=endpoint_url, endpoint_token=endpoint_token)
    demo.queue(default_concurrency_limit=1).launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
        show_error=True,
        theme=gr.themes.Base(primary_hue="blue", secondary_hue="slate"),
        css=build_app_css(),
        head=stitch_head_html(),
        allowed_paths=[str(ASSETS_DIR.resolve())],
    )


if __name__ == "__main__":
    main()
