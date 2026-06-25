"""
SKILL-Bridge web server — FastAPI + Stitch HTML frontend.

Usage:
  python skill_bridge_server.py --4bit --model D:\\models\\SKILL-Bridge --port 7863
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from inference_service import (
    device_status,
    preload,
    resolve_detail_tokens,
    resolve_language,
    resolve_model_path,
    run_profile_generation,
    should_use_4bit,
)
from stitch_theme import stitch_results_html

ROOT = Path(__file__).resolve().parent
FRONTEND = ROOT / "frontend"
ASSETS = ROOT / "assets"
HF_MODEL_URL = "https://huggingface.co/hicham-taoufik/SKILL-Bridge"

app = FastAPI(title="SKILL-Bridge", version="1.0.0")

# Set at startup from CLI args
_runtime: dict = {}


class GenerateRequest(BaseModel):
    input_type: str = Field(..., pattern="^(target_occupation|job_title|degree|module)$")
    language: str
    text: str
    detail_level: str = "Standard"


def sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(FRONTEND / "index.html")


@app.get("/api/status")
async def api_status() -> dict:
    cfg = _runtime
    status = device_status(cfg["use_4bit"], cfg.get("endpoint_url"))
    status["model"] = cfg["model_path"]
    status["hf_url"] = HF_MODEL_URL
    return status


@app.post("/api/generate")
async def api_generate(body: GenerateRequest) -> StreamingResponse:
    cfg = _runtime
    language = resolve_language(body.language)
    max_new_tokens = resolve_detail_tokens(body.detail_level)
    loop = asyncio.get_event_loop()
    queue: asyncio.Queue[tuple[str, dict] | None] = asyncio.Queue()

    def on_progress(elapsed: float, eta: float, stage: str) -> None:
        pct = min(92, int(100 * elapsed / eta)) if eta > 0 else 10
        loop.call_soon_threadsafe(
            queue.put_nowait,
            (
                "progress",
                {
                    "elapsed": round(elapsed, 1),
                    "eta": round(eta, 1),
                    "remaining": max(0, round(eta - elapsed, 1)),
                    "stage": stage,
                    "percent": pct,
                },
            ),
        )

    def run_sync() -> None:
        try:
            result, elapsed, schema_ok, errors = run_profile_generation(
                input_type=body.input_type,
                language=language,
                text=body.text,
                max_new_tokens=max_new_tokens,
                model_path=cfg["model_path"],
                use_4bit=cfg["use_4bit"],
                endpoint_url=cfg.get("endpoint_url"),
                endpoint_token=cfg.get("endpoint_token"),
                on_progress=on_progress,
            )
            html = stitch_results_html(result, elapsed, schema_ok, errors)
            essential = result.get("essential_skills") or []
            optional = result.get("optional_skills") or []
            loop.call_soon_threadsafe(
                queue.put_nowait,
                (
                    "complete",
                    {
                        "html": html,
                        "json": result,
                        "essential_text": "\n".join(essential),
                        "optional_text": "\n".join(optional),
                        "elapsed": round(elapsed, 1),
                        "schema_ok": schema_ok,
                        "errors": errors,
                    },
                ),
            )
        except Exception as exc:
            loop.call_soon_threadsafe(queue.put_nowait, ("error", {"message": str(exc)}))
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, None)

    asyncio.create_task(asyncio.to_thread(run_sync))

    async def stream():
        while True:
            item = await queue.get()
            if item is None:
                break
            event, payload = item
            yield sse(event, payload)

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


app.mount("/static", StaticFiles(directory=str(FRONTEND)), name="static")
if ASSETS.exists():
    app.mount("/assets", StaticFiles(directory=str(ASSETS)), name="assets")


def main() -> None:
    parser = argparse.ArgumentParser(description="SKILL-Bridge web server")
    parser.add_argument("--model", default=None)
    parser.add_argument("--4bit", dest="use_4bit", action="store_true")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7863)
    parser.add_argument("--endpoint-url", default=None)
    args = parser.parse_args()

    model_path = resolve_model_path(args.model)
    use_4bit = should_use_4bit(args.use_4bit)

    _runtime.update(
        {
            "model_path": model_path,
            "use_4bit": use_4bit,
            "endpoint_url": args.endpoint_url,
            "endpoint_token": os.getenv("HF_TOKEN"),
        }
    )

    print("=" * 60, flush=True)
    print("SKILL-Bridge web server", flush=True)
    print(f"Model: {model_path}", flush=True)
    if args.endpoint_url:
        print(f"Endpoint: {args.endpoint_url}", flush=True)
    else:
        print("Preloading model (~3–4 min on 6 GB VRAM)…", flush=True)
        preload(
            model_path,
            use_4bit,
            args.endpoint_url,
            os.getenv("HF_TOKEN"),
        )
    print("=" * 60, flush=True)
    print(f"Open http://{args.host}:{args.port}", flush=True)
    print("=" * 60, flush=True)

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
