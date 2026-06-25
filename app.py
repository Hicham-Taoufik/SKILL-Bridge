from __future__ import annotations

import os

from run_skill_bridge import MODEL_ID
from skill_bridge_app import build_ui


def env_flag(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


model_path = os.getenv("MODEL_ID", MODEL_ID)
use_4bit = env_flag("USE_4BIT", True)
endpoint_url = os.getenv("HF_INFERENCE_ENDPOINT_URL")
endpoint_token = os.getenv("HF_TOKEN")

demo = build_ui(model_path, use_4bit, endpoint_url=endpoint_url, endpoint_token=endpoint_token)
demo.queue(default_concurrency_limit=1)


if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.getenv("PORT", "7860")),
        show_error=True,
    )