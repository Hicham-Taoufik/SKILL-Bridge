#!/usr/bin/env python3
"""
HF/TRL QLoRA SFT for ESCO UCB v2 — fresh adapter on Qwen/Qwen3.5-4B (not v1 Base LoRA).

Does NOT load or continue esco_ucb_profiles_qlora (v1 Base adapter).
"""

from __future__ import annotations

import os
from pathlib import Path

from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

TRAIN_JSONL = os.environ.get(
    "ESCO_TRAIN_JSONL",
    str(
        Path(__file__).resolve().parents[1]
        / "data/ucb_profiles_v2_concept_disjoint_train.jsonl"
    ),
)
# Post-trained Qwen3.5 (instruct-style); use enable_thinking=False at inference.
BASE_MODEL = os.environ.get("ESCO_BASE_MODEL", "Qwen/Qwen3.5-4B")
CKPT_DIR = os.environ.get(
    "ESCO_CKPT_DIR",
    "/home/aphelionx1/finetune/checkpoints/skill_bridge_phase1b_concept_disjoint",
)
RUN_NAME = os.environ.get("ESCO_RUN_NAME", "skill-bridge-phase1b-concept-disjoint")

MICRO_BATCH = int(os.environ.get("ESCO_MICRO_BATCH_SIZE", "2"))
GRAD_ACCUM = int(os.environ.get("ESCO_GRAD_ACCUM", "8"))
SEQ_LENGTH = int(os.environ.get("ESCO_SEQ_LENGTH", "6144"))
LR = float(os.environ.get("ESCO_LR", "1e-4"))
MAX_EPOCHS = int(os.environ.get("ESCO_MAX_EPOCHS", "2"))
SAVE_STEPS = int(os.environ.get("ESCO_SAVE_STEPS", "250"))
LORA_R = int(os.environ.get("ESCO_LORA_R", "64"))
LORA_ALPHA = int(os.environ.get("ESCO_LORA_ALPHA", "128"))


def main() -> None:
    import torch

    print(f"HF QLoRA — base: {BASE_MODEL}")
    print(f"Train: {TRAIN_JSONL}")
    print(f"Checkpoint (new, separate from v1): {CKPT_DIR}")
    print(f"batch={MICRO_BATCH} grad_accum={GRAD_ACCUM} seq_length={SEQ_LENGTH} lr={LR}")

    v1_dir = "/home/aphelionx1/finetune/checkpoints/esco_ucb_profiles_qlora"
    if os.path.abspath(CKPT_DIR) == os.path.abspath(v1_dir):
        raise SystemExit("Refusing to overwrite v1 checkpoint. Use ESCO_CKPT_DIR=..._qlora_v2")

    Path(CKPT_DIR).mkdir(parents=True, exist_ok=True)

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=bnb,
        device_map="auto",
        trust_remote_code=True,
    )

    lora = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )

    ds = load_dataset("json", data_files=TRAIN_JSONL, split="train")

    def formatting_func(example: dict) -> str:
        return tokenizer.apply_chat_template(
            example["messages"],
            tokenize=False,
            add_generation_prompt=False,
            chat_template_kwargs={"enable_thinking": False},
        )

    training_args = SFTConfig(
        output_dir=CKPT_DIR,
        per_device_train_batch_size=MICRO_BATCH,
        gradient_accumulation_steps=GRAD_ACCUM,
        learning_rate=LR,
        num_train_epochs=MAX_EPOCHS,
        bf16=True,
        logging_steps=10,
        save_steps=SAVE_STEPS,
        save_total_limit=5,
        report_to="none",
        gradient_checkpointing=True,
        optim="adamw_torch",
        warmup_ratio=0.03,
        lr_scheduler_type="cosine",
        max_length=SEQ_LENGTH,
        packing=False,
        assistant_only_loss=True,
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=ds,
        processing_class=tokenizer,
        peft_config=lora,
        formatting_func=formatting_func,
    )
    trainer.train()
    trainer.save_model(CKPT_DIR)
    tokenizer.save_pretrained(CKPT_DIR)
    marker = Path(CKPT_DIR) / "training_complete.marker"
    marker.write_text(f"run={RUN_NAME}\nbase={BASE_MODEL}\n", encoding="utf-8")
    print(f"Training complete. Adapter saved to {CKPT_DIR}")


if __name__ == "__main__":
    main()
