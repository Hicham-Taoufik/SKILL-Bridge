"""Shared normalize / set-F1 helpers for Phase 1 NLP baselines."""

from __future__ import annotations

import json
import re
from typing import Any, Iterable

WS = re.compile(r"\s+")


def normalize_label(s: str) -> str:
    return WS.sub(" ", s.strip().lower())


def norm_set(labels: Iterable[str] | None) -> set[str]:
    if not labels:
        return set()
    out: set[str] = set()
    for x in labels:
        if isinstance(x, str):
            n = normalize_label(x)
            if n:
                out.add(n)
    return out


def set_counts(pred: set[str], gold: set[str]) -> tuple[int, int, int]:
    return len(pred & gold), len(pred - gold), len(gold - pred)


def prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * p * r / (p + r)) if (p + r) else 0.0
    return {"precision": p, "recall": r, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def micro_f1(pairs: list[tuple[set[str], set[str]]]) -> dict[str, float]:
    tp = fp = fn = 0
    for pred, gold in pairs:
        t, f_p, f_n = set_counts(pred, gold)
        tp += t
        fp += f_p
        fn += f_n
    return prf(tp, fp, fn)


def extract_gold_from_assistant(assistant_content: str) -> dict[str, set[str]]:
    data = json.loads(assistant_content)
    ess = norm_set(data.get("essential_skills"))
    opt = norm_set(data.get("optional_skills"))
    return {
        "essential": ess,
        "optional": opt,
        "combined": ess | opt,
        "resolved_title": (data.get("resolved_title") or "").strip(),
        "raw": data,
    }


def extract_pred_from_raw_json(raw_json: str | None) -> dict[str, set[str]] | None:
    if not raw_json:
        return None
    try:
        data = json.loads(raw_json)
    except Exception:
        return None
    if not isinstance(data, dict):
        return None
    ess = norm_set(data.get("essential_skills"))
    opt = norm_set(data.get("optional_skills"))
    return {"essential": ess, "optional": opt, "combined": ess | opt, "raw": data}


def load_jsonl(path) -> list[dict[str, Any]]:
    from pathlib import Path

    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows
