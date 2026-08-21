#!/usr/bin/env python3
"""Recompute locked Phase 1 headlines from frozen predictions + splits.

Does not re-decode the model. Fail if rounded headlines drift from the lock file.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from f1_common import (  # noqa: E402
    extract_gold_from_assistant,
    extract_pred_from_raw_json,
    load_jsonl,
    micro_f1,
    normalize_label,
)

WS = re.compile(r"\s+")
LOCK_PATH = ROOT / "locks" / "PHASE1_NUMBERS_LOCKED.json"


def user_text(row: dict) -> str:
    user = next(m["content"] for m in row["messages"] if m["role"] == "user")
    m = re.search(r"(?m)^text:\s*(.*)$", user)
    raw = m.group(1).strip() if m else user
    return WS.sub(" ", raw.strip().lower())


def tokens(s: str) -> set[str]:
    return {t for t in re.split(r"[^\w]+", s, flags=re.UNICODE) if t}


def gold_fp(row: dict) -> frozenset[str]:
    assistant = next(m["content"] for m in row["messages"] if m["role"] == "assistant")
    return frozenset(extract_gold_from_assistant(assistant)["combined"])


def score_pred(pred_path: Path, golds: list[dict]) -> dict:
    preds = load_jsonl(pred_path)
    by_id = {int(p["row_id"]): p for p in preds}
    pairs = []
    schema_ok = 0
    for rid, g in enumerate(golds):
        p = by_id[rid]
        assistant = next(m["content"] for m in g["messages"] if m["role"] == "assistant")
        gold = extract_gold_from_assistant(assistant)["combined"]
        pred_sets = extract_pred_from_raw_json(p.get("raw_json"))
        pred = pred_sets["combined"] if pred_sets else set()
        pairs.append((pred, gold))
        if (p.get("structural") or {}).get("schema_ok"):
            schema_ok += 1
    point = micro_f1(pairs)
    rng = np.random.default_rng(42)
    n = len(pairs)
    scores = np.empty(1000, dtype=np.float64)
    for b in range(1000):
        idx = rng.integers(0, n, size=n)
        scores[b] = micro_f1([pairs[i] for i in idx])["f1"]
    lo, hi = np.quantile(scores, [0.025, 0.975])
    return {
        "n": n,
        "schema_pct": round(100.0 * schema_ok / n, 1),
        "micro_f1": round(point["f1"], 3),
        "micro_f1_raw": point["f1"],
        "ci95": [round(float(lo), 3), round(float(hi), 3)],
    }


def leakage(train: list[dict], test: list[dict]) -> dict:
    train_fp = {gold_fp(r) for r in train}
    train_txt = {user_text(r) for r in train}
    train_tok = [(t, tokens(t)) for t in train_txt]

    n = len(test)
    fp_hit = exact = near = 0
    for row in test:
        fp = gold_fp(row)
        if fp in train_fp:
            fp_hit += 1
        txt = user_text(row)
        if txt in train_txt:
            exact += 1
            continue
        tt = tokens(txt)
        if not tt:
            continue
        for _, tr in train_tok:
            if not tr:
                continue
            jac = len(tt & tr) / len(tt | tr)
            if jac >= 0.9:
                near += 1
                break
    fp_pct2 = round(100.0 * fp_hit / n, 2)
    return {
        "fingerprint_pct": round(fp_pct2, 1),
        "exact_or_near_pct": round(100.0 * (exact + near) / n, 1),
        "fingerprint_n": fp_hit,
        "exact_n": exact,
        "near_n": near,
        "n": n,
    }


def check(name: str, got, want, tol: float) -> bool:
    ok = abs(float(got) - float(want)) <= tol
    flag = "PASS" if ok else "FAIL"
    print(f"  [{flag}] {name}: got {got}  lock {want}")
    return ok


def main() -> int:
    lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    golds = load_jsonl(ROOT / "data" / "ucb_profiles_v2_test.jsonl")
    train = load_jsonl(ROOT / "data" / "ucb_profiles_v2_train.jsonl")

    sb = score_pred(ROOT / "predictions" / "structural_990.jsonl", golds)
    r1 = score_pred(ROOT / "predictions" / "baseline_r1_text_990.jsonl", golds)
    r2 = score_pred(ROOT / "predictions" / "baseline_r2_dense_990.jsonl", golds)
    leak = leakage(train, golds)

    print("=== Phase A3 reproduce (frozen preds, no decode) ===")
    print(json.dumps({"SKILL-Bridge": sb, "R1": r1, "R2": r2, "leakage": leak}, indent=2))
    print("--- vs lock ---")
    ok = True
    ok &= check("schema_pct", sb["schema_pct"], lock["schema_pct"], 0.05)
    ok &= check("sb_f1", sb["micro_f1"], lock["sb_f1"], 0.0005)
    ok &= check("r1_f1", r1["micro_f1"], lock["r1_f1"], 0.0005)
    ok &= check("r2_f1", r2["micro_f1"], lock["r2_f1"], 0.0005)
    ok &= check("fingerprint_pct", leak["fingerprint_pct"], lock["fingerprint_pct"], 0.05)
    out = ROOT / "reports" / "reproduce_locked.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps({"ok": ok, "sb": sb, "r1": r1, "r2": r2, "leakage": leak}, indent=2),
        encoding="utf-8",
    )
    print("wrote", out)
    if not ok:
        print("LOCKED NUMBER DRIFT")
        return 1
    print("ALL LOCKED HEADLINES MATCH")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
