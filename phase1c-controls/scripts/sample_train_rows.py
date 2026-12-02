#!/usr/bin/env python3
"""Stratified sample of Phase 1b train rows for memorisation probe."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

EMPTY = "EMPTY_OR_UNMATCHED"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--train",
        type=Path,
        default=Path(
            "/home/aphelionx1/SKILL-Bridge/phase1b-eval/data/ucb_profiles_v2_concept_disjoint_train.jsonl"
        ),
    )
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    args = ap.parse_args()

    rows = []
    for i, line in enumerate(args.train.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        obj = json.loads(line)
        meta = obj.get("meta") or {}
        if meta.get("concept_id") == EMPTY:
            continue
        lang = meta.get("language") or ""
        itype = meta.get("input_type") or ""
        rows.append((i, lang, itype, obj))

    by_cell: dict[tuple[str, str], list[tuple[int, dict]]] = defaultdict(list)
    for i, lang, itype, obj in rows:
        by_cell[(lang, itype)].append((i, obj))

    rng = np.random.default_rng(args.seed)
    cells = sorted(by_cell.keys())
    # proportional allocation
    total = len(rows)
    alloc = {}
    remaining = args.n
    for j, cell in enumerate(cells):
        if j == len(cells) - 1:
            alloc[cell] = remaining
        else:
            k = max(1, int(round(args.n * len(by_cell[cell]) / total)))
            k = min(k, len(by_cell[cell]), remaining - (len(cells) - j - 1))
            alloc[cell] = k
            remaining -= k

    sampled = []
    for cell in cells:
        pool = by_cell[cell]
        k = min(alloc[cell], len(pool))
        idx = rng.choice(len(pool), size=k, replace=False)
        for t in idx:
            src_i, obj = pool[int(t)]
            out = dict(obj)
            meta = dict(out.get("meta") or {})
            meta["phase1c_train_sample_source_row"] = src_i
            out["meta"] = meta
            sampled.append(out)

    rng.shuffle(sampled)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for obj in sampled:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")

    counts: dict[str, int] = defaultdict(int)
    for obj in sampled:
        m = obj.get("meta") or {}
        counts[f"{m.get('language')}|{m.get('input_type')}"] += 1
    man = {
        "seed": args.seed,
        "n_requested": args.n,
        "n_written": len(sampled),
        "exclude": EMPTY,
        "source_train": str(args.train),
        "strata_counts": dict(sorted(counts.items())),
        "command": f"sample_train_rows.py --n {args.n} --seed {args.seed}",
    }
    args.manifest.write_text(json.dumps(man, indent=2), encoding="utf-8")
    print(json.dumps(man, indent=2))


if __name__ == "__main__":
    main()
