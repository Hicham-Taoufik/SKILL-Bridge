#!/usr/bin/env python3
"""kNN-over-train baseline (non-circular). No ESCO occupation→skill lookup."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent / "phase1b-eval" / "scripts"))
from f1_common import (  # noqa: E402
    extract_gold_from_assistant,
    load_jsonl,
    micro_f1,
    normalize_label,
)

EMPTY = "EMPTY_OR_UNMATCHED"


def parse_user_text(user_content: str) -> tuple[str, str, str]:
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


def row_query(obj: dict) -> str:
    user = next(m["content"] for m in obj["messages"] if m["role"] == "user")
    itype, lang, text = parse_user_text(user)
    meta = obj.get("meta") or {}
    itype = itype or meta.get("input_type") or ""
    lang = lang or meta.get("language") or ""
    # E5 prefers "query: ..." / "passage: ..."
    return f"query: input_type={itype}; language={lang}; text={text}"


def row_passage(obj: dict) -> str:
    user = next(m["content"] for m in obj["messages"] if m["role"] == "user")
    itype, lang, text = parse_user_text(user)
    meta = obj.get("meta") or {}
    itype = itype or meta.get("input_type") or ""
    lang = lang or meta.get("language") or ""
    return f"passage: input_type={itype}; language={lang}; text={text}"


def gold_combined(obj: dict) -> set[str]:
    asst = next(m["content"] for m in obj["messages"] if m["role"] == "assistant")
    return extract_gold_from_assistant(asst)["combined"]


def bootstrap_cluster(pairs, concept_ids, rng, B=1000):
    by_c = defaultdict(list)
    for i, c in enumerate(concept_ids):
        by_c[c].append(i)
    clusters = list(by_c.keys())
    n_c = len(clusters)
    point = micro_f1(pairs)
    scores = np.empty(B)
    for b in range(B):
        chosen = [clusters[i] for i in rng.integers(0, n_c, size=n_c)]
        sample = []
        for c in chosen:
            sample.extend(pairs[i] for i in by_c[c])
        scores[b] = micro_f1(sample)["f1"]
    lo, hi = np.quantile(scores, [0.025, 0.975])
    return {
        "point": point,
        "bootstrap_cluster": {
            "B": B,
            "n_clusters": n_c,
            "mean": float(scores.mean()),
            "std": float(scores.std(ddof=1)),
            "ci95": [float(lo), float(hi)],
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--train",
        type=Path,
        default=Path(
            "/home/aphelionx1/SKILL-Bridge/phase1b-eval/data/ucb_profiles_v2_concept_disjoint_train.jsonl"
        ),
    )
    ap.add_argument(
        "--test",
        type=Path,
        default=Path(
            "/home/aphelionx1/SKILL-Bridge/phase1b-eval/data/ucb_profiles_v2_concept_disjoint_test.jsonl"
        ),
    )
    ap.add_argument("--model", default="intfloat/multilingual-e5-base")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "baselines")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(args.model)

    train_all = load_jsonl(args.train)
    test_all = load_jsonl(args.test)

    train_idx = []
    train_passages = []
    train_skills = []
    train_concepts = []
    for i, obj in enumerate(train_all):
        meta = obj.get("meta") or {}
        if meta.get("concept_id") == EMPTY:
            continue
        train_idx.append(i)
        train_passages.append(row_passage(obj))
        train_skills.append(gold_combined(obj))
        train_concepts.append(meta.get("concept_id") or f"row:{i}")

    # concept canonical gold = union of skills for that concept in train
    concept_skills: dict[str, set[str]] = defaultdict(set)
    for c, sk in zip(train_concepts, train_skills):
        concept_skills[c] |= sk

    print(f"Encoding {len(train_passages)} train passages...", flush=True)
    train_emb = model.encode(
        train_passages,
        batch_size=args.batch_size,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    # one embedding per concept (mean of its train rows)
    concept_ids_unique = sorted(concept_skills.keys())
    concept_to_row_idxs = defaultdict(list)
    for j, c in enumerate(train_concepts):
        concept_to_row_idxs[c].append(j)
    concept_emb = []
    for c in concept_ids_unique:
        idxs = concept_to_row_idxs[c]
        concept_emb.append(train_emb[idxs].mean(axis=0))
    concept_emb = np.stack(concept_emb)
    concept_emb = concept_emb / np.linalg.norm(concept_emb, axis=1, keepdims=True)

    test_queries = []
    test_meta = []
    for i, obj in enumerate(test_all):
        meta = obj.get("meta") or {}
        if meta.get("concept_id") == EMPTY:
            continue
        test_queries.append(row_query(obj))
        test_meta.append(
            {
                "row_id": i,
                "concept_id": meta.get("concept_id"),
                "gold": gold_combined(obj),
            }
        )

    print(f"Encoding {len(test_queries)} test queries...", flush=True)
    test_emb = model.encode(
        test_queries,
        batch_size=args.batch_size,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    # kNN-1 over train rows
    sims = test_emb @ train_emb.T
    nn = sims.argmax(axis=1)
    knn1_pairs = []
    knn1_concepts = []
    knn1_preds = []
    for ti, j in enumerate(nn):
        pred = train_skills[int(j)]
        gold = test_meta[ti]["gold"]
        knn1_pairs.append((pred, gold))
        knn1_concepts.append(test_meta[ti]["concept_id"])
        knn1_preds.append(
            {
                "row_id": test_meta[ti]["row_id"],
                "concept_id": test_meta[ti]["concept_id"],
                "nn_train_row": train_idx[int(j)],
                "nn_train_concept": train_concepts[int(j)],
                "sim": float(sims[ti, j]),
                "pred_skills": sorted(pred),
                "mode": "knn1",
            }
        )

    # kNN-concept
    sims_c = test_emb @ concept_emb.T
    nn_c = sims_c.argmax(axis=1)
    knnc_pairs = []
    knnc_concepts = []
    knnc_preds = []
    for ti, j in enumerate(nn_c):
        c = concept_ids_unique[int(j)]
        pred = concept_skills[c]
        gold = test_meta[ti]["gold"]
        knnc_pairs.append((pred, gold))
        knnc_concepts.append(test_meta[ti]["concept_id"])
        knnc_preds.append(
            {
                "row_id": test_meta[ti]["row_id"],
                "concept_id": test_meta[ti]["concept_id"],
                "nn_train_concept": c,
                "sim": float(sims_c[ti, j]),
                "pred_skills": sorted(pred),
                "mode": "knn_concept",
            }
        )

    rng = np.random.default_rng(args.seed)
    s1 = bootstrap_cluster(knn1_pairs, knn1_concepts, rng, 1000)
    rng2 = np.random.default_rng(args.seed + 1)
    sc = bootstrap_cluster(knnc_pairs, knnc_concepts, rng2, 1000)

    def round_boot(b):
        return {
            "micro_f1": round(b["point"]["f1"], 6),
            "precision": round(b["point"]["precision"], 6),
            "recall": round(b["point"]["recall"], 6),
            "bootstrap_cluster": {
                **b["bootstrap_cluster"],
                "mean": round(b["bootstrap_cluster"]["mean"], 6),
                "std": round(b["bootstrap_cluster"]["std"], 6),
                "ci95": [round(x, 6) for x in b["bootstrap_cluster"]["ci95"]],
            },
        }

    report = {
        "embedder": args.model,
        "n_train_rows_indexed": len(train_passages),
        "n_train_concepts": len(concept_ids_unique),
        "n_test_scored": len(test_meta),
        "note": "Non-circular: copies gold skills from nearest TRAIN neighbour only. Not R1.",
        "knn1": round_boot(s1),
        "knn_concept": round_boot(sc),
        "command": f"knn_over_train.py --model {args.model} --seed {args.seed}",
    }

    (args.out_dir / "knn_preds_1nn.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in knn1_preds) + "\n",
        encoding="utf-8",
    )
    (args.out_dir / "knn_preds_concept.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in knnc_preds) + "\n",
        encoding="utf-8",
    )
    # also store nearest-train sims for curve
    np.save(args.out_dir / "test_to_train_row_maxsim.npy", sims.max(axis=1))
    np.save(args.out_dir / "test_to_train_concept_maxsim.npy", sims_c.max(axis=1))
    (args.out_dir / "knn_score.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
