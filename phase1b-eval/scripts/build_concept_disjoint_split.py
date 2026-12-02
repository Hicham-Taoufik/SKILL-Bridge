#!/usr/bin/env python3
"""Build occupation-concept IDs and a concept-disjoint train/test split (Phase 1b).

Does not modify locked Phase-1 artifacts.
Empty / unmatched rows use concept_id EMPTY_OR_UNMATCHED and may appear in both
splits (documented). Primary F1 later excludes that bucket.
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRAIN = Path("/home/aphelionx1/finetune/esco_ucb/data/ucb_profiles_v2_train.jsonl")
DEFAULT_TEST = Path("/home/aphelionx1/finetune/esco_ucb/data/ucb_profiles_v2_test.jsonl")
ESCO_DB = Path("/home/aphelionx1/finetune/esco/esco_index/esco.db")
EMPTY_ID = "EMPTY_OR_UNMATCHED"


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s or "")
    return re.sub(r"\s+", " ", s.strip().lower())


def parse_user(user_content: str) -> tuple[str, str, str]:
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


def load_esco(db_path: Path):
    con = sqlite3.connect(str(db_path))
    label_to_uri: dict[str, set[str]] = defaultdict(set)
    for uri, _lang, pref, alt in con.execute(
        "SELECT concept_uri, lang, preferred_label, alt_labels_raw FROM occupations"
    ):
        for lab in [pref] + (alt or "").split("\n"):
            n = norm(lab)
            if n:
                label_to_uri[n].add(uri)

    skill_en = {
        uri: lab
        for uri, lab in con.execute(
            "SELECT concept_uri, preferred_label FROM skills WHERE lang='en'"
        )
    }
    occ_skills: dict[str, set[str]] = defaultdict(set)
    for oui, sui, _rel in con.execute(
        "SELECT occupation_uri, skill_uri, relation_type FROM occ_skill"
    ):
        lab = skill_en.get(sui)
        if lab:
            occ_skills[oui].add(norm(lab))

    en_pref = {
        uri: lab
        for uri, lab in con.execute(
            "SELECT concept_uri, preferred_label FROM occupations WHERE lang='en'"
        )
    }
    return label_to_uri, occ_skills, en_pref


def resolve_uri(
    title: str,
    gold_skills: set[str],
    label_to_uri: dict[str, set[str]],
    occ_skills: dict[str, set[str]],
) -> tuple[str | None, str]:
    """Return (concept_uri or None, method)."""
    candidates = label_to_uri.get(norm(title), set())
    if not candidates:
        left = title.split("/")[0].strip()
        candidates = label_to_uri.get(norm(left), set())
    if not candidates:
        return None, "unmatched_label"
    if len(candidates) == 1:
        return next(iter(candidates)), "unique_label"
    scored = []
    for u in candidates:
        os_ = occ_skills.get(u, set())
        scored.append((len(gold_skills & os_), len(gold_skills ^ os_), u))
    scored.sort(key=lambda x: (-x[0], x[1], x[2]))
    if scored[0][0] == 0:
        return None, "ambiguous_no_skill_overlap"
    if len(scored) > 1 and scored[0][0] == scored[1][0] and scored[0][1] == scored[1][1]:
        return None, "ambiguous_tie"
    return scored[0][2], "disambiguated_by_skill_fingerprint"


def load_merged(train_path: Path, test_path: Path) -> list[dict[str, Any]]:
    rows = []
    for split_name, path in [("old_train", train_path), ("old_test", test_path)]:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            user = next(m for m in obj["messages"] if m["role"] == "user")
            asst = next(m for m in obj["messages"] if m["role"] == "assistant")
            input_type, language, text = parse_user(user["content"])
            meta = obj.get("meta") or {}
            gold = json.loads(asst["content"])
            rows.append(
                {
                    "source_split": split_name,
                    "messages": obj["messages"],
                    "meta": meta,
                    "input_type": input_type or meta.get("input_type"),
                    "language": language or meta.get("language"),
                    "text": text,
                    "gold": gold,
                }
            )
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=Path, default=DEFAULT_TRAIN)
    ap.add_argument("--test", type=Path, default=DEFAULT_TEST)
    ap.add_argument("--esco-db", type=Path, default=ESCO_DB)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--test-concept-frac", type=float, default=0.15)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    label_to_uri, occ_skills, en_pref = load_esco(args.esco_db)
    rows = load_merged(args.train, args.test)

    concept_map_rows = []
    for i, r in enumerate(rows):
        gold = r["gold"]
        ess = gold.get("essential_skills") or []
        opt = gold.get("optional_skills") or []
        empty = bool(gold.get("needs_review")) or (not ess and not opt)
        title = (gold.get("resolved_title") or "").strip()
        gold_skills = {norm(x) for x in ess + opt if isinstance(x, str)}
        method = "empty_or_needs_review"
        uri = None
        if not empty:
            uri, method = resolve_uri(title, gold_skills, label_to_uri, occ_skills)
        if empty or uri is None:
            concept_id = EMPTY_ID
            if not empty and uri is None:
                method = method or "unmatched"
        else:
            concept_id = uri
        en_title = en_pref.get(uri, "") if uri else ""
        concept_map_rows.append(
            {
                "row_id_full": i,
                "concept_id": concept_id,
                "concept_method": method,
                "occupation_uri": uri,
                "en_preferred_label": en_title,
                "resolved_title": title,
                "language": r["language"],
                "input_type": r["input_type"],
                "source_split": r["source_split"],
                "needs_review": bool(gold.get("needs_review")),
                "n_essential": len(ess),
                "n_optional": len(opt),
                "skill_fingerprint": sorted(gold_skills),
            }
        )
        r["concept_id"] = concept_id
        r["concept_method"] = method
        r["occupation_uri"] = uri

    # Split nonempty concepts
    concepts = sorted({m["concept_id"] for m in concept_map_rows if m["concept_id"] != EMPTY_ID})
    rng = np.random.default_rng(args.seed)
    n_test_c = max(1, int(round(len(concepts) * args.test_concept_frac)))
    perm = rng.permutation(len(concepts))
    test_concepts = sorted(concepts[i] for i in perm[:n_test_c])
    train_concepts = sorted(concepts[i] for i in perm[n_test_c:])
    test_set = set(test_concepts)
    train_set = set(train_concepts)

    train_rows: list[dict[str, Any]] = []
    test_rows: list[dict[str, Any]] = []
    empty_train = empty_test = 0
    for r, m in zip(rows, concept_map_rows):
        cid = m["concept_id"]
        out_meta = dict(r["meta"] or {})
        out_meta.update(
            {
                "concept_id": cid,
                "concept_method": m["concept_method"],
                "occupation_uri": m["occupation_uri"],
                "phase1b_split": None,
            }
        )
        out = {"messages": r["messages"], "meta": out_meta}
        if cid == EMPTY_ID:
            # Allow empty bucket in both splits: keep original old-split proportion by hash of text
            h = abs(hash(norm(r["text"]))) % 100
            if h < int(round(100 * args.test_concept_frac)):
                out_meta["phase1b_split"] = "test"
                test_rows.append(out)
                empty_test += 1
            else:
                out_meta["phase1b_split"] = "train"
                train_rows.append(out)
                empty_train += 1
            continue
        if cid in test_set:
            out_meta["phase1b_split"] = "test"
            test_rows.append(out)
        else:
            out_meta["phase1b_split"] = "train"
            train_rows.append(out)

    # Sanity: no nonempty concept in both
    train_c = {row["meta"]["concept_id"] for row in train_rows if row["meta"]["concept_id"] != EMPTY_ID}
    test_c = {row["meta"]["concept_id"] for row in test_rows if row["meta"]["concept_id"] != EMPTY_ID}
    leak = train_c & test_c
    if leak:
        raise SystemExit(f"CONCEPT LEAKAGE: {len(leak)} concepts in both splits")

    def dist(rs):
        by_lang = Counter(r["meta"].get("language") for r in rs)
        by_type = Counter(r["meta"].get("input_type") for r in rs)
        by_method = Counter(r["meta"].get("concept_method") for r in rs)
        return {
            "n_rows": len(rs),
            "n_concepts_nonempty": len(
                {r["meta"]["concept_id"] for r in rs if r["meta"]["concept_id"] != EMPTY_ID}
            ),
            "n_empty_bucket_rows": sum(
                1 for r in rs if r["meta"]["concept_id"] == EMPTY_ID
            ),
            "by_language": dict(by_lang),
            "by_input_type": dict(by_type),
            "by_concept_method": dict(by_method),
        }

    map_path = args.out_dir / "phase1b_concept_map.jsonl"
    with map_path.open("w", encoding="utf-8") as f:
        for m in concept_map_rows:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")

    train_path = args.out_dir / "ucb_profiles_v2_concept_disjoint_train.jsonl"
    test_path = args.out_dir / "ucb_profiles_v2_concept_disjoint_test.jsonl"
    with train_path.open("w", encoding="utf-8") as f:
        for row in train_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with test_path.open("w", encoding="utf-8") as f:
        for row in test_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    concept_list_path = args.out_dir / "concept_lists.json"
    concept_list_path.write_text(
        json.dumps(
            {
                "train_concepts": train_concepts,
                "test_concepts": test_concepts,
                "empty_id": EMPTY_ID,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    method_counts = Counter(m["concept_method"] for m in concept_map_rows)
    manifest = {
        "seed": args.seed,
        "test_concept_frac": args.test_concept_frac,
        "empty_policy": (
            "EMPTY_OR_UNMATCHED may appear in BOTH train and test "
            "(split by hash of input text at test_concept_frac). "
            "Primary Phase-1b F1 MUST exclude EMPTY_OR_UNMATCHED rows."
        ),
        "sources": {"old_train": str(args.train), "old_test": str(args.test)},
        "esco_db": str(args.esco_db),
        "n_full_rows": len(rows),
        "n_concepts_total_nonempty": len(concepts),
        "n_concepts_train": len(train_concepts),
        "n_concepts_test": len(test_concepts),
        "concept_leakage_nonempty": 0,
        "method_counts": dict(method_counts),
        "train": dist(train_rows),
        "test": dist(test_rows),
        "empty_rows_train": empty_train,
        "empty_rows_test": empty_test,
        "paths": {
            "concept_map": str(map_path),
            "train": str(train_path),
            "test": str(test_path),
            "concept_lists": str(concept_list_path),
        },
    }
    man_path = args.out_dir / "split_manifest.json"
    man_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
