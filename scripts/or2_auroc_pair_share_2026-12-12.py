"""Share of positive-negative pairs that come from the same question in OR1 step AUROC.

Descriptive count for the OR2 protocol (RC3, Section 1). Reads only OR1 train reference steps and their
stored labels. No scores, probes, test trajectories or audit sheets are read.

For any score, pooled AUROC = pi_w * AUROC_within + (1 - pi_w) * AUROC_across, where pi_w is the share of
positive-negative pairs whose two steps belong to the same question. A change in within-question ranking
alone can therefore move the pooled AUROC by at most pi_w. Each (question, step) has one reference action,
so no pair shares a state.

Run from the repository root with .venv/Scripts/python.exe -B scripts/or2_auroc_pair_share_2026-12-12.py
Writes only to results/reproduced/.
"""
from collections import defaultdict
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs" / "open"
MODELS = ("qwen2.5-7b", "llama3.1-8b", "qwen3-8b")
DATASETS = ("hotpot", "musique", "2wiki")


def share(per_question):
    pos = sum(v[1] for v in per_question.values())
    neg = sum(v[0] for v in per_question.values())
    within = sum(v[0] * v[1] for v in per_question.values())
    return {"steps": pos + neg, "positives": pos, "negatives": neg, "pairs": pos * neg,
            "within_question_pairs": within, "within_question_share": within / (pos * neg)}


def main():
    out = {"meta": {"status": "Descriptive. OR1 train reference steps only. Label is the stored OR1 step label "
                              "(Search: support hit; Finish: token F1 >= 0.5).",
                    "identity": "pooled AUROC = pi_w * within + (1 - pi_w) * across, pairs counted unweighted "
                                "within each dataset as in OR1 P1",
                    "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
           "cells": {}}
    for model in MODELS:
        for ds in DATASETS:
            shards = sorted((RUNS / model / f"{ds}-train").glob("shard-*"))
            assert shards, (model, ds)
            every, search = defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0])
            states = set()
            for shard in shards:
                meta = json.loads((shard / "meta.json").read_bytes())
                assert meta["split"] == "train" and meta["dataset"] == ds and meta["model_key"] == model
                for line in (shard / "steps.jsonl").open(encoding="utf-8"):
                    s = json.loads(line)
                    assert s["split"] == "train" and s["correct"] in (0, 1)
                    key = (s["qid"], s["t"])
                    assert key not in states  # one reference action per state
                    states.add(key)
                    every[s["qid"]][s["correct"]] += 1
                    if s["kind"] == "Search":
                        search[s["qid"]][s["correct"]] += 1
            out["cells"][f"{ds}/{model}"] = {"questions": len(every), "all_steps": share(every),
                                             "search_steps": share(search), "same_state_pairs": 0}
    for scope in ("all_steps", "search_steps"):
        values = [c[scope]["within_question_share"] for c in out["cells"].values()]
        out[f"range_{scope}"] = [min(values), max(values)]
    path = ROOT / "results" / "reproduced" / Path(__file__).with_suffix(".json").name
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print({k: v for k, v in out.items() if k.startswith("range")})
    print("Saved pair shares", path)


if __name__ == "__main__":
    main()
