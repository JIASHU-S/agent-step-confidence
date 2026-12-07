"""Pilot checks of the open-retrieval study (protocols/open_retrieval_v1.md, section 9). CPU, no scores or AUROC.

    python scripts/29_open_pilot_report.py --model qwen2.5-7b

Reads runs/open/<model>/{hotpot,musique,2wiki}-pilot and source-matched-pilot; reports label counts per step, the P3
sample requirements, timings and memory, and writes 20 distractor steps per dataset to read by hand.
"""
import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agentconf.io import read_jsonl, write_json, write_jsonl  # noqa: E402
from agentconf.openrun import DATASETS, ROOT, shard_dirs  # noqa: E402
from agentconf.text import normalize  # noqa: E402

LIMITS = {"invalid_steps_max": 0.05, "unfinished_max": 0.30, "step_error": (0.15, 0.70)}
P3_PER_100 = {"distractor_steps": 17, "distractor_groups": 14, "pairs": 280}  # for a 100-question pilot
P3_DATASETS = ("hotpot", "musique")
MIN_MINORITY = 300


def load_pilot(path):
    metas, eps, steps, res = [], [], [], []
    for d in shard_dirs(path):
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        e = {x["qid"]: x for x in read_jsonl(d / "episodes.jsonl")}
        if set(e) != set(meta["ids"]):
            raise SystemExit(f"{d}: {len(e)} of {len(meta['ids'])} episodes are complete")
        s = {(x["qid"], x["t"]): x for x in read_jsonl(d / "steps.jsonl") if x["qid"] in e}
        metas.append(meta)
        eps += e.values()
        steps += [s[k] for k in sorted(s) if k[1] <= e[k[0]]["n_steps"]]
        if (d / "resources.json").exists():
            res.append(json.loads((d / "resources.json").read_text()))
    return metas, eps, steps, res


def requeries(steps):
    """Searches that would have returned an earlier paragraph again if read paragraphs were not skipped, and searches
    that use an earlier query word for word."""
    asked, n, same = {}, 0, 0
    for s in steps:  # ordered by (qid, t) within a shard
        if s["kind"] == "Search":
            q = normalize(s["arg"])
            seen = asked.setdefault(s["qid"], set())
            n, same = n + s["requery"], same + (q in seen)
            seen.add(q)
    return {"requery_steps": n, "identical_queries": same}


def report(dataset, eps, steps):
    n, etypes = len(eps), Counter(s["etype"] for s in steps)
    ok, dis = Counter(), Counter()
    for s in steps:
        ok[s["t"]] += s["etype"] == "search_ok"
        dis[s["t"]] += s["etype"] == "search_distractor"
    pairs = {t: ok[t] * dis[t] for t in sorted(set(ok) | set(dis))}
    yes_no = [e for e in eps if normalize(e["gold"]) in ("yes", "no") and e["finished"]]
    wrong_par = {e["qid"]: set(e["gold_titles"]) for e in eps}
    distractors = [s for s in steps if s["etype"] == "search_distractor"]
    out = {
        "questions": n, "steps": len(steps), "steps_per_question": len(steps) / n, "etypes": dict(etypes),
        "success": float(np.mean([e["success"] for e in eps])),
        "invalid_steps": etypes["invalid"] / len(steps), "unfinished": float(np.mean([not e["finished"] for e in eps])),
        "step_error": float(np.mean([1 - s["correct"] for s in steps])),
        "per_step": {t: {"search_ok": ok[t], "distractor": dis[t], "pairs": p} for t, p in pairs.items()},
        **requeries(steps), "distractor_steps": len(distractors), "distractor_questions": len({s["qid"] for s in distractors}),
        "distractor_groups": len({s["group"] for s in distractors}), "pairs": sum(pairs.values()),
        "yes_no_questions": len(yes_no),
        "yes_no_answered_otherwise": sum(normalize(e["answer"] or "") not in ("yes", "no") for e in yes_no),
        "right_page_wrong_paragraph": sum(s["title"] in wrong_par[s["qid"]] for s in distractors),
        "p_true_mass_median": float(np.median([s["p_true_mass"] for s in steps])),
        "verbalized_missing": float(np.mean([not np.isfinite(s["verbalized"]) for s in steps])),
        "seconds_per_question": {k: sum(s["cost"]["seconds"][k] for s in steps) / n
                                 for k in steps[0]["cost"]["seconds"]},
        "tokens_per_step": {k: float(np.mean([s["cost"][k] for s in steps]))
                            for k in ("prompt_tokens", "action_tokens", "sample_tokens", "verbal_tokens")},
    }
    lo, hi = LIMITS["step_error"]
    out["checks"] = {"invalid_steps": out["invalid_steps"] <= LIMITS["invalid_steps_max"],
                     "unfinished": out["unfinished"] <= LIMITS["unfinished_max"],
                     "step_error": lo <= out["step_error"] <= hi}
    if dataset in P3_DATASETS:
        # step and group counts grow with the number of questions, pairs with its square
        need = {k: v * (n / 100) ** (2 if k == "pairs" else 1) for k, v in P3_PER_100.items()}
        out["checks"].update({f"p3_{k}": out[k] >= v for k, v in need.items()})
        out["p3_required"] = need
    return out


def sources(path):
    rows = [r for d in shard_dirs(path) for r in read_jsonl(d / "items.jsonl")]
    out = {"questions": len(rows)}
    for task in ("ans", "doc"):
        c = sum(r[task]["correct"] for r in rows)
        minority = min(c, len(rows) - c)
        out[task] = {"correct": c, "wrong": len(rows) - c, "expected_minority_in_4000": 4000 * minority / len(rows),
                     "by_hop": {h: [sum(r[task]["correct"] for r in rows if r["hop"] == h),
                                    sum(r["hop"] == h for r in rows)] for h in (1, 2)}}
    table = defaultdict(int)
    for r in rows:
        table[f"ans={r['ans']['correct']} doc={r['doc']['correct']}"] += 1
    out["joint_labels"] = dict(table)
    out["extra_batches_likely"] = any(out[t]["expected_minority_in_4000"] < MIN_MINORITY for t in ("ans", "doc"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--root", type=Path, default=ROOT / "runs/open")
    ap.add_argument("--suffix", default="", help="'-smoke' for smoke runs")
    args = ap.parse_args()
    base, out = args.root / args.model, {}
    dest = base / f"pilot_report{args.suffix}"
    for ds in DATASETS:
        path = base / f"{ds}-pilot{args.suffix}"
        if not path.exists():
            print(f"{ds}: no pilot")
            continue
        metas, eps, steps, res = load_pilot(path)
        out[ds] = {**report(ds, eps, steps), "gpu": metas[0]["gpu"], "shards": len(metas),
                   "peak_reserved_gib": max((r["peak_reserved_gib"] for r in res), default=None)}
        by_q = {e["qid"]: e for e in eps}
        dis = sorted((s for s in steps if s["etype"] == "search_distractor"),
                     key=lambda s: hashlib.sha256(f"pilot-read:{s['qid']}:{s['t']}".encode()).hexdigest())[:20]
        write_jsonl(dest / f"{ds}_distractors.jsonl", [
            {"question": s_ep["question"], "gold": s_ep["gold"], "gold_titles": s_ep["gold_titles"], "t": s["t"],
             "step": s["text"], "obs": s["obs"], "right_page": s["title"] in s_ep["gold_titles"]}
            for s in dis for s_ep in [by_q[s["qid"]]]])
    path = base / f"source-matched-pilot{args.suffix}"
    if path.exists():
        out["matched_source"] = sources(path)
    write_json(dest / "report.json", out)
    print(json.dumps(out, indent=1))
    failed = [f"{ds}:{k}" for ds in DATASETS if ds in out for k, v in out[ds]["checks"].items() if not v]
    print("all checks passed" if not failed else f"NOT MET: {failed}")


if __name__ == "__main__":
    main()
