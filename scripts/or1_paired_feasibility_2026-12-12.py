"""Post-hoc feasibility calculations for a research review. Only OR1 train is read.
No test episodes, audit sheets, generation, new model selection or final-answer scores.
Run with .venv/Scripts/python.exe -B scripts/or1_paired_feasibility_2026-12-12.py.
Checks against the archived training diagnostic and writes to results/reproduced/.
Run without python -O (assertions check split/provenance).
"""
from pathlib import Path
import copy
import gc
import hashlib
import json
import os
import runpy
import sys
from collections import Counter, defaultdict
from itertools import combinations

for name in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "2"
sys.dont_write_bytecode = True
import numpy as np
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from agentconf.io import read_jsonl
from agentconf.openrun import DATASETS, MODELS, load_manifest, load_targets, shard_dirs
from agentconf.sources import fold
from agentconf.text import normalize

BASE = HERE / "or1_train_diagnostic_2026-12-12.py"
BASE_RESULT = ROOT / "results" / BASE.with_suffix(".json").name
AGENT = "qwen2.5-7b"
METHODS = ("T", "TH", "TI", "TIH")
MANIFEST = load_manifest()


def diagnostic_scores(ds):
    """Capture the earlier diagnostic's all-Search OOF array in an isolated module.
    Verify identity against the existing t=1 AUROCs. Do not invoke its file-writing main.
    """
    fn = runpy.run_path(str(BASE))["evaluate"]
    space = fn.__globals__
    load, auc = space["load"], space["stratified_auc"]
    capture = {}

    def keep_rows(*args):
        result = load(*args)
        capture["ids"] = [(s["qid"], s["t"]) for s in result[0]]
        return result

    def keep_predictions(y, scores, strata):
        if "all" not in capture:
            capture["all"] = (y.copy(), scores.copy())
        return auc(y, scores, strata)

    space.update(load=keep_rows, stratified_auc=keep_predictions)
    result = fn(AGENT, ds)
    old = json.loads(BASE_RESULT.read_text(encoding="utf-8"))
    table = old["models"][AGENT]["by_data"][ds]["metrics"]["first_search_t1"]
    labels, pred = capture["all"]
    mask = np.array([t == 1 for _, t in capture["ids"]])
    assert len(mask) == len(labels) and mask.sum() == table["n"]
    assert result["metrics"]["first_search_t1"]["n"] == int(mask.sum())
    columns = list(table["auc"])
    for j, key in enumerate(columns):
        assert abs(roc_auc_score(labels[mask], pred[mask, j]) - table["auc"][key]) < 1e-6
    return {qid: {key: float(row[columns.index(key)]) for key in METHODS}
            for (qid, t), row in zip(capture["ids"], pred) if t == 1}


def pid(pool, q, seen):
    i = pool.search(q, seen)
    return pool.ids[i] if i is not None else None


def no_priority(pool, q, seen):
    if not normalize(fold(q)):
        return None
    scores = pool.scores(q)
    if seen:
        scores[[pool._at[p] for p in seen]] = 0.0
    best = int(np.argmax(scores))
    return pool.ids[best] if scores[best] > 0 else None


def summary(c):
    n, plus, minus = c["n"], c["gains"], c["losses"]
    return {**{k: c[k] for k in ("n", "changed_doc", "gains", "losses", "no_match")},
            "q": (plus + minus)/n, "q_over_4": (plus + minus)/(4*n),
            "max_gain_vs_original": plus/n, "max_gain_vs_best_fixed": min(plus, minus)/n,
            "mean_change": (plus-minus)/n}


def pair_feasibility(rows, counter):
    """Uniform unordered pair of nonempty Search actions, within one t=1 prefix.
    Original draws include different thoughts. This is not a controlled-thought run.
    A no-hit on either backend is a miss. No fallback here. Count all ties.
    """
    counter["prefixes"] += 1
    counter["search_draws"] += len(rows)
    if len(rows) < 2:
        return
    counter["eligible"] += 1
    n = len(rows)*(len(rows)-1)//2
    counter["all_pairs"] += n
    c = Counter()
    for (q0, p0, y0, z0), (q1, p1, y1, z1) in combinations(rows, 2):
        a, b = y1-y0, z1-z0
        c["different_query"] += int(q1 != q0)
        c["different_document"] += int(p1 != p0)
        c["orig_discordant"] += int(a != 0)
        c["body_discordant"] += int(b != 0)
        c["different_effect"] += int(a != b)
        c["strict_reversal"] += int(a*b < 0)
    for key, val in c.items():
        counter["pairs_"+key] += val
        counter["prefixes_"+key] += int(val > 0)
        counter["expected_"+key] += val/n


def selected(rows):
    """Risk = negative OOF estimated P(old hit). Batch ranking within each dataset.
    'resample' averages 10 Bernoulli deltas per state, never takes best-of-10.
    """
    out = {}
    for frac in (.05, .10, .20):
        n = len(rows)
        k = round(frac*n)
        picks, ties = {}, {}
        for key in METHODS:
            scores = np.array([row["scores"][key] for row in rows])
            order = np.argsort(scores, kind="stable")
            picks[key] = set(order[:k].tolist())
            ties[key] = bool(scores[order[k-1]] == scores[order[k]])
        v = {"n": n, "k": k, "boundary_tie": ties, "models": {}, "pair": {}}
        for key, indices in picks.items():
            v["models"][key] = {
                "errors_selected": sum(1-rows[i]["y"] for i in indices),
                "draw_gain_count": sum(rows[i]["gains"] for i in indices),
                "draw_loss_count": sum(rows[i]["losses"] for i in indices),
                "net_expected_hits": sum(rows[i]["delta"] for i in indices)/10,
                "net_body_hits": sum(rows[i]["body"] for i in indices)}
        for aa, bb in (("T", "TH"), ("TH", "TI"), ("TI", "TIH")):
            a, b = picks[aa], picks[bb]
            v["pair"][aa+"->"+bb] = {
                "both": len(a & b), "only_each": k-len(a & b),
                "n_disagree": len(a ^ b),
                "n_disagree_groups": len({rows[i]["group"] for i in a ^ b}),
                "n_disagree_nonzero_mc_mean": sum(rows[i]["delta"] != 0 for i in a ^ b),
                "n_disagree_body_flips": sum(rows[i]["body"] != 0 for i in a ^ b)}
        v["random_net_expected_hits"] = k*sum(row["delta"] for row in rows)/(n*10)
        out[str(frac)] = v
    return out


def main():
    meta = {"status": "Exploratory OR1 training data only. No final answers, test trajectories or human ratings.",
            "weights": "Step counts pooled (not the equal-cell OR1 estimator). First means t=1 Search.",
            "body": "Same IDs, BM25 on paragraph text only, no title priority. No-match is a miss.",
            "resample": "Use one new full thought-and-action sample from original prefix. Average over ten logged draws. Non-search or no match keeps the old result. No selection across draws.",
            "pairs": "Separate diagnostics. Pick two uniform valid Search draws from the same pre-thought t=1 prefix. Ties kept, no hit is a miss. Sum per-prefix probabilities, not independent rows.",
            "policy": "Within-dataset t=1 OOF risk order, rounded fraction. Qwen2.5 only. T and H are the earlier fixed diagnostic, not OR1-selected.",
            "hashes": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (
                Path(__file__), BASE, BASE_RESULT, ROOT / "manifests/open_retrieval/questions_v1.json",
                ROOT / "agentconf/openpool.py")}}
    counts, group = defaultdict(Counter), defaultdict(set)
    report = {"meta": meta, "backend": {}, "first_step_resample": {}, "risk_policy": {}, "pairs": {}}
    for ds in DATASETS:
        print("Checking training aggregates", ds, flush=True)
        scores = diagnostic_scores(ds)
        gc.collect()
        _, pool, gold, groups = load_targets(ds, "train", MANIFEST)
        assert len(gold) == 400 and set(gold) == set(MANIFEST["splits"][ds]["train"])
        body = copy.copy(pool)
        body.titles = [""]*len(pool)
        body._by_title = defaultdict(list)
        body._index(k1=1.2, b=.75)
        for model in MODELS:
            data = []
            for shard in shard_dirs(ROOT / "runs/open" / model / (ds+"-train")):
                spec = json.loads((shard / "meta.json").read_bytes())
                assert spec["split"] == "train" and spec["dataset"] == ds and spec["model_key"] == model
                for step in read_jsonl(shard / "steps.jsonl"):
                    assert step["split"] == "train" and step["qid"] in gold
                    if step["kind"] == "Search":
                        data.append(step)
            data.sort(key=lambda s: (s["qid"], s["t"]))
            assert len(set((s["qid"],s["t"]) for s in data)) == len(data)
            seen = defaultdict(set)
            tally = Counter()
            pairs = Counter()
            cached = {}
            rows = []
            for s in data:
                i, q, t = s["qid"], s["arg"] or "", s["t"]
                old = pid(pool, q, seen[i])
                y = int(old in gold[i])
                assert old == s["pid"] and y == int(s["correct"])
                other = pid(body, q, seen[i])
                for name, new in (("no_exact", no_priority(pool,q,seen[i])), ("body", other)):
                    z = int(new in gold[i])
                    v = Counter(n=1, changed_doc=int(new != old), gains=int(z>y),
                                losses=int(z<y), no_match=int(new is None))
                    for sub in (["all","t1"] if t==1 else ["all"]):
                        for cell in ("pooled", ds, ds+"/"+model):
                            key = f"{name}/{sub}/{cell}"
                            counts[key].update(v)
                            if y != z:
                                group[key].add((ds,groups[i]))
                if t == 1:
                    assert not seen[i] and len(s["samples"]) == 10
                    gains = losses = 0
                    candidates = []
                    for a in s["samples"]:
                        arg = a["arg"] or ""
                        p = None
                        if a["kind"] == "Search" and arg.strip():
                            if arg not in cached:
                                cached[arg] = (pid(pool, arg, ()), pid(body, arg, ()))
                            p, bp = cached[arg]
                            candidates.append((normalize(fold(arg)), p, int(p in gold[i]), int(bp in gold[i])))
                        if p is None:
                            tally["fallback"] += 1
                            p = old
                        tally["changed_id"] += int(p != old)
                        z = int(p in gold[i])
                        gains += int(z > y)
                        losses += int(z < y)
                    pair_feasibility(candidates, pairs)
                    tally.update(n=1, draws=10, gains=gains, losses=losses,
                                 any_change=int(gains+losses>0))
                    if model == AGENT:
                        rows.append(dict(y=y, scores=scores[i], gains=gains, losses=losses,
                                         delta=gains-losses, group=groups[i], body=int(other in gold[i])-y))
                if old:
                    seen[i].add(old)
            report["first_step_resample"][ds+"/"+model] = dict(tally)
            report["pairs"][ds+"/"+model] = dict(pairs)
            if model == AGENT:
                assert len(rows) == len(scores)
                report["risk_policy"][ds] = selected(rows)
            del data
        del pool, body
        gc.collect()
    report["backend"] = {k:dict(summary(c), groups_with_flip=len(group[k])) for k,c in counts.items()}
    assert counts["body/all/pooled"]["n"] == 12084
    assert counts["body/t1/pooled"]["n"] == 3596
    path = ROOT / "results" / "reproduced" / Path(__file__).with_suffix(".json").name
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=True, allow_nan=False)+"\n", encoding="utf-8")
    print("Saved aggregate diagnostics", path)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
