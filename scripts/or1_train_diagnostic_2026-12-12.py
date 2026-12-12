"""Exploratory reviewer diagnostic, 12 Dec 2026. Uses OR1 train runs and pool titles.

Run with .venv/Scripts/python.exe -B scripts/or1_train_diagnostic_2026-12-12.py.
Writes only to results/reproduced/. No audit, test runs, model downloads or
model generation. The fixed specifications below were
chosen after the paper's results were available. They are NOT registered P1/P2.
The title dictionary and the within-title-match strata were added after seeing the
five-feature index control. All are diagnostics, not independent replications.
"""
import json
import os
from pathlib import Path
from functools import lru_cache
import sys

for key in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "3"
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import normalize as unit

from agentconf.io import read_jsonl
from agentconf.openmethods import TextLogistic, logit, text_table
from agentconf.openrun import MODELS, DATASETS, shard_dirs, load_manifest, checked_path
from agentconf.sources import fold
from agentconf.text import normalize
from agentconf.textbase import contexts

MANIFEST = load_manifest()


@lru_cache(None)
def titles_in_pool(dataset):
    """Public pool metadata only, irrespective of the current question or its labels."""
    import pyarrow.parquet as pq
    from agentconf.data import _pairs
    spec = MANIFEST["datasets"][dataset]
    raw = set()
    if dataset == "musique":
        for file in spec["files"].values():
            with checked_path(file).open(encoding="utf-8") as f:
                for line in f:
                    raw.update(p["title"] for p in json.loads(line)["paragraphs"])
    else:
        contexts_only = pq.read_table(checked_path(spec), columns=["context"]).column("context")
        for row in contexts_only:
            v = row.as_py()
            raw.update(v["title"] if dataset == "hotpot" else [t for t, _ in _pairs(v)])
    return set(normalize(fold(title)) for title in raw) - {""}


def load(model, dataset):
    """Load only indexed training questions. Use the first and sixth stored layers."""
    base = ROOT / "runs/open" / model / (dataset + "-train")
    steps, questions, features = [], {}, {}
    allowed = set(MANIFEST["splits"][dataset]["train"])
    for shard in shard_dirs(base):
        meta = json.loads((shard / "meta.json").read_bytes())
        assert meta["split"] == "train" and meta["dataset"] == dataset and meta["model_key"] == model
        layers = meta["layers"]
        assert len(layers) == 8 and layers[0] == 0
        for e in read_jsonl(shard / "episodes.jsonl"):
            q = e["qid"]
            assert q in allowed and q not in questions
            questions[q] = e["question"]
            with np.load(shard / "feats" / (q + ".npz")) as z:
                features[q] = [z[p][:, [0, 5], :].astype("float32") for p in ("mean", "last")]
        steps.extend(read_jsonl(shard / "steps.jsonl"))
    assert set(questions) == allowed and len(allowed) == 400
    assert all(s["split"] == "train" and s["qid"] in allowed for s in steps)
    steps.sort(key=lambda s: (s["qid"], s["t"]))
    table = text_table(steps, questions)
    ctx = contexts(steps, questions)
    rows = [i for i, s in enumerate(steps) if s["kind"] == "Search"]
    sr = [steps[i] for i in rows]
    txt = TextLogistic(table[rows], ctx=[ctx[i] for i in rows])
    states = {}
    for j, k in enumerate(("E", "H")):
        states[k] = np.hstack([unit(np.stack([features[s["qid"]][p][s["t"]-1, j] for s in sr])) for p in (0, 1)])
    return sr, txt, states, questions, layers[5]


def index_features(s, question):
    # A dry run of the greedy query only. This *uses* the index. No gold,
    # paragraph body, alternative queries or subsequent step enters here.
    title, arg, q = [normalize(fold(x or "")) for x in (s["title"], s["arg"], question)]
    t, a = set(title.split()), set(arg.split())
    return [float(s["requery"]), float(not title), float(bool(title) and title == arg),
            len(t & a) / max(1, len(t | a)), len(t & set(q.split())) / max(1, len(t))]


def splits(ids, groups, n):
    for i, j in GroupKFold(n).split(ids, groups=groups[ids]):
        a, b = ids[i], ids[j]
        assert set(groups[a]).isdisjoint(groups[b])
        yield a, b


def stratified_auc(y, scores, strata):
    """Pair-weighted, allowing ties. Compare only within a given stratum."""
    wins = np.zeros(scores.shape[1])
    pairs = 0
    for key in np.unique(strata):
        m = strata == key
        pos = y[m] == 1
        n = int(pos.sum())
        if not n or n == len(pos):
            continue
        wins += rankdata(scores[m], axis=0)[pos].sum(0) - n*(n+1)/2
        pairs += n*(len(pos)-n)
    assert pairs > 0
    return wins/pairs, pairs


def evaluate(model, dataset):
    sr, txt, states, qs, layer = load(model, dataset)
    y = np.array([int(s["correct"]) for s in sr])
    ids = np.arange(len(y))
    groups = np.array([s["group"] for s in sr])
    step = np.array([s["t"] for s in sr])
    qid = np.array([s["qid"] for s in sr])
    decisive = np.array([s["etype"] in ("search_ok", "search_distractor") for s in sr])
    fresh = decisive & np.array([not s["requery"] for s in sr])
    titles = titles_in_pool(dataset)
    hit = np.array([normalize(fold(s["arg"] or "")) in titles for s in sr])
    assert all(normalize(fold(s["title"])) in titles or not normalize(fold(s["title"])) for s in sr if s["title"])
    for i in np.flatnonzero(fresh):
        # The exact-title route is tried first. If the first hit was already
        # read, the action would be marked requery and excluded from this check.
        if hit[i]:
            assert normalize(fold(sr[i]["title"])) == normalize(fold(sr[i]["arg"]))
    cols = {
        "I": np.array([index_features(s, qs[s["qid"]]) for s in sr]),
        "D": hit[:, None].astype(float),
        "C": np.array([[s["consistency_hit"]] for s in sr]),
        "Q": np.array([[s["consistency_text"]] for s in sr]),
    }
    names = ("T", "H", "TE", "TH", "TQ", "TC", "TI", "TIH", "TIC", "TIHC", "THC", "TD", "TDH", "TDC")
    scores = np.full((len(y), len(names)), np.nan)

    def train_predict(a, b):
        # Fixed C=1. Means, feature scaling and TF-IDF vocabularies fitted on a only.
        p = txt.predict(txt.prepare(a, b), 1-y[a], 1., 2)[:, 0]
        pred = {"T": logit(p).reshape(-1, 1)}
        for k, x in states.items():
            mu = x[a].mean(axis=0)
            clf = LogisticRegression(C=1., max_iter=2000).fit(unit(x[a]-mu), y[a])
            pred[k] = logit(clf.predict_proba(unit(x[b]-mu))[:, 1]).reshape(-1, 1)
        return pred

    # All arms have the same outer held-out rows, and a fresh inner
    # cross-fit of all trained scores before fitting the logistic stack.
    for tr, val in splits(ids, groups, 5):
        x = {**cols, **{k: np.full((len(y), 1), np.nan) for k in ("T", "H", "E")}}
        for a, b in [*splits(tr, groups, 3), (tr, val)]:
            for k, v in train_predict(a, b).items():
                x[k][b] = v
        for j, name in enumerate(names):
            z = np.hstack([x[k] for k in name])
            clf = LogisticRegression(C=10., max_iter=2000).fit(z[tr], y[tr])
            scores[val, j] = clf.predict_proba(z[val])[:, 1]
    assert np.isfinite(scores).all()
    out = {"queries": len(set(qid)), "groups": len(set(groups)), "layer": layer, "metrics": {}}
    out["pool_titles_normalized"] = len(titles)
    out["fresh_by_title"] = {str(i): {"n": int((fresh & (hit == i)).sum()),
                                       "correct": int(y[fresh & (hit == i)].sum())} for i in (0, 1)}
    for name, mask, strata in [
        ("all_search", np.ones(len(y), bool), np.zeros(len(y))),
        ("fresh", fresh, np.zeros(len(y))),
        ("fresh_same_step", fresh, step),
        ("fresh_same_step_title_status", fresh, step*2+hit),
        ("fresh_same_question", fresh, qid),
        ("first_search_t1", decisive & (step == 1), np.zeros(len(y))),
    ]:
        a, pairs = stratified_auc(y[mask], scores[mask], strata[mask])
        if name in ("all_search", "fresh", "first_search_t1"):
            assert np.allclose(a, [roc_auc_score(y[mask], p) for p in scores[mask].T])
        out["metrics"][name] = {"n": int(mask.sum()), "positive": int(y[mask].sum()),
                                "pairs": pairs, "auc": dict(zip(names, a.tolist()))}
    return out


if __name__ == "__main__":
    results = {"status": "Exploratory train only. Post hoc. No test or audit records. No inferential claims.",
               "methods": {"T": "handcrafted + TF-IDF", "E": "embedding layer 0", "H": "stored layer index 5",
                           "D": "query is in the public pool title dictionary (no retrieval or skipping)",
                           "Q": "10-sample normalized query match", "C": "10-sample hit match",
                           "I": "greedy retrieval metadata incl. requery and title, requires index"},
               "models": {}}
    for m in MODELS:
        by_data = {}
        for d in DATASETS:
            print("train only", m, d, flush=True)
            by_data[d] = evaluate(m, d)
        avg = {}
        for k in by_data[DATASETS[0]]["metrics"]:
            rows = [v["metrics"][k]["auc"] for v in by_data.values()]
            avg[k] = {name: float(np.mean([row[name] for row in rows])) for name in rows[0]}
            print(m, k, {name: round(x, 4) for name, x in avg[k].items()}, flush=True)
        results["models"][m] = {"by_data": by_data, "macro": avg}
    path = ROOT / "results" / "reproduced" / Path(__file__).with_suffix(".json").name
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(results, indent=2, allow_nan=False), encoding="utf-8")
    print("Saved aggregate diagnostics", path)
