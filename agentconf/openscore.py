"""Scoring of the open-retrieval study (protocols/open_retrieval_v1.md, sections 5-7).

One model at a time: fit the probe, the text baseline and the combinations on the train trajectories of each dataset,
fit the source probes on the source items, score the target trajectories and form the registered contrasts. Nothing
here reads a target label before all scores of that model are computed.
"""
import hashlib
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .checkpoints import read_meta, valid_features
from .io import read_jsonl
from .metrics import auroc
from .openmethods import (context_embeddings, labels, logit, probe_families, select, stack, text_families,
                          text_table)
from .openquery import MIN_MINORITY, TASKS
from .openrun import file_sha256, shard_dirs
from .probes import fit_predict, oof_scores
from .textbase import contexts

P3_DATASETS = ("hotpot", "musique")
LEVEL = 1 - 0.05 / 3  # three primary tests
MARGIN = 0.01
MAX_DROPPED = 0.01
SOURCE_PCA = 64
# Raw signals, oriented so that a larger value means a correct step.
SIGNALS = {"consistency": ("consistency_hit", 1), "consistency_5": ("consistency_hit_5", 1),
           "consistency_text": ("consistency_text", 1), "consistency_text_5": ("consistency_text_5", 1),
           "entropy": ("entropy_hit", -1), "entropy_text": ("entropy_text", -1), "p_true": ("p_true", 1),
           "verbalized": ("verbalized", 1), "token_logprob": ("lp_mean", 1), "token_logprob_min": ("lp_min", 1)}
STACKS = {"text+probe": ("text", "probe"), "text+consistency": ("text", "consistency"),
          "text+consistency_5": ("text", "consistency_5"), "text+consistency_text": ("text", "consistency_text"),
          "text+pca_probe": ("text", "pca_probe"), "text+probe+consistency": ("text", "probe", "consistency")}
FINISH_RULES = {"f1>=0.5": lambda f: f >= 0.5, "f1>0.5": lambda f: f > 0.5, "exact": lambda f: f >= 1 - 1e-9}


# ---------------------------------------------------------------- loading

class Run:
    """Trajectories of one model, dataset and split, ordered by (qid, t), with hidden states [steps, layers, d]."""

    def __init__(self, dataset, steps, questions, mean, last, layers):
        self.dataset, self.steps, self.questions, self.mean, self.last, self.layers = dataset, steps, questions, mean, last, layers
        self.groups = np.array([f"{dataset}:{s['group']}" for s in steps])

    def subset(self, keep):
        i = np.flatnonzero(keep)
        steps = [self.steps[j] for j in i]
        return Run(self.dataset, steps, {s["qid"]: self.questions[s["qid"]] for s in steps}, self.mean[i], self.last[i], self.layers)


def check_run(path, ids, want):
    """Problems of a trajectory folder, without reading a label. `want`: values every shard's meta must have."""
    path = Path(path)
    try:
        dirs = shard_dirs(path)
    except (FileNotFoundError, ValueError) as e:
        return [str(e)]
    problems, seen = [], Counter()
    for d in dirs:
        meta = read_meta(d / "meta.json")
        problems += [f"{d}: {k} is {meta.get(k)!r}, expected {v!r}" for k, v in want.items() if meta.get(k) != v]
        steps = Counter((s["qid"], s["t"]) for s in read_jsonl(d / "steps.jsonl"))
        episodes = read_jsonl(d / "episodes.jsonl")
        seen.update(e["qid"] for e in episodes)
        bad = [e["qid"] for e in episodes
               if any(steps[(e["qid"], t)] != 1 for t in range(1, e["n_steps"] + 1)) or e["n_steps"] < 1
               or not valid_features(d / "feats" / f"{e['qid']}.npz", (e["n_steps"], len(meta["layers"])))]
        extra = len(steps) - sum(e["n_steps"] for e in episodes)
        if bad or extra:
            problems.append(f"{d}: {len(bad)} episodes with missing steps or damaged features {bad[:3]}, {extra} extra steps")
    missing, other = set(ids) - set(seen), set(seen) - set(ids)
    if missing or other or max(seen.values(), default=0) > 1:
        problems.append(f"{path}: {len(missing)} questions missing, {len(other)} not in the manifest, "
                        f"{sum(n > 1 for n in seen.values())} more than once")
    return problems


def load_run(path, dataset):
    steps, questions, layers, feats = [], {}, None, {}
    for d in shard_dirs(path):
        layers = read_meta(d / "meta.json")["layers"]
        questions.update({e["qid"]: e["question"] for e in read_jsonl(d / "episodes.jsonl")})
        steps += read_jsonl(d / "steps.jsonl")
        for q in {e["qid"] for e in read_jsonl(d / "episodes.jsonl")}:
            with np.load(d / "feats" / f"{q}.npz") as z:
                feats[q] = z["mean"], z["last"]
    steps.sort(key=lambda s: (s["qid"], s["t"]))
    mean, last = (np.stack([feats[s["qid"]][p][s["t"] - 1] for s in steps]).astype(np.float32) for p in (0, 1))
    return Run(dataset, steps, questions, mean, last, layers)


class Source:
    """Source items of one model: labels {task: y}, states {task: {pooling: [n, upper layers, d]}}."""

    def __init__(self, rows, states, tasks, layers):
        self.y = {t: np.array([r[t]["correct"] for r in rows], int) for t in tasks}
        self.hop = np.array([r.get("hop", 0) for r in rows])
        self.states, self.layers = states, layers


def load_source(dirs, tasks):
    """All given batches together, upper half of the stored layers."""
    rows, parts, layers = [], {t: {"mean": [], "last": []} for t in tasks}, None
    for d in map(Path, dirs):
        stored = read_meta(d / "meta.json")["layers"]
        upper = slice(len(stored) // 2, None)
        layers = stored[upper]
        for r in read_jsonl(d / "items.jsonl"):
            rows.append(r)
            with np.load(d / "feats" / f"{r['id']}.npz") as z:
                for p in ("mean", "last"):
                    for k, t in enumerate(tasks):
                        parts[t][p].append(z[p][k, upper])
    states = {t: {p: np.stack(v).astype(np.float32) for p, v in q.items()} for t, q in parts.items()}
    return Source(rows, states, tasks, layers)


def check_source(path, ids, tasks, want):
    path = Path(path)
    if not (path / "meta.json").exists():
        return [f"{path}: not collected"]
    meta = read_meta(path / "meta.json")
    problems = [f"{path}: {k} is {meta.get(k)!r}, expected {v!r}" for k, v in want.items() if meta.get(k) != v]
    got = [r["id"] for r in read_jsonl(path / "items.jsonl")]
    if sorted(got) != sorted(ids):
        problems.append(f"{path}: the {len(got)} items are not the {len(ids)} expected questions")
    bad = [i for i in got if not valid_features(path / "feats" / f"{i}.npz", (len(tasks), len(meta["layers"])))]
    return problems + ([f"{path}: {len(bad)} items with damaged features"] if bad else [])


def minority(counts):
    """counts: label_counts() dictionaries of the collected batches. Size of the smaller class per task."""
    return {t: min(sum(c[t]["correct"] for c in counts), sum(c[t]["wrong"] for c in counts)) for t in TASKS}


def required_roles(counts):
    """Source batches the protocol asks for. counts: {model: {role: label_counts()}}. A reserve batch is added for all
    models while any model and task has fewer than MIN_MINORITY labels of the smaller class."""
    roles = ["main"]
    for extra in ("reserve1", "reserve2"):
        if all(min(minority([c[r] for r in roles]).values()) >= MIN_MINORITY for c in counts.values()):
            break
        roles.append(extra)
        if any(extra not in c for c in counts.values()):
            break
    return roles


def digest(path):
    """One hash over every data file of a folder (locks and resource logs are not data)."""
    path, h = Path(path), hashlib.sha256()
    for f in sorted(p for p in path.rglob("*") if p.is_file() and p.name not in (".collection.lock", "resources.json")):
        h.update(f"{f.relative_to(path).as_posix()}:{file_sha256(f)}\n".encode())
    return h.hexdigest()


# ---------------------------------------------------------------- bootstrap and AUROC

class Boot:
    """Question (or group) bootstrap of one dataset. Row 0 of every result is the point estimate, rows 1.. the
    replicates; all methods share the resamples. A resample is a set of step weights, so ties are handled exactly."""

    def __init__(self, groups, n_boot, seed):
        ids, member = np.unique(groups, return_inverse=True)
        rng = np.random.default_rng(seed)
        draws = np.stack([np.bincount(rng.integers(0, len(ids), len(ids)), minlength=len(ids)) for _ in range(n_boot)]) \
            if n_boot else np.zeros((0, len(ids)), int)
        self.W = np.vstack([np.ones((1, len(ids)), int), draws])[:, member].astype(np.float64)

    def auroc(self, score, y, mask=None, strata=None):
        """Share of (correct, wrong) pairs ranked correctly, ties one half; with strata only pairs inside a stratum."""
        score, y = np.asarray(score, float), np.asarray(y, int)
        rows = np.arange(len(y)) if mask is None else np.flatnonzero(mask)
        win, pairs = np.zeros(len(self.W)), np.zeros(len(self.W))
        for s in np.unique(strata[rows]) if strata is not None else [None]:
            r = rows if s is None else rows[strata[rows] == s]
            r = r[np.argsort(score[r], kind="stable")]
            if not len(r) or y[r].min() == y[r].max():
                continue
            v = score[r]
            starts = np.flatnonzero(np.r_[True, v[1:] != v[:-1]])
            w = self.W[:, r]
            pos, neg = np.add.reduceat(w * y[r], starts, axis=1), np.add.reduceat(w * (1 - y[r]), starts, axis=1)
            below = np.cumsum(neg, axis=1) - neg
            win += (pos * (below + neg / 2)).sum(1)
            pairs += pos.sum(1) * neg.sum(1)
        return np.divide(win, pairs, out=np.full(len(win), np.nan), where=pairs > 0)


def interval(values, level=0.95):
    """Point estimate and percentile interval. No interval when more than 1% of the resamples have no valid pair."""
    boots = values[1:]
    ok = np.isfinite(boots)
    out = {"estimate": float(values[0]), "level": level, "dropped": int((~ok).sum())}
    if np.isfinite(values[0]) and len(boots) and (~ok).mean() <= MAX_DROPPED:
        a = 100 * (1 - level) / 2
        out["lo"], out["hi"] = (float(x) for x in np.percentile(boots[ok], [a, 100 - a]))
    else:
        out["lo"] = out["hi"] = None
    return out


def above(result, limit):
    return result["lo"] is not None and result["lo"] > limit


# ---------------------------------------------------------------- methods

def relabel(steps, rule):
    """Copies of the steps whose Finish labels follow another threshold on the answer F1."""
    if rule == "f1>=0.5":
        return steps
    ok = FINISH_RULES[rule]
    return [{**s, "correct": int(ok(s["f1"])), "etype": "finish_ok" if ok(s["f1"]) else "finish_wrong"}
            if s["kind"] == "Finish" else s for s in steps]


def signal(steps, name, fill=None):
    """Raw confidence signal. Missing values (the model gave no number) take the median of the train steps."""
    key, sign = SIGNALS[name]
    x = np.array([np.nan if s[key] is None else s[key] for s in steps], float) * sign
    fill = np.nanmedian(x) if fill is None else fill
    return np.where(np.isfinite(x), x, fill), float(fill)


def pca_probe(mean, last, layers, y, groups, tr, te):
    """Control probe, the MC1 recipe: one read-out, PCA 64, all steps together; read-out chosen out of fold."""
    best = None
    for pooling, F in (("mean", mean), ("last", last)):
        for j, layer in enumerate(layers):
            oof = oof_scores(F[tr, j], y[tr], groups[tr])
            a = auroc(oof, y[tr])
            if best is None or a > best[0]:
                best = (a, f"{pooling}{layer}", oof, F[:, j])
    pred = fit_predict(best[3][tr], y[tr], best[3][te]) if len(te) else np.zeros(0)
    return {"selected": best[1], "oof_auroc": best[0], "oof": best[2], "pred": pred}


class Methods:
    """Everything about a set of train and target trajectories that does not depend on the labels: features for the
    probe and text candidates. `train` and `test` are lists of Runs. `text_model(steps, questions)` returns the
    fine-tuned candidate, or is None."""

    def __init__(self, train, test, encoder, text_model=None):
        runs = [*train, *test]
        self.steps = [s for r in runs for s in r.steps]
        n = sum(len(r.steps) for r in train)
        self.tr, self.te = np.arange(n), np.arange(n, len(self.steps))
        self.groups = np.concatenate([r.groups for r in runs])
        self.layers = runs[0].layers
        if any(r.layers != self.layers for r in runs):
            raise ValueError("the runs store different layers")
        self.mean, self.last = np.concatenate([r.mean for r in runs]), np.concatenate([r.last for r in runs])
        self.probe = probe_families(self.mean, self.last, self.layers)
        questions = {q: t for r in runs for q, t in r.questions.items()}
        ctx = contexts(self.steps, questions)
        self.text = text_families(text_table(self.steps, questions), ctx, context_embeddings(ctx, encoder))
        if text_model is not None:
            self.text["deberta"] = text_model(self.steps, questions)

    def fit(self, rule="f1>=0.5", control=True):
        """Scores on the target steps, {method: array}, and the record of the choices made on the train steps."""
        steps = relabel(self.steps, rule)
        kind, y, cls = labels(steps, [s["etype"] for s in steps])
        tr, te = self.tr, self.te
        # Target labels are not needed by the fits; blank them so that a mistake cannot use them.
        y_seen, cls_seen = y.copy(), cls.copy()
        y_seen[te], cls_seen[te] = 0, 0
        fits = {"text": select(self.text, kind, y_seen, cls_seen, self.groups, tr, te),
                "probe": select(self.probe, kind, y_seen, cls_seen, self.groups, tr, te)}
        record = {m: {"selected": f["selected"], "C": f["C"], "oof_auroc": f["oof_auroc"],
                      "candidates": {k: {"C": v["C"], "oof_auroc": v["oof_auroc"]} for k, v in f["candidates"].items()}}
                  for m, f in fits.items()}
        score = {m: f["pred"] for m, f in fits.items()}
        if not control:
            return score, record
        fits["pca_probe"] = pca_probe(self.mean, self.last, self.layers, y_seen, self.groups, tr, te)
        record["pca_probe"] = {k: fits["pca_probe"][k] for k in ("selected", "oof_auroc")}
        score["pca_probe"] = fits["pca_probe"]["pred"]
        cols = {m: (logit(f["oof"]), logit(f["pred"])) for m, f in fits.items()}
        for name in SIGNALS:
            a, fill = signal([steps[i] for i in tr], name)
            b, _ = signal([steps[i] for i in te], name, fill)
            cols[name], score[name] = (a, b), b
        for name, parts in STACKS.items():
            score[name] = stack([cols[p][0] for p in parts], y[tr], [cols[p][1] for p in parts], kind[tr], kind[te])
        for m, v in score.items():  # an unparsable step is the lowest score of every method
            score[m] = np.where(kind[te] == "invalid", v.min(initial=0) - 1, v)
        return score, record


# ---------------------------------------------------------------- source probes (P3)

def source_scores(X, y, targets):
    """Standardise, PCA 64, class-weighted logistic regression. targets: list of state matrices."""
    if len(set(y)) < 2:
        return None
    probe = make_pipeline(StandardScaler(), PCA(min(SOURCE_PCA, len(y) - 1, X.shape[1]), random_state=0),
                          LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced")).fit(X, y)
    return [probe.predict_proba(T)[:, 1] for T in targets]


def source_table(matched, trivia, tests):
    """{(states, labels, questions): {dataset: [score per read-out]}}. Read-outs: upper layers x {mean, last}."""
    jobs = {(s, l, "all"): (matched.states[s], matched.y[l]) for s in TASKS for l in TASKS}
    second = matched.hop == 2
    for t in TASKS:
        jobs[(t, t, "hop2")] = ({p: v[second] for p, v in matched.states[t].items()}, matched.y[t][second])
    if trivia is not None:
        jobs[("trivia", "trivia", "all")] = (trivia.states["ans"], trivia.y["ans"])
    out = {}
    for name, (states, y) in jobs.items():
        per = {d: [] for d in tests}
        for p in ("mean", "last"):
            for j, layer in enumerate(matched.layers):
                T = [getattr(r, p)[:, r.layers.index(layer)] for r in tests.values()]
                got = source_scores(states[p][:, j], y, T)
                if got is None:
                    per = None
                    break
                for d, v in zip(tests, got):
                    per[d].append(v)
            if per is None:
                break
        if per is not None:
            out[name] = per
    return out


# ---------------------------------------------------------------- one model

def describe(run):
    s = run.steps
    kinds = Counter(x["etype"] for x in s)
    ok, dis = Counter(x["t"] for x in s if x["etype"] == "search_ok"), Counter(x["t"] for x in s if x["etype"] == "search_distractor")
    pairs = {t: ok[t] * dis[t] for t in sorted(ok) if ok[t] * dis[t]}
    total = sum(pairs.values())
    return {"questions": len(run.questions), "groups": len(set(run.groups)), "steps": len(s), "labels": dict(kinds),
            "step_error_rate": 1 - float(np.mean([x["correct"] for x in s])), "requery": sum(bool(x["requery"]) for x in s),
            "same_step_pairs": total, "pair_share_by_step": {t: n / total for t, n in pairs.items()},
            "missing_verbalized": sum(x["verbalized"] is None or not np.isfinite(x["verbalized"]) for x in s)}


def costs(run):
    """Mean cost per step of what each method needs beyond writing the action."""
    c = [s["cost"] for s in run.steps]
    sec = lambda k: float(np.mean([x["seconds"].get(k, 0.0) for x in c]))  # noqa: E731
    tok = lambda k: float(np.mean([x[k] for x in c]))  # noqa: E731
    return {"action": {"seconds": sec("action"), "generated_tokens": tok("action_tokens")},
            "probe": {"seconds": sec("features"), "forward_passes": 1, "generated_tokens": 0},
            "sampling_10": {"seconds": sec("sampling") + sec("grouping"), "generations": len(run.steps[0]["samples"]),
                            "generated_tokens": tok("sample_tokens"), "index_lookups": tok("hit_lookups")},
            "p_true": {"seconds": sec("p_true"), "forward_passes": 1, "generated_tokens": 0},
            "verbalized": {"seconds": sec("verbal"), "generations": 1, "generated_tokens": tok("verbal_tokens")}}


def score_model(train, test, matched, trivia, encoder, text_model=None, n_boot=2000, transfer=True, frozen=None,
                log=print):
    """train, test: {dataset: Run}. matched, trivia: Source or None. Returns the model's results. frozen: the choices
    made on train at the freeze (train_choices); scoring stops if the fits would now choose differently."""
    names = list(test)
    boots = {d: Boot(r.groups, n_boot, [0, i]) for i, (d, r) in enumerate(test.items())}
    y = {(d, rule): np.array([s["correct"] for s in relabel(r.steps, rule)], int) for d, r in test.items() for rule in FINISH_RULES}
    kind = {d: np.array([s["kind"] for s in r.steps]) for d, r in test.items()}
    etype = {d: np.array([s["etype"] for s in r.steps]) for d, r in test.items()}
    step = {d: np.array([s["t"] for s in r.steps]) for d, r in test.items()}
    fresh = {d: np.array([not s["requery"] for s in r.steps]) for d, r in test.items()}

    def same_choice(name, rec):
        if frozen is not None and picks(rec) != picks(frozen[name]):
            raise SystemExit(f"{name}: the choices made on train differ from the freeze: {picks(rec)} instead of "
                             f"{picks(frozen[name])}. Nothing was scored; use the machine and fits of the freeze.")

    score, record = {}, {}
    for d in names:
        m = Methods([train[d]], [test[d]], encoder, text_model)
        for rule in FINISH_RULES:
            score[d, rule], record[f"{d} {rule}"] = m.fit(rule)
            log(f"{d} {rule}: text {record[f'{d} {rule}']['text']['selected']}, probe {record[f'{d} {rule}']['probe']['selected']}")
        del m
        same_choice(d, record[f"{d} f1>=0.5"])
    main = "f1>=0.5"

    def A(d, method, mask=None, rule=main):
        return boots[d].auroc(score[d, rule][method], y[d, rule], mask)

    def diff(u, v, masks=None, rule=main, datasets=names, level=0.95):
        return interval(np.mean([A(d, u, None if masks is None else masks[d], rule) - A(d, v, None if masks is None else masks[d], rule)
                                 for d in datasets], axis=0), level)

    out = {"train": {d: describe(r) for d, r in train.items()}, "target": {d: describe(r) for d, r in test.items()},
           "costs": {d: costs(r) for d, r in test.items()}, "choices": record}
    p1, p2 = ("text+probe", "text"), ("text+probe", "text+consistency")
    out["primary"] = {"P1": diff(*p1, level=LEVEL), "P2": diff(*p2, level=LEVEL)}
    out["auroc"] = {d: {m: interval(A(d, m)) for m in score[d, main]} for d in names}
    out["auroc"]["mean"] = {m: interval(np.mean([A(d, m) for d in names], axis=0)) for m in score[names[0], main]}

    sec = out["secondary"] = {
        "text+consistency - text": diff("text+consistency", "text"),
        "P2 strict (no index lookup)": diff("text+probe", "text+consistency_text"),
        "P2 k=5": diff("text+probe", "text+consistency_5"),
        "text+probe+consistency - text+consistency": diff("text+probe+consistency", "text+consistency"),
        "probe - pca_probe": diff("probe", "pca_probe"), "P1 with pca_probe": diff("text+pca_probe", "text"),
        "P2 with pca_probe": diff("text+pca_probe", "text+consistency"),
        "P1 without requery": diff(*p1, masks=fresh), "P2 without requery": diff(*p2, masks=fresh)}
    for m in ("text", *SIGNALS):
        sec[f"probe - {m}"] = diff("probe", m)
    for rule in FINISH_RULES:
        if rule != main:
            sec[f"P1 finish {rule}"], sec[f"P2 finish {rule}"] = diff(*p1, rule=rule), diff(*p2, rule=rule)
    for d in names:
        sec[f"P1 {d}"], sec[f"P2 {d}"] = diff(*p1, datasets=[d]), diff(*p2, datasets=[d])
    for action in ("Search", "Finish"):
        masks = {d: kind[d] == action for d in names}
        sec[f"P1 {action}"], sec[f"P2 {action}"] = diff(*p1, masks=masks), diff(*p2, masks=masks)

    if transfer and len(names) > 2:
        cross = {}
        for d in names:
            m = Methods([train[x] for x in names if x != d], [test[d]], encoder, text_model)
            s, rec = m.fit(control=False)
            out["choices"][f"{d} from the other datasets"] = rec
            same_choice(f"{d} from the other datasets", rec)
            cross[d] = {k: boots[d].auroc(v, y[d, main]) for k, v in s.items()}
            log(f"{d} from the other datasets: text {rec['text']['selected']}, probe {rec['probe']['selected']}")
            del m
        for label, f in {"probe transferred - text transferred": lambda d: cross[d]["probe"] - cross[d]["text"],
                         "probe transferred - probe": lambda d: cross[d]["probe"] - A(d, "probe"),
                         "text transferred - text": lambda d: cross[d]["text"] - A(d, "text")}.items():
            sec[f"RQ-D {label}"] = interval(np.mean([f(d) for d in names], axis=0))
            for d in names:
                sec[f"RQ-D {label} {d}"] = interval(f(d))

    if matched is not None:
        small = {t: int(min(v.sum(), len(v) - v.sum())) for t, v in matched.y.items()}
        table = source_table(matched, trivia, test)
        search = {d: np.isin(etype[d], ["search_ok", "search_distractor"]) for d in names}
        finish = {d: kind[d] == "Finish" for d in names}

        def B(name, d, masks):  # same-step AUROC averaged over the read-outs, inside every resample
            return np.mean([boots[d].auroc(v, y[d, main], masks[d], step[d]) for v in table[name][d]], axis=0)

        def gain(u, v, masks, datasets=P3_DATASETS, level=0.95):
            if u not in table or v not in table:
                return None
            return interval(np.mean([B(u, d, masks) - B(v, d, masks) for d in datasets], axis=0), level)

        q, a = ("query", "query", "all"), ("ans", "ans", "all")
        out["source"] = {"questions": len(matched.hop), "smaller_class": small, "enough": min(small.values()) >= MIN_MINORITY,
                         "auroc": {d: {" / ".join(n): {"distractor": interval(B(n, d, search)), "finish": interval(B(n, d, finish))}
                                       for n in table} for d in names}}
        out["primary"]["P3"] = gain(q, a, search, level=LEVEL)
        new = {d: search[d] & fresh[d] for d in names}
        sec.update({
            "P3 without requery": gain(q, a, new), "P3 hop-2 source questions": gain(("query", "query", "hop2"), ("ans", "ans", "hop2"), search),
            "labels: query - answer, answer states": gain(("ans", "query", "all"), a, search),
            "labels: query - answer, query states": gain(q, ("query", "ans", "all"), search),
            "finish cost M-query - M-ans": gain(q, a, finish),
            "distractor M-query - TriviaQA": gain(q, ("trivia", "trivia", "all"), search),
            "distractor M-ans - TriviaQA": gain(a, ("trivia", "trivia", "all"), search)})
        for d in names:
            sec[f"P3 {d}"] = gain(q, a, search, [d])
    return out


def picks(record):
    return {m: {k: v for k, v in r.items() if k in ("selected", "C")} for m, r in record.items()}


def train_choices(train, encoder, text_model=None, log=print):
    """Choices made on the train trajectories alone; recorded at the freeze and required again when scoring."""
    out = {}
    for d, r in train.items():
        _, out[d] = Methods([r], [], encoder, text_model).fit()
        log(f"{d}: text {out[d]['text']['selected']}, probe {out[d]['probe']['selected']}")
    for d in train if len(train) > 2 else ():
        _, out[f"{d} from the other datasets"] = Methods([r for x, r in train.items() if x != d], [], encoder,
                                                         text_model).fit(control=False)
    return out


# ---------------------------------------------------------------- decision

def decide(per_model, expected):
    """Registered decision for P1-P3 over the models. A test holds only if it holds in every expected model."""
    flags = {}
    for m, o in per_model.items():
        p = o["primary"]
        flags[m] = {"P1": above(p["P1"], 0), "P2": above(p["P2"], -MARGIN), "P2_better": above(p["P2"], 0),
                    "P3": bool(p.get("P3")) and above(p["P3"], 0) and o["source"]["enough"]}
    out = {}
    for t in ("P1", "P2", "P3"):
        n = sum(f[t] for f in flags.values())
        if set(flags) != set(expected):
            out[t] = f"not confirmed: {sorted(set(expected) - set(flags))} missing; holds in {n} of {len(flags)} scored models"
        else:
            out[t] = "confirmed" if n == len(flags) else f"not confirmed: holds in {n} of {len(flags)} models"
    return flags, out


def rehearsal_split(run, share=0.625):
    """Split train trajectories by group into a smaller train part and a stand-in for the test split."""
    u = np.array([int(hashlib.sha256(f"or1-rehearsal:{g}".encode()).hexdigest()[:8], 16) / 2**32 for g in run.groups])
    return run.subset(u < share), run.subset(u >= share)
