"""Exploratory: stronger text-only baselines against the action probe, on the development data. CPU.

    python scripts/25_strong_text_baseline.py --run runs/qwen7b

Written after the MC1 v1.1 text baselines were fixed and not part of that protocol. It fits on the development
training split, scores the development test split and never opens a *-final run. The extra features were designed
while looking at development results, so the output is a check on how far the registered comparison P2 depends on
the choice of text baseline, not a confirmation.

The MC1 candidates (agentconf/textbase.py) do not use the document titles listed in the prompt, and only detect a
repeated search when the query wording overlaps. `extra_features` adds both, computed from what the agent can see
before the action is executed: the question, the listed titles, earlier observations and the current action.

Candidates with the added features: handcrafted and TF-IDF logistic regression, sentence embeddings, and boosted
trees. Regularisation and the candidate are chosen by question-grouped out-of-fold AUROC on the training split. The
chosen candidate is compared with the probe, and stacked with it to see what the hidden states add.
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agentconf.data import load_hotpot_parquet  # noqa: E402
from agentconf.env import BM25  # noqa: E402
from agentconf.io import write_json  # noqa: E402
from agentconf.metrics import auroc  # noqa: E402
from agentconf.probes import fit_predict, oof_scores  # noqa: E402
from agentconf.runs import load_features, load_run  # noqa: E402
from agentconf.text import normalize, tokens  # noqa: E402
from agentconf.textbase import C_GRID, _fit, contexts, resolve_encoder, select_and_fit  # noqa: E402

EXTRA = ["exact_title", "title_match", "best_title_seen", "best_title_in_q_overlap", "arg_in_q_overlap",
         "max_unseen_title_overlap", "max_seen_title_overlap", "max_obs_overlap", "best_match_already_read",
         "best_title_in_obs", "best_title_in_q", "n_titles_seen", "n_unseen_titles_in_q", "is_search"]


def _module(name):
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""), ROOT / "scripts" / name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def overlap(a, b):
    return len(a & b) / max(len(a), 1)


def extra_features(steps, questions, titles):
    """[n_steps, len(EXTRA)] array. `steps` must be ordered by (qid, t); `titles` maps qid to the listed titles.
    The current step's observation, returned title and label are only read after its features are computed."""
    history, out = {}, []
    for s in steps:
        seen, obs = history.setdefault(s["qid"], ([], []))
        listed, question = titles[s["qid"]], questions[s["qid"]]
        arg = s.get("arg", "") or ""
        a, q = set(tokens(arg)), set(tokens(question))
        unseen = [t for t in listed if t not in seen]
        f = dict.fromkeys(EXTRA, 0.0)
        if s["kind"] in ("Search", "Finish"):
            f["arg_in_q_overlap"] = overlap(a, q)
            f["max_obs_overlap"] = max((overlap(a, set(tokens(o))) for o in obs), default=0.0)
            f["n_titles_seen"] = len(set(seen))
            f["n_unseen_titles_in_q"] = sum(normalize(t) in normalize(question) for t in unseen)
        if s["kind"] == "Search":
            query = sorted(a)
            scores = BM25([tokens(t) for t in listed]).scores(query)
            exact = [i for i, t in enumerate(listed) if normalize(t) == normalize(arg)]
            best = listed[exact[0] if exact else int(np.argmax(scores))]
            match = bool(exact) or max(scores) > 0
            # Would the query best match a paragraph that was already read, rather than an unread title?
            docs = [tokens(o) for o in obs] + [tokens(t) for t in unseen]
            read = BM25(docs).scores(query) if docs else [0.0]
            f.update({
                "exact_title": bool(exact), "title_match": match, "best_title_seen": match and best in seen,
                "best_title_in_q_overlap": overlap(set(tokens(best)), q),
                "max_unseen_title_overlap": max((overlap(set(tokens(t)), a) for t in unseen), default=0.0),
                "max_seen_title_overlap": max((overlap(set(tokens(t)), a) for t in listed if t in seen), default=0.0),
                "best_match_already_read": bool(obs) and max(read) > 0 and int(np.argmax(read)) < len(obs),
                "best_title_in_obs": any(normalize(best) in normalize(o) for o in obs),
                "best_title_in_q": normalize(best) in normalize(question), "is_search": 1.0})
            if s.get("title"):
                seen.append(s["title"])
            obs.append(s.get("obs", "") or "")
        out.append([float(f[k]) for k in EXTRA])
    return np.array(out, float)


def candidates(ctx, X, emb, y):
    """name -> f(train_idx, target_idx, C) returning probabilities. Only y[train_idx] is read."""
    def text(kind):
        def f(a, b, C):
            return _fit(kind, C, [ctx[i] for i in a], X[a], y[a], None).predict([ctx[i] for i in b], X[b])
        return f

    def embedding(a, b, C):  # only the tabular block is standardised; the embeddings stay unit-norm
        sc = StandardScaler().fit(X[a])
        lr = LogisticRegression(C=C, max_iter=5000).fit(np.hstack([sc.transform(X[a]), emb[a]]), y[a])
        return lr.predict_proba(np.hstack([sc.transform(X[b]), emb[b]]))[:, 1]

    def trees(a, b, C):
        m = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, max_leaf_nodes=8,
                                           l2_regularization=1 / C, random_state=0).fit(X[a], y[a])
        return m.predict_proba(X[b])[:, 1]

    return {"handcrafted": text("handcrafted"), "tfidf": text("tfidf"), "embedding": embedding, "trees": trees}


def tune(f, y, groups, tr):
    """C with the best question-grouped out-of-fold AUROC on the training rows, and its out-of-fold scores."""
    best = None
    for C in C_GRID:
        oof = np.full(len(y), np.nan)
        for i, j in GroupKFold(5).split(tr, y[tr], groups[tr]):
            oof[tr[j]] = f(tr[i], tr[j], C)
        a = auroc(oof[tr], y[tr])
        if best is None or a > best["oof_auroc_train"]:
            best = {"C": C, "oof_auroc_train": a, "oof": oof[tr]}
    return best


def logit(p):
    p = np.clip(p, 1e-5, 1 - 1e-5)
    return np.log(p / (1 - p))


def stack(train_cols, y, test_cols):
    m = LogisticRegression(C=10, max_iter=2000).fit(np.column_stack(train_cols), y)
    return m.predict_proba(np.column_stack(test_cols))[:, 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True, help="development run with train and test splits")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--pca", type=int, default=64)
    args = ap.parse_args()

    meta, episodes, steps = load_run(args.run)
    split = np.array([s["split"] for s in steps])
    if set(split) != {"train", "test"}:
        raise SystemExit(f"{args.run}: expected the development splits train/test, found {sorted(set(split))}")
    frozen = json.loads((ROOT / "manifests/main_confirmation/v1_frozen_inputs.json").read_text(encoding="utf-8"))
    heldout = json.loads((ROOT / "manifests/heldout_v1/heldout_manifest.json").read_text(encoding="utf-8"))
    pooling, layer = _module("23_confirm_main.py").REGISTERED[meta["model"]]["action"]

    questions = {e["qid"]: e["question"] for e in episodes}
    examples = load_hotpot_parquet(ROOT / heldout["dataset"]["local_path"], sorted(questions))
    titles = {e["id"]: e["titles"] for e in examples}
    y = np.array([s["correct"] for s in steps], int)
    groups = np.array([s["qid"] for s in steps])
    kind = np.array([s["kind"] for s in steps])
    tr, te = np.flatnonzero(split == "train"), np.flatnonzero(split == "test")

    hand = _module("16_review_checks.py").text_features(steps)
    names = list(next(iter(hand.values())))
    H = np.array([[hand[(s["qid"], s["t"])][k] for k in names] for s in steps], float)
    ctx = contexts(steps, questions)

    # MC1 candidates, exactly as registered
    encoder = resolve_encoder(frozen["scoring"]["text_encoder"])
    mc1_scores, mc1 = select_and_fit([ctx[i] for i in tr], H[tr], y[tr], groups[tr], [ctx[i] for i in te], H[te],
                                     encoder)
    # Stronger candidates. The encoder reads 256 tokens; keep the end of long histories, not the beginning.
    encoder.tok.truncation_side = "left"
    emb = np.hstack([encoder.encode([c[k] or "(none)" for c in ctx]) for k in ("question", "history", "current")])
    X = np.hstack([H, extra_features(steps, questions, titles)])
    tuned, strong_scores = {}, {}
    for name, f in candidates(ctx, X, emb, y).items():
        tuned[name] = tune(f, y, groups, tr)
        strong_scores[name] = f(tr, te, tuned[name]["C"])
    selected = max(tuned, key=lambda k: tuned[k]["oof_auroc_train"])
    text, text_oof = strong_scores[selected], tuned[selected]["oof"]

    F = load_features(args.run, steps, pooling)[:, meta["layers"].index(layer), :]
    probe = fit_predict(F[tr], y[tr], F[te], n_components=args.pca)
    probe_oof = oof_scores(F[tr], y[tr], groups[tr], n_components=args.pca)
    cons = np.array([s["consistency"] for s in steps], float)
    cons = np.nan_to_num(cons, nan=np.nanmedian(cons[tr]))
    both = stack([logit(text_oof), logit(probe_oof)], y[tr], [logit(text), logit(probe)])
    text_cons = stack([logit(text_oof), cons[tr]], y[tr], [logit(text), cons[te]])

    yt, gt, kt = y[te], groups[te], kind[te]
    subsets = {"all": np.ones(len(te), bool), "Search": kt == "Search", "Finish": kt == "Finish"}
    ids = np.unique(gt)
    members = [np.flatnonzero(gt == q) for q in ids]
    rng = np.random.default_rng(0)
    boots = [np.concatenate([members[i] for i in rng.integers(0, len(ids), len(ids))]) for _ in range(args.n_boot)]

    def by_kind(v):
        return {k: auroc(v[m], yt[m]) for k, m in subsets.items()}

    def contrast(u, v):
        out = {}
        for k, m in subsets.items():
            d = np.array([auroc(u[i[m[i]]], yt[i[m[i]]]) - auroc(v[i[m[i]]], yt[i[m[i]]]) for i in boots])
            d = d[np.isfinite(d)]
            out[k] = {"diff": auroc(u[m], yt[m]) - auroc(v[m], yt[m]),
                      "ci95": np.percentile(d, [2.5, 97.5]).tolist(),
                      "ci98_3": np.percentile(d, [100 * 0.025 / 3, 100 * (1 - 0.025 / 3)]).tolist()}
        return out

    result = {
        "status": "exploratory; development data only; not part of MC1",
        "model": meta["model"], "probe_readout": [pooling, layer], "n_boot": args.n_boot,
        "n_steps": {"train": len(tr), "test": len(te)}, "n_questions_test": len(ids),
        "n_test_by_kind": {k: int((kt == k).sum()) for k in sorted(set(kt))},
        "extra_features": EXTRA, "encoder": mc1["encoder"],
        "mc1_candidates": {"selected": mc1["selected"], **{
            k: {"C": r["C"], "oof_auroc_train": r["oof_auroc_train"], "test_auroc": by_kind(mc1_scores[k])}
            for k, r in mc1["candidates"].items()}},
        "strong_candidates": {"selected": selected, **{
            k: {"C": r["C"], "oof_auroc_train": r["oof_auroc_train"], "test_auroc": by_kind(strong_scores[k])}
            for k, r in tuned.items()}},
        "test_auroc": {"probe": by_kind(probe), "strong_text": by_kind(text), "consistency": by_kind(cons[te]),
                       "strong_text+probe": by_kind(both), "strong_text+consistency": by_kind(text_cons)},
        "contrasts": {
            "probe - mc1_text": contrast(probe, mc1_scores[mc1["selected"]]),
            "probe - strong_text": contrast(probe, text),
            "strong_text+probe - strong_text": contrast(both, text),
            "strong_text+probe - strong_text+consistency": contrast(both, text_cons),
            "strong_text - consistency": contrast(text, cons[te])}}
    out = args.run / "results" / "strong_text_baseline.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out, result)

    for group in ("mc1_candidates", "strong_candidates"):
        print(f"{group}: selected {result[group]['selected']}")
        for k, r in result[group].items():
            if k != "selected":
                print(f"  {k:12s} train OOF {r['oof_auroc_train']:.3f}  test {r['test_auroc']['all']:.3f}")
    print("test AUROC:", {k: round(v["all"], 3) for k, v in result["test_auroc"].items()})
    for k, r in result["contrasts"].items():
        print(f"  {k:46s} " + "  ".join(f"{s} {v['diff']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]"
                                        for s, v in r.items()))
    print("wrote", out)


if __name__ == "__main__":
    main()
