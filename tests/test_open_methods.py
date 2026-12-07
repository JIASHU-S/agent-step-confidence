"""Shared training procedure of the open-retrieval probe and text baseline."""
import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from agentconf import openmethods as om
from agentconf.textbase import HashEncoder, contexts

QUESTIONS = {"q": "Was Alpha River longer than Beta Lake?"}


def _steps():
    return [
        {"qid": "q", "t": 1, "kind": "Search", "arg": "Alpha River", "text": "Thought 1: Alpha River.\nAction 1: x",
         "title": "Alpha River", "correct": 1, "etype": "search_ok", "obs": "[Alpha River] A stone bridge."},
        {"qid": "q", "t": 2, "kind": "Search", "arg": "stone bridge", "text": "Thought 2: Next.", "title": "Alpha River",
         "correct": 0, "etype": "search_repeat", "obs": "[Alpha River] A stone bridge."},
        {"qid": "q", "t": 3, "kind": "Search", "arg": "stone bridge", "text": "Thought 3: Again.", "title": None,
         "correct": 0, "etype": "search_nomatch", "obs": "No matching document."},
        {"qid": "q", "t": 4, "kind": "Finish", "arg": "Alpha River", "text": "Thought 4: Done.", "title": None,
         "correct": 1, "etype": "finish_ok", "obs": "Episode finished."}]


def _data(n_q=40, seed=0):
    """Synthetic steps: two searches and a finish per question; the state carries the class."""
    rng = np.random.default_rng(seed)
    steps, X = [], []
    centre = {"search_ok": 0, "search_distractor": 1, "search_repeat": 2, "finish_ok": 3, "finish_wrong": 4}
    for q in range(n_q):
        for t, e in enumerate([rng.choice(["search_ok", "search_distractor"]),
                               rng.choice(["search_ok", "search_distractor", "search_repeat"]),
                               rng.choice(["finish_ok", "finish_wrong"])], 1):
            steps.append({"qid": f"q{q}", "t": t, "kind": "Finish" if e.startswith("finish") else "Search",
                          "correct": int(e.endswith("ok")), "etype": e})
            x = rng.normal(size=30)
            x[centre[e]] += 3
            X.append(x)
    kind, y, cls = om.labels(steps, [s["etype"] for s in steps])
    return np.array(X), kind, y, cls, np.array([s["qid"] for s in steps])


def test_text_table_sees_only_the_past():
    base = om.text_table(_steps(), QUESTIONS)
    row = [dict(zip(om.TAB, r)) for r in base]
    assert row[1]["n_repeats"] == 0 and row[2]["n_repeats"] == row[2]["last_was_repeat"] == 1
    assert row[2]["same_query"] == 1 and row[1]["same_query"] == 0 and row[1]["max_obs_overlap"] == 1
    assert row[3]["answer_in_obs"] == row[3]["answer_in_q"] == 1 and row[3]["last_was_repeat"] == 0
    for t in range(1, 5):
        changed = _steps()
        for s in changed[t - 1:]:
            s.update(title="Other", obs="[Other] changed", correct=1 - s["correct"], etype="search_distractor")
        for s in changed[t:]:
            s.update(arg="Other", text="changed")
        assert np.array_equal(om.text_table(changed, QUESTIONS)[:t], base[:t])


def test_labels_put_correct_first():
    kind, y, cls = om.labels(_steps(), [s["etype"] for s in _steps()])
    assert cls.tolist() == [0, 2, 1, 0] and ((cls == 0) == (y == 1)).all()


def test_row_space_fit_equals_the_full_fit():
    X, kind, y, *_ = _data()
    wide = np.hstack([X, np.random.default_rng(1).normal(size=(len(X), 200))])
    fam, a, b = om.LinearStates(wide), np.arange(60), np.arange(60, 120)
    got = fam.predict(fam.prepare(a, b), y[a], 1.0, 2)[:, 1]
    mu = fam.X[a].mean(0)
    A, B = om.unit(fam.X[a] - mu).astype(float), om.unit(fam.X[b] - mu).astype(float)
    want = LogisticRegression(C=1.0, max_iter=5000, tol=1e-8).fit(A, y[a]).predict_proba(B)[:, 1]
    assert np.allclose(got, want, atol=2e-3)


def test_procedure_learns_and_never_reads_target_labels():
    X, kind, y, cls, g = _data()
    tr, te = np.arange(90), np.arange(90, 120)
    noise = np.random.default_rng(2).normal(size=X.shape)
    fams = {"noise": om.LinearStates(noise), "signal": om.LinearStates(X)}
    r = om.select(fams, kind, y, cls, g, tr, te)
    assert r["selected"] == "signal" and om.auroc(r["pred"], y[te]) > 0.8
    assert np.isnan(r["cond"][kind[te] == "Finish"]).all() and (r["cond"][kind[te] == "Search"] >= r["pred"][kind[te] == "Search"]).all()
    y2, cls2 = y.copy(), cls.copy()
    y2[te], cls2[te] = 1 - y[te], (cls[te] + 1) % 2
    r2 = om.select(fams, kind, y2, cls2, g, tr, te)
    assert np.array_equal(r["pred"], r2["pred"]) and r["C"] == r2["C"]


def test_folds_do_not_split_a_group():
    X, kind, y, cls, g = _data()
    used = []

    class Spy(om.LinearStates):
        def prepare(self, a, b):
            used.append((set(g[a]), set(g[b])))
            return super().prepare(a, b)

    tr, te = np.arange(90), np.arange(90, 120)
    om.fit_by_action(Spy(X), kind, cls, g, tr, te)
    assert len(used) == 12 and all(not a & b for a, b in used)


def test_unparsable_steps_and_missing_classes():
    X, kind, y, cls, g = _data()
    kind, cls = kind.copy(), cls.copy()
    kind[5] = kind[100] = "invalid"
    cls[cls == 2] = 1  # no repeats in this dataset
    tr, te = np.arange(90), np.arange(90, 120)
    r = om.fit_by_action(om.LinearStates(X), kind, cls, g, tr, te)
    assert r["oof"][5] == r["pred"][10] == om.LOWEST and np.isfinite(r["pred"]).all()


def test_text_candidates_and_stack():
    rng = np.random.default_rng(0)
    X, kind, y, cls, g = _data()
    steps = [{"qid": q, "t": i % 3 + 1, "text": rng.choice(["good path", "bad path"]), "obs": "some text here"}
             for i, q in enumerate(g)]
    for s, c in zip(steps, y):
        s["text"] = "right answer" if c else "wrong turn"
    ctx = contexts(steps, {q: "what is this" for q in g})
    emb = om.context_embeddings(ctx, HashEncoder(16))
    tr, te = np.arange(90), np.arange(90, 120)
    r = om.select(om.text_families(X[:, :3], ctx, emb), kind, y, cls, g, tr, te)
    assert set(r["candidates"]) == {"handcrafted", "tfidf", "embedding", "trees"} and r["oof_auroc"] > 0.95
    s = om.stack([om.logit(r["oof"])], y[tr], [om.logit(r["pred"])], kind[tr], kind[te])
    assert om.auroc(s, y[te]) == pytest.approx(om.auroc(r["pred"], y[te]), abs=0.1)
