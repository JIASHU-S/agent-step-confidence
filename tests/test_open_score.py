"""Scoring, freeze and fine-tuned text candidate of the open-retrieval study, on synthetic data (no model, no GPU)."""
import importlib.util
import json
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest

from agentconf import openscore as sc
from agentconf import opentext as ot
from agentconf.errtypes import auroc_pairs
from agentconf.io import save_npz, write_json, write_jsonl
from agentconf.metrics import auroc
from agentconf.openquery import label_counts
from agentconf.textbase import HashEncoder

ROOT = Path(__file__).resolve().parents[1]
LAYERS, D = [0, 4, 8, 12], 12


# ---------------------------------------------------------------- synthetic data

def _episode(rng, qid, split, dataset):
    """Two searches and a finish. The states carry the label; a wrong search is a distractor."""
    steps, mean, last = [], [], []
    for t, kind in enumerate(["Search", "Search", "Finish"], 1):
        y = int(rng.random() < 0.6)
        f = None if kind == "Search" else (1.0 if y else 0.2)
        etype = ("search_ok" if y else "search_distractor") if kind == "Search" else ("finish_ok" if y else "finish_wrong")
        noisy = lambda s: float(np.clip(0.5 + (y - 0.5) * s + 0.3 * rng.normal(), 0, 1))  # noqa: E731
        steps.append({"qid": qid, "t": t, "kind": kind, "arg": f"thing {rng.integers(9)}", "text": f"Thought {t}: x\nAction {t}: {kind}",
                      "obs": "[A] some words", "title": "A" if kind == "Search" else None, "pid": "p", "correct": y, "etype": etype,
                      "f1": f, "requery": bool(rng.random() < 0.2), "lp_mean": -rng.random(), "lp_min": -rng.random(), "p_true": noisy(0.4),
                      "verbalized": None if rng.random() < 0.05 else noisy(0.3), "samples": [{}] * 10,
                      **{f"{a}_{b}{c}": noisy(0.6) for a in ("consistency", "entropy") for b in ("hit", "text") for c in ("", "_5")},
                      "cost": {"seconds": {"action": 1.0}, "action_tokens": 5, "sample_tokens": 50, "verbal_tokens": 3, "hit_lookups": 9},
                      "dataset": dataset, "split": split, "group": qid})
        x = rng.normal(size=(2, len(LAYERS), D))
        x[:, 1:, t % 2] += 3 * y
        mean.append(x[0])
        last.append(x[1])
    return steps, np.array(mean, np.float16), np.array(last, np.float16)


def _run(n, dataset="hotpot", split="train", seed=0):
    rng = np.random.default_rng(seed)
    eps = [_episode(rng, f"{split}{i:03d}", split, dataset) for i in range(n)]
    steps = [s for e in eps for s in e[0]]
    return sc.Run(dataset, steps, {s["qid"]: f"what is {s['qid']}" for s in steps},
                  *(np.concatenate([e[k] for e in eps]).astype(np.float32) for k in (1, 2)), LAYERS)


def _item(rng, i, tasks):
    row, x = {"id": f"s{i:04d}", "hop": i % 2 + 1}, rng.normal(size=(2, len(tasks), len(LAYERS), D))
    for k, t in enumerate(tasks):
        y = int(rng.random() < 0.6)
        row[t] = {"correct": y}
        x[:, k, :, {"query": 0, "ans": 5}[t]] += 3 * y  # only the query source shares a direction with the searches
        x[:, k, :, 1] += 3 * y * (t == "query")
    return row, x.astype(np.float16)


def _source(n=200, seed=5):
    rng = np.random.default_rng(seed)
    rows, X = zip(*[_item(rng, i, sc.TASKS) for i in range(n)])
    X = np.array(X, np.float32)
    states = {t: {p: X[:, j, k, 2:] for j, p in enumerate(("mean", "last"))} for k, t in enumerate(sc.TASKS)}
    return sc.Source(rows, states, sc.TASKS, LAYERS[2:])


# ---------------------------------------------------------------- AUROC, bootstrap, decisions

def test_weighted_auroc_equals_direct_computation():
    rng = np.random.default_rng(0)
    groups = np.array([f"g{i // 3}" for i in range(90)])
    y, t = rng.integers(0, 2, 90), rng.integers(1, 4, 90)
    s = np.round(rng.normal(size=90) + y, 1)  # with ties
    boot, mask = sc.Boot(groups, 20, 0), rng.random(90) < 0.8
    assert boot.auroc(s, y)[0] == pytest.approx(auroc(s, y))
    got = boot.auroc(s, y, mask, t)
    assert got[0] == pytest.approx(auroc_pairs(s[mask], y[mask], t[mask]))
    for b in range(1, 21):
        i = np.repeat(np.arange(90), boot.W[b].astype(int))  # the same resample written out
        i = i[mask[i]]
        assert got[b] == pytest.approx(auroc_pairs(s[i], y[i], t[i]))
    assert (boot.W[:, ::3] == boot.W[:, 1::3]).all() and (boot.W[1:, ::3].sum(1) == 30).all()


def test_auroc_without_pairs_and_dropped_resamples():
    boot = sc.Boot(np.array(["a", "b", "c"]), 400, 0)
    assert np.isnan(boot.auroc([1, 2, 3], [1, 1, 1])).all()
    r = sc.interval(boot.auroc([1, 2, 3], [0, 0, 1]))
    assert r["estimate"] == 1 and r["dropped"] > 4 and r["lo"] is None and not sc.above(r, 0)
    v = np.r_[0.5, np.linspace(0, 1, 1000)]
    v[1:11] = np.nan
    assert sc.interval(v)["lo"] is not None
    v[11] = np.nan
    assert sc.interval(v)["lo"] is None


def test_decision_needs_every_model():
    def model(p1, p2, p3, enough=True):
        iv = lambda lo: {"estimate": lo + 0.01, "lo": lo, "hi": lo + 0.02}  # noqa: E731
        return {"primary": {"P1": iv(p1), "P2": iv(p2), "P3": iv(p3)}, "source": {"enough": enough}}

    good = model(0.01, -0.009, 0.02)
    flags, d = sc.decide({"a": good, "b": good}, ["a", "b"])
    assert set(d.values()) == {"confirmed"} and not flags["a"]["P2_better"]
    _, d = sc.decide({"a": good, "b": model(0.0, -0.01, 0.02, enough=False)}, ["a", "b"])
    assert all(v == "not confirmed: holds in 1 of 2 models" for v in d.values())
    _, d = sc.decide({"a": good}, ["a", "b"])
    assert all(v.startswith("not confirmed: ['b'] missing") for v in d.values())


def test_reserve_rule(monkeypatch):
    monkeypatch.setattr(sc, "MIN_MINORITY", 300)
    c = lambda ans, query: {"ans": {"correct": ans, "wrong": 9999}, "query": {"correct": 9999, "wrong": query}}  # noqa: E731
    enough, low = {"main": c(900, 400)}, {"main": c(900, 280)}
    assert sc.required_roles({"a": enough, "b": enough}) == ["main"]
    assert sc.required_roles({"a": enough, "b": low}) == ["main", "reserve1"]
    a, b = {**enough, "reserve1": c(200, 90)}, {**low, "reserve1": c(200, 30)}
    assert sc.required_roles({"a": a, "b": b}) == ["main", "reserve1"]
    b["reserve1"] = c(200, 10)
    assert sc.required_roles({"a": a, "b": b}) == ["main", "reserve1", "reserve2"]


# ---------------------------------------------------------------- methods

def test_signals_and_finish_rules():
    steps = [{"kind": "Finish", "f1": f, "correct": int(f >= 0.5), "etype": "finish_ok", "verbalized": v, "entropy_hit": 1.0}
             for f, v in ((0.4, 0.2), (0.5, None), (0.8, float("nan")), (1.0, 0.8))]
    assert sc.signal(steps, "verbalized")[0].tolist() == [0.2, 0.5, 0.5, 0.8]
    assert sc.signal(steps, "verbalized", 0.1)[0].tolist() == [0.2, 0.1, 0.1, 0.8]
    assert sc.signal(steps, "entropy")[0].tolist() == [-1.0] * 4
    assert [[s["correct"] for s in sc.relabel(steps, r)] for r in sc.FINISH_RULES] == [[0, 1, 1, 1], [0, 0, 1, 1], [0, 0, 0, 1]]
    assert steps[1]["correct"] == 1


def test_scores_do_not_depend_on_target_labels():
    train, test = _run(40), _run(20, split="test", seed=1)
    test.steps[4].update(kind="invalid", etype="invalid", correct=0, f1=None)
    a, rec = sc.Methods([train], [test], HashEncoder(8)).fit()
    flipped = [{**s, "correct": 1 - s["correct"], "etype": {"search_ok": "search_distractor", "search_distractor": "search_ok",
                                                          "finish_ok": "finish_wrong", "finish_wrong": "finish_ok"}.get(s["etype"], "invalid")}
               for s in test.steps]
    b, rec2 = sc.Methods([train], [sc.Run("hotpot", flipped, test.questions, test.mean, test.last, LAYERS)], HashEncoder(8)).fit()
    assert rec == rec2 and set(a) == {"text", "probe", "pca_probe", *sc.SIGNALS, *sc.STACKS}
    for m in a:
        assert np.array_equal(a[m], b[m]) and a[m][4] < np.delete(a[m], 4).min()
    y = np.array([s["correct"] for s in test.steps])
    assert auroc(a["probe"], y) > 0.85 and auroc(a["text+probe"], y) > 0.85


def test_score_model_finds_planted_effects(monkeypatch):
    monkeypatch.setattr(sc, "MIN_MINORITY", 50)
    train = {d: _run(40, d, seed=i) for i, d in enumerate(("hotpot", "musique", "2wiki"))}
    test = {d: _run(40, d, "test", seed=i + 10) for i, d in enumerate(train)}
    frozen = sc.train_choices(train, HashEncoder(8), log=lambda *_: None)
    o = sc.score_model(train, test, _source(), None, HashEncoder(8), n_boot=60, frozen=frozen, log=lambda *_: None)
    flags, _ = sc.decide({"m": o}, ["m"])
    assert flags["m"]["P1"] and flags["m"]["P3"] and o["source"]["enough"] and o["primary"]["P1"]["level"] == sc.LEVEL
    assert o["secondary"]["distractor M-query - TriviaQA"] is None and o["secondary"]["P3 hop-2 source questions"]["estimate"] > 0
    assert {"P2 strict (no index lookup)", "RQ-D probe transferred - probe", "P1 finish exact", "labels: query - answer, query states"} <= set(o["secondary"])
    json.dumps(o)
    frozen["hotpot"]["probe"]["selected"] = "layer99"
    with pytest.raises(SystemExit, match="differ from the freeze"):
        sc.score_model(train, test, None, None, HashEncoder(8), n_boot=5, frozen=frozen, log=lambda *_: None)


def test_rehearsal_split_keeps_groups_together():
    run = _run(60)
    a, b = sc.rehearsal_split(run)
    assert len(a.steps) + len(b.steps) == 180 and not set(a.groups) & set(b.groups) and len(b.steps) > 30
    assert set(a.questions) == {s["qid"] for s in a.steps}


# ---------------------------------------------------------------- fine-tuned text candidate

def test_layout_keeps_question_steps_and_current():
    limits = {"max_length": 60, "max_question": 10, "max_current": 10}
    past = [([1] * 5, [2] * 100), ([3] * 5, [4] * 4)]
    ids = ot.layout([7] * 20, past, [8] * 20, 0, 9, limits)
    assert len(ids) <= 60 and ids.count(7) == 10 and ids.count(8) == 10 and ids.count(1) == ids.count(3) == 5
    assert ids.count(4) == 4 and ids.count(2) == 60 - 4 - 20 - 10 - 4  # the short paragraph is kept whole
    ids = ot.layout([7], [([1] * 40, [2]), ([3] * 30, [4])], [8], 0, 9, limits)
    assert 1 not in ids and ids.count(3) == 30  # the oldest step is dropped
    assert ot.layout([7], [], [8], 0, 9, limits) == [0, 7, 9, 9, 8, 9]


def test_past_steps_exclude_the_current_observation():
    steps = [{"qid": q, "t": t, "text": f"{q}{t}", "obs": f"o{q}{t}"} for q in "ab" for t in (2, 1)]
    assert ot.past_steps(steps) == [[("a1", "oa1")], [], [("b1", "ob1")], []]


def test_finetuned_candidate_caches_by_data_and_labels(tmp_path):
    calls = []

    def trainer(a, y, b, s):
        calls.append(len(a))
        return np.array([[(e + 1) / 10 + 0.01 * x[0] for x in b] for e in range(s["epochs"])]) * y.mean()

    fam = ot.Deberta([[i] for i in range(10)], tmp_path, settings={"epochs": 3}, trainer=trainer)
    state, cls = fam.prepare(range(6), range(6, 10)), np.array([0, 1, 0, 1, 0, 1])
    p = fam.predict(state, cls, 2, 3)
    assert fam.grid == (1, 2, 3) and p[:, 0] == pytest.approx([(0.2 + 0.01 * i) * 0.5 for i in range(6, 10)], abs=1e-6)
    assert np.allclose(p.sum(1), 1) and (p[:, 2] == 0).all()
    fam.predict(state, cls, 3, 3)
    assert len(calls) == 1
    fam.predict(state, 1 - np.array([1, 1, 0, 1, 0, 1]), 3, 3)
    assert len(calls) == 2  # other labels, other fit
    assert fam.predict(state, np.zeros(6, int), 1, 2)[:, 0].tolist() == [1] * 4 and len(calls) == 2
    with pytest.raises(ValueError):
        fam.predict(state, np.array([0, 1, 2, 0, 1, 2]), 1, 3)


# ---------------------------------------------------------------- freeze and confirmation

def _write_run(root, key, dataset, split, ids, meta, seed):
    rng = np.random.default_rng(seed)
    for k in range(2):
        d = root / key / f"{dataset}-{split}" / f"shard-{k}of2"
        steps, episodes = [], []
        for q in ids[k::2]:
            s, mean, last = _episode(rng, q, split, dataset)
            steps += s
            episodes.append({"qid": q, "question": f"what is {q}", "n_steps": len(s)})
            save_npz(d / "feats" / f"{q}.npz", mean=mean, last=last)
        write_jsonl(d / "steps.jsonl", steps)
        write_jsonl(d / "episodes.jsonl", episodes)
        write_json(d / "meta.json", {**meta, "dataset": dataset, "split": split, "k_samples": 10, "temperature": 0.7, "max_steps": 8})


def _write_source(path, ids, tasks, meta, seed):
    rng, rows = np.random.default_rng(seed), []
    for i, q in enumerate(ids):
        row, x = _item(rng, i, tasks)
        rows.append({**row, "id": q})
        save_npz(path / "feats" / f"{q}.npz", mean=x[0], last=x[1])
    write_jsonl(path / "items.jsonl", rows)
    write_json(path / "meta.json", {**meta, "ids": ids})
    if len(tasks) == 2:
        write_json(path / "counts.json", label_counts(rows))


@pytest.fixture
def study(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("open_confirm", ROOT / "scripts/33_open_confirm.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    sets = ("hotpot", "musique", "2wiki")
    manifest = {"splits": {d: {s: [f"{d}-{s}{i}" for i in range(24)] for s in ("train", "test")} for d in sets}}
    manifest["splits"]["2wiki_source"] = {"pilot": [], "main": [f"m{i}" for i in range(120)], "reserve": [f"r{i}" for i in range(2000)]}
    protocol = tmp_path / "protocol.md"
    protocol.write_text("text", encoding="utf-8")
    for k, v in {"FROZEN": tmp_path / "frozen.json", "PROTOCOL": str(protocol), "ROOT": tmp_path, "N_BOOT": 20,
                 "MODELS": {"a": ("org/a", "r1"), "b": ("org/b", "r2")}, "load_manifest": lambda: manifest,
                 "resolve_encoder": lambda spec: HashEncoder(8), "text_model": lambda args, key: None,
                 "code_sha256": lambda files=None: "analysis" if files else "collect", "source_code_sha256": lambda: "source",
                 "ANALYSIS_CODE": ["protocol.md"]}.items():
        monkeypatch.setattr(m, k, v)
    monkeypatch.setattr(sc, "MIN_MINORITY", 20)
    runs = tmp_path / "runs"
    metas = {}
    for n, key in enumerate(m.MODELS):
        metas[key] = {**m.expected_meta(key), "gpu": "G", "torch": "1", "transformers": "2", "layers": LAYERS}
        for i, d in enumerate(sets):
            _write_run(runs, key, d, "train", manifest["splits"][d]["train"], {**metas[key], "collection_code_sha256": "collect"}, 10 * n + i)
        _write_source(runs / key / "source-query-main", manifest["splits"]["2wiki_source"]["main"], sc.TASKS,
                      {**metas[key], "source": "query", "role": "main", "collection_code_sha256": "source"}, n)
        _write_source(runs / key / "source-trivia", [f"t{i}" for i in range(60)], ["ans"],
                      {**metas[key], "source": "trivia", "collection_code_sha256": "collect"}, n + 50)
    args = Namespace(runs=runs, out=tmp_path / "out.json", n_boot=20, no_deberta=False, no_transfer=False, missing=[])

    def collect_test(key):
        for i, d in enumerate(sets):
            _write_run(runs, key, d, "test", manifest["splits"][d]["test"], {**metas[key], "collection_code_sha256": "collect"}, 100 + i)

    return Namespace(m=m, args=args, collect_test=collect_test, runs=runs, protocol=protocol)


def test_freeze_then_score_once(study, capsys):
    m, args = study.m, study.args
    with pytest.raises(SystemExit, match="not frozen"):
        m.confirm(args)
    with pytest.raises(SystemExit, match="--prepare a first"):
        m.freeze(args)
    for key in m.MODELS:
        m.prepare(args, key)
    m.freeze(args)
    frozen = json.loads(m.FROZEN.read_text(encoding="utf-8"))
    assert frozen["collection_code_sha256"] == "collect" and frozen["source_roles"] == ["main"] and set(frozen["models"]) == {"a", "b"}
    with pytest.raises(SystemExit, match="already frozen"):
        m.freeze(args)
    study.collect_test("a")
    with pytest.raises(SystemExit, match="not scoring"):  # model b is missing and was not declared
        m.confirm(args)
    study.collect_test("b")
    study.protocol.write_text("changed", encoding="utf-8")
    with pytest.raises(SystemExit, match="protocol text differs"):
        m.confirm(args)
    study.protocol.write_text("text", encoding="utf-8")
    m.confirm(args)
    out = json.loads(args.out.read_text(encoding="utf-8"))
    assert set(out["models"]) == {"a", "b"} and set(out["decision"]) == {"P1", "P2", "P3"} and not out["missing_models"]
    with pytest.raises(SystemExit, match="scored once"):
        m.confirm(args)


def test_changed_data_and_missing_model(study):
    m, args = study.m, study.args
    for key in m.MODELS:
        m.prepare(args, key)
    m.freeze(args)
    study.collect_test("a")
    feats = next((study.runs / "a/hotpot-test/shard-0of2/feats").glob("*.npz"))
    keep = feats.read_bytes()
    feats.write_bytes(b"damaged")
    args.missing = ["b"]
    with pytest.raises(SystemExit, match="damaged features"):
        m.confirm(args)
    feats.write_bytes(keep)
    items = study.runs / "a/source-query-main/items.jsonl"
    text = items.read_bytes()
    items.write_bytes(text.replace(b'"correct": 1', b'"correct": 0', 1))
    with pytest.raises(SystemExit, match="source-query-main differs"):
        m.confirm(args)
    items.write_bytes(text)
    m.confirm(args)
    out = json.loads(args.out.read_text(encoding="utf-8"))
    assert all(v.startswith("not confirmed: ['b'] missing") for v in out["decision"].values())


def test_no_freeze_after_test_collection_or_with_unneeded_batches(study):
    m, args = study.m, study.args
    for key in m.MODELS:
        m.prepare(args, key)
    extra = study.runs / "a/source-query-reserve1"
    extra.mkdir()
    write_json(extra / "counts.json", {t: {"correct": 9, "wrong": 9} for t in sc.TASKS})
    with pytest.raises(SystemExit, match="the rule does not ask"):
        m.freeze(args)
    (extra / "counts.json").unlink()
    (study.runs / "b/hotpot-test").mkdir()
    with pytest.raises(SystemExit, match="pre-registration"):
        m.freeze(args)
