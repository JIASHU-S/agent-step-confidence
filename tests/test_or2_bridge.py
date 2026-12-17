"""Checks for the split freeze, deterministic historical exclusions and restartable C1."""
from datetime import date
import json
import shutil

import numpy as np
import pytest

from agentconf.io import write_json
from agentconf.openrun import MODELS
from agentconf.or2 import c1, collector, plan, registration, selection
from agentconf.or2.metrics import Layout
from agentconf.or2.selector import scale_phi


def test_collection_survives_downstream_edits(tmp_path, monkeypatch):
    files = plan.source_files()
    for name in files:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(plan.ROOT / name, path)
    monkeypatch.setattr(plan, "ROOT", tmp_path)
    m, record = next(iter(MODELS)), dict(seed=0)
    cfg = dict(collector.identity(record, m, "A1", .7), layers=list(range(8)))
    write_json(tmp_path / "collection.json", cfg)
    def key():
        return collector.checkpoint(tmp_path, "train", m, record, cfg, plan.QUESTIONS_HASH)[1]
    assert key() == plan.digest(cfg)
    for name in ("agentconf/metrics.py", "agentconf/or2/b1.py", "agentconf/or2/scoring.py", "agentconf/or2/inference.py",
                 "agentconf/or2/c1.py", "agentconf/or2/training.py", "scripts/41_or2_confirm.py",
                 "scripts/42_or2_freeze.py", "scripts/43_or2_collect_test.py"):
        before = plan.analysis_source_hash()
        with (tmp_path / name).open("a") as f:
            f.write("\n# harmless change\n")
        assert before != plan.analysis_source_hash()
        assert key() == plan.digest(cfg) and cfg["source"] == plan.collection_source_hash()
    with (tmp_path / "agentconf/or2/replay.py").open("a") as f:
        f.write("\n# changed feature extraction\n")
    assert cfg["source"] != plan.collection_source_hash()
    with pytest.raises(ValueError, match="incompatible collection"):
        key()


def test_selection_checks_historical_and_cross_dataset_similarity():
    def item(key, text=None, hops=(), gold=(0,)):
        return dict(id=key, question=text or key, hops=hops, gold=gold)
    shared = " ".join(f"word{i}" for i in range(40))
    data = {
        "hotpot": [item("legacy"), item("held"), item("old"), item("dup", "OLD!"),
                   item("similar", shared + " extra"), item("ok", "lunar district")],
        "musique_dev": [item("m1", hops=["a"]), item("link", hops=["a", "b"], gold=None),
                        item("blocked", hops=["b"]), item("m2", hops=["c"]), item("m3", hops=["c"])],
        "musique_train": [item("train")],
        "2wiki": [item("reserve"), item("oldsource"), item("w"), item("duped", "Lunar district!")]
    }
    mf = dict(rule=dict(near_dup_cosine=.8),
              splits=dict(hotpot=dict(train=["old"]), musique=dict(test=["m1"], train=["train"]),
                          **{"2wiki_source": dict(reserve=["reserve"])}))
    used = {"hotpot": {"legacy", "held"}, "2wiki": {"oldsource"}}
    refs = dict(hotpot_legacy=["legacy"], hotpot_heldout_v1=["held"],
                triviaqa_validation=[shared], old_source=["oldsource"])
    ids, groups, report = selection.select(data, used, refs, mf, (1, 2, 1))
    assert ids["hotpot"] == ["ok"] and ids["2wiki"] == ["w"]
    assert set(ids["musique"]) == {"m2", "m3"} and set(groups.values()) == {"m2"}
    assert report["cosine"] == .8
    with pytest.raises(ValueError, match="insufficient"):
        selection.select(data, used, refs, mf, (2, 2, 1))
    with pytest.raises(ValueError, match="insufficient"):
        selection.select(data, used, refs, mf, (1, 3, 1))


def test_registration_requires_pilot_and_b1_decision(monkeypatch, tmp_path):
    monkeypatch.setattr(registration, "today", lambda: date(2026, 12, 19))
    record = {"registered_brisbane": "2026-12-18"}
    reg = dict(registered=True, date_brisbane="2026-12-19", archive="synthetic")
    fallback = dict(status="B1 precision assessment required")
    for decision in (dict(status="pending"), fallback):
        with pytest.raises(ValueError):
            registration.configuration(record, reg, decision)
    reg["b1"] = dict(config=["A2", "all", .7], questions=[600, 400, 600], precision_accepted=True)
    assert registration.configuration(record, reg, fallback)["primary"] == "D1"
    with pytest.raises(ValueError, match="cannot replace"):
        registration.configuration(record, reg, dict(status="A passes"))
    dest = tmp_path / "freeze.json"
    registration.publish(dest, {"mock": 1})
    with pytest.raises(FileExistsError):
        registration.publish(dest, {"mock": 2})
    assert json.loads(dest.read_bytes()) == {"mock": 1}


def test_c1_atomic_question_resume_and_corruption(tmp_path):
    layout = Layout(np.array(["hotpot"]*3), np.array(["a", "a", "b"]), np.array(["a", "a", "b"]))
    coeff = np.array([[.1, -.1, 0, 0, 0, 0]]*3)
    def row(i, j):
        return dict(prefix=i, draw=j, f1=.5, em=0, complete=True, steps=1, tokens=9,
                    lookups=1, cached=False, seconds=.1)
    def finish(q, idx, callback, signature="pred"):
        return c1.question_checkpoint(tmp_path, signature, "hotpot", q, idx, coeff, callback)
    def interrupted():
        yield row(0, 0)
        raise InterruptedError("lost worker")
    with pytest.raises(InterruptedError):
        finish("a", [0, 1], interrupted)
    assert not list(tmp_path.rglob("*.json"))
    a = finish("a", [0, 1], lambda: [row(i, j) for i in (0, 1) for j in (0, 1)])
    assert finish("a", [0, 1], interrupted) == a
    with pytest.raises(ValueError, match="damaged"):
        finish("a", [0, 1], interrupted, "new")
    parts = {"hotpot": {"a": a["sha256"]}}
    with pytest.raises(ValueError, match="incomplete"):
        c1.read_parts(tmp_path, "pred", parts, layout, coeff)
    parts["hotpot"]["b"] = finish("b", [2], lambda: [row(2, 0), row(2, 1)])["sha256"]
    assert len(c1.read_parts(tmp_path, "pred", parts, layout, coeff)) == 6
    path = next(tmp_path.rglob("*.json"))
    damaged = json.loads(path.read_bytes())
    damaged["outcomes"][0]["em"] = 1
    write_json(path, damaged)
    with pytest.raises(ValueError, match="damaged"):
        c1.read_parts(tmp_path, "pred", parts, layout, coeff)


def test_chunked_scaling_matches_weighted_formula():
    rng = np.random.default_rng(13)
    x, z = rng.normal(size=(2, 12, 7, 719))
    x[:, :, 256] = 3.
    layout = Layout(np.repeat(np.arange(3), 4), np.arange(12), np.arange(12))
    valid = rng.random((12, 6)) > .2
    valid[0] = False
    i, j = np.nonzero(valid & (valid.sum(1) >= 2)[:, None])
    w = layout.weights()[i]/valid.sum(1)[i]
    data = x[i, j+1]
    mean = np.average(data, axis=0, weights=w)
    sd = np.sqrt(np.average((data-mean)**2, axis=0, weights=w))
    mean[256], sd[256] = 3., 1.
    a, b = scale_phi(layout, x.copy(), z.copy(), valid, True, in_place=True)
    np.testing.assert_allclose(a, (x-mean)/sd, atol=1e-12)
    np.testing.assert_allclose(b, (z-mean)/sd, atol=1e-12)
