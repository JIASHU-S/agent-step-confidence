from dataclasses import replace
from datetime import date
import json
from pathlib import Path
import runpy

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from agentconf.openrun import DATASETS, MODELS
from agentconf.or2.collection import complete, question_path, read_question, write_question
from agentconf.or2.fixture import examples
from agentconf.or2.frames import _screen
from agentconf.or2.metrics import Layout
from agentconf.or2.collector import identity
from agentconf.or2.plan import (TEMPLATE, check_replay, collection_declaration, train_manifest,
                                validate_collection, validate_record)
from agentconf.or2.review import ORDER, SIZES, decision, project
from agentconf.or2.training import Frame, Pilot, assignments


def test_real_entry_points_refuse_placeholder_and_future_record(monkeypatch):
    script = Path(__file__).resolve().parents[1] / "scripts/39_or2_pilot.py"
    main = runpy.run_path(str(script))["main"]
    for action in ("fit", "collect", "review"):
        args = [str(script), action, "--record", str(TEMPLATE)]
        if action != "review":
            args += ["--model", "qwen2.5-7b", "--design", "A1", "--temperature", "0.7"]
        monkeypatch.setattr("sys.argv", args)
        with pytest.raises(SystemExit) as err:
            main()
        assert err.value.code == 2
    record = json.loads(TEMPLATE.read_bytes())
    record.update(margins_declared_brisbane="2026-12-14", repeat_completed_brisbane="2026-12-17",
                  registered_brisbane="2026-12-18", epsilon_q=.01, epsilon_u=.02, q1_half_width_target=.03)
    with pytest.raises(ValueError, match="window"):
        validate_record(record, date(2026, 12, 13))
    validate_record(record, date(2026, 12, 18))
    for change in (dict(margins_declared_brisbane=None), dict(margins_declared_brisbane="2026-12-13"),
                   dict(margins_declared_brisbane="2026-12-19")):
        with pytest.raises(ValueError):
            validate_record({**record, **change}, date(2026, 12, 19))
    for change in (dict(epsilon_q=None), dict(epsilon_u=np.nan), dict(reporting="show all"),
                   dict(q1_half_width_target=0), dict(protocol_sha256_lf="changed")):
        with pytest.raises(ValueError):
            validate_record({**record, **change}, date(2026, 12, 19))


def test_collection_may_precede_the_repeat_but_fit_and_review_may_not(monkeypatch, tmp_path):
    early = dict(json.loads(TEMPLATE.read_bytes()), margins_declared_brisbane="2026-12-14",
                 epsilon_q=.01, epsilon_u=.02, q1_half_width_target=.03)
    validate_collection(early, date(2026, 12, 14))
    with pytest.raises(ValueError, match="dates are required"):
        validate_record(early, date(2026, 12, 14))
    for change in (dict(margins_declared_brisbane=None), dict(margins_declared_brisbane="2026-12-15"),
                   dict(epsilon_u=None), dict(registered_brisbane="2026-12-14")):
        with pytest.raises(ValueError):
            validate_collection({**early, **change}, date(2026, 12, 14))
    later = dict(early, repeat_completed_brisbane="2026-12-17", registered_brisbane="2026-12-18")
    validate_record(later, date(2026, 12, 18))
    assert identity(collection_declaration(early), "qwen3-8b", "A1", .7) == identity(
        collection_declaration(later), "qwen3-8b", "A1", .7)
    moved = dict(later, epsilon_u=.03)
    assert identity(collection_declaration(moved), "qwen3-8b", "A1", .7) != identity(
        collection_declaration(later), "qwen3-8b", "A1", .7)
    record = tmp_path / "early.json"
    record.write_text(json.dumps(early))
    script = Path(__file__).resolve().parents[1] / "scripts/39_or2_pilot.py"
    main = runpy.run_path(str(script))["main"]
    g = main.__globals__
    monkeypatch.setitem(g, "validate_collection", lambda rec: validate_collection(rec, date(2026, 12, 14)))
    monkeypatch.setitem(g, "validate_record", lambda rec: validate_record(rec, date(2026, 12, 14)))
    called = []
    monkeypatch.setitem(g, "collect", lambda args, rec, mf: called.append(rec))
    config = ["--model", "qwen3-8b", "--design", "A1", "--temperature", "0.7"]
    monkeypatch.setattr("sys.argv", [str(script), "collect", "--record", str(record), *config])
    main()
    assert called == [early]
    for action, extra in (("fit", config), ("review", [])):
        monkeypatch.setattr("sys.argv", [str(script), action, "--record", str(record), *extra])
        with pytest.raises(SystemExit) as err:
            main()
        assert err.value.code == 2


def test_train_and_group_membership():
    mf, frame = train_manifest()
    mapping = assignments(frame)
    assert len(mapping) == 1200 and list(np.bincount(list(mapping.values()))) == [240]*5
    for ds in DATASETS:
        assert {q for d, q in mapping if d == ds} == set(mf["splits"][ds]["train"])
    seen = {}
    for d, q, g in zip(frame.dataset, frame.question, frame.group):
        assert seen.setdefault((d, g), mapping[d, q]) == mapping[d, q]


def test_screen_counts_boundary_reencoding():
    def row(converted):
        slots = [dict(ids=[1], reason=None, query="ref")] + [dict(ids=[1, 2], reason="empty", query="")] * 6
        return dict(converted=converted, empty_reference=False, index=dict(seconds=0.), sample_seconds=0.,
                    replay_seconds=0., replay_tokens=3, slots=slots, outcomes=[None] * 7)
    counts = _screen([row(True), row(False), row(True)])
    assert counts["prefixes"] == 3 and counts["converted"] == 2 and counts["empty"] == 18


def test_question_checkpoint_refuses_mixing_and_corruption(tmp_path):
    p = question_path(tmp_path, "mock", "q")
    meta = dict(dataset="mock", qid="q", rows=[])
    assert not complete(p, "key")
    write_question(p, "key", meta, np.empty(0))
    assert complete(p, "key")
    assert read_question(p, "key", "mock", "q")[0] == meta
    with pytest.raises(ValueError, match="identity"):
        read_question(p, "key", "mock", "other")
    with pytest.raises(ValueError, match="configuration"):
        complete(p, "bad")
    with p.open("ab") as f:
        f.write(b"broken")
    with pytest.raises(ValueError, match="damaged"):
        complete(p, "key")


def test_preflight_rejects_offload(tmp_path):
    m = "llama3.1-8b"
    data = dict(model=m, revision=MODELS[m][1], synthetic=True, tokens=dict(aligned_cases=26),
                replay=dict(passed=True, cpu_offload=True, dtype="torch.bfloat16"))
    (tmp_path / f"or2_synthetic_replay_{m}.json").write_text(json.dumps(data))
    with pytest.raises(ValueError):
        check_replay(tmp_path, m)


def make_frame():
    rng = np.random.default_rng(13)
    _, universe = examples()
    repeated = np.repeat(np.arange(len(universe.dataset)), 2)
    layout = universe.subset(repeated)
    n = len(repeated)
    steps = np.tile([1, 2], n // 2)
    y = rng.integers(0, 2, size=(n, 7))
    y[:, 0] = steps - 1
    y[:, 1:3] = (0, 1)
    ctx = [dict(question="library", history="", current=f"Query {j%3}") for j in range(n*7)]
    return Frame(universe, layout, steps, rng.normal(size=(n, 7, 4)), rng.normal(size=(n, 7, 3)),
                 ctx, rng.normal(size=(n*7, 8)), rng.normal(size=(n, 7, 3, 8)), (0, 4, 8),
                 np.ones((n, 6), bool), y)


def test_nested_tuning_never_sees_held_labels_or_tunes_on_alternatives():
    data = make_frame()
    p = Pilot(data, smoke=True)
    assert set(p.text) == {"handcrafted", "tfidf", "embedding", "trees"}
    assert set(p.probes) == {"layer4", "layer8"}
    held = p.fold == 1
    flip = data.y.copy()
    flip[held] = 1 - flip[held]
    q = Pilot(replace(data, y=flip), smoke=True)
    with threadpool_limits(limits=1):
        for pair in [True, False]:
            rows, a = p.predict_fold(1, pair, data.steps == 1)
            _, b = q.predict_fold(1, pair, data.steps == 1)
            np.testing.assert_array_equal(rows, np.flatnonzero(held))
            np.testing.assert_array_equal(a, b)
        flip = data.y.copy()
        flip[:, 1:] = 1 - flip[:, 1:]
        alt = Pilot(replace(data, y=flip), smoke=True)
        train = frozenset({0, 2, 3, 4})
        np.testing.assert_array_equal(p.base(train)[held], alt.base(train)[held])


def test_projection_and_decision_order():
    f = make_frame()
    valid, y = f.valid, f.y[:, 1:]
    s = np.stack([y, 1-y])
    a = project(f.universe, f.layout, s, valid, y, [12]*3)
    b = project(f.universe, f.layout, s[::-1], valid, y, [12]*3)
    assert a == b and a["projected_discordant_groups"] == 30
    assert a["projected_rollout_terms"] > 0
    projs = [dict(projected_discordant_groups=41, conditional=dict(half_width=.08),
                  q1=dict(half_width=.03 if i == 0 else .01)) for i in range(3)]
    report = dict(pair=dict(valid_prefix_fraction=.85, zero_changes=False, projections=projs))
    complete_set = dict.fromkeys(MODELS, report)
    assert decision({ORDER[1]: complete_set}, .02)["status"] == "pending"
    result = decision({ORDER[0]: complete_set}, .02)
    assert result["status"] == "A passes" and result["questions"] == list(SIZES[1])
    report["pair"]["zero_changes"] = True
    assert decision(dict.fromkeys(ORDER, complete_set), .02)["status"].startswith("B1")
