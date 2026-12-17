from dataclasses import replace
from datetime import date
import json
from pathlib import Path
import runpy
from xml.etree import ElementTree

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from agentconf.io import write_json
from agentconf.openrun import DATASETS, MODELS, text_sha256
from agentconf.or2 import b1, c1, collector, registration, review, scoring, selection
from agentconf.or2.collection import episode, question_path, read_frame, write_question, index_metadata
from agentconf.or2.fixture import fixture
from agentconf.or2.inference import Sample, rank_totals
from agentconf.or2.metrics import Layout
from agentconf.or2.frames import bundle_hash
from agentconf.or2.plan import (QUESTIONS_HASH, TEMPLATE, collection_declaration, collection_source_hash, digest,
                                pilot_source_hash, source_hash, validate_record)
from agentconf.textbase import HashEncoder


@pytest.fixture(scope="module")
def toy(tmp_path_factory):
    folder = tmp_path_factory.mktemp("test_or2_formal")
    r, pool, gold, records, universe = fixture("A1")
    examples = {}
    for offset in (0, 100):
        for ds, qs in records.items():
            for i, record in enumerate(qs):
                record = dict(record, id=f"mock-{i + offset}")
                meta, hidden = episode(r, ds, record, pool, gold)
                write_question(question_path(folder, ds, record["id"]), "mock", meta, hidden)
                examples[ds, record["id"]] = meta, record
    ids = np.array([f"mock-{100+int(s.split('-')[1])}" for s in universe.question])
    target = Layout(universe.dataset, ids, np.char.add("held-", universe.group))
    encoder = HashEncoder(16)
    a, b = [read_frame(folder, "mock", u, r.layers, encoder)[0] for u in (universe, target)]
    blind = read_frame(folder, "mock", target, r.layers, encoder, blinded=True)[0]
    return a, b, blind, r, pool, examples


def test_tied_weighted_rank_bootstrap():
    y = np.array([0, 1, 1, 0, 0])
    g = np.array([0, 0, 1, 2, 3])
    x = np.array([1., 2., 1., 0., 1.])
    weights = np.array([[1, 1, 1, 1], [2, 0, 1, 1]])
    wins = rank_totals(y, x, g, weights)
    for k, row in enumerate(weights):
        assert wins[k, 0]/wins[k, 1] == pytest.approx(roc_auc_score(y, x, sample_weight=row[g]))


def test_index_fields_and_b1_no_test_label_leak(toy):
    train, test, blind, runtime, pool, _ = toy
    meta = index_metadata(pool, "Lake", set(), dict(title="Lake", pid=pool.ids[pool.search("Lake")],
                          requery=False), "Lake on the moon")
    assert meta["title"] == [0, 0, 1, 1, 1] and meta["full"][3] == 1
    assert len(meta["full"]) == 6 and train.index.shape[1] == 11
    assert meta["full"][-2:] == [0, 0]
    miss = index_metadata(pool, "", set(), dict(title=None, pid=None, requery=False), "Lake")
    assert miss["full"][-2:] == [1, 0]
    assert blind.title_route is None and not blind.y.any()
    p = b1.predict(train, blind, layer=1)
    np.testing.assert_array_equal(p, b1.predict(train, replace(test, y=1-test.y), layer=1))
    with pytest.raises(ValueError, match="sixth"):
        b1.predict(train, test)
    a = b1.estimate(test, p, Sample(test.universe, 50))
    assert a["replication"]["D1"]["estimate"] is not None
    assert len(a["replication"]["cells"]["hotpot"]["calibration"]["TI"]) == 10
    z = b1.predict(train, train, oof=True, layer=1)
    review = b1.estimate(train, z, Sample(train.universe, 50), masked=True)
    assert set(review) == {"coverage", "precision"}
    assert all(d["requery"] == 0 for d in review["coverage"].values())


def test_actual_cross_fit_and_scoring(toy):
    a, b, blind, _, _, _ = toy
    with threadpool_limits(limits=1):
        pred, plan = scoring.predict(a, blind, False, "Q1", .99, smoke=True, reps=30)
    assert not plan["run"]
    out = scoring.score_model(b, pred, plan, .99, reps=30)
    assert out["pair"]["q1"]["estimate"] is not None
    assert "U1" not in out["c1"]
    with pytest.raises(ValueError, match="blinded"):
        scoring.predict(a, b, False, "Q1", .01, smoke=True)
    with pytest.raises(ValueError, match="overlapping"):
        scoring.predict(a, replace(a, blinded=True), False, "Q1", .01, smoke=True)
    d, skip = scoring.predict(a, blind, False, "D1", .01, smoke=True)
    assert set(d) == {"b1", "b1_tuned"} and not skip["run"]
    assert {"layer_zero_pair", "text_monitor", "action_lp_pair", "vector_pair", "discordant_pair",
            "separate_musique_pair"}.issubset(out["secondary"])
    assert not plan["missing_fits"]
    with pytest.raises(ValueError, match="plan mismatch"):
        scoring.verify_plan(blind, pred, {**plan, "run": True}, .99, Sample(b.universe, 30))


def test_c1_mandatory_branches_and_repeat(toy):
    a, b, blind, runtime, pool, examples = toy
    sample = Sample(b.universe, 50)
    cfg = c1.settings(runtime, "1", "tok", "pool")
    meta, record = examples["hotpot", "mock-101"]
    repeat = c1.check_repeat(runtime, meta, record, pool, cfg, 1)
    assert repeat["stable"] and repeat["matches_original"]
    p = np.tile(np.arange(6.), (len(b.steps), 1))
    scores = np.stack([p, -p])
    plan, coeff = c1.plan(b.layout, scores, b.valid, sample, .01)
    assert plan["run"]
    pred = dict(scope=b.steps > 0, coeff=coeff, pair=scores, monitor=scores,
                b1=b1.predict(a, blind, layer=1))
    pred["b1_tuned"] = pred["b1"]
    results = []
    for i, (d, q, t) in enumerate(zip(b.layout.dataset, b.layout.question, b.steps)):
        meta, record = examples[d, q]
        for row in c1.rollout(runtime, meta, record, pool, cfg, t, coeff[i]):
            results.append(dict(prefix=i, **row))
    assert len(results) == plan["terms"]
    with pytest.raises(ValueError, match="missing C1"):
        scoring.score_model(b, pred, plan, .01, results[:-1], reps=50)
    report = scoring.score_model(b, pred, plan, .01, results, reps=50)
    assert report["c1"]["U1"]["estimate"] == pytest.approx(0)
    assert abs(report["pair"]["q1"]["estimate"]) <= plan["delta"]["estimate"]
    # Perfect EM only where the enhanced selector gains mass. The bound is attained.
    for k, row in enumerate(results):
        row["em"] = int(coeff[row["prefix"], row["draw"]] > 0)
        row["seconds"] = float(k)
    report = scoring.score_model(b, pred, plan, .01, results, reps=50)["c1"]
    assert report["U1_em"] == plan["delta"]
    assert report["collected"]["branch_seconds_mean"] == pytest.approx((len(results)-1)/2)
    assert report["collected"]["branch_seconds_p95"] == pytest.approx((len(results)-1)*.95)
    with pytest.raises(ValueError, match="invalid C1"):
        scoring.score_model(b, pred, plan, .01, [dict(results[0], em=2), *results[1:]], reps=50)


def test_a2_continuation_checks_reference_and_rejects_unstable_repeat(monkeypatch):
    from agentconf.or2.replay import encode
    runtime, pool, gold, records, _ = fixture("A2")
    record = records["musique"][1]
    meta, _ = episode(runtime, "musique", record, pool, gold)
    cfg = c1.settings(runtime, "1", "tok", "pool")
    branch = c1.reconstruct(runtime, meta, record, pool, cfg, 2, 1)
    assert "Try again." in branch.action and branch.remaining == 6
    orig = runtime.greedy
    def other(state, prompt):
        return encode(runtime.tok, f" Done.\nAction {state.t}: Finish[East]")
    monkeypatch.setattr(runtime, "greedy", other)
    stable = c1.check_repeat(runtime, meta, record, pool, cfg, 1)
    assert stable["stable"] and not stable["matches_original"] and stable["first_difference"] == 2
    functions = iter([other, orig, orig])
    monkeypatch.setattr(runtime, "greedy", lambda state, prompt: next(functions)(state, prompt))
    with pytest.raises(RuntimeError, match="diverged"):
        c1.check_repeat(runtime, meta, record, pool, cfg, 1)


def test_repeat_states_and_check_rules(toy):
    *_, examples = toy
    meta, _ = examples["hotpot", "mock-1"]
    assert c1.repeat_states(meta) == [1, 2]
    assert c1.repeat_states(examples["hotpot", "mock-0"][0]) == []
    ok = dict(stable=True, matches_original=True)
    checks = {ds: [ok, dict(ok, matches_original=False, explanation="documented cause")] for ds in DATASETS}
    assert c1.repeat_ok(checks)
    for change in (dict(hotpot=[]), dict(hotpot=[dict(ok, stable=False)]),
                   dict(hotpot=[dict(ok, matches_original=False)]),
                   dict(hotpot=[dict(ok, matches_original=False, explanation=" ")])):
        assert not c1.repeat_ok({**checks, **change})
    assert not c1.repeat_ok({ds: checks[ds] for ds in DATASETS[1:]})


def test_b1_stratification_and_d1_sign(toy):
    _, b, *_ = toy
    y = b.y[:, 0]
    # Perfect TH, reversed T and equal TI/TIH. Changing a whole step's offset
    # reverses many pooled pairs without changing any within-step rank.
    top = (2*b.steps+y)/6
    low = (2*b.steps+1-y)/6
    pred = np.stack([low, top, top, top, low, low], axis=1)
    report = b1.estimate(b, pred, Sample(b.universe, 100))
    result = report["replication"]
    assert result["D1"]["estimate"] == pytest.approx(1)
    assert result["R"]["estimate"] == pytest.approx(0)
    assert result["auc"]["TH"]["ci"] == [1., 1.]
    assert result["cells"]["hotpot"]["pairs"] > 0
    assert report["within_question"]["cells"]["hotpot"]["pairs"] == 12
    bad = replace(b, y=np.zeros_like(b.y))
    d = b1.estimate(bad, pred, Sample(b.universe, 100))["replication"]["D1"]
    assert d == dict(estimate=None, ci=None, invalid=100)


def test_conjunction():
    models = {m: {"pair": {"q1": {"ci": [.01, .2]}}} for m in MODELS}
    assert scoring.conclude(models, "Q1")["consistent_positive"]
    models["qwen3-8b"]["pair"]["q1"]["ci"] = None
    assert not scoring.conclude(models, "Q1")["consistent_positive"]
    with pytest.raises(ValueError):
        scoring.conclude({}, "Q1")


def test_confirmation_cli(tmp_path, toy, monkeypatch):
    """Exercise the file contract with three copies of the invented moon-library fixture."""
    script = Path(__file__).resolve().parents[1] / "scripts/41_or2_confirm.py"
    main = runpy.run_path(str(script))["main"]
    env = main.__globals__
    monkeypatch.setattr("sys.argv", [str(script), "score", "--record", str(TEMPLATE)])
    with pytest.raises(SystemExit) as err:
        main()
    assert err.value.code == 2
    a, b, _, runtime, pool, examples = toy
    record_path, freeze = tmp_path / "mock.json", tmp_path / "mock-freeze.json"
    record = dict(json.loads(TEMPLATE.read_bytes()), epsilon_q=.1, epsilon_u=.01, q1_half_width_target=.2,
                  margins_declared_brisbane="2026-12-14", repeat_completed_brisbane="2026-12-17",
                  registered_brisbane="2026-12-18")
    write_json(record_path, record)
    source = source_hash()
    mf = {"splits": {ds: {"train": a.universe.question[a.universe.dataset == ds].tolist(), "test": []}
                     for ds in DATASETS}, "rule": {"near_dup_cosine": .8}, "musique_group_of": {},
          "document_pools": {ds: {"ids_sha256": "mock-pool"} for ds in DATASETS}}
    mf["splits"]["2wiki_source"] = {"reserve": ["reserved"]}
    ids = {ds: b.universe.question[b.universe.dataset == ds].tolist() for ds in DATASETS}
    def item(ds, q):
        return dict(id=q, question=ds+q.replace("-", ""), hops=[q], gold=[0])
    records = {ds: [item(ds, q) for q in ids[ds] + mf["splits"][ds]["train"]] for ds in DATASETS}
    records["musique_dev"] = records.pop("musique")[:12]
    records["musique_train"] = [item("musique", q) for q in mf["splits"]["musique"]["train"]]
    records["2wiki"].append(item("2wiki", "reserved"))
    monkeypatch.setattr(selection, "load_inputs", lambda mf: (records, {}, {}))
    monkeypatch.setattr(registration, "today", lambda: date(2026, 12, 19))
    monkeypatch.setattr(review, "SIZES", ((12, 12, 12),))
    monkeypatch.setattr(review, "ORDER", [("A1", "first", .7)])
    def populate(folder, cfg, frame):
        write_json(folder / "collection.json", cfg)
        key = digest(cfg)
        for ds, q in zip(frame.universe.dataset, frame.universe.question):
            meta, _ = examples[ds, q]
            h = frame.hidden[(frame.layout.dataset == ds) & (frame.layout.question == q)]
            write_question(question_path(folder, ds, q), key, meta, h[:, :, [0, 1, 2, 1, 2, 1, 2, 1]])
        return key
    configs = {}
    for model, (_, rev) in MODELS.items():
        cfg = dict(model=model, revision=rev, design="A1", temperature=.7, split="train", seed=record["seed"],
                   questions=QUESTIONS_HASH, record=digest(collection_declaration(record)), source=collection_source_hash(), attempts=6, max_steps=8,
                   max_new_tokens=128, reference_batch=1, candidate_batch=1, replay="independent-v1",
                   device="mock", torch="mock", transformers="mock", tokenizer="mock", layers=list(range(8)))
        configs[model] = cfg
        path = tmp_path / "train" / model / "A1-0.7"
        key = populate(path, cfg, a)
        precision = dict(projected_discordant_groups=50, q1=dict(half_width=.01), conditional=dict(half_width=.01))
        pair = dict(projections=[precision], valid_prefix_fraction=.9, zero_changes=False)
        write_json(path / "masked.json", dict(synthetic=False, masked=True, registration=digest(record),
                    collection=key, pilot_source=pilot_source_hash(), train_files=bundle_hash(path, a.universe, key),
                    scopes=dict(first=dict(pair=pair))))
    write_json(tmp_path / "train/decision.json", review.saved_decision(tmp_path, record))
    reg = tmp_path / "declaration.json"
    write_json(reg, dict(registered=True, date_brisbane="2026-12-19", archive="synthetic-test", b1=None))
    def launch(filename, *extra):
        cmd = script.with_name(filename)
        entry = runpy.run_path(str(cmd))["main"]
        g = entry.__globals__
        monkeypatch.setitem(g, "validate_record", lambda rec: validate_record(rec, date(2026, 12, 19)))
        monkeypatch.setitem(g, "train_manifest", lambda: (mf, a.universe))
        def pretend_gpu(root, hub, cfg):
            return {**configs[cfg["model"]], **cfg}
        monkeypatch.setitem(g, "gpu_config", pretend_gpu)
        monkeypatch.setattr("sys.argv", [str(cmd), "--root", str(tmp_path), "--record", str(record_path), *extra])
        return entry()
    def freeze_cmd(*opts):
        launch("42_or2_freeze.py", "--out", str(freeze), *opts)
    freeze_cmd("--registration", str(reg))
    freeze_cmd("--verify")
    with pytest.raises(SystemExit):
        freeze_cmd("--registration", str(reg))
    lock = json.loads(freeze.read_bytes())
    assert lock["source"] == source and lock["collection_source"] != source
    for change in (dict(registered=False), dict(primary="D1"), dict(musique_groups=None),
                   dict(questions={**ids, "2wiki": ["reserved"]})):
        with pytest.raises(ValueError):
            env["freeze_info"]({**lock, **change}, mf, record, source)
    forged = tmp_path / "forged.json"
    groups = dict(lock["musique_groups"])
    groups[ids["musique"][0]] = "other"
    write_json(forged, dict(lock, musique_groups=groups))
    with pytest.raises(ValueError, match="historical"):
        registration.load_freeze(forged, tmp_path, record, mf, a.universe)
    def targets(ds, split, manifest):
        qs = manifest["splits"][ds][split]
        gold = {q: [pool.ids[pool.search(k)] for k in ("Lake", "Maple")] for q in qs}
        return [examples[ds, q][1] for q in qs], pool, gold, {}
    monkeypatch.setattr(collector, "load_targets", targets)
    monkeypatch.setattr(runtime, "layers", (0, 1, 2, 1, 2, 1, 2, 1))
    monkeypatch.setattr(collector, "load_runtime", lambda *_: runtime)
    def collect(model, sha=text_sha256(freeze)):
        launch("43_or2_collect_test.py", "--freeze", str(freeze), "--freeze-sha256", sha, "--model", model)
    one = next(iter(MODELS))
    with pytest.raises(SystemExit):
        collect(one, "0"*64)
    assert not (tmp_path / "evaluation").exists()
    seen = []
    def interrupt(*args):
        seen.append((args[1], args[2]["id"]))
        if len(seen) == 2:
            raise InterruptedError("disconnect")
        return episode(*args)
    monkeypatch.setattr(collector, "episode", interrupt)
    with pytest.raises(SystemExit):
        collect(one)
    collect(one)
    assert len(seen) == 37 and seen.count(seen[0]) == 1 and seen.count(seen[1]) == 2
    collect(one)
    assert len(seen) == 37
    for model in list(MODELS)[1:]:
        collect(model)
    cfg = json.loads((tmp_path / "evaluation" / one / "collection.json").read_bytes())
    assert cfg == dict(configs[one], split="test", questions=text_sha256(freeze))
    monkeypatch.setitem(env, "validate_record", lambda rec: validate_record(rec, date(2026, 12, 19)))
    monkeypatch.setitem(env, "train_manifest", lambda: (mf, a.universe))
    monkeypatch.setitem(env, "snapshot", lambda *_: "synthetic")
    monkeypatch.setitem(env, "HFEncoder", lambda *_: HashEncoder(16))
    monkeypatch.setitem(env, "gpu_config", lambda root, hub, cfg: cfg)
    monkeypatch.setitem(env, "load_runtime", lambda *_: runtime)
    monkeypatch.setitem(env, "load_targets", targets)
    # Fit once for identical synthetic model inputs. Real fits are tested separately above.
    original = scoring.predict
    cache = []
    def reduced(*args):
        assert args[1].blinded and args[2]
        first = not cache
        if first:
            cache.append(original(*args, smoke=True))
        pred, _ = cache[0]
        target, mask = args[1], pred["scope"]
        p = np.tile(np.arange(6.), (mask.sum(), 1))
        # Force both coverage paths independent of local solver details.
        scores = np.stack([p, -p if first else p])
        plan, coeff = c1.plan(target.layout.subset(mask), scores, target.valid[mask], Sample(target.universe), .01)
        return dict(pred, pair=scores, coeff=coeff), plan
    monkeypatch.setattr(scoring, "predict", reduced)
    def call(action, *extra):
        monkeypatch.setattr("sys.argv", [str(script), action, "--root", str(tmp_path), "--record",
                                         str(record_path), "--freeze", str(freeze), *extra])
        main()
    call("b1-pilot", "--model", one, "--design", "A1", "--temperature", "0.7")
    masked = json.loads((tmp_path / "train" / one / "A1-0.7/b1-masked.json").read_bytes())
    assert set(masked) == {"masked", "model", "key", "precision", "coverage", "source", "train_files"}
    root = tmp_path / "confirmation"
    called = []
    rollout = c1.rollout
    def disconnect(*args):
        called.append((args[1]["dataset"], args[2]["id"]))
        if len(called) == 2:
            raise InterruptedError("C1 disconnect")
        return rollout(*args)
    monkeypatch.setattr(c1, "rollout", disconnect)
    for model in MODELS:
        call("predict", "--model", model)
        if model == one:
            with pytest.raises(InterruptedError):
                call("c1", "--model", model)
            assert len(list((root / model / "c1").rglob("*.json"))) == 1
        call("c1", "--model", model)
        assert (root / model / "branches.json").exists() == (model == one)
    call("c1", "--model", one)
    assert len(called) == 37 and called.count(called[0]) == 1 and called.count(called[1]) == 2
    # mock-0 finishes at step 1. The next five questions each contribute both replayable Search steps.
    checks = json.loads((root / one / "branches.json").read_bytes())["checks"]
    for ds in DATASETS:
        assert len({x["qid"] for x in checks[ds]}) == c1.REPEAT_QUESTIONS and len(checks[ds]) == 10
        assert {x["t"] for x in checks[ds]} == {1, 2} and all(x["matches_original"] for x in checks[ds])
    with pytest.raises(FileExistsError):
        call("predict", "--model", one)
    private = root / one / "private.npz"
    saved = private.read_bytes()
    private.write_bytes(saved + b"altered")
    with pytest.raises(ValueError, match="integrity"):
        call("score")
    assert not (root / "results.json").exists()
    private.write_bytes(saved)
    call("score")
    report = json.loads((root / "results.json").read_bytes())
    assert set(report["models"]) == set(MODELS)
    assert report["models"][one]["c1"]["U1_em"]["estimate"] == pytest.approx(0.)
    assert report["bootstrap"] == dict(seed=0, reps=2000)
    assert ElementTree.parse(root / one / "b1-calibration.svg").getroot().tag.endswith("svg")
    with pytest.raises(FileExistsError):
        call("score")
