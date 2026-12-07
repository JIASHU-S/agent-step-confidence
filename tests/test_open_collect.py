"""Open-retrieval collection on tiny random models: episodes, signals, matched sources, resume, freeze check, report."""
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from agentconf import openagent, openrun  # noqa: E402
from agentconf.io import read_jsonl  # noqa: E402
from agentconf.opendata import source_hop  # noqa: E402
from agentconf.openpool import Pool  # noqa: E402
from agentconf.openprompts import agent_messages, source_messages  # noqa: E402
from tests.test_model_tiny import _models, tok  # noqa: E402,F401

ROOT = Path(__file__).resolve().parents[1]
PARS = [("Kyoto University", "Kyoto University is a national university founded in 1897"),
        ("Tohoku University", "Tohoku University is a public university established in 1907 in Sendai"),
        ("Osaka", "Osaka is a large port city with a castle")]
REC = {"id": "q1", "question": "Which was founded first, Kyoto University or Tohoku University?",
       "answers": ["Kyoto University", "Kyodai"], "paragraphs": PARS, "gold": [0, 1], "hops": [], "type": "cmp"}


def script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def pool():
    return Pool(PARS)


def test_agreement_and_entropy():
    assert openagent.agreement("a", ["a", "a"]) == (1.0, 0.0)
    c, h = openagent.agreement("a", ["a", "b", "b", "c"])
    assert c == 0.25 and h == pytest.approx(-(0.5 * math.log(0.5) + 2 * 0.25 * math.log(0.25)))
    assert np.isnan(openagent.agreement("a", [])).all()


def test_scripted_episode(tok, pool, monkeypatch):  # noqa: F811
    acts = {1: " Kyoto.\nAction 1: Search[Kyoto University]\nObservation 1: x", 2: " Port.\nAction 2: Search[port city castle]",
            3: " Again.\nAction 3: Search[Osaka]", 4: " no action", 5: " Done.\nAction 5: Finish[Kyodai]"}
    alts = [" x\nAction 1: Search[national university founded in 1897]"] * 4 + [" x\nAction 1: Search[Osaka]"] * 6
    seen = []

    def fake(model, tok_, prompt, n=1, do_sample=False, **kw):
        seen.append(prompt)
        if "How confident" in prompt:
            return ["80"]
        t = int(prompt.rsplit("Thought ", 1)[1].split(":")[0])
        if do_sample:
            assert n == kw["sample_batch_size"] == 10
            return alts if t == 1 else [acts[t]] * n
        return [acts[t]]

    monkeypatch.setattr(openagent, "generate", fake)
    gold = [pool.id_of(*PARS[0]), pool.id_of(*PARS[1])]
    ep, steps, mean, last = openagent.run_open_episode(next(_models(tok)), tok, REC, pool, gold, [0, 2])
    assert [s["etype"] for s in steps] == ["search_ok", "search_distractor", "search_nomatch", "invalid", "finish_ok"]
    assert [s["requery"] for s in steps] == [False, False, True, False, False]  # Osaka was read, nothing else matches
    assert ep["success"] == 1 and ep["finished"] and mean.shape == last.shape == (5, 2, 32)
    s = steps[0]
    assert s["consistency_hit"] == 0.4 and s["consistency_hit_5"] == 0.8  # same paragraph, different wording
    assert s["consistency_text"] == 0.0 and s["entropy_text"] == s["entropy_hit"] > 0
    assert len(s["samples"]) == 10 and s["samples"][0]["arg"] == "national university founded in 1897"
    assert s["cost"]["hit_lookups"] == 11 and steps[3]["cost"]["hit_lookups"] == 0
    assert all(0 <= x["p_true"] <= 1 and x["verbalized"] == 0.8 for x in steps)
    assert ep["gold_titles"] == ["Kyoto University", "Tohoku University"]
    # No list of titles in the prompt, and the current observation is not visible to any signal of its own step.
    assert "Documents:" not in seen[0] and "Sendai" not in seen[0].split("Example 2")[0]
    review1 = [p for p in seen if "How confident are you that Action 1 " in p][0]
    assert "Action 1: Search[Kyoto University]" in review1 and "Observation 1" not in review1
    # signals can be recomputed from the stored samples
    assert openagent.sampling_signals(s["kind"], s["arg"], s["samples"], pool)["consistency_hit"] == 0.4


def test_p_true_matches_full_softmax(tok):  # noqa: F811
    for model in _models(tok):
        yes, no = openagent.true_false_ids(tok)
        assert not set(yes) & set(no)
        p, mass = openagent.p_true(model, tok, "Is Action 1 correct?")
        enc = tok("Is Action 1 correct?", return_tensors="pt", add_special_tokens=False, return_token_type_ids=False)
        with torch.no_grad():
            q = torch.softmax(model(**enc).logits[0, -1].float(), -1)
        assert mass == pytest.approx(float(q[yes + no].sum()), abs=1e-5)
        assert p == pytest.approx(float(q[yes].sum() / q[yes + no].sum()), abs=1e-5)


def test_matched_sources_share_everything_but_the_question():
    for hop in (1, 2):
        env, ctx, read = openagent.matched_item(REC, hop)
        ans, doc = (source_messages(t, ctx, read) for t in ("ans", "doc"))
        assert len(ans) == len(doc) == 6 and [m["role"] for m in ans] == [m["role"] for m in doc]
        for a, d in zip(ans, doc):
            if a["role"] == "user":
                assert a["content"].rsplit("\n", 1)[0] == d["content"].rsplit("\n", 1)[0]
                assert a["content"].rsplit("\n", 1)[1] != d["content"].rsplit("\n", 1)[1]
        assert ctx in ans[-1]["content"] and ("Already read" in ctx) == (hop == 2)
        first = env.step("Search", "Kyoto University")[1]
        assert first["etype"] == ("search_ok" if hop == 1 else "search_repeat")
    assert "Documents:" not in agent_messages("q")[1]["content"]


def test_source_items_end_to_end(tok, monkeypatch):  # noqa: F811
    model = next(_models(tok))
    row, f = openagent.run_matched_item(model, tok, REC, 2, [0, 2])
    assert f["mean"].shape == f["last"].shape == (2, 2, 32) and np.isfinite(f["mean"]).all()
    assert row["ans"]["correct"] in (0, 1) and row["doc"]["etype"].startswith("search_")
    monkeypatch.setattr(openagent, "generate",
                        lambda m, t, p, **k: ['"Tohoku University".\nmore'] if "read next" in p[-60:] else ["Kyodai"])
    row, _ = openagent.run_matched_item(model, tok, REC, 2, [0, 2])
    assert row["doc"]["answer"] == "Tohoku University" and row["doc"]["correct"] == row["ans"]["correct"] == 1
    row, f = openagent.run_trivia_item(model, tok, {"id": "t", "question": "?", "answers": ["kyodai"]}, [0, 2])
    assert row["ans"]["correct"] == 1 and f["mean"].shape == (1, 2, 32)


# ---------------------------------------------------------------- scripts

@pytest.fixture
def small_study(tok, tmp_path, monkeypatch):  # noqa: F811
    """Two-question study on a tiny model: replaces the dataset loader and the model loader only."""
    import agentconf.model as model_mod

    s27, s28, s29 = (script(n) for n in ("27_open_agent", "28_open_sources", "29_open_pilot_report"))
    recs = [{**REC, "id": f"q{i}"} for i in range(4)]
    ids = [r["id"] for r in recs]
    man = {"splits": {"hotpot": {"pilot": ids}, "2wiki_source": {"pilot": ids, "main": [], "reserve": []}}}
    pool = Pool(PARS)
    gold = {i: [pool.id_of(*PARS[0]), pool.id_of(*PARS[1])] for i in ids}
    monkeypatch.setattr(s27, "load_manifest", lambda: man)
    monkeypatch.setattr(s28, "load_manifest", lambda: man)
    monkeypatch.setattr(s27, "load_targets", lambda *a: (recs, pool, gold, {i: "g" for i in ids}))
    monkeypatch.setattr(s28, "load_records", lambda *a: recs)
    monkeypatch.setattr(model_mod, "load_model", lambda *a, **k: (next(_models(tok)), tok))

    def run(mod, *argv):
        monkeypatch.setattr("sys.argv", ["x", "--model", "qwen2.5-7b", "--out-root", str(tmp_path), *argv])
        mod.main()

    return s27, s28, s29, run, tmp_path / "qwen2.5-7b"


def test_collect_resume_shards_and_report(small_study, monkeypatch, capsys):
    s27, s28, s29, run, base = small_study
    args = ["--dataset", "hotpot", "--split", "pilot", "--max-steps", "2", "--k-samples", "2"]
    original, calls = openagent.run_open_episode, []

    def crash_second(*a, **k):
        calls.append(a[2]["id"])
        if len(calls) == 2:
            raise KeyboardInterrupt
        return original(*a, **k)

    monkeypatch.setattr(openagent, "run_open_episode", crash_second)
    with pytest.raises(KeyboardInterrupt):
        run(s27, *args, "--shard", "0/2")
    run(s27, *args, "--shard", "0/2")
    assert calls == ["q0", "q2", "q2"]  # q0 is not repeated
    with pytest.raises(ValueError, match="shards are missing"):
        openrun.shard_dirs(base / "hotpot-pilot")  # shard 1 is still missing
    with pytest.raises(ValueError, match="different settings"):
        run(s27, "--dataset", "hotpot", "--split", "pilot", "--max-steps", "3", "--k-samples", "2", "--shard", "0/2")
    run(s27, *args, "--shard", "1/2")
    dirs = openrun.shard_dirs(base / "hotpot-pilot")
    assert sorted(e["qid"] for d in dirs for e in read_jsonl(d / "episodes.jsonl")) == ["q0", "q1", "q2", "q3"]
    step = read_jsonl(dirs[0] / "steps.jsonl")[0]
    assert step["group"] == "g" and step["split"] == "pilot" and step["dataset"] == "hotpot"
    run(s28, "--source", "matched", "--role", "pilot")
    run(s28, "--source", "matched", "--role", "pilot")  # complete: nothing is recomputed
    assert "4 done, 0 to run" in capsys.readouterr().out
    monkeypatch.setattr("sys.argv", ["x", "--model", "qwen2.5-7b", "--root", str(base.parent)])
    s29.main()
    rep = json.loads((base / "pilot_report" / "report.json").read_text())
    assert rep["hotpot"]["questions"] == 4 and "p3_pairs" in rep["hotpot"]["checks"]
    assert sum(rep["matched_source"]["joint_labels"].values()) == 4
    assert "auroc" not in json.dumps(rep).lower()


def test_test_split_needs_a_matching_freeze(small_study, tmp_path, monkeypatch):
    s27, _, _, run, _ = small_study
    frozen = openrun.ROOT / "manifests/open_retrieval/not_there.json"
    monkeypatch.setattr(openrun, "FROZEN", frozen)
    with pytest.raises(SystemExit, match="until the protocol is frozen"):
        run(s27, "--dataset", "hotpot", "--split", "test")
    f = tmp_path / "frozen.json"
    monkeypatch.setattr(openrun, "FROZEN", f)
    good = {"collection_code_sha256": openrun.code_sha256(), "questions_sha256": openrun.text_sha256(openrun.QUESTIONS)}
    f.write_text(json.dumps({**good, "questions_sha256": "other"}))
    with pytest.raises(SystemExit, match="questions_sha256"):
        openrun.require_frozen("test")
    f.write_text(json.dumps(good))
    openrun.require_frozen("test")
    with pytest.raises(SystemExit):
        run(s27, "--dataset", "hotpot", "--split", "test", "--load-4bit")


def test_hash_ignores_line_endings_and_hops_are_balanced(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.write_bytes(b"x\r\ny\r\n")
    b.write_bytes(b"x\ny\n")
    assert openrun.text_sha256(a) == openrun.text_sha256(b) != openrun.file_sha256(a)
    ids = openrun.load_manifest()["splits"]["2wiki_source"]["main"]
    assert abs(np.mean([source_hop(i) == 2 for i in ids]) - 0.5) < 0.03


def test_report_counts_pairs_within_a_step():
    s29 = script("29_open_pilot_report")
    cost = {"seconds": {"action": 1.0}, "prompt_tokens": 1, "action_tokens": 1, "sample_tokens": 1, "verbal_tokens": 1}
    kinds = [("a", 1, "search_ok", "T"), ("b", 1, "search_distractor", "T"), ("b", 2, "search_distractor", "U"),
             ("c", 1, "search_nomatch", None), ("c", 2, "finish_ok", None)]
    steps = [{"qid": q, "t": t, "etype": e, "title": ti, "group": q, "correct": int(e.endswith("_ok")), "cost": cost,
              "p_true_mass": 1.0, "verbalized": 0.5, "kind": "Finish" if e == "finish_ok" else "Search",
              "arg": "Same query", "requery": q == "c" and t == 1} for q, t, e, ti in kinds]
    eps = [{"qid": q, "finished": True, "success": 0, "gold_titles": ["T"], "gold": g, "answer": "No."}
           for q, g in (("a", "yes"), ("b", "Paris"), ("c", "no"))]
    eps[2]["answer"] = "Osaka"
    r = s29.report("musique", eps, steps)
    assert r["pairs"] == 1 and r["distractor_steps"] == 2 and r["distractor_questions"] == 1
    assert r["right_page_wrong_paragraph"] == 1 and r["step_error"] == pytest.approx(0.6)
    assert r["p3_required"]["distractor_steps"] == pytest.approx(0.51)
    assert r["requery_steps"] == 1 and r["identical_queries"] == 1  # question b asks the same thing twice
    assert r["yes_no_questions"] == 2 and r["yes_no_answered_otherwise"] == 1
