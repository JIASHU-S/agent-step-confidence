"""Matched query and answer sources of the open-retrieval study: shared context, labels, collection, code hash."""
import hashlib
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from agentconf import openagent, openquery, openrun  # noqa: E402
from agentconf.io import read_jsonl  # noqa: E402
from agentconf.openpool import Pool  # noqa: E402
from tests.test_model_tiny import _models, tok  # noqa: E402,F401
from tests.test_open_collect import PARS, REC, script  # noqa: E402


@pytest.fixture
def pool():
    return Pool(PARS)


def test_both_tasks_get_the_same_context_without_titles(pool):
    for hop in (1, 2):
        _, ctx = openquery.query_item(REC, pool, hop)
        ans, query = (openquery.query_messages(t, ctx, hop == 2) for t in ("ans", "query"))
        assert [m["role"] for m in ans] == [m["role"] for m in query] and len(ans) == 6
        for a, q in zip(ans, query):
            if a["role"] == "user":
                assert a["content"].rsplit("\n", 1)[0] == q["content"].rsplit("\n", 1)[0]
                assert a["content"].rsplit("\n", 1)[1] != q["content"].rsplit("\n", 1)[1]
        assert ctx in ans[-1]["content"] and ("Already read" in ctx) == (hop == 2)
        assert "Documents" not in ctx and "Osaka" not in ctx and "[Tohoku University]" not in ctx


def test_query_labels_follow_the_agent_environment(pool):
    env, _ = openquery.query_item(REC, pool, 1)
    assert env.step("Search", "Kyoto University")[1]["etype"] == "search_ok"
    env, _ = openquery.query_item(REC, pool, 2)  # Kyoto University has been read, so it is skipped
    lab = env.step("Search", "Kyoto University")[1]
    assert lab["requery"] and lab["title"] == "Tohoku University" and lab["correct"] == 1
    env, _ = openquery.query_item(REC, pool, 2)
    assert env.step("Search", "port city castle")[1]["etype"] == "search_distractor"


def test_items_end_to_end(tok, pool, monkeypatch):  # noqa: F811
    monkeypatch.setattr(openquery, "source_hop", lambda i: 2)
    model = next(_models(tok))
    row, f = openquery.run_query_item(model, tok, REC, pool, [0, 2])
    assert f["mean"].shape == f["last"].shape == (2, 2, 32) and np.isfinite(f["mean"]).all()
    monkeypatch.setattr(openagent, "generate",
                        lambda m, t, p, **k: ["Search[Tohoku University]\nmore"] if "searched for next" in p[-60:] else ["Kyodai"])
    row, _ = openquery.run_query_item(model, tok, REC, pool, [0, 2])
    assert row["query"]["answer"] == "Tohoku University" and row["query"]["correct"] == row["ans"]["correct"] == 1


def test_counts():
    rows = [{"hop": 1 + i % 2, "ans": {"correct": int(i < 30)}, "query": {"correct": int(i >= 2)}} for i in range(100)]
    c = openquery.label_counts(rows)
    assert c["query"]["wrong"] == 2 and c["query"]["minority_share"] == 0.02 and c["ans"]["minority_share"] == 0.3
    assert c["query"]["interval"] == pytest.approx([0.0024, 0.0704], abs=1e-4)
    assert openquery.label_counts([{"hop": 1, "ans": {"correct": 1}, "query": {"correct": 1}}] * 5)["ans"]["interval"][0] == 0


def test_collect_resumes_and_flags_a_small_class(tok, pool, tmp_path, monkeypatch, capsys):  # noqa: F811
    import agentconf.model as model_mod

    s32 = script("32_open_query_source")
    ids = [f"q{i}" for i in range(4)]
    man = {"splits": {"2wiki_source": {"pilot": ids, "main": [], "reserve": []}}}
    monkeypatch.setattr(s32, "load_manifest", lambda: man)
    monkeypatch.setattr(s32, "load_source", lambda m: ({i: {**REC, "id": i} for i in ids}, pool))
    monkeypatch.setattr(model_mod, "load_model", lambda *a, **k: (next(_models(tok)), tok))
    original, calls = s32.run_query_item, []

    def crash_third(*a):
        calls.append(a[2]["id"])
        if len(calls) == 3:
            raise KeyboardInterrupt
        return original(*a)

    monkeypatch.setattr(s32, "run_query_item", crash_third)
    monkeypatch.setattr("sys.argv", ["x", "--model", "qwen2.5-7b", "--out-root", str(tmp_path), "--role", "pilot"])
    with pytest.raises(KeyboardInterrupt):
        s32.main()
    s32.main()
    assert calls == ["q0", "q1", "q2", "q2", "q3"]
    out = tmp_path / "qwen2.5-7b/source-query-pilot"
    assert [r["id"] for r in read_jsonl(out / "items.jsonl")] == ids
    assert json.loads((out / "counts.json").read_text())["questions"] == 4
    meta = json.loads((out / "meta.json").read_text())
    assert meta["collection_code_sha256"] == openquery.source_code_sha256() != openrun.code_sha256()
    assert "NOT MET" in capsys.readouterr().out  # a random model gets no answer right
    monkeypatch.setattr(openquery, "SOURCE_CODE", openrun.COLLECTION_CODE)
    with pytest.raises(ValueError, match="different settings"):
        s32.main()


def test_pool_must_match_the_manifest(pool, monkeypatch):
    monkeypatch.setattr(openquery, "load_records", lambda *a: [REC])
    good = hashlib.sha256("\n".join(pool.ids).encode()).hexdigest()
    records, p = openquery.load_source({"document_pools": {"2wiki": {"ids_sha256": good}}})
    assert list(records) == ["q1"] and p.ids == pool.ids
    with pytest.raises(SystemExit, match="document pool"):
        openquery.load_source({"document_pools": {"2wiki": {"ids_sha256": "other"}}})


def test_trajectory_code_is_unchanged():
    """The pilots and the train trajectories were collected with this code."""
    assert openrun.code_sha256() == "d698dce2cf99a686c10edee0622910a013082de2dabcfb8ddc5ab7e8dffdb9e4"
