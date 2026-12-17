import numpy as np
import pytest

from agentconf.openpool import OpenEnv, Pool, NO_MATCH
from agentconf.or2.candidates import State, step_prefix, parse_draw, visible_features, lookup


def history():
    return [dict(qid="q", t=1, kind="Search", arg="Iris", text="Thought 1: Check.\nAction 1: Search[Iris]",
                 obs="[Iris] At the station", title="Iris", pid="old", correct=0),
            dict(qid="q", t=2, obs="secret", correct=1), dict(qid="q", t=3, obs="future", correct=0)]


REF = "Thought 2: Next.\nAction  2 : search [Maple]"


def test_visible_inputs_and_order():
    rows = history()
    s = State.before("mock", "q", "Where is Maple?", 2, rows)
    p = step_prefix(s, "A1", REF)
    assert p == REF[:-6] and step_prefix(s, "A2", REF) == "Thought 2:"
    a, b = [parse_draw("A1", p, x) for x in ("Iris]", "Maple]")]
    expected, ctx = visible_features(s, b)
    assert ctx["prev_obs"] == ["[Iris] At the station"] and ctx["current"] == REF
    for r in rows:
        r.update(correct=9, etype="secret", gold_ids=["bad"])
        if r["t"] >= 2:
            r.update(obs="poison", title="poison", pid="poison")
    assert State.before("mock", "q", "Where is Maple?", 2, rows) == s
    for order in ([a, b], [b, a], [b]):
        for c in order:
            tab, context = visible_features(s, c)
            if c == b:
                np.testing.assert_array_equal(tab, expected)
                assert context == ctx
    rows[0].update(obs="changed", pid="new")
    assert s.read == {"old"} and visible_features(s, b)[1] == ctx
    with pytest.raises(ValueError):
        State.before("mock", "q", "?", 2, rows[:1] * 2)
    assert len({s.seed("M", d, j) for d in ("A1", "A2") for j in range(6)}) == 12


def test_retrieval_forks_and_label_perturbation():
    pool = Pool([("Iris", "At the station"), ("Maple", "The Iris painter"), ("Lake", "Purple fish")])
    support = {pool.id_of("Maple", "The Iris painter")}
    env = OpenEnv(pool, support, [])
    obs, label = env.step("Search", "Iris")
    row = dict(history()[0], obs=obs, pid=label["pid"])
    state = State.before("mock", "q", "Where?", 2, [row])
    a, b, miss = [parse_draw("A1", step_prefix(state, "A1", REF), x) for x in ("Maple]", "Iris]", "Zzzzz]")]
    before = visible_features(state, b)
    ref_obs, ref = env.step("Search", "Iris")
    assert ref["requery"] and ref["correct"] == 1
    for gold in (support, set()):
        assert lookup(state, a, pool, gold).hit == int(bool(gold))
        out = lookup(state, b, pool, support)
        assert (out.observation, out.pid, out.hit, out.read) == (ref_obs, ref["pid"], ref["correct"], env.read)
        tab, ctx = visible_features(state, b)
        np.testing.assert_array_equal(tab, before[0])
        assert ctx == before[1]
    out = lookup(state, miss, pool, support)
    assert out.observation == NO_MATCH and out.hit == 0 and out.read == state.read


@pytest.mark.parametrize("raw,reason", [(" ]", "empty"), ("abc\n]", "newline"), ("a\r]", "newline"),
                                         ("abc", "limit"), ("Maple]\nextra", None)])
def test_a1(raw, reason):
    c = parse_draw("A1", REF[:-6], raw)
    assert c.reason == reason
    if c.valid:
        assert c.text == REF and c.text[slice(*c.argument)] == c.arg == "Maple"


def test_a2():
    def draw(x):
        return parse_draw("A2", "Thought 2:", x)
    assert draw(" Wait.\nAction 2: Finish[no]\nAction 2: Search[other]").reason == "finish"
    assert draw(" Action 2: Search[]").reason == "empty"
    assert draw(" Action 2: Search[broken").reason == "malformed"
    c = draw(" Different.\nAction 2: Search[  Blue River  ]tail")
    assert c.arg == "Blue River" and c.text.endswith("  ]") and c.text[slice(*c.argument)] == c.arg
    assert parse_draw("A1", REF[:-6], "Bad", "eos").reason == "eos"
