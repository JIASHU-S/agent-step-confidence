from dataclasses import replace

import numpy as np
import pytest

from agentconf.openpool import Pool
from agentconf.or2.branches import Settings, continue_branch, fork, run_c1, score
from agentconf.or2.candidates import State, parse_draw, visible_features
from agentconf.or2.metrics import shift, contrasts
from agentconf.or2.replay import Draw, Prefix


SETTINGS = Settings("mock@1", "ascii@1", "index@1", "cpu", "fp32", "mock-1", "greedy", "bracket",
                    1, "left", "fixed")
STATE = State.before("mock", "Q", "Where is the festival?", 1, [])
POOL = Pool([("Orchard", "Apple growing. Festival at lake."), ("Bridge", "A crossing."),
             ("Lake", "The festival venue.")])


def draw(arg):
    step = "Thought 1: Locate.\nAction 1: Search["
    text = step + arg + "]"
    p = Prefix("A1", tuple(step.encode()), step, False)
    c = parse_draw("A1", step, arg + "]")
    return Draw(p, tuple((arg + "]").encode()), c, tuple(range(*c.action)), tuple(range(*c.argument)))


def greedy(question, history, marker, settings):
    if marker == "Thought 2:":
        raw = " Check.\nAction 2: Search[Lake]"
    else:
        place = "Lake" if "Apple growing." in history else "Bridge"
        raw = f" Done.\nAction 3: Finish[{place}]"
    return raw, tuple(raw.encode())


def test_cache_identity_and_repeat():
    b = fork(STATE, draw("Orchard"), POOL, SETTINGS)
    other = fork(STATE, draw("Apple"), POOL, SETTINGS)
    assert b.observation == other.observation and b != other
    cache = {}
    trace = continue_branch(b, POOL, greedy, cache)
    assert trace == continue_branch(b, POOL, greedy)
    assert len(trace.steps) == 2 and trace.steps[-1][0] == 3 and trace.answer == "Lake"
    assert trace.steps[0][-1] == POOL.id_of("Lake", "The festival venue.")
    assert continue_branch(b, POOL, None, cache) is trace
    assert score(trace, ["Silver Lake", "The Lake"]) == (1., 1)
    assert score(trace, ["Silver Lake"]) == (pytest.approx(2/3), 0)
    for branch in [other, replace(b, tokens=b.tokens + (1,)), replace(b, read=frozenset()),
                   replace(b, observation="Changed"), replace(b, remaining=1),
                   replace(b, settings=replace(SETTINGS, precision="bf16")),
                   replace(b, settings=replace(SETTINGS, batch_construction="other"))]:
        assert branch not in cache
        continue_branch(branch, POOL, greedy, cache)
    assert score(cache[replace(b, remaining=1)], ["Lake"]) == (0., 0)
    assert score(continue_branch(replace(b, remaining=0), POOL, greedy), ["Lake"]) == (0., 0)
    assert run_c1(0.1, 0.1) and not run_c1(0.09, 0.1)
    with pytest.raises(ValueError):
        run_c1(float("nan"), 0.1)


def test_synthetic_query_to_answer_sparse_equals_full():
    draws = [draw(q) for q in ("Bridge", "Orchard", "Lake", "Bridge", "Apple", "Zzz")]
    # Only the two highest-ranked draws swap. Their immediate labels coincide.
    valid = np.array([[d.candidate.valid for d in draws]])
    a = np.array([[5, 4, 3, 2, 1, 0]])
    b = np.array([[4, 5, 3, 2, 1, 0]])
    c, delta = shift(a, b, valid)
    required = np.flatnonzero(c[0])
    assert list(required) == [0, 1]
    y = np.zeros((1, 6))
    u = np.full((1, 6), np.nan)
    for i in [*required, 2, 3, 4, 5]:
        d = draws[i]
        assert visible_features(STATE, d.candidate)[1]["history"] == ""
        branch = fork(STATE, d, POOL, SETTINGS)
        trace = continue_branch(branch, POOL, greedy)
        u[0, i] = score(trace, ["Lake"])[0]
        if i == 1:
            sparse = contrasts(a, b, valid, y, u)
    full = contrasts(a, b, valid, y, u)
    assert sparse["u1"][0] == full["u1"][0] == pytest.approx(1/15)
    assert sparse["q1"][0] == 0 and delta[0] == pytest.approx(1/15)
