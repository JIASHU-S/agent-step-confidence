import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from agentconf.or2.collection import episode
from agentconf.or2.fixture import fixture
from agentconf.or2.metrics import Layout
from agentconf.or2.replay import encode
from agentconf.or2.selector import pairs, reference_auc, scale_phi


@pytest.mark.parametrize("design", ["A1", "A2"])
@pytest.mark.parametrize("blank", ["", "  "])
def test_empty_reference_is_a_miss_and_not_a_missing_prefix(design, blank, monkeypatch):
    runtime, pool, support, records, _ = fixture(design)
    orig = runtime.greedy
    def generate(state, prompt):
        if state.t == 1:
            return encode(runtime.tok, f" Check.\nAction 1: Search[{blank}]")
        if state.t == 2:
            assert not state.read and "No matching document." in state.transcript
        return orig(state, prompt) if state.t == 2 else encode(runtime.tok, " End.\nAction 3: Finish[West]")
    monkeypatch.setattr(runtime, "greedy", generate)
    import agentconf.or2.replay as module
    real = module.replay
    sizes = []
    def audit(model, draws, *args):
        sizes.append(len(draws))
        return real(model, draws, *args)
    monkeypatch.setattr(module, "replay", audit)
    m, h = episode(runtime, "hotpot", records["hotpot"][1], pool, support)
    row = m["rows"][0]
    assert len(m["rows"]) == len(h) == 2 and len(row["slots"]) == 7
    assert row["empty_reference"] and not row["outcomes"][0]["y"]
    assert row["slots"][0]["lp"] == [0, 0, 0] and row["slots"][0]["action_lp"][2] > 0
    assert row["slots"][6]["reason"] == "empty" and row["outcomes"][6] is None
    assert set(sizes) == {1} and np.isfinite(h).all()


@pytest.mark.parametrize("pair", [True, False])
def test_scale_uses_only_fit_population(pair):
    layout = Layout(np.array([1, 2]), np.array([1, 1]), np.array([1, 1]))
    a = np.arange(42, dtype=float).reshape(2, 7, 3)
    mask = np.array([[True]*3+[False]*3, [True]*6])
    b = a + 1000
    x, z = scale_phi(layout, a, b, mask, pair)
    y, zz = scale_phi(layout, a * [2, 1, 100], b * [2, 1, 100], mask, pair)
    np.testing.assert_allclose(x, y)
    np.testing.assert_allclose(z, zz)
    modified = a.copy()
    modified[0, -1] = -1e9
    np.testing.assert_allclose(scale_phi(layout, modified, b+11, mask, pair)[0][:, :4], x[:, :4])


def test_macro_auroc_is_not_row_pooled():
    d = np.repeat([0, 1, 2], [20, 2, 2])
    y = np.arange(24) % 2
    z = np.where(d == 0, y, 1-y)
    layout = Layout(d, np.arange(24), np.arange(24))
    assert reference_auc(layout, y, z) == pytest.approx(1/3)
    assert roc_auc_score(y, z) > .8
    alternative = np.where(d == 0, .5, y)
    assert roc_auc_score(y, z) > roc_auc_score(y, alternative)
    assert reference_auc(layout, y, z) < reference_auc(layout, y, alternative)
    with pytest.raises(ValueError, match="undefined"):
        reference_auc(layout, np.where(d == 1, 0, y), z)


def test_reference_mass_is_per_question_and_pair_weight_sensitivity():
    layout = Layout(np.zeros(4), np.array([0, 0, 1, 2]), np.array([0, 0, 1, 2]))
    assert reference_auc(layout, np.array([1, 1, 0, 1]), np.array([1, 1, 0, -1])) == pytest.approx(.5)
    valid = np.ones((4, 6), bool)
    y = np.zeros_like(valid, int)
    y[0, 0] = 1
    x = y[:, :, None]
    assert pairs(layout, x, y, valid)[2].sum() == pytest.approx(1/6 * 5/15)
    assert pairs(layout, x, y, valid, discordant_only=True)[2].sum() == pytest.approx(1/6)
