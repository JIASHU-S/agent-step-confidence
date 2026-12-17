from dataclasses import replace
from itertools import combinations

import numpy as np
import pytest

from agentconf.or2.metrics import Layout, accuracy_gain, bootstrap, choice_weights, contrasts, interval, shift, masked_summary
from agentconf.or2.selector import Synthetic, folds, outer_fit, pairs


def test_exhaustive_pair_enumeration_and_bounds():
    rng = np.random.default_rng(0)
    valid = np.array([[bool(mask & (1 << j)) for j in range(6)] for mask in range(64)])
    base, enhanced = rng.integers(3, size=(2, *valid.shape))
    y, u = rng.integers(2, size=valid.shape), rng.random(valid.shape)
    m = contrasts(base, enhanced, valid, y, u)
    coeff, delta = shift(base, enhanced, valid)
    expected = []
    for i, row in enumerate(valid):
        pairs_i = list(combinations(np.flatnonzero(row), 2))
        disagreement = 0
        change = np.zeros(6)
        for a, b in pairs_i:
            def left(s):
                return 0.5 if s[i, a] == s[i, b] else float(s[i, a] > s[i, b])
            diff = left(enhanced) - left(base)
            change[a] += diff
            change[b] -= diff
            disagreement += int(y[i, a] != y[i, b])
        expected.append(change / max(1, len(pairs_i)))
        assert m["q_a"][i] == pytest.approx(disagreement / max(1, len(pairs_i)))
    np.testing.assert_allclose(expected, coeff, atol=1e-12)
    np.testing.assert_allclose(coeff.sum(1), 0, atol=1e-12)
    for k in ("q1", "u1"):
        assert (np.abs(m[k]) <= delta + 1e-12).all()
    # The bound is attainable using a binary outcome.
    np.testing.assert_allclose(contrasts(base, enhanced, valid, (coeff > 0).astype(int))["q1"], delta)
    same = contrasts(base, base, valid, y, np.full(valid.shape, np.nan))
    assert all((same[k] == 0).all() for k in ("q1", "u1", "delta"))
    no_opportunity = contrasts(base, enhanced, valid, np.ones_like(y))
    np.testing.assert_allclose(no_opportunity["q1"], 0, atol=1e-12)
    assert np.isnan(accuracy_gain(0, 0))
    with pytest.raises(ValueError):
        contrasts(base, enhanced, valid, y, np.full(valid.shape, np.nan))


def test_ties_fallback_and_conditional_accuracy():
    valid = np.array([[1, 1, 1, 0, 0, 0], [1, 0, 0, 0, 0, 0]], bool)
    y = np.array([[1, 1, 0, 0, 0, 0], [0] * 6])
    ties = np.zeros((2, 6))
    weights = choice_weights(ties, valid)
    np.testing.assert_allclose(weights[0, :3], 1 / 3)
    assert weights[1].sum() == 0
    m = contrasts(ties, y, valid, y)
    assert m["q1"].mean() == pytest.approx(1 / 6)
    assert accuracy_gain(m["q1"].mean(), m["q_a"].mean()) == pytest.approx(0.5)
    assert interval(np.r_[np.zeros(99), np.nan])["ci"] == [0., 0.]
    assert interval(np.r_[np.zeros(98), np.nan, np.nan])["ci"] is None


def test_layout_weights_pairs_and_group_draws():
    layout = Layout(np.array([0, 0, 0, 1, 1, 1, 2]), np.array([0, 0, 1, 0, 1, 2, 0]),
                    np.array([0, 0, 1, 0, 0, 1, 0]))
    np.testing.assert_allclose(layout.weights(), [1/12, 1/12, 1/6, 1/9, 1/9, 1/9, 1/3])
    valid = np.zeros((7, 6), bool)
    valid[0, :3] = True
    y = np.zeros_like(valid, int)
    y[0, 0] = 1
    x, targets, w = pairs(layout, y[:, :, None], y, valid)
    assert x.shape == (4, 1)
    np.testing.assert_array_equal(x[:, 0] > 0, targets)
    np.testing.assert_allclose(w, 1/72)  # 1/12 for the prefix, 3 pairs, both orientations
    with pytest.raises(ValueError, match="no informative"):
        pairs(layout, y[:, :, None], y * 0, valid)
    v = np.array([0, 0, 0, 1, 1, 0, 0])
    point, draws, sigma = bootstrap(layout, {"d": v, "u": -v})
    assert point["d"] == pytest.approx(2/9) and sigma["d"] == pytest.approx(2/9)
    np.testing.assert_array_equal(draws["d"], -draws["u"])
    # The two-question component cannot split. The resampled denominator is 2, 3 or 4.
    np.testing.assert_allclose(np.unique(draws["d"]), [0, 2/9, 1/3])
    assert (bootstrap(layout, {"d": v})[1]["d"] == draws["d"]).all()


def test_grouped_cross_fit_and_holdout_label_isolation():
    rng = np.random.default_rng(7)
    ds, q = np.repeat(np.arange(3), 36), np.tile(np.arange(36), 3)
    layout = Layout(ds, q, q // 2)
    shape = (len(q), 7)
    data = Synthetic(layout, *(rng.normal(size=shape + (2,)) for _ in range(3)),
                     rng.integers(2, size=shape), np.ones((len(q), 6), bool))
    for tr, va in folds(layout, 5):
        def groups(idx):
            return set(zip(ds[idx], layout.group[idx]))
        assert not groups(tr) & groups(va) and set(ds[va]) == {0, 1, 2}
    train, hold = data.subset(tr), data.subset(va)
    pred, hp = outer_fit(train, hold, 2, (0.1, 1.))
    alt, hp2 = outer_fit(train, replace(hold, y=1-hold.y, valid=~hold.valid), 2, (0.1, 1.))
    assert hp == hp2
    for k in pred:
        np.testing.assert_array_equal(pred[k], alt[k])


def test_design_review_is_invariant_to_arm_swap_and_withholds_undefined_interval():
    layout = Layout(np.repeat([0, 1, 2], 10), np.tile(np.arange(10), 3), np.tile(np.arange(10), 3))
    rng = np.random.default_rng(22)
    a, b, y = rng.integers(2, size=(3, 30, 6))
    v = rng.random(y.shape) > 0.2
    result = masked_summary(layout, a, b, v, y)
    assert result == masked_summary(layout, b, a, v, y)
    assert set(result["q1_precision"]) == {"half_width", "invalid"}
    assert 0 < result["change_mass"] < 1 and not result["zero_changes"]
    tied = masked_summary(layout, a, b, v, y * 0)
    assert tied["zero_changes"] and tied["discordant_groups"] == 0
    assert tied["conditional_precision"] == {"half_width": None, "invalid": 2000}
