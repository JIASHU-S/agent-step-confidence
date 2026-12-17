"""Paired question/component bootstrap. Row zero always represents the original sample."""
import numpy as np

from ..openrun import DATASETS
from .metrics import interval


def ratio(num, den):
    return np.divide(num, den, out=np.full(np.broadcast_shapes(np.shape(num), np.shape(den)), np.nan),
                     where=np.asarray(den) > 0)


def summary(series):
    return dict(estimate=float(series[0]) if np.isfinite(series[0]) else None, **interval(series[1:]))


class Sample:
    def __init__(self, universe, reps=2000, seed=0):
        self.universe = universe
        self.counts = {}
        rng = np.random.default_rng(seed)
        if set(universe.dataset) != set(DATASETS):
            raise ValueError("expected all three datasets")
        for ds in DATASETS:
            rows = np.flatnonzero(universe.dataset == ds)
            groups, idx = np.unique(universe.group[rows], return_inverse=True)
            w = np.ones((reps+1, len(groups)), dtype=np.int32)
            for b in range(1, reps+1):
                w[b] = np.bincount(rng.integers(len(groups), size=len(groups)), minlength=len(groups))
            self.counts[ds] = dict(groups={g: i for i, g in enumerate(groups)}, weights=w, size=w[:, idx].sum(1))

    def rows(self, layout, ds):
        rows = np.flatnonzero(layout.dataset == ds)
        info = self.counts[ds]
        ix = np.asarray([info["groups"][g] for g in layout.group[rows]], int)
        return rows, info["weights"], ix

    def average(self, layout, values):
        """Average prefixes within questions first. No-Search questions contribute only to size."""
        cells, sigma = {}, np.zeros(len(values))
        x = np.column_stack(list(values.values()))
        if len(x) != len(layout.dataset) or not np.isfinite(x).all():
            raise ValueError("missing prefix values")
        for ds in DATASETS:
            rows, weights, ix = self.rows(layout, ds)
            if not len(rows):
                raise ValueError(f"no eligible Search for {ds}")
            _, q, sizes = np.unique(layout.question[rows], return_inverse=True, return_counts=True)
            grouped = np.zeros((weights.shape[1], x.shape[1]+1))
            np.add.at(grouped, ix, np.column_stack([x[rows], np.ones(len(rows))]) / sizes[q, None])
            sums = weights @ grouped
            cells[ds] = dict(zip(values, ratio(sums[:, :-1], sums[:, -1:]).T))
            cells[ds]["questions"] = sums[:, -1]
            cells[ds]["total_questions"] = self.counts[ds]["size"]
            sigma += (grouped[:, :-1]**2).sum(0) / (9*len(sizes)**2)
        return ({k: np.mean([cells[d][k] for d in DATASETS], axis=0) for k in values},
                cells, dict(zip(values, np.sqrt(sigma))))


def rank_totals(y, scores, groups, weights, mass=None):
    """Weighted Mann–Whitney numerator and comparable pairs, half credit for ties."""
    order = np.argsort(scores, kind="stable")
    sorted_scores = scores[order]
    boundaries = np.r_[0, np.flatnonzero(np.diff(sorted_scores)) + 1]
    pos = y[order].astype(float)
    out = np.zeros((len(weights), 2))
    for start in range(0, len(weights), 64):
        w = weights[start:start+64, groups[order]]
        if mass is not None:
            w = w * mass[order]
        p = np.add.reduceat(w * pos, boundaries, axis=1)
        n = np.add.reduceat(w * (1-pos), boundaries, axis=1)
        out[start:start+len(w), 0] = (p * (np.cumsum(n, axis=1) - .5*n)).sum(1)
        out[start:start+len(w), 1] = p.sum(1)*n.sum(1)
    return out
