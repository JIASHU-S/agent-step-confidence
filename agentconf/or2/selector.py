"""OR2 pairwise learning and cross-fitting for controlled synthetic experiments.

The synthetic base models are deliberately small, with fixed C, one numeric T
family and one H layer. This is not the OR1 family/layer search for the pilot.
"""
from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from .metrics import Layout, choice_weights


def folds(layout, n):
    """Balance questions within each dataset, keeping related questions together."""
    result = np.full(len(layout.dataset), -1)
    for rows, idx, _, groups in layout.strata():
        if len(np.unique(groups)) < n:
            raise ValueError("too few independent groups")
        part = np.empty(len(groups), int)
        for fold, (_, test) in enumerate(GroupKFold(n).split(groups, groups=groups)):
            part[test] = fold
        result[rows] = part[idx]
    return [(np.flatnonzero(result != i), np.flatnonzero(result == i)) for i in range(n)]


def pairs(layout, x, y, valid, *, discordant_only=False):
    """Form the differences with original pair weights, then remove ties."""
    if x.shape[:2] != valid.shape or y.shape != valid.shape or valid.shape[1] != 6:
        raise ValueError("incompatible feature/label shapes")
    a, b = np.triu_indices(6, k=1)
    v = valid.sum(1)
    informative = valid[:, a] & valid[:, b] & (y[:, a] != y[:, b])
    denominator = informative.sum(1) if discordant_only else v * (v - 1) // 2
    w = layout.weights() / np.maximum(1, denominator)
    i, j = np.nonzero(informative)
    if not len(i):
        raise ValueError("no informative pairs in pooled fit")
    diff = x[i, a[j]] - x[i, b[j]]
    target = y[i, a[j]] > y[i, b[j]]
    return np.vstack((diff, -diff)), np.r_[target, ~target], np.tile(w[i] / 2, 2)


def fit(x, y, w, c, pairwise=False):
    # One common rescaling to unit mean weight for this fit.
    model = LogisticRegression(C=c, fit_intercept=not pairwise, max_iter=1000, tol=1e-9)
    return model.fit(x, y, sample_weight=w / w.mean())


def reference_auc(layout, labels, scores):
    """Macro-average within-dataset AUROC. Equal question mass within each dataset."""
    values = []
    for rows, idx, counts, _ in layout.strata():
        if np.unique(labels[rows]).size != 2:
            raise ValueError("reference AUROC undefined in a dataset")
        values.append(roc_auc_score(labels[rows], scores[rows], sample_weight=1 / counts[idx]))
    return float(np.mean(values))


def scale_phi(layout, train, target, valid, pairwise, *, in_place=False):
    """Fit on training phi only, before pairing. Invalid and fallback slots supply no pairs."""
    w = layout.weights()
    if pairwise:
        n = valid.sum(1)
        rows, j = np.nonzero(valid & (n[:, None] >= 2))
        if not len(rows):
            raise ValueError("no informative pairs in pooled fit")
        w = w[rows] / n[rows]
    if not in_place:
        train, target = train.astype(float), target.astype(float)
    # Only the freshly concatenated stage matrices may be transformed in place.
    # Limit the gather and variance temporaries for 8K-dimensional vector probes.
    for start in range(0, train.shape[-1], 256):
        cols = slice(start, start+256)
        x = train[rows, j+1, cols] if pairwise else train[:, 0, cols]
        mean = np.average(x, axis=0, weights=w)
        scale = np.sqrt(np.average((x - mean)**2, axis=0, weights=w))
        constant = np.ptp(x, axis=0) == 0
        mean[constant] = x[0, constant]
        scale[constant | (scale == 0)] = 1.
        for arr in (train, target):
            arr[..., cols] -= mean
            arr[..., cols] /= scale
    return train, target


@dataclass(frozen=True)
class Synthetic:
    """Slot 0 is a greedy reference, slots 1..6 are attempts from the same state."""
    layout: Layout
    text: np.ndarray
    logp: np.ndarray
    hidden: np.ndarray
    y: np.ndarray
    valid: np.ndarray

    def subset(self, rows):
        return Synthetic(self.layout.subset(rows), self.text[rows], self.logp[rows], self.hidden[rows],
                         self.y[rows], self.valid[rows])


def base_scores(train, hold):
    """Fit on reference Search only. No outcome or validity from hold enters the scores."""
    w = train.layout.weights()
    scores = []
    for x, z in ((train.text, hold.text), (train.hidden, hold.hidden)):
        sc = StandardScaler().fit(x[:, 0], sample_weight=w)
        model = fit(sc.transform(x[:, 0]), train.y[:, 0], w, 1.0)
        flat = sc.transform(z.reshape(-1, z.shape[-1]))
        scores.append(model.decision_function(flat).reshape(*z.shape[:2], 1))
    return np.concatenate([hold.text, hold.logp, *scores], axis=-1)


def features(train, hold, inner):
    b = base_scores(train, hold)
    a = np.empty((len(train.y), *b.shape[1:]))
    for tr, va in folds(train.layout, inner):
        a[va] = base_scores(train.subset(tr), train.subset(va))
    return a, b


def stage(train, a, b, c, pairwise):
    a, b = scale_phi(train.layout, a, b, train.valid, pairwise)
    if pairwise:
        x, y, w = pairs(train.layout, a[:, 1:], train.y[:, 1:], train.valid)
    else:
        x, y, w = a[:, 0], train.y[:, 0], train.layout.weights()
    m = fit(x, y, w, c, pairwise)
    return m.decision_function(b.reshape(-1, b.shape[-1])).reshape(b.shape[:2])


def outer_fit(train, hold, inner=3, grid=(0.1, 1.0, 10.0)):
    """Tune the second stage with fresh cross-fits inside every validation split."""
    trials = []
    for tr, va in folds(train.layout, inner):
        sub = train.subset(tr)
        trials.append((sub, va, *features(sub, train.subset(va), inner)))
    a, b = features(train, hold, inner)
    predictions, choices = {}, {}
    for pairwise, kind in ((True, "pair"), (False, "monitor")):
        for arm, end in (("TL", -1), ("TLH", None)):
            best = -np.inf
            for c in grid:
                pred = np.empty(train.y.shape, dtype=float)
                for sub, va, ta, tb in trials:
                    pred[va] = stage(sub, ta[:, :, :end], tb[:, :, :end], c, pairwise)
                if pairwise:
                    weights = choice_weights(pred[:, 1:], train.valid)
                    v = (weights * train.y[:, 1:]).sum(1)
                    v[train.valid.sum(1) < 2] = train.y[train.valid.sum(1) < 2, 0]
                    score = train.layout.weights() @ v
                else:
                    score = reference_auc(train.layout, train.y[:, 0], pred[:, 0])
                if score > best:  # first grid value wins exact ties
                    best, chosen = score, c
            key = kind + "_" + arm
            predictions[key] = stage(train, a[:, :, :end], b[:, :, :end], chosen, pairwise)
            choices[key] = chosen
    return predictions, choices


def cross_fit(data, outer=5, inner=3, grid=(0.1, 1.0, 10.0)):
    result, selected = {}, []
    for tr, va in folds(data.layout, outer):
        preds, settings = outer_fit(data.subset(tr), data.subset(va), inner, grid)
        for key, scores in preds.items():
            if key not in result:
                result[key] = np.empty(data.y.shape, dtype=float)
            result[key][va] = scores
        selected.append(settings)
    return result, selected
