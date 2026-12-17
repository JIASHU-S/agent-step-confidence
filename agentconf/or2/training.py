"""Nested, reference-only base selection and masked OR2 pilot predictions (RC4 §§4–5)."""
from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize

from ..openmethods import LinearStates, text_families
from .metrics import Layout, choice_weights
from .selector import fit, folds, pairs, reference_auc, scale_phi

FOLDS = frozenset(range(5))
STAGE_GRID = (0.1, 1.0, 10.0)


class Infeasible(ValueError):
    """A required training or validation partition has inadequate support."""


def assignments(universe):
    """Assign the complete manifest once, before filtering out non-Search questions."""
    result = {}
    for f, (_, va) in enumerate(folds(universe, 5)):
        for i in va:
            key = universe.dataset[i], universe.question[i]
            if key in result:
                raise ValueError("duplicate manifest key")
            result[key] = f
    return result


@dataclass
class Frame:
    universe: Layout                    # one row per train question including those without Search
    layout: Layout                      # one row per reference Search
    steps: np.ndarray
    tab: np.ndarray                     # [prefix, reference + 6 draws, features]
    lp: np.ndarray                      # argument mean, minimum and length
    context: list                       # flattened in prefix-major order
    embedding: np.ndarray               # fixed encoder, same order as context
    hidden: np.ndarray                  # [prefix, 7, layer, mean concatenated with last]
    layers: tuple
    valid: np.ndarray                   # [prefix, 6]
    y: np.ndarray                       # [prefix, 7], never part of feature vectors
    index: np.ndarray | None = None     # reference only, B1
    title_route: np.ndarray | None = None
    blinded: bool = False
    action_lp: np.ndarray | None = None

    def __post_init__(self):
        n = len(self.steps)
        if (len(self.layout.dataset) != n or self.valid.shape != (n, 6) or self.valid.dtype != bool
                or self.y.shape != (n, 7) or self.lp.shape != (n, 7, 3) or self.tab.shape[:2] != (n, 7)
                or len(self.context) != n * 7 or len(self.embedding) != n * 7
                or self.hidden.shape[:3] != (n, 7, len(self.layers)) or self.hidden.shape[-1] % 2):
            raise ValueError("invalid prefix/attempt dimensions")
        if not np.isin(self.y[:, 0], [0, 1]).all() or not np.isin(self.y[:, 1:][self.valid], [0, 1]).all():
            raise ValueError("missing required training label")
        groups = {(d, q): g for d, q, g in zip(self.universe.dataset, self.universe.question, self.universe.group)}
        keys = list(zip(self.layout.dataset, self.layout.question, self.steps))
        if len(set(keys)) != n or any(groups.get((d, q)) != g for (d, q, _), g in zip(keys, self.layout.group)):
            raise ValueError("duplicate or unrecognized prefix")

    def dataset(self, name):
        """Slice both the question universe and all seven slots for a separate fit."""
        rows = np.flatnonzero(self.layout.dataset == name)
        if not len(rows):
            raise Infeasible("no reference Search in dataset")
        slots = (7 * rows[:, None] + np.arange(7)).ravel()
        return Frame(self.universe.subset(self.universe.dataset == name), self.layout.subset(rows),
                     self.steps[rows], self.tab[rows], self.lp[rows], [self.context[j] for j in slots],
                     self.embedding[slots], self.hidden[rows], self.layers, self.valid[rows], self.y[rows],
                     blinded=self.blinded)


class Pilot:
    """Inner folds reuse the remaining buckets of the fixed outer partition.

    A base fit may exclude one (outer), two (inner), or three (inner cross-fit)
    buckets. Each base model chooses its own hyperparameters on the remaining
    reference rows. Memoization keys contain the complete set of fitting buckets.
    """

    def __init__(self, frame, *, smoke=False, target=None, layer_zero=False):
        self.f = frame
        if frame.blinded:
            raise ValueError("training requires development labels")
        self.smoke = smoke
        self.stage_grid = (0.1, 1.) if smoke else STAGE_GRID
        mapping = assignments(frame.universe)
        self.fold = np.array([mapping[d, q] for d, q in zip(frame.layout.dataset, frame.layout.question)])
        self.text = text_families(frame.tab.reshape(len(frame.context), -1), frame.context, frame.embedding)
        self.target = target
        if target is not None:
            fit_ids = set(zip(frame.universe.dataset, frame.universe.question))
            if fit_ids.intersection(zip(target.universe.dataset, target.universe.question)):
                raise ValueError("overlapping development and evaluation questions")
            if frame.layers != target.layers:
                raise ValueError("layer mismatch")
            self.combined_text = text_families(
                np.concatenate((frame.tab, target.tab)).reshape(-1, frame.tab.shape[-1]),
                frame.context + target.context, np.vstack((frame.embedding, target.embedding)))
        self.probes = {f"layer{layer}": i for i, layer in enumerate(frame.layers) if (layer == 0) == layer_zero}
        if not self.probes:
            raise ValueError("missing required probe layers")
        self._validation, self._bases, self.selected = {}, {}, {}

    def rows(self, buckets):
        rows = np.flatnonzero(np.isin(self.fold, sorted(buckets)))
        if set(self.f.layout.dataset[rows]) != set(self.f.universe.dataset):
            raise Infeasible("missing reference Search in a dataset partition")
        return rows

    def _matrix(self, name, tr, va, external=False):
        if name in self.text:
            if external:
                return self.combined_text[name].prepare(tr, va + len(self.f.context))
            return self.text[name].prepare(tr, va)
        # Same mean/last normalization and centering as LinearStates. Fit in
        # feature space to avoid a separate Gram eigendecomposition per trial.
        j = self.probes[name]
        def vectors(frame, slots):
            h = frame.hidden[slots // 7, slots % 7, j].astype(np.float32)
            return np.hstack([normalize(x) for x in np.split(h, 2, axis=1)])
        a, b = vectors(self.f, tr), vectors(self.target if external else self.f, va)
        mu = a.mean(0)
        return normalize(a - mu), normalize(b - mu)

    def _predict(self, name, c, matrices, rows):
        a, b = matrices
        y = self.f.y[rows, 0]
        if len(np.unique(y)) < 2:
            raise Infeasible("single-class reference fit")
        w = self.f.layout.subset(rows).weights()
        if name == "trees":
            clf = HistGradientBoostingClassifier(max_iter=5 if self.smoke else 150, learning_rate=.05,
                    max_leaf_nodes=8, l2_regularization=1/c, random_state=0, early_stopping=False)
        else:
            clf = LogisticRegression(C=c, max_iter=5000)
        clf.fit(a, y, sample_weight=w / w.mean())
        return clf.decision_function(b)

    def _validation_scores(self, buckets, held):
        """Grid scores on greedy actions only. Training and held buckets are disjoint."""
        key = buckets, held
        if key not in self._validation:
            tr, va = self.rows(buckets), self.rows({held})
            scores = {}
            for name in [*self.text, *self.probes]:
                matrix = self._matrix(name, tr * 7, va * 7)
                grid = (0.1, 1.) if self.smoke else (LinearStates.grid if name in self.probes else self.text[name].grid)
                for c in grid:
                    scores[name, c] = self._predict(name, c, matrix, tr)
            self._validation[key] = scores
        return self._validation[key]

    def base(self, buckets):
        """Refit on the selected buckets and score all excluded rows, with no target labels."""
        if buckets not in self._bases:
            pieces = [self._validation_scores(buckets - {i}, i) for i in sorted(buckets)]
            rows = np.concatenate([self.rows({i}) for i in sorted(buckets)])
            layout = self.f.layout.subset(rows)
            auroc = {k: self._auc(layout, self.f.y[rows, 0], np.concatenate([part[k] for part in pieces]))
                     for k in pieces[0]}
            picks = [max((k for k in auroc if k[0] in family), key=auroc.get)
                     for family in (self.text, self.probes)]
            self.selected[buckets] = picks
            external = buckets == FOLDS
            frame = self.target if external else self.f
            tr = self.rows(buckets)
            va = np.arange(len(frame.steps)) if external else self.rows(FOLDS - buckets)
            slots = (7 * va[:, None] + np.arange(7)).ravel()
            out = np.full((len(frame.steps), 7, 2), np.nan)
            for j, (name, c) in enumerate(picks):
                x = self._matrix(name, tr * 7, slots, external)
                out[va, :, j] = self._predict(name, c, x, tr).reshape(-1, 7)
            self._bases[buckets] = out
        return self._bases[buckets]

    @staticmethod
    def _auc(layout, y, scores):
        try:
            return reference_auc(layout, y, scores)
        except ValueError as exc:
            raise Infeasible(str(exc)) from exc

    def _features(self, buckets, rows, train, variant="main"):
        f = self.target if not train and buckets == FOLDS else self.f
        learned = np.empty((len(rows), 7, 2))
        if train:
            for k in sorted(buckets):
                mask = self.fold[rows] == k
                learned[mask] = self.base(buckets - {k})[rows[mask]]
        else:
            learned[:] = self.base(buckets)[rows]
        features = [f.tab[rows]]
        if variant != "text":
            features.append((f.action_lp if variant == "action_lp" else f.lp)[rows])
        if variant == "vector":
            # Select the layer on this training partition, never on a larger fit.
            self.base(buckets)
            layer = self.probes[self.selected[buckets][1][0]]
            features.extend([learned[:, :, :1], f.hidden[rows, :, layer]])
        else:
            features.append(learned)
        x = np.concatenate(features, axis=2)
        if not np.isfinite(x).all():
            raise ValueError("nonfinite feature or overlapping folds")
        return x

    def _stage(self, buckets, va, pair, scope, grid, variant):
        f = self.f
        tr = self.rows(buckets)
        if pair:
            tr = tr[scope[tr]]
            if set(f.layout.dataset[tr]) != set(f.universe.dataset):
                raise Infeasible("missing scoped Search in training partition")
        layout = f.layout.subset(tr)
        a, b = self._features(buckets, tr, True, variant), self._features(buckets, va, False, variant)
        try:
            a, b = scale_phi(layout, a, b, f.valid[tr], pair, in_place=True)
            if pair:
                x, y, w = pairs(layout, a[:, 1:], f.y[tr, 1:], f.valid[tr],
                                discordant_only=variant == "discordant")
            else:
                x, y, w = a[:, 0], f.y[tr, 0], layout.weights()
        except ValueError as exc:
            raise Infeasible(str(exc)) from exc
        del a
        result = {}
        width = f.hidden.shape[-1] if variant == "vector" else 1
        for arm, end in (("TL", -width), ("TLH", None)):
            target = b[:, :, :end].reshape(len(va) * 7, -1)
            for c in grid[arm]:
                model = fit(x[:, :end], y, w, c, pair)
                result[arm, c] = model.decision_function(target).reshape(-1, 7)
        return result

    def predict_fold(self, outer, pair, scope, variant="main"):
        """Tune inside the outer training buckets. Return only the outer predictions."""
        buckets = FOLDS - {outer}
        grid = {arm: self.stage_grid for arm in ("TL", "TLH")}
        held, trials = [], []
        for k in sorted(buckets):
            va = self.rows({k})
            held.append(va)
            trials.append(self._stage(buckets - {k}, va, pair, scope, grid, variant))
        idx = np.concatenate(held)
        f = self.f
        def quality(key):
            z = np.vstack([part[key] for part in trials])
            if not pair:
                return self._auc(f.layout.subset(idx), f.y[idx, 0], z[:, 0])
            mask = scope[idx]
            rows = idx[mask]
            w = choice_weights(z[mask, 1:], f.valid[rows])
            v = (w * f.y[rows, 1:]).sum(1)
            v = np.where(f.valid[rows].sum(1) >= 2, v, f.y[rows, 0])
            return f.layout.subset(rows).weights() @ v

        best = {arm: [max(cs, key=lambda c: quality((arm, c)))] for arm, cs in grid.items()}
        va = self.rows({outer}) if outer is not None else np.arange(len(self.target.steps))
        fitted = self._stage(buckets, va, pair, scope, best, variant)
        return va, np.stack([fitted[arm, best[arm][0]][:, 1:] for arm in best])

    def final_scores(self, pair, first_only, variant="main"):
        """All five buckets tune and refit on development. The target supplies no labels."""
        if self.target is None:
            raise ValueError("missing external features")
        scope = (self.f.steps == 1) if first_only else np.ones(len(self.fold), bool)
        return self.predict_fold(None, pair, scope, variant)[1]

    def predict(self, pair, scope):
        result = np.empty((2, len(self.fold), 6))
        for i in range(5):
            rows, result_i = self.predict_fold(i, pair, scope)
            result[:, rows] = result_i
        return result
