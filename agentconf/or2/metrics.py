"""OR2 §§4.4–4.5 and 7.1. One row per reference prefix, six draw slots per row."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Layout:
    """Question and resampling keys are local to a dataset."""
    dataset: np.ndarray
    question: np.ndarray
    group: np.ndarray

    def __post_init__(self):
        if not (len(self.dataset) == len(self.question) == len(self.group)) or not len(self.dataset):
            raise ValueError("empty or mismatched keys")
        seen = {}
        for d, q, g in zip(self.dataset, self.question, self.group):
            if seen.setdefault((d, q), g) != g:
                raise ValueError("a question cannot cross groups")

    def subset(self, rows):
        return Layout(self.dataset[rows], self.question[rows], self.group[rows])

    def strata(self):
        for ds in np.unique(self.dataset):
            rows = np.flatnonzero(self.dataset == ds)
            q, first, idx, counts = np.unique(self.question[rows], return_index=True, return_inverse=True,
                                              return_counts=True)
            groups = np.unique(self.group[rows[first]], return_inverse=True)[1]
            yield rows, idx, counts, groups

    def weights(self):
        weights = np.empty(len(self.dataset))
        for rows, idx, counts, _ in self.strata():
            weights[rows] = 1 / (len(counts) * counts[idx])
        return weights / len(np.unique(self.dataset))


def choice_weights(scores, valid):
    """Uniform unordered pairs. Return zero mass on fallback. Never use labels here."""
    if scores.shape != valid.shape or scores.shape[1:] != (6,) or valid.dtype != bool:
        raise ValueError("expected a boolean mask and six attempts per prefix")
    if not np.isfinite(scores[valid]).all():
        raise ValueError("nonfinite valid score")
    n = valid.sum(1)
    a, b = scores[:, :, None], scores[:, None, :]
    # Twice the wins, removing the self-tie. A shared denominator keeps exact zeros exact.
    wins = ((2 * (a > b) + (a == b)) * valid[:, None, :]).sum(2) - 1
    return np.where(valid & (n[:, None] >= 2), wins, 0) / np.maximum(1, n * (n - 1))[:, None]


def shift(base, enhanced, valid):
    coeff = choice_weights(enhanced, valid) - choice_weights(base, valid)
    return coeff, np.abs(coeff).sum(1) / 2


def contrasts(base, enhanced, valid, y, u=None):
    """Paired per-prefix contrasts. Only this evaluation layer sees the outcomes."""
    valid_y = y[valid]
    if not np.isin(valid_y, (0, 1)).all():
        raise ValueError("expected binary Y")
    coeff, delta = shift(base, enhanced, valid)
    n = valid.sum(1)
    hit = np.where(valid, y, 0)
    k = hit.sum(1)
    discord = 2 * k * (n - k) / np.maximum(1, n * (n - 1))
    result = dict(q1=(coeff * hit).sum(1), delta=delta, q_a=discord)
    if u is not None:
        need = coeff != 0
        if not ((0 <= u[need]) & (u[need] <= 1)).all():
            raise ValueError("missing or invalid F1 on a required branch")
        result["u1"] = (coeff * np.where(need, u, 0)).sum(1)
    return result


def bootstrap(layout, values, reps=2000, seed=0):
    """Shared paired draws for all columns. Recompute denominators even for unequal groups.

    Return original estimates, replicates and the fixed-denominator sigma approximation.
    Multiple models with different eligible populations must align their resampling
    frames separately before using this routine.
    """
    x = np.column_stack(list(values.values())).astype(float)
    if len(x) != len(layout.dataset) or not np.isfinite(x).all():
        raise ValueError("expected finite values per eligible prefix")
    rng = np.random.default_rng(seed)
    boot, var = np.zeros((reps, x.shape[1])), np.zeros(x.shape[1])
    for rows, idx, counts, groups in layout.strata():
        sizes = np.bincount(groups)
        sums = np.zeros((len(sizes), x.shape[1]))
        np.add.at(sums, groups[idx], x[rows] / counts[idx, None])
        var += (sums ** 2).sum(0) / len(counts) ** 2
        for start in range(0, reps, 128):
            part = boot[start:start + 128]
            pick = rng.integers(len(sizes), size=(len(part), len(sizes)))
            part += sums[pick].sum(1) / sizes[pick].sum(1)[:, None]
    nd = len(np.unique(layout.dataset))
    return (dict(zip(values, layout.weights() @ x)), dict(zip(values, (boot / nd).T)),
            dict(zip(values, np.sqrt(var) / nd)))


def interval(draws):
    valid = np.isfinite(draws)
    invalid = int((~valid).sum())
    ci = None if invalid > 0.01 * len(draws) else np.percentile(draws[valid], [2.5, 97.5]).tolist()
    return dict(invalid=invalid, ci=ci)


def accuracy_gain(q1, q_a):
    q1 = np.asarray(q1, float)
    return np.divide(q1, q_a, out=np.full_like(q1, np.nan), where=np.asarray(q_a) > 0)


def masked_summary(layout, base, enhanced, valid, y, reps=2000, seed=0):
    """Unsigned diagnostics on the supplied frame, without a design or margin decision."""
    values = contrasts(base, enhanced, valid, y)
    point, draws, sigma = bootstrap(layout, values, reps, seed)

    def precision(x):
        summary = interval(x)
        ends = summary["ci"]
        width = None if ends is None else round((ends[1] - ends[0]) / 2, 12)
        return dict(half_width=width, invalid=summary["invalid"])

    a, b = np.triu_indices(6, 1)
    eligible = valid[:, a] & valid[:, b]
    def picks(s):
        return (s[:, a] > s[:, b]) + 0.5 * (s[:, a] == s[:, b])

    changes = np.abs(picks(enhanced) - picks(base)) * eligible * (y[:, a] != y[:, b])
    mass = changes.sum(1) / np.maximum(eligible.sum(1), 1)
    w = layout.weights()
    group_mass = []
    discordant = 0
    for rows, idx, _, groups in layout.strata():
        group_mass.extend(np.bincount(groups[idx], weights=(w * mass)[rows]))
        discordant += int(np.count_nonzero(np.bincount(groups[idx], weights=values["q_a"][rows])))
    total = float(w @ mass)
    coeff, _ = shift(base, enhanced, valid)
    return dict(valid_prefix_fraction=float(eligible.any(1).mean()), groups=len(group_mass),
                discordant_groups=discordant, change_mass=total,
                largest_group_fraction=max(group_mass) / total if total else None,
                zero_changes=not total, q1_precision=precision(draws["q1"]),
                conditional_precision=precision(accuracy_gain(draws["q1"], draws["q_a"])),
                selection_shift=float(point["delta"]), sigma_delta=float(sigma["delta"]),
                rollout_terms=int(np.count_nonzero(coeff)))
