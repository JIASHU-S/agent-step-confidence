"""B1, RC4 Appendix A. The primary title controls preserve the archived C=1/10 recipe."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler, normalize

from ..openmethods import TextLogistic, logit
from ..openrun import DATASETS
from .collection import INDEX_COLUMNS, TITLE_COLUMNS
from .inference import rank_totals, ratio, summary

ARMS = ("T", "TH", "TI", "TIH", "TF", "TFH")


def _base(text, h, y, fit, score):
    p = text.predict(text.prepare(fit, score), 1-y[fit], 1., 2)[:, 0]
    mu = h[fit].mean(0)
    probe = LogisticRegression(C=1., max_iter=2000).fit(normalize(h[fit]-mu), y[fit])
    z = probe.predict_proba(normalize(h[score]-mu))[:, 1]
    return np.column_stack([logit(p), logit(z)])


def predict(train, test, *, oof=False, layer=5, tuned=None):
    """Fit per dataset on reference steps including misses. Do not filter until scoring.

    oof=True produces development-only predictions with 5 outer and 3 inner folds.
    tuned optionally supplies OR2-selected cross-fitted and held base logits.
    """
    if train.blinded or train.index is None or test.index is None:
        raise ValueError("B1 requires reference training labels and retrieval metadata")
    if not oof and set(zip(train.universe.dataset, train.universe.question)).intersection(
            zip(test.universe.dataset, test.universe.question)):
        raise ValueError("overlapping training and evaluation questions")
    if oof and train is not test:
        raise ValueError("OOF evaluation requires the training frame")
    if train.layers != test.layers or layer >= len(train.layers):
        raise ValueError("missing sixth stored layer")
    result = np.full((len(test.steps), len(ARMS)), np.nan)
    for ds in DATASETS:
        a = np.flatnonzero(train.layout.dataset == ds)
        b = np.flatnonzero(test.layout.dataset == ds)
        if not len(b):
            raise ValueError("missing dataset")
        a = a[np.lexsort((train.steps[a], train.layout.question[a]))]
        if oof:
            b = a
        groups = train.layout.group[a]
        y = train.y[a, 0]
        datasets = [(train, a)] if oof else [(train, a), (test, b)]
        t = TextLogistic(np.vstack([f.tab[ix, 0] for f, ix in datasets]),
                         ctx=[f.context[7*j] for f, ix in datasets for j in ix])
        h = np.vstack([f.hidden[ix, 0, layer] for f, ix in datasets]).astype(np.float32)
        h = np.hstack([normalize(z) for z in np.split(h, 2, axis=1)])
        ix = np.vstack([f.index[rows] for f, rows in datasets])
        if ix.shape[1] != len(INDEX_COLUMNS) or not np.isfinite(ix).all():
            raise ValueError("invalid B1 schema")
        ids = np.arange(len(a))
        outer = GroupKFold(5).split(ids, groups=groups) if oof else [(ids, np.arange(len(b))+len(a))]
        for tr, val in outer:
            x = np.zeros((len(ix), 2))
            if tuned is None:
                for u, v in GroupKFold(3).split(tr, groups=groups[tr]):
                    x[tr[v]] = _base(t, h, y, tr[u], tr[v])
                x[val] = _base(t, h, y, tr, val)
            else:
                if oof:
                    raise ValueError("external tuned scores only")
                x = np.vstack([tuned[0][a], tuned[1][b]])
            # Preserve the title controls as entered in the original diagnostic.
            n = len(TITLE_COLUMNS)
            extra = StandardScaler().fit(ix[tr, n:]).transform(ix[:, n:])
            cols = dict(T=x[:, :1], H=x[:, 1:], I=ix[:, :n], F=np.hstack([ix[:, :n], extra]))
            for j, arm in enumerate(ARMS):
                z = np.hstack([cols[k] for k in arm])
                model = LogisticRegression(C=10., max_iter=2000).fit(z[tr], y[tr])
                result[b[val] if oof else b, j] = model.predict_proba(z[val])[:, 1]
    if not np.isfinite(result).all():
        raise ValueError("incomplete B1 predictions")
    return result


def calibration(y, scores):
    bins = np.minimum(9, (scores * 10).astype(int))
    rows = []
    for i in range(10):
        mask = bins == i
        rows.append(dict(bin=i, n=int(mask.sum()), probability=float(scores[mask].mean()) if mask.any() else None,
                         observed=float(y[mask].mean()) if mask.any() else None))
    return rows


def calibration_plot(report, path):
    """One panel per dataset. Empty tenths have no marker or interpolated value."""
    from ..io import atomic_open
    colors = ("#0e5086", "#cf4f1d", "#188375", "#7c429b", "#926100", "#344356")
    with atomic_open(path, encoding="utf-8") as f:
        def line(s):
            print(s, file=f)
        line('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 940 400" '
             'font-family="sans-serif" font-size="13" fill="#1c2631">')
        line('<rect width="940" height="400" fill="white"/>')
        line('<text x="470" y="23" text-anchor="middle">B1 calibration · Fresh, returned Search steps</text>')
        line('<text transform="translate(15 193) rotate(-90)" text-anchor="middle">Observed hit rate</text>')
        for i, ds in enumerate(DATASETS):
            cell = report["replication"]["cells"][ds]
            line(f'<g transform="translate({60 + 300*i} 68)">')
            line(f'<text x="120" y="-15" text-anchor="middle">{ds} (n = {cell["rows"]})</text>')
            for t in (0, 60, 120, 180, 240):
                line(f'<path d="M{t} 0v240M0 {t}h240" stroke="#e3e8ef"/>')
                line(f'<text x="{t}" y="259" text-anchor="middle">{t/240:g}</text>')
                line(f'<text x="-6" y="{244-t}" text-anchor="end">{t/240:g}</text>')
            line('<path d="M0 240L240 0" stroke="#737d86" stroke-dasharray="4 3"/>')
            for arm, color in zip(ARMS, colors):
                for row in cell.get("calibration", {}).get(arm, []):
                    if row["n"]:
                        x, y = row["probability"]*240, (1-row["observed"])*240
                        line(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="3.4" fill="{color}" fill-opacity=".72">'
                             f'<title>{arm}, bin {row["bin"]}, n = {row["n"]}</title></circle>')
            line('</g>')
        line('<text x="470" y="353" text-anchor="middle">Mean predicted probability · 10 equal-width bins</text>')
        for j, (arm, color) in enumerate(zip(ARMS, colors)):
            line(f'<text x="{253+j*80}" y="381" fill="{color}" font-weight="bold">{arm}</text>')
        line('</svg>')


def estimate(frame, pred, sample, *, masked=False):
    """Pair-weight AUROC inside step, then equal datasets. Flip no signs for D1."""
    if frame.blinded:
        raise ValueError("cannot score a blinded frame")
    y, meta = frame.y[:, 0], frame.index
    if pred.shape != (len(y), len(ARMS)) or not ((0 <= pred) & (pred <= 1)).all():
        raise ValueError("expected a probability for every B1 arm and row")
    if meta.shape != (len(y), len(INDEX_COLUMNS)):
        raise ValueError("invalid B1 schema")
    returned = meta[:, INDEX_COLUMNS.index("missing_return")] == 0
    requery = meta[:, INDEX_COLUMNS.index("requery")] == 1
    fresh = returned & ~requery
    subsets = dict(replication=fresh, all_search=np.ones(len(y), bool),
                   first=frame.steps == 1, within_question=fresh)
    report = {}
    for name, keep in subsets.items():
        if masked and name != "replication":
            continue
        cells, aucs, losses = {}, [], []
        for ds in DATASETS:
            rows, w, group = sample.rows(frame.layout, ds)
            group = group[keep[rows]]
            rows = rows[keep[rows]]
            strata = frame.layout.question[rows] if name == "within_question" else frame.steps[rows]
            totals = np.zeros((len(w), len(ARMS), 2))
            contributing = set()
            for key in np.unique(strata):
                mask = strata == key
                sel = rows[mask]
                if np.unique(y[sel]).size < 2:
                    continue
                contributing.update(frame.layout.question[sel])
                for j in range(len(ARMS)):
                    if name == "within_question":
                        # Each resampled copy contributes one copy of the within-question
                        # pairs. Never form pairs between duplicate copies of a question.
                        pair = rank_totals(y[sel], pred[sel, j], np.zeros(len(sel), int), np.ones((1, 1)))
                        totals[:, j] += w[:, group[mask][0], None] * pair
                    else:
                        totals[:, j] += rank_totals(y[sel], pred[sel, j], group[mask], w)
            scores = ratio(totals[:, :, 0], totals[:, :, 1])
            aucs.append(scores)
            cells[ds] = dict(rows=len(rows), contributing_questions=len(contributing),
                             pairs=int(totals[0, 0, 1]), requery=int(requery[rows].sum()),
                             empty_title=int(meta[rows, 1].sum()))
            if not masked:
                cells[ds]["auc"] = {arm: summary(scores[:, j]) for j, arm in enumerate(ARMS)}
                weights = w[:, group]
                loss = ratio(weights @ ((pred[rows] - y[rows, None])**2), weights.sum(1, keepdims=True))
                losses.append(loss)
                cells[ds]["brier"] = {arm: summary(loss[:, j]) for j, arm in enumerate(ARMS)}
                if len(rows):
                    if name == "replication":
                        cells[ds]["calibration"] = {arm: calibration(y[rows], pred[rows, j])
                                                     for j, arm in enumerate(ARMS)}
        scores = np.mean(aucs, axis=0)
        t, th, ti, tih, tf, tfh = scores.T
        d = (th-t)-(tih-ti)
        if masked:
            from .review import _precision
            return dict(precision=_precision(d[1:]), coverage=cells)
        brier = np.mean(losses, axis=0)
        report[name] = dict(cells=cells, auc={arm: summary(scores[:, j]) for j, arm in enumerate(ARMS)},
                            brier={arm: summary(brier[:, j]) for j, arm in enumerate(ARMS)},
                            D1=summary(d), R=summary(tih-ti), full_D1=summary((th-t)-(tfh-tf)), full_R=summary(tfh-tf))
    return report
