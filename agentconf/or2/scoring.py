"""Separation between selector fitting, label-free rollout planning and unblinded scoring."""
import time

import numpy as np

from ..openrun import DATASETS, MODELS
from . import b1, c1
from .inference import Sample, rank_totals, ratio, summary
from .metrics import choice_weights, contrasts
from .training import FOLDS, Infeasible, Pilot


def secondary(pilot, scope, first_only):
    """Appendix B and full-action L. Never use these predictions to plan C1."""
    extra, gaps = {}, {}
    for variant in ("text", "action_lp", "discordant", "vector"):
        for pair in ([True] if variant in ("vector", "discordant") else [True, False]):
            key = variant + ("_pair" if pair else "_monitor")
            extra[key] = pilot.final_scores(pair, first_only, variant)[:, scope]
    f, t = pilot.f, pilot.target
    zero = Pilot(f, smoke=pilot.smoke, target=t, layer_zero=True)
    for pair, key in ((True, "pair"), (False, "monitor")):
        extra["layer_zero_"+key] = zero.final_scores(pair, first_only)[:, scope]
    for ds in DATASETS:
        try:
            single = Pilot(f.dataset(ds), smoke=pilot.smoke, target=t.dataset(ds))
        except Infeasible as exc:
            gaps[ds] = str(exc)
            continue
        for pair, key in ((True, "pair"), (False, "monitor")):
            try:
                scores = single.final_scores(pair, first_only)
            except Infeasible as exc:
                gaps[ds+"_"+key] = str(exc)
                continue
            extra["separate_"+ds+"_"+key] = scores[:, scope[t.layout.dataset == ds]]
    return extra, gaps


def predict(train, target, first_only, primary, epsilon_u, *, smoke=False, reps=2000):
    if not target.blinded:
        raise ValueError("expected blinded evaluation inputs")
    start = time.perf_counter()
    pilot = Pilot(train, target=target, smoke=smoke)
    layer = 1 if smoke else 5
    out = {"b1": b1.predict(train, target, layer=layer)}
    coverage = dict(run=False, reason="B1 primary")
    if primary == "Q1":
        scope = target.steps == 1 if first_only else np.ones(len(target.steps), bool)
        out["scope"] = scope
        for kind in ("pair", "monitor"):
            out[kind] = pilot.final_scores(kind == "pair", first_only)[:, scope]
        coverage, out["coeff"] = c1.plan(target.layout.subset(scope), out["pair"], target.valid[scope],
                                         Sample(target.universe, reps), epsilon_u)
    elif primary != "D1":
        raise ValueError("unknown primary")
    # Secondary tuned B1. Reference scores used for stacking always exclude their own groups.
    try:
        tr = pilot._features(FOLDS, np.arange(len(train.steps)), True)[:, 0, -2:]
        te = pilot.base(FOLDS)[:, 0, :]
        out["b1_tuned"] = b1.predict(train, target, layer=layer, tuned=(tr, te))
    except Infeasible as exc:
        coverage["b1_tuned_unavailable"] = str(exc)
    if primary == "Q1":
        more, coverage["missing_fits"] = secondary(pilot, scope, first_only)
        out.update(more)
    coverage["fit_seconds"] = time.perf_counter()-start
    return out, coverage


def verify_plan(frame, predictions, coverage, epsilon_u, sample):
    if "pair" not in predictions:
        if coverage["run"]:
            raise ValueError("C1 is unavailable with D1 primary")
        return
    scope = predictions["scope"]
    plan, c = c1.plan(frame.layout.subset(scope), predictions["pair"], frame.valid[scope], sample, epsilon_u)
    if not np.array_equal(c, predictions["coeff"]) or any(coverage[k] != v for k, v in plan.items()):
        raise ValueError("C1 plan mismatch")


def secondary_report(layout, predictions, valid, y, sample):
    results = {}
    for name, scores in predictions.items():
        if name.startswith("separate_"):
            ds = name.split("_")[1]
            rows, weights, ix = sample.rows(layout, ds)
            stats = contrasts(*scores, valid[rows], y[rows])
            _, q, sizes = np.unique(layout.question[rows], return_inverse=True, return_counts=True)
            mass = weights[:, ix] / sizes[q]
            results[name] = dict(questions=len(sizes), groups=len(np.unique(ix)),
                                 q1=summary(ratio(mass @ stats["q1"], mass.sum(1))))
        elif name.endswith(("_pair", "_monitor")):
            stats = contrasts(*scores, valid, y)
            means, _, _ = sample.average(layout, stats)
            results[name] = {k: summary(v) for k, v in means.items()}
    return results


def _across(layout, steps, valid, y, scores, sample):
    """Remove every same-group pair, including copies of resampled groups."""
    cells, coverage = [], {}
    for ds in DATASETS:
        rows, weights, ix = sample.rows(layout, ds)
        _, q, count = np.unique(layout.question[rows], return_inverse=True, return_counts=True)
        total = np.zeros((len(weights), 2))
        for t in np.unique(steps[rows]):
            i, j = np.nonzero(valid[rows] & (steps[rows, None] == t))
            if not len(i):
                continue
            mass = 1 / (count[q[i]] * valid[rows[i]].sum(1))
            g, label, score = ix[i], y[rows[i], j], scores[rows[i], j]
            total += rank_totals(label, score, g, weights, mass)
            same = np.zeros((weights.shape[1], 2))
            for k in np.unique(g):
                m = g == k
                same[k] = rank_totals(label[m], score[m], np.zeros(m.sum(), int),
                                      np.ones((1, 1)), mass[m])[0]
            total -= (weights ** 2) @ same
        total[total[:, 1] < 1.e-9] = 0
        coverage[ds] = dict(valid_candidates=int(valid[rows].sum()), groups=len(np.unique(ix[valid[rows].any(1)])),
                            comparable_pair_mass=float(total[0, 1] / len(count)**2))
        cells.append(ratio(total[:, 0], total[:, 1]))
    return np.mean(cells, axis=0), coverage


def _selector(layout, a, b, valid, y, greedy, title, sample, u=None, em=None):
    stats = contrasts(a, b, valid, y, u)
    if em is not None:
        stats["u1_em"] = contrasts(a, b, valid, y, em)["u1"]
    fallback = valid.sum(1) < 2
    for name, scores in (("TL", a), ("TLH", b), ("random", np.zeros_like(a))):
        w = choice_weights(scores, valid)
        stats[name] = np.where(fallback, greedy, (w * y).sum(1))
    stats.update(greedy=greedy, fallback=fallback.astype(float), eligible=(~fallback).astype(float))
    i, j = np.triu_indices(6, 1)
    ok = valid[:, i] & valid[:, j]
    den = np.maximum(1, ok.sum(1))
    def pick(s):
        return (s[:, i] > s[:, j]) + .5 * (s[:, i] == s[:, j])
    gain = (pick(b) - pick(a)) * (y[:, i].astype(float) - y[:, j])
    stats["selector_disagreement"] = (np.abs(pick(b)-pick(a))*ok).sum(1)/den
    stats["outcome_changing"] = (np.abs(gain)*ok).sum(1)/den
    routed = title[:, i] | title[:, j]
    for key, mask in (("title", routed), ("other", ~routed)):
        stats[key+"_mass"] = (ok & mask & (y[:, i] != y[:, j])).sum(1)/den
        stats[key+"_gain"] = (gain*ok*mask).sum(1)/den
    v, cells, _ = sample.average(layout, stats)
    report = {k: summary(x) for k, x in v.items()}
    report["datasets"] = {ds: {k: summary(x) for k, x in cell.items()
                                if k not in ("questions", "total_questions")} for ds, cell in cells.items()}
    report["no_search_questions"] = {ds: round(c["total_questions"][0]-c["questions"][0]) for ds, c in cells.items()}
    report["q1_all_questions"] = summary(np.mean([np.nan_to_num(c["q1"])*c["questions"]/c["total_questions"]
                                                 for c in cells.values()], axis=0))
    report["opportunity"] = summary(v["q_a"]/2)
    report["q1_valid_pairs"] = summary(ratio(v["q1"], v["eligible"]))
    masks = dict(eligible=~fallback, discordant=stats["q_a"] > 0,
                 different=stats["selector_disagreement"] > 0, changing=stats["outcome_changing"] > 0)
    report["groups"] = {ds: {name: len(np.unique(layout.group[mask & (layout.dataset == ds)]))
                             for name, mask in masks.items()} for ds in DATASETS}
    report["accuracy_gain"] = summary(ratio(v["q1"], v["q_a"]))
    for key in ("TL", "TLH"):
        report[key+"_accuracy"] = summary(.5 + ratio(v[key]-v["random"], v["q_a"]))
    for key in ("title", "other"):
        report[key+"_accuracy_gain"] = summary(ratio(v[key+"_gain"], v[key+"_mass"]))
        report[key+"_share"] = summary(ratio(v[key+"_mass"], v["q_a"]))
    return report


def score_model(frame, predictions, coverage, epsilon_u, rollouts=None, *, reps=2000):
    if frame.blinded:
        raise ValueError("blinded frame cannot be scored")
    sample = Sample(frame.universe, reps)
    verify_plan(frame, predictions, coverage, epsilon_u, sample)
    result = {"b1": b1.estimate(frame, predictions["b1"], sample), "c1": dict(coverage)}
    if "b1_tuned" in predictions:
        result["b1_tuned"] = b1.estimate(frame, predictions["b1_tuned"], sample)
    if "pair" not in predictions:
        return result
    scope = predictions["scope"]
    layout, valid = frame.layout.subset(scope), frame.valid[scope]
    plan, c = coverage, predictions["coeff"]
    u = em = None
    if plan["run"]:
        if rollouts is None:
            raise ValueError("C1 outcomes required")
        c1.validate_outcomes(rollouts, set(zip(*np.nonzero(c))))
        u, em = np.full(c.shape, np.nan), np.full(c.shape, np.nan)
        for row in rollouts:
            i, j = row["prefix"], row["draw"]
            u[i, j], em[i, j] = row["f1"], row["em"]
        times = [r["seconds"] for r in rollouts]
        uncached = [r["seconds"] for r in rollouts if not r["cached"]]
        result["c1"]["collected"] = dict(branches=len(rollouts), cache_hits=sum(r["cached"] for r in rollouts),
                  completed=sum(r["complete"] for r in rollouts), continuation_tokens=sum(r["tokens"] for r in rollouts),
                  completion_rate=float(np.mean([r["complete"] for r in rollouts])),
                  steps=sum(r["steps"] for r in rollouts), lookups=sum(r["lookups"] for r in rollouts),
                  branch_seconds=sum(times), branch_seconds_mean=float(np.mean(times)),
                  branch_seconds_p95=float(np.percentile(times, 95)),
                  uncached_seconds_mean=float(np.mean(uncached)) if uncached else None,
                  uncached_seconds_p95=float(np.percentile(uncached, 95)) if uncached else None,
                  limits="Sparse paired F1 and EM. Absolute scores, rescue/harm and end-to-end latency unavailable.")
    elif rollouts:
        raise ValueError("C1 was skipped")
    y = frame.y[scope, 1:]
    result["secondary"] = secondary_report(layout, predictions, valid, y, sample)
    for key in ("pair", "monitor"):
        scores = predictions[key]
        result[key] = _selector(layout, *scores, valid, y, frame.y[scope, 0], frame.title_route[scope],
                                sample, u if key == "pair" else None, em if key == "pair" else None)
    across, info = zip(*[_across(layout, frame.steps[scope], valid, y, s, sample) for s in predictions["monitor"]])
    result["monitor"]["across_auroc"] = dict(TL=summary(across[0]), TLH=summary(across[1]),
                                             gain=summary(across[1]-across[0]), coverage=info[0])
    if plan["run"]:
        result["c1"]["U1"] = result["pair"]["u1"]
        result["c1"]["U1_em"] = result["pair"]["u1_em"]
    return result


def conclude(models, primary):
    if set(models) != set(MODELS) or primary not in ("Q1", "D1"):
        raise ValueError("the sole primary test requires all three models")
    tests = {m: r["pair"]["q1"] if primary == "Q1" else r["b1"]["replication"]["D1"]
             for m, r in models.items()}
    return dict(primary=primary, consistent_positive=all(t["ci"] is not None and t["ci"][0] > 0 for t in tests.values()),
                models=models)
