"""RC4 design review. Keep signed estimates, endpoints and predictions inside the process."""
import json

import numpy as np

from ..openrun import DATASETS, MODELS
from .collector import checkpoint, folder
from .plan import QUESTIONS_HASH, collection_declaration, digest, pilot_source_hash
from .metrics import accuracy_gain, contrasts, interval, masked_summary, shift
from .training import Infeasible

SIZES = ((400, 400, 400), (600, 400, 600), (800, 400, 800))
ORDER = [(a, scope, temp) for a in ("A1", "A2") for scope in ("all", "first") for temp in (0.7, 1.)]


def _precision(x):
    result = interval(x)
    ends = result["ci"]
    return dict(invalid=result["invalid"], half_width=None if ends is None else round((ends[1] - ends[0])/2, 12))


def project(universe, layout, scores, valid, y, targets, reps=2000):
    """Scale numbers of independent groups to target questions under the train size distribution.

    Draw indices come from the whole question frame, shared across models. Retain
    questions without eligible Search in the resampling frame with zero denominator.
    """
    a, b = scores
    stats = contrasts(a, b, valid, y)
    coeff, _ = shift(a, b, valid)
    rng = np.random.default_rng(0)
    totals = np.zeros((reps, 3))
    groups, terms, sigma2 = 0., 0., 0.
    for ds, size in zip(DATASETS, targets):
        src = np.flatnonzero(universe.dataset == ds)
        idx = np.flatnonzero(layout.dataset == ds)
        if not len(idx):
            raise Infeasible("no eligible questions in one dataset")
        _, g = np.unique(universe.group[src], return_inverse=True)
        pos = {q: i for i, q in enumerate(universe.question[src])}
        row = np.asarray([pos[q] for q in layout.question[idx]])
        n = np.bincount(row, minlength=len(src))
        sums = np.zeros((g.max()+1, 4))
        for j, name in enumerate(("q1", "q_a", "delta")):
            np.add.at(sums[:, j], g[row], stats[name][idx] / n[row])
        np.add.at(sums[:, 3], g, n > 0)
        scale = size / len(src)
        groups += scale * np.count_nonzero(sums[:, 1])
        terms += scale * np.count_nonzero(coeff[idx])
        sigma2 += (sums[:, 2] ** 2).sum() / (9 * scale * np.count_nonzero(n)**2)
        count = max(1, round(len(sums) * scale))
        for start in range(0, reps, 128):
            part = totals[start:start+128]
            sampled = sums[rng.integers(len(sums), size=(len(part), count))].sum(1)
            with np.errstate(invalid="ignore"):
                part += sampled[:, :3] / sampled[:, 3:] / 3
    return dict(questions=list(targets), projected_discordant_groups=float(groups),
                projected_rollout_terms=float(terms), sigma_delta=float(np.sqrt(sigma2)),
                q1=_precision(totals[:, 0]), conditional=_precision(accuracy_gain(totals[:, 0], totals[:, 1])))


def counts(pilot, mask):
    f = pilot.f
    info = ((f.y[:, 1:] == 1) & f.valid).any(1) & ((f.y[:, 1:] == 0) & f.valid).any(1)
    out = {}
    for ds in DATASETS:
        idx = np.flatnonzero(mask & (f.layout.dataset == ds))
        out[ds] = dict(prefixes=len(idx), informative=int(info[idx].sum()),
                       groups=len(set(f.layout.group[idx])), informative_groups=len(set(f.layout.group[idx[info[idx]]])))
    return out


def review(pilot, scope_name, reps=2000, sizes=SIZES):
    f = pilot.f
    scope = f.steps == 1 if scope_name == "first" else np.ones(len(f.steps), bool)
    report = dict(scope=scope_name, counts=counts(pilot, scope), folds=[])
    for outer in range(5):
        train = scope & (pilot.fold != outer)
        report["folds"].append(dict(outer=outer, fit=counts(pilot, train), validation=counts(pilot, scope & ~train),
            inner=[dict(fold=k, fit=counts(pilot, train & (pilot.fold != k)),
                        validation=counts(pilot, train & (pilot.fold == k))) for k in range(5) if k != outer]))
    try:
        if not scope.any() or any(row["prefixes"] == 0 for row in report["counts"].values()):
            raise Infeasible("no scoped Search in a dataset")
        layout, valid, y = f.layout.subset(scope), f.valid[scope], f.y[scope, 1:]
        for pair, key in ((True, "pair"), (False, "monitor")):
            scores = pilot.predict(pair, scope)[:, scope]
            out = masked_summary(layout, *scores, valid, y, reps=reps)
            out["projections"] = [project(f.universe, layout, scores, valid, y, target, reps) for target in sizes]
            report[key] = out
    except Infeasible as exc:
        report["infeasible"] = str(exc)
    return report


def problems(report, i, target):
    if "infeasible" in report:
        return [report["infeasible"]]
    pair = report["pair"]
    p = pair["projections"][i]
    why = []
    if pair["valid_prefix_fraction"] < .85:
        why.append("coverage")
    if p["projected_discordant_groups"] < 40:
        why.append("groups")
    if pair["zero_changes"]:
        why.append("zero_changes")
    for name, limit in (("q1", target), ("conditional", .08)):
        width = p[name]["half_width"]
        if width is None or width > limit:
            why.append(name)
    return why


def decision(reports, target):
    """Stop at the first missing configuration. No partial-model decisions."""
    log = []
    for config in ORDER:
        per_model = reports.get(config, {})
        missing = [m for m in MODELS if m not in per_model]
        if missing:
            return dict(status="pending", next=list(config), missing=missing, log=log)
        for i, size in enumerate(SIZES):
            reasons = {m: problems(per_model[m], i, target) for m in MODELS}
            log.append(dict(config=list(config), questions=list(size), reasons=reasons))
            if not any(reasons.values()):
                return dict(status="A passes", config=list(config), questions=list(size), log=log)
    return dict(status="B1 precision assessment required", log=log)


def saved_decision(root, record):
    reports, fingerprints = {}, {}
    folds = set()
    for design in ("A1", "A2"):
        for temperature in (.7, 1.):
            for name in MODELS:
                path = folder(root, name, design, temperature)
                if not (path / "masked.json").is_file():
                    continue
                _, key = checkpoint(path, "train", name, collection_declaration(record),
                                    dict(design=design, temperature=temperature), QUESTIONS_HASH)
                data = json.loads((path / "masked.json").read_bytes())
                if (data["synthetic"] or not data["masked"] or data["registration"] != digest(record)
                        or data.get("pilot_source") != pilot_source_hash() or data["collection"] != key):
                    raise ValueError("unexpected report")
                fingerprints[path.relative_to(root).as_posix()] = digest(data)
                if "fold_sha256" in data:
                    folds.add(data["fold_sha256"])
                for scope, result in data["scopes"].items():
                    reports.setdefault((design, scope, temperature), {})[name] = result
    if len(folds) > 1:
        raise ValueError("different question folds across runs")
    result = decision(reports, record["q1_half_width_target"])
    result["registration"] = digest(record)
    result["reports"] = fingerprints
    return result
