"""Known-mechanism simulations. No dataset, trajectory, audit or model files are opened."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agentconf.or2.metrics import Layout, bootstrap, contrasts, interval, accuracy_gain
from agentconf.or2.selector import Synthetic, cross_fit, reference_auc


def simulate(case, n=400, seed=12):
    rng = np.random.default_rng(seed)
    # 1 or 2 prefixes per question, 3 datasets, some shared groups in dataset 1.
    count = rng.integers(1, 3, size=n * 3)
    ids = np.repeat(np.arange(len(count)), count)
    ds, q = ids // n, ids % n
    group = np.where(ds == 1, q // 2, q)
    layout = Layout(ds, q, group)
    shape = (len(q), 7)
    difficulty = rng.normal(size=len(count))[ids, None]
    t = rng.normal(size=shape)
    lp = rng.normal(size=shape)
    signal = rng.normal(size=shape)
    noise = rng.normal(size=shape)
    if case == "noise":
        h = noise
    elif case == "difficulty":
        h = np.broadcast_to(difficulty, shape)
    elif case in ("quality", "duplicates"):
        h = signal
    else:
        raise ValueError(case)
    y = (0.5 * t + 0.3 * lp + 1.5 * difficulty + 1.4 * signal + rng.logistic(size=shape) > 0).astype(int)
    valid = rng.random((len(q), 6)) < 0.92
    if case == "duplicates":
        # Four copies of draw 1 plus the original and one other draw, same labels included.
        for a in (t, lp, h, y):
            a[:, 2:6] = a[:, 1:2]
        valid[:, 1:5] = valid[:, :1]
    return Synthetic(layout, t[..., None], lp[..., None], h[..., None], y, valid)


def evaluate(case):
    data = simulate(case)
    preds, chosen = cross_fit(data)
    w = data.layout.weights()
    report = dict(prefixes=len(w), eligible_mass=float(w @ (data.valid.sum(1) >= 2)), chosen_C=chosen)
    for kind in ("pair", "monitor"):
        a, b = [preds[kind + "_" + arm] for arm in ("TL", "TLH")]
        stats = contrasts(a[:, 1:], b[:, 1:], data.valid, data.y[:, 1:])
        point, draws, sigma = bootstrap(data.layout, stats)
        cond = accuracy_gain(draws["q1"], draws["q_a"])
        if not (np.abs(draws["q1"]) <= draws["delta"] + 1e-10).all():
            raise ArithmeticError("bootstrap contrast violated the shift bound")
        report[kind] = dict(**point, q1_interval=interval(draws["q1"]),
                            conditional_gain=float(accuracy_gain(point["q1"], point["q_a"])),
                            conditional_interval=interval(cond), opportunity=point["q_a"] / 2,
                            sigma_delta=sigma["delta"])
        if kind == "monitor":
            report[kind]["reference_auroc"] = [reference_auc(data.layout, data.y[:, 0], p[:, 0]) for p in (a, b)]
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results/or2_single")
    args = parser.parse_args()
    output = dict(synthetic=True, questions_per_dataset=400, seed=12, bootstrap_seed=0, bootstrap_reps=2000,
                  outer=5, inner=3, base_C=1, stage_grid=[0.1, 1.0, 10.0], cases={})
    with threadpool_limits(limits=2):
        for case in ("noise", "difficulty", "quality", "duplicates"):
            result = output["cases"][case] = evaluate(case)
            print(case, result["pair"], result["monitor"]["reference_auroc"], flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "or2_synthetic_selector.json").write_text(
        json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
