"""Monte Carlo stress test of the OR2 paired percentile bootstrap on synthetic groups.

Each question has one prefix. With probability 'coverage' all six draws are valid,
otherwise there is a greedy fallback. On a fraction q/0.6 of eligible prefixes the
two label classes each occur three times (9/15 discordant pairs). On 'switch' of
these mixed prefixes the selectors rank the two tied blocks in opposite orders.
This gives contrast 0 or +/-0.6 and shift equal to its absolute value. Each group
shares its sign and magnitude. Equal-size groups with identical contributions are
compressed into multinomial counts, exactly preserving the group bootstrap law.
"""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np


def counts(rng, n, prob, positive):
    active = rng.binomial(n, prob)
    plus = rng.binomial(active, positive)
    return active, 2 * plus - active


def cell(rng, n, q, coverage, switch, unequal, effect, runs, reps):
    prob, positive = coverage * q * switch / 0.6, (1 + effect) / 2
    truth = 0.6 * prob * effect
    sim = np.zeros((runs, reps))
    sigma2 = np.zeros(runs)
    for ds in range(3):
        # In stratum 1 only, n/10 groups of size five and n/2 singletons.
        sizes = [(1, n // 2), (5, n // 10)] if unequal and ds == 1 else [(1, n)]
        total_groups = sum(g for _, g in sizes)
        if len(sizes) == 2:
            single = rng.binomial(total_groups, sizes[0][1] / total_groups, size=sim.shape)
            draws = [single, total_groups - single]
        else:
            draws = [np.full(sim.shape, n)]
        numerator, denominator = np.zeros_like(sim), np.zeros_like(sim)
        for (size, groups), draw in zip(sizes, draws):
            active, sign = counts(rng, np.full(runs, groups), prob, positive)
            sigma2 += active * (size * 0.6 / (3 * n)) ** 2
            p = active[:, None] / groups
            plus = ((active + sign) / (2 * np.maximum(1, active)))[:, None]
            _, boot_sign = counts(rng, draw, p, plus)
            numerator += size * boot_sign
            denominator += size * draw
        sim += 0.6 / 3 * numerator / denominator
    lo, hi = np.percentile(sim, [2.5, 97.5], axis=1)
    outside = (lo > truth + 1e-12) | (hi < truth - 1e-12)
    return dict(n=n, eligible=coverage, conditional_q=q, switch=switch, unequal=unequal, sign_mean=effect,
                truth=truth, coverage=float(1 - outside.mean()), zero_excluded=float(((lo > 1e-12) | (hi < -1e-12)).mean()),
                zero_events=float((sigma2 == 0).mean()), mean_half_width=float(((hi - lo) / 2).mean()),
                mean_sigma_delta=float(np.sqrt(sigma2).mean()), mean_boot_sd=float(sim.std(1).mean()))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", type=int, default=200)
    ap.add_argument("--reps", type=int, default=2000)
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    rows = []
    for n in (400, 600, 800):
        for q, coverage, switch, unequal in product((.01, .02, .05, .10, .20), (.7, .85, .95, 1.),
                                                    (.1, .3, .6), (False, True)):
            rows.append(cell(rng, n, q, coverage, switch, unequal, 0, args.runs, args.reps))
        print("Completed null simulations through n =", n, flush=True)
    for q, unequal in product((.01, .05, .2), (False, True)):
        rows.append(cell(rng, 400, q, .85, .3, unequal, .3, args.runs, args.reps))
    output = dict(synthetic=True, seed=0, runs=args.runs, reps=args.reps, cells=rows)
    path = Path(__file__).resolve().parents[1] / "results/or2_synthetic_bootstrap.json"
    path.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
