"""Synthetic high-dimensional OR2 second-stage benchmark. Run each width in a fresh process."""
import argparse
import json
import os
from pathlib import Path
import platform
import sys
import time
import warnings

import numpy as np
import sklearn
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agentconf.io import write_json
from agentconf.or2.metrics import Layout
from agentconf.or2.selector import fit, folds, pairs, scale_phi
from agentconf.or2.training import STAGE_GRID


def peak_mib():
    if os.name == "nt":
        import psutil
        return psutil.Process().memory_info().peak_wset / 2**20
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**20 if sys.platform == "darwin" else 1024)


def run(width, questions, steps, seed):
    rng = np.random.default_rng(seed)
    ds = np.repeat(np.arange(3), questions * steps)
    q = np.tile(np.repeat(np.arange(questions), steps), 3)
    layout = Layout(ds, q, np.where(ds == 1, q // 2, q))
    n = len(ds)
    # One selected layer, seven slots, plus 20 scalar columns. No model or dataset files.
    x = rng.standard_normal((n, 7, width + 20), dtype=np.float32).astype(np.float16)
    valid = np.ones((n, 6), bool)
    y = np.zeros((n, 6), int)
    active = rng.choice(n, n // 5, replace=False)
    y[active, rng.integers(0, 6, size=len(active))] = 1
    runs = []
    start = time.perf_counter()
    for k, (tr, va) in enumerate(folds(layout, 5)):
        layout_tr = layout.subset(tr)
        a, b = scale_phi(layout_tr, x[tr].astype(float), x[va].astype(float), valid[tr], True, in_place=True)
        inputs, target, w = pairs(layout_tr, a[:, 1:], y[tr], valid[tr])
        del a
        for c in STAGE_GRID:
            tic = time.perf_counter()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                model = fit(inputs, target, w, c, True)
            elapsed = time.perf_counter() - tic
            if not np.isfinite(model.decision_function(b.reshape(-1, b.shape[-1]))).all():
                raise ValueError("nonfinite scores")
            runs.append(dict(fold=k, C=c, rows=len(target), iterations=int(model.n_iter_[0]),
                             convergence_warning=any(issubclass(r.category, ConvergenceWarning) for r in caught),
                             fit_seconds=elapsed))
        del inputs, b
        print(f"fold {k+1}/5, elapsed {time.perf_counter()-start:.1f}s, peak {peak_mib():.0f} MiB", flush=True)
    return dict(synthetic=True, width=width, extra_columns=20, questions_per_dataset=questions,
                steps=steps, valid_per_prefix=6, informative_prefixes=len(active), seed=seed, threads=1,
                sklearn=sklearn.__version__, numpy=np.__version__, cpu=platform.processor(),
                total_seconds=time.perf_counter()-start, peak_mib=peak_mib(), fits=runs)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--width", type=int, choices=(7168, 8192), required=True)
    ap.add_argument("--questions", type=int, default=400)
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    with threadpool_limits(limits=1):
        write_json(args.out, run(args.width, args.questions, args.steps, args.seed))
