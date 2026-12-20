"""Exploratory, post hoc: two follow-up checks on the 600 held-out questions. CPU.

    python scripts/30_posthoc_heldout.py --check     # development test split: must reproduce scripts 06 and 25
    python scripts/30_posthoc_heldout.py             # held-out questions, once; refuses if the output exists

Written on 2026-12-07, after the MC1 v1.1 held-out results and the development results of scripts 06 and 25 were
known. It is not part of MC1 and confirms nothing. The analysis below was fixed before it was run on the held-out
questions, and every number it writes is reported whatever its sign.

A. Stronger text baseline (Table 3 of the report has development numbers only). The candidate (boosted trees) and its
   regularisation are the ones script 25 chose on the development training split. Fitted on that split, scored on the
   held-out questions: text, probe, consistency, and text stacked with the probe or with consistency. Gaps: probe -
   text, (text + probe) - text, (text + consistency) - text, (text + probe) - (text + consistency); all steps, Search
   and Finish.

B. Repeated searches. MC1 scored the strictly trained probe against lenient labels (a repeated search for a supporting
   paragraph counts as correct). Here the probe is also refitted on the training split with lenient labels, at the
   registered read-out. Gap to consistency for both probes. In addition, strict labels restricted to searches that
   returned a paragraph not read before (correct against distractor), so that repeats play no part.

Intervals: 95% percentiles over 2000 resamples of whole questions (seed 0). No correction for multiple comparisons.
"""
import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

# PCA rounding depends on the number of BLAS threads (about 1e-5 in AUROC). Four threads reproduce MC1 exactly.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "4"

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sklearn.model_selection import GroupKFold  # noqa: E402

from agentconf.data import load_hotpot_parquet  # noqa: E402
from agentconf.errtypes import error_types  # noqa: E402
from agentconf.io import write_json  # noqa: E402
from agentconf.metrics import auroc  # noqa: E402
from agentconf.probes import fit_predict, oof_scores  # noqa: E402
from agentconf.runs import load_features  # noqa: E402

MODELS = ["qwen7b", "llama8b"]
PCA, N_BOOT = 64, 2000


def _module(name):
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""), ROOT / "scripts" / name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


s06, s16, s23, s25 = (_module(n) for n in ("06_robustness.py", "16_review_checks.py", "23_confirm_main.py",
                                           "25_strong_text_baseline.py"))


def analyse(name, split):
    """Fit on the development training split of `name`; score the development test or the held-out final split."""
    train_run = ROOT / "runs" / name
    target_run = train_run if split == "test" else ROOT / "runs" / f"{name}-final"
    meta, ep_tr, steps_tr = s23.load_side(train_run, "train")
    _, ep_te, steps_te = s23.load_side(target_run, split)
    pooling, layer = s23.REGISTERED[meta["model"]]["action"]
    j = meta["layers"].index(layer)

    steps = steps_tr + steps_te
    tr, te = np.arange(len(steps_tr)), np.arange(len(steps_tr), len(steps))
    groups = np.array([s["qid"] for s in steps])
    assert not set(groups[tr]) & set(groups[te])
    y = np.array([s["correct"] for s in steps], int)
    kind = np.array([s["kind"] for s in steps])[te]
    boot = s23.Boot(groups[te], N_BOOT, seed=0)
    yt = y[te]

    # ---- signals
    F_tr = load_features(train_run, steps_tr, pooling)[:, j, :]
    F_te = load_features(target_run, steps_te, pooling)[:, j, :]
    probe = fit_predict(F_tr, y[tr], F_te, n_components=PCA)
    probe_oof = oof_scores(F_tr, y[tr], groups[tr], n_components=PCA)
    cons = np.array([s["consistency"] for s in steps], float)
    cons = np.nan_to_num(cons, nan=np.nanmedian(cons[tr]))

    # ---- A. stronger text baseline, as chosen by script 25
    dev = json.loads((ROOT / "results" / name / "strong_text_baseline.json").read_text(encoding="utf-8"))
    chosen = dev["strong_candidates"]["selected"]
    assert chosen == "trees" and dev["probe_readout"] == [pooling, layer]
    C = dev["strong_candidates"][chosen]["C"]
    questions = {e["qid"]: e["question"] for e in ep_tr + ep_te}
    heldout = json.loads((ROOT / "manifests/heldout_v1/heldout_manifest.json").read_text(encoding="utf-8"))
    examples = load_hotpot_parquet(ROOT / heldout["dataset"]["local_path"], sorted(questions))
    titles = {e["id"]: e["titles"] for e in examples}
    hand = s16.text_features(steps)
    names = list(next(iter(hand.values())))
    H = np.array([[hand[(s["qid"], s["t"])][k] for k in names] for s in steps], float)
    X = np.hstack([H, s25.extra_features(steps, questions, titles)])
    trees = s25.candidates(None, X, None, y)["trees"]
    text = trees(tr, te, C)
    oof = np.full(len(tr), np.nan)
    for a, b in GroupKFold(5).split(tr, y[tr], groups[tr]):
        oof[b] = trees(tr[a], tr[b], C)
    logit = s25.logit
    sig = {"probe": probe, "text": text, "consistency": cons[te],
           "text+probe": s25.stack([logit(oof), logit(probe_oof)], y[tr], [logit(text), logit(probe)]),
           "text+consistency": s25.stack([logit(oof), cons[tr]], y[tr], [logit(text), cons[te]])}
    subsets = {"all": np.ones(len(te), bool), "Search": kind == "Search", "Finish": kind == "Finish"}

    def gap(u, v, labels, mask):
        return boot.interval(lambda i: auroc(u[i], labels[i]) - auroc(v[i], labels[i]), mask=mask)

    pairs = [("probe", "text"), ("text+probe", "text"), ("text+consistency", "text"),
             ("text+probe", "text+consistency")]
    strong = {"candidate": chosen, "C": C, "oof_auroc_train": auroc(oof, y[tr]),
              "auroc": {k: {s: auroc(v[m], yt[m]) for s, m in subsets.items()} for k, v in sig.items()},
              "gaps": {f"{u} - {v}": {s: gap(sig[u], sig[v], yt, m) for s, m in subsets.items()} for u, v in pairs}}

    # ---- B. repeated searches
    yl_tr, yl = s06.lenient_labels(steps_tr), s06.lenient_labels(steps_te)
    refit = fit_predict(F_tr, yl_tr, F_te, n_components=PCA)
    types = error_types(steps_te)
    new = np.isin(types, ["search_ok", "search_distractor"])
    every = subsets["all"]
    repeats = {
        "labels_changed": {"train": int((yl_tr != y[tr]).sum()), "target": int((yl != yt).sum())},
        "auroc": {"strict_labels_strict_probe": auroc(probe, yt), "strict_labels_consistency": auroc(cons[te], yt),
                  "lenient_labels_strict_probe": auroc(probe, yl), "lenient_labels_refit_probe": auroc(refit, yl),
                  "lenient_labels_consistency": auroc(cons[te], yl),
                  "new_paragraph_searches_probe": auroc(probe[new], yt[new]),
                  "new_paragraph_searches_consistency": auroc(cons[te][new], yt[new])},
        "gap_to_consistency": {"strict_labels": gap(probe, cons[te], yt, every),
                               "lenient_labels_strict_probe": gap(probe, cons[te], yl, every),
                               "lenient_labels_refit_probe": gap(refit, cons[te], yl, every),
                               "new_paragraph_searches": gap(probe, cons[te], yt, new)},
        "new_paragraph_searches": {"n": int(new.sum()), "n_distractor": int((types == "search_distractor").sum())}}
    return {"model": meta["model"], "split": split, "probe_readout": [pooling, layer],
            "n_questions": len(boot.ids), "n_steps": len(te), "strong_text": strong, "repeats": repeats}


def same(what, a, b, tol=1e-4):
    if abs(a - b) > tol:
        raise SystemExit(f"{what}: {a} differs from the recorded {b}")


def check_development(name, r):
    """The development scores must equal those of scripts 25 and 06."""
    dev = json.loads((ROOT / "results" / name / "strong_text_baseline.json").read_text(encoding="utf-8"))["test_auroc"]
    for k, old in [("probe", "probe"), ("text", "strong_text"), ("consistency", "consistency"),
                   ("text+probe", "strong_text+probe"), ("text+consistency", "strong_text+consistency")]:
        for s in ("all", "Search", "Finish"):
            same(f"{name} {k} {s}", r["strong_text"]["auroc"][k][s], dev[old][s])
    rows = {x["signal"]: float(x["auroc"]) for x in s16.read_csv(ROOT / "results" / name / "robust_lenient_rq1.csv")}
    same(f"{name} refit", r["repeats"]["auroc"]["lenient_labels_refit_probe"], rows["probe"])
    same(f"{name} lenient consistency", r["repeats"]["auroc"]["lenient_labels_consistency"], rows["consistency"])


def check_heldout(name, r):
    """The parts that MC1 already scored must be reproduced."""
    mc1 = json.loads((ROOT / "results" / f"{name}-final" / "main_confirmation_model.json").read_text(encoding="utf-8"))
    a = r["repeats"]["auroc"]
    same(f"{name} probe", a["strict_labels_strict_probe"], mc1["signals"]["probe_action"]["auroc"]["estimate"])
    same(f"{name} consistency", a["strict_labels_consistency"], mc1["signals"]["consistency"]["auroc"]["estimate"])
    same(f"{name} lenient probe", a["lenient_labels_strict_probe"], mc1["estimates"]["lenient"]["probe"])
    same(f"{name} lenient consistency", a["lenient_labels_consistency"], mc1["estimates"]["lenient"]["consistency"])


def show(name, r):
    print(f"== {name} ({r['split']}, {r['n_questions']} questions, {r['n_steps']} steps)")
    for k, v in r["strong_text"]["auroc"].items():
        print(f"  {k:36s} " + "  ".join(f"{s} {x:.3f}" for s, x in v.items()))
    gaps = [(k, v) for k, v in r["strong_text"]["gaps"].items()]
    for k, v in gaps:
        print(f"  {k:36s} " + "  ".join(f"{s} {x['estimate']:+.3f} [{x['ci_lo']:+.3f}, {x['ci_hi']:+.3f}]"
                                        for s, x in v.items()))
    print("  repeats:", {k: round(v, 3) for k, v in r["repeats"]["auroc"].items()}, r["repeats"]["labels_changed"],
          r["repeats"]["new_paragraph_searches"])
    for k, x in r["repeats"]["gap_to_consistency"].items():
        print(f"  probe - consistency, {k:30s} {x['estimate']:+.3f} [{x['ci_lo']:+.3f}, {x['ci_hi']:+.3f}]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="development test split only; never opens a *-final run")
    args = ap.parse_args()
    split = "test" if args.check else "final"
    out = ROOT / "results" / ("posthoc_development.json" if args.check else "posthoc_heldout.json")
    if not args.check:
        if out.exists():
            raise SystemExit(f"{s23.rel(out)} exists; the held-out questions are scored once")
        ref = ROOT / "results" / "posthoc_development.json"
        if not ref.exists() or json.loads(ref.read_text(encoding="utf-8"))["script_sha256"] != s23.sha256(__file__):
            raise SystemExit("run --check with this version of the script first")
    res = {}
    for name in MODELS:
        res[name] = analyse(name, split)
        (check_development if args.check else check_heldout)(name, res[name])
    write_json(out, {"status": "exploratory; post hoc; not part of MC1", "script_sha256": s23.sha256(__file__),
                     "n_boot": N_BOOT, "models": res})
    for name in MODELS:
        show(name, res[name])
    print("wrote", s23.rel(out))


if __name__ == "__main__":
    main()
