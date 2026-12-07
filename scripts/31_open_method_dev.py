"""Check the probe and text baseline of the open-retrieval study on the old development runs. CPU, exploratory.

    python scripts/31_open_method_dev.py --run runs/qwen7b

Nested question-grouped 5-fold CV over all 900 development questions (train and test splits together): every choice
(layer, feature set, regularisation, stacking weights) is made inside the outer training folds. The held-out questions
are refused. The old environment listed ten titles in the prompt; as in the new study, the text baseline does not use
that list. The recipe was designed after the development and held-out results were known, so these numbers support the
choice of method and confirm nothing. Output: results/<run name>/open_method_dev.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agentconf.errtypes import error_types  # noqa: E402
from agentconf.io import write_json  # noqa: E402
from agentconf.metrics import auroc  # noqa: E402
from agentconf.openmethods import (context_embeddings, labels, logit, probe_families, select, stack,  # noqa: E402
                                   text_families, text_table)
from agentconf.probes import fit_predict, oof_scores  # noqa: E402
from agentconf.runs import load_features, load_run  # noqa: E402
from agentconf.textbase import contexts, resolve_encoder  # noqa: E402


def pca_probe(mean, last, layers, y, groups, tr, te):
    """The registered MC1 recipe: one read-out, PCA 64, all steps together; read-out chosen out of fold."""
    best = None
    for pooling, F in (("mean", mean), ("last", last)):
        for j, layer in enumerate(layers):
            oof = oof_scores(F[tr, j], y[tr], groups[tr])
            a = auroc(oof, y[tr])
            if best is None or a > best[0]:
                best = (a, f"{pooling}{layer}", oof, F[:, j])
    return {"selected": best[1], "oof": best[2], "pred": fit_predict(best[3][tr], y[tr], best[3][te])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()
    meta, episodes, steps = load_run(args.run)
    if {s["split"] for s in steps} != {"train", "test"}:
        raise SystemExit(f"{args.run} is not a development run")
    etypes = error_types(steps)
    for s, e in zip(steps, etypes):
        s["etype"] = e
    kind, y, cls = labels(steps, etypes)
    groups = np.array([s["qid"] for s in steps])
    questions = {e["qid"]: e["question"] for e in episodes}
    ctx = contexts(steps, questions)
    frozen = json.loads((ROOT / "manifests/main_confirmation/v1_frozen_inputs.json").read_text(encoding="utf-8"))
    emb = context_embeddings(ctx, resolve_encoder(frozen["scoring"]["text_encoder"]))
    tab = text_table(steps, questions)
    mean, last = (load_features(args.run, steps, p) for p in ("mean", "last"))
    cons = np.array([np.nan if s["consistency"] is None else s["consistency"] for s in steps], float)

    score, picks = {}, []
    for fold, (tr, te) in enumerate(GroupKFold(5).split(y, y, groups)):
        c = np.nan_to_num(cons, nan=np.nanmedian(cons[tr]))
        text = select(text_families(tab, ctx, emb), kind, y, cls, groups, tr, te)
        probe = select(probe_families(mean, last, meta["layers"]), kind, y, cls, groups, tr, te)
        old = pca_probe(mean, last, meta["layers"], y, groups, tr, te)
        picks.append({"text": text["selected"], "probe": probe["selected"], "pca_probe": old["selected"],
                      "text_oof": {k: v["oof_auroc"] for k, v in text["candidates"].items()}})
        print(args.run.name, "fold", fold, {k: picks[-1][k] for k in ("text", "probe", "pca_probe")}, flush=True)
        cols = {"text": (logit(text["oof"]), logit(text["pred"])), "probe": (logit(probe["oof"]), logit(probe["pred"])),
                "pca_probe": (logit(old["oof"]), logit(old["pred"])), "cons": (c[tr], c[te])}
        new = {"text": text["pred"], "probe": probe["pred"], "pca_probe": old["pred"], "cons": c[te],
               "probe|new": probe["cond"], "text|new": text["cond"]}
        for names in (("text", "cons"), ("text", "probe"), ("text", "pca_probe"), ("text", "probe", "cons")):
            new["+".join(names)] = stack([cols[n][0] for n in names], y[tr], [cols[n][1] for n in names],
                                         kind[tr], kind[te])
        for k, v in new.items():
            score.setdefault(k, np.full(len(y), np.nan))[te] = v

    subsets = {"all": np.ones(len(y), bool), "Search": kind == "Search", "Finish": kind == "Finish",
               "new_paragraph": np.isin(etypes, ["search_ok", "search_distractor"])}
    ids = np.unique(groups)
    members = [np.flatnonzero(groups == q) for q in ids]
    rng = np.random.default_rng(0)
    boots = [np.concatenate([members[i] for i in rng.integers(0, len(ids), len(ids))]) for _ in range(args.n_boot)]

    def contrast(u, v, m):
        d = [auroc(score[u][i], y[i]) - auroc(score[v][i], y[i]) for i in (b[m[b]] for b in boots)]
        return {"diff": auroc(score[u][m], y[m]) - auroc(score[v][m], y[m]),
                "ci95": np.nanpercentile(d, [2.5, 97.5]).tolist()}

    every = [("probe", "pca_probe"), ("probe", "text"), ("text+cons", "text"), ("text+probe", "text"),
             ("text+pca_probe", "text+cons"), ("text+probe", "text+cons"), ("text+probe+cons", "text+cons")]
    result = {
        "status": "exploratory; development questions only; supports the choice of method in OR1",
        "model": meta["model"], "n_questions": len(ids), "n_steps": len(y), "n_boot": args.n_boot, "choices": picks,
        "auroc": {k: {s: auroc(v[m], y[m]) for s, m in subsets.items() if np.isfinite(v[m]).all()}
                  for k, v in score.items()},
        "contrasts": {f"{u} - {v}": {s: contrast(u, v, m) for s, m in subsets.items()} for u, v in every}}
    result["contrasts"]["new paragraph, given new: probe - text"] = contrast("probe|new", "text|new", subsets["new_paragraph"])
    result["contrasts"]["new paragraph, given new: probe - cons"] = contrast("probe|new", "cons", subsets["new_paragraph"])
    write_json(ROOT / "results" / args.run.name / "open_method_dev.json", result)
    print(json.dumps({k: result[k] for k in ("auroc", "contrasts")}, indent=1))


if __name__ == "__main__":
    main()
