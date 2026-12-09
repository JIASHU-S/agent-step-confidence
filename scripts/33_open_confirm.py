"""Open-retrieval study: rehearsal on train data, freeze, and the single scoring of the test trajectories.

    python scripts/33_open_confirm.py --rehearse qwen2.5-7b    # train data only, part of it stands in for the test split
    python scripts/33_open_confirm.py --prepare qwen2.5-7b     # choices made on all train data (layer, text candidate)
    python scripts/33_open_confirm.py --freeze                 # after every model's train data, sources and --prepare
    python scripts/33_open_confirm.py                          # once, after all test trajectories are complete

The freeze writes manifests/open_retrieval/v1_frozen_inputs.json (hashes of the protocol, code, questions, train and
source data, and the choices made on train). scripts/27_open_agent.py refuses to collect the test split without it.
Scoring first runs every label-free check for all models and stops if anything is missing or changed; a model that
could not be finished must be named with --missing. Results are written only when every model has been scored.
Fine-tuning the DeBERTa text candidate needs a GPU; everything else runs on the CPU.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agentconf import openscore as sc  # noqa: E402
from agentconf.checkpoints import read_meta, run_lock  # noqa: E402
from agentconf.io import write_json  # noqa: E402
from agentconf.openquery import ROLES, TASKS, source_code_sha256, source_ids  # noqa: E402
from agentconf.openrun import (DATASETS, FROZEN, MODELS, QUESTIONS, code_sha256, file_sha256, load_manifest,  # noqa: E402
                               shard_dirs, text_sha256)
from agentconf.opentext import DEBERTA, SETTINGS, Deberta, step_ids  # noqa: E402
from agentconf.textbase import resolve_encoder  # noqa: E402

PROTOCOL = "protocols/open_retrieval_v1.md"
ENCODER = "sentence-transformers/all-MiniLM-L6-v2@1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
ANALYSIS_CODE = [f"agentconf/{m}.py" for m in ("checkpoints", "io", "metrics", "openmethods", "openquery", "openrun",
                                               "openscore", "opentext", "probes", "text", "textbase")] + ["scripts/33_open_confirm.py"]
N_BOOT = 2000
SAME = ("gpu", "torch", "transformers", "layers")  # one model's data must agree on these


def analysis_dir(args, key):
    d = args.runs / key / "analysis"
    d.mkdir(parents=True, exist_ok=True)
    return d


def text_model(args, key):
    if args.no_deberta:
        return None
    cache = analysis_dir(args, key) / "deberta"
    cache.mkdir(exist_ok=True)
    return lambda steps, questions: Deberta(step_ids(steps, questions), cache)


def expected_meta(key):
    repo, revision = MODELS[key]
    return {"model": repo, "revision": revision, "load_4bit": False, "dtype": "bfloat16", "limit": None,
            "questions_sha256": text_sha256(QUESTIONS)}


def first_meta(path):
    return read_meta(shard_dirs(path)[0] / "meta.json")


def check_targets(args, key, split, manifest, same):
    want = {**expected_meta(key), "split": split, "k_samples": 10, "temperature": 0.7, "max_steps": 8,
            "collection_code_sha256": code_sha256(), **same}
    return [p for d in DATASETS for p in sc.check_run(args.runs / key / f"{d}-{split}", manifest["splits"][d][split],
                                                      {**want, "dataset": d})]


def check_sources(args, key, roles, manifest, same):
    want, root = {**expected_meta(key), **same}, args.runs / key
    problems = []
    for role in roles:
        problems += sc.check_source(root / f"source-query-{role}", source_ids(role, manifest), TASKS,
                                    {**want, "source": "query", "role": role, "collection_code_sha256": source_code_sha256()})
    trivia = root / "source-trivia"
    ids = read_meta(trivia / "meta.json")["ids"] if (trivia / "meta.json").exists() else []
    return problems + sc.check_source(trivia, ids, ["ans"], {**want, "source": "trivia", "collection_code_sha256": code_sha256()})


def source_counts(args, key):
    root = args.runs / key
    return {r: read_meta(root / f"source-query-{r}" / "counts.json") for r in ROLES[1:]
            if (root / f"source-query-{r}" / "counts.json").exists()}


def load_sources(args, key, roles):
    root = args.runs / key
    return (sc.load_source([root / f"source-query-{r}" for r in roles], TASKS), sc.load_source([root / "source-trivia"], ["ans"]))


def stop_if(problems, what):
    if problems:
        raise SystemExit(f"{what}; fix these first:\n  " + "\n  ".join(problems))


def load_split(args, key, split):
    return {d: sc.load_run(args.runs / key / f"{d}-{split}", d) for d in DATASETS}


def show(o):
    for k, v in {**o["primary"], **o["secondary"]}.items():
        if v:
            span = "no interval" if v["lo"] is None else f"[{v['lo']:+.3f}, {v['hi']:+.3f}]"
            print(f"  {k}: {v['estimate']:+.3f} {span} ({v['level']:.2%})")


def rehearse(args, key):
    """Full scoring code on train data. The estimates describe train questions only and decide nothing."""
    manifest = load_manifest()
    stop_if(check_targets(args, key, "train", manifest, {}), "cannot rehearse")
    parts = {d: sc.rehearsal_split(r) for d, r in load_split(args, key, "train").items()}
    counts, sources = source_counts(args, key), (None, None)
    if "main" in counts:
        roles = [r for r in ROLES[1:] if r in counts]
        stop_if(check_sources(args, key, roles, manifest, {}), "cannot rehearse")
        sources = load_sources(args, key, roles)
    out = sc.score_model({d: p[0] for d, p in parts.items()}, {d: p[1] for d, p in parts.items()}, *sources,
                         resolve_encoder(ENCODER), text_model(args, key), args.n_boot, transfer=not args.no_transfer)
    out["status"] = "rehearsal on train questions; not a result"
    name = "rehearsal.json" if not args.no_deberta else "rehearsal_no_deberta.json"
    write_json(analysis_dir(args, key) / name, out)
    show(out)


def prepare(args, key):
    """Choices made on all train data, and the fine-tuned fits behind them."""
    stop_if(check_targets(args, key, "train", load_manifest(), {}), "cannot prepare")
    data = {d: sc.digest(args.runs / key / f"{d}-train") for d in DATASETS}
    choices = sc.train_choices(load_split(args, key, "train"), resolve_encoder(ENCODER), text_model(args, key))
    write_json(analysis_dir(args, key) / "train_choices.json", {"train": data, "analysis_code_sha256": code_sha256(ANALYSIS_CODE),
                                                                "choices": choices})


def freeze(args):
    if FROZEN.exists():
        raise SystemExit(f"{FROZEN.relative_to(ROOT)} exists: the protocol is already frozen")
    if args.no_deberta or args.n_boot != N_BOOT:
        raise SystemExit("the freeze uses the registered settings")
    if started := [str(p) for p in args.runs.glob("*/*-test*")]:
        raise SystemExit(f"test trajectories exist, so this would not be a pre-registration: {started}")
    manifest, problems, models = load_manifest(), [], {}
    counts = {k: source_counts(args, k) for k in MODELS}
    if lacking := [k for k, c in counts.items() if "main" not in c]:
        raise SystemExit(f"no source items yet for {lacking}")
    roles = sc.required_roles(counts)
    analysis = code_sha256(ANALYSIS_CODE)
    for key in MODELS:
        root = args.runs / key
        if not (root / "analysis/train_choices.json").exists():
            problems.append(f"{key}: run --prepare {key} first")
            continue
        try:
            same = {k: first_meta(root / f"{DATASETS[0]}-train")[k] for k in SAME}
        except FileNotFoundError as e:
            problems.append(str(e))
            continue
        found = check_targets(args, key, "train", manifest, same) + check_sources(args, key, roles, manifest, same)
        if found:
            problems += found
            continue
        if extra := set(counts[key]) - set(roles):
            problems.append(f"{key}: source batches {sorted(extra)} were collected although the rule does not ask for them")
        done = read_meta(root / "analysis/train_choices.json")
        train = {d: sc.digest(root / f"{d}-train") for d in DATASETS}
        if done["train"] != train or done["analysis_code_sha256"] != analysis:
            problems.append(f"{key}: the train data or analysis code changed after --prepare; run it again")
        models[key] = {"model": MODELS[key][0], "revision": MODELS[key][1], "environment": same, "train": train,
                       "sources": {n: sc.digest(root / n) for n in [f"source-query-{r}" for r in roles] + ["source-trivia"]},
                       "smaller_class": sc.minority([counts[key][r] for r in roles]), "choices": done["choices"]}
    stop_if(problems, "not freezing")
    write_json(FROZEN, {
        "protocol": {"path": PROTOCOL, "sha256": text_sha256(ROOT / PROTOCOL)}, "collection_code_sha256": code_sha256(),
        "questions_sha256": text_sha256(QUESTIONS), "source_code_sha256": source_code_sha256(), "source_roles": roles,
        "analysis_code_sha256": analysis, "analysis_code": {f: text_sha256(ROOT / f) for f in ANALYSIS_CODE},
        "scoring": {"n_boot": N_BOOT, "level": sc.LEVEL, "margin": sc.MARGIN, "datasets": list(DATASETS),
                    "p3_datasets": list(sc.P3_DATASETS), "text_encoder": ENCODER, "deberta": DEBERTA, "deberta_settings": SETTINGS},
        "test_questions": {d: len(manifest["splits"][d]["test"]) for d in DATASETS}, "models": models})
    print(f"frozen -> {FROZEN.relative_to(ROOT)}\nCommit and push it with the protocol and the code before collecting any test trajectory.")


def confirm(args):
    if not FROZEN.exists():
        raise SystemExit("the protocol is not frozen")
    if args.no_deberta or args.n_boot != N_BOOT or args.no_transfer:
        raise SystemExit("the scoring settings were fixed at the freeze")
    fz, frozen_hash = read_meta(FROZEN), file_sha256(FROZEN)
    if args.out.exists():
        raise SystemExit(f"{args.out} exists: the test split is scored once")
    manifest, models = load_manifest(), [k for k in fz["models"] if k not in args.missing]
    now = {"collection_code_sha256": code_sha256(), "questions_sha256": text_sha256(QUESTIONS),
           "source_code_sha256": source_code_sha256(), "analysis_code_sha256": code_sha256(ANALYSIS_CODE)}
    problems = [f"{k} differs from the freeze" for k, v in now.items() if fz[k] != v]
    if text_sha256(ROOT / PROTOCOL) != fz["protocol"]["sha256"]:
        problems.append("the protocol text differs from the freeze")
    for key in models:
        f, root = fz["models"][key], args.runs / key
        for name, h in {**{f"{d}-train": v for d, v in f["train"].items()}, **f["sources"]}.items():
            if not (root / name).exists() or sc.digest(root / name) != h:
                problems.append(f"{key}: {name} differs from the freeze")
        problems += check_targets(args, key, "test", manifest, f["environment"])
    stop_if(problems, "not scoring")

    encoder, per_model = resolve_encoder(ENCODER), {}
    for key in models:
        print(f"scoring {key}", flush=True)
        matched, trivia = load_sources(args, key, fz["source_roles"])
        o = sc.score_model(load_split(args, key, "train"), load_split(args, key, "test"), matched, trivia, encoder,
                           text_model(args, key), N_BOOT, frozen=fz["models"][key]["choices"])
        o["test_data"] = {d: sc.digest(args.runs / key / f"{d}-test") for d in DATASETS}
        per_model[key] = o
    flags, decision = sc.decide(per_model, list(fz["models"]))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, {"protocol": fz["protocol"], "frozen_sha256": frozen_hash, "missing_models": args.missing,
                          "decision": decision, "flags": flags, "models": per_model})
    for key, o in per_model.items():
        print(key, flags[key])
        show(o)
    print(json.dumps(decision, indent=1))


def main():
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--rehearse", choices=list(MODELS))
    mode.add_argument("--prepare", choices=list(MODELS))
    mode.add_argument("--freeze", action="store_true")
    ap.add_argument("--missing", nargs="*", default=[], choices=list(MODELS), help="models whose test collection was given up")
    ap.add_argument("--runs", type=Path, default=ROOT / "runs/open")
    ap.add_argument("--out", type=Path, default=ROOT / "results/open_retrieval_confirmation.json")
    ap.add_argument("--n-boot", type=int, default=N_BOOT, help="rehearsal only")
    ap.add_argument("--no-deberta", action="store_true", help="rehearsal only: leave out the fine-tuned text candidate")
    ap.add_argument("--no-transfer", action="store_true", help="rehearsal only: leave out the cross-dataset analysis")
    args = ap.parse_args()
    with run_lock(args.runs):
        if args.rehearse:
            rehearse(args, args.rehearse)
        elif args.prepare:
            if args.no_deberta:
                ap.error("--prepare uses the registered settings")
            prepare(args, args.prepare)
        elif args.freeze:
            freeze(args)
        else:
            confirm(args)


if __name__ == "__main__":
    main()
