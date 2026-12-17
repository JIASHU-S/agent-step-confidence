"""RC4 B1 development, blind prediction, C1 and final inference on existing OR2 checkpoints."""
import argparse
import json
import os
from pathlib import Path
import sys

os.environ["HF_HUB_OFFLINE"] = os.environ["TRANSFORMERS_OFFLINE"] = "1"
import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agentconf.io import save_npz, write_json
from agentconf.openrun import DATASETS, MODELS, file_sha256, load_targets
from agentconf.or2 import b1, c1, scoring
from agentconf.or2.collection import question_path, read_question
from agentconf.or2.collector import checkpoint, folder, gpu_config, load_runtime
from agentconf.or2.frames import bundle_hash, read_frame
from agentconf.or2.registration import evaluation_manifest, freeze_info, load_freeze
from agentconf.or2.inference import Sample
from agentconf.or2.plan import (ENCODER, QUESTIONS_HASH, collection_declaration, digest, snapshot, source_hash,
                                train_manifest, validate_record)
from agentconf.textbase import HFEncoder


def run_branches(args, model, mf, universe, cfg, paths, keys, coeff, scope, frame, signature):
    if gpu_config(args.root, args.hub, cfg) != cfg:
        raise ValueError("C1 execution environment differs from collection")
    runtime = load_runtime(args.hub, cfg)
    dest = args.root / "confirmation" / model / "c1"
    test_mf = evaluation_manifest(mf, universe)
    layout, steps = frame.layout.subset(scope), frame.steps[scope]
    checks, parts = {}, {}
    # Check every dataset before producing even one evaluation outcome.
    for split in ("train", "test"):
        for ds in DATASETS:
            records, pool, gold, _ = load_targets(ds, split, mf if split == "train" else test_mf)
            settings = c1.settings(runtime, cfg["revision"], cfg["tokenizer"], mf["document_pools"][ds]["ids_sha256"])
            for record in records:
                q = record["id"]
                p = question_path(paths[split], ds, q)
                if split == "train":
                    # Every recorded greedy suffix of the first REPEAT_QUESTIONS development
                    # questions that have one, so later steps and longer histories are covered.
                    meta, _h = read_question(p, keys[split], ds, q)
                    for t in c1.repeat_states(meta):
                        check = dict(qid=q, t=t, **c1.check_repeat(runtime, meta, record, pool, settings, t))
                        if not check["matches_original"]:
                            if not (args.discrepancy or "").strip():
                                raise ValueError(f"stable repeat differs from original in {ds} {q} step {t}, "
                                                 "investigate and document cause")
                            check["explanation"] = args.discrepancy
                        checks.setdefault(ds, []).append(check)
                    if len({c["qid"] for c in checks.get(ds, [])}) == c1.REPEAT_QUESTIONS:
                        break
                    continue
                idx = np.flatnonzero((layout.dataset == ds) & (layout.question == q) & coeff.any(axis=1))
                if not len(idx):
                    continue

                def produce():
                    meta, _h = read_question(p, keys[split], ds, q)
                    for i in idx:
                        for row in c1.rollout(runtime, meta, record, pool, settings, int(steps[i]), coeff[i]):
                            yield dict(prefix=int(i), **row)

                item = c1.question_checkpoint(dest, signature, ds, q, idx, coeff, produce)
                parts.setdefault(ds, {})[q] = item["sha256"]
            if not checks.get(ds):
                raise ValueError("no replayable development suffix")
            del records, pool, gold
    return dict(checks=checks, parts=parts)


def process(args, record, mf, train, source, model, encoder, lock=None, test=None):
    cfg = lock or vars(args)
    path = folder(args.root, model, cfg["design"], cfg["temperature"])
    tconf, tk = checkpoint(path, "train", model, collection_declaration(record), cfg, QUESTIONS_HASH)
    if args.action == "b1-pilot":
        data, _ = read_frame(path, tk, train, tconf["layers"], encoder)
        out = b1.estimate(data, b1.predict(data, data, oof=True), Sample(train), masked=True)
        write_json(path / "b1-masked.json", dict(model=model, key=tk, masked=True, source=source,
                   train_files=bundle_hash(path, train, tk), **out))
        return
    evaluation = args.root / "evaluation" / model
    vconf, vk = checkpoint(evaluation, "test", model, collection_declaration(record), cfg, args.freeze_sha256)
    if any(tconf[k] != vconf[k] for k in ("tokenizer", "device", "torch", "transformers", "layers")):
        raise ValueError("development and evaluation settings differ")
    training_hash = bundle_hash(path, train, tk)
    if training_hash != lock["train_files"][model]:
        raise ValueError("frozen training data changed")
    signature = digest([model, tk, vk, training_hash, bundle_hash(evaluation, test, vk), digest(lock)])
    work = args.root / "confirmation" / model
    datafile, planfile, branchfile = work / "private.npz", work / "coverage.json", work / "branches.json"
    if args.action == "predict":
        if planfile.exists():
            raise FileExistsError("predictions already sealed")
        development, _ = read_frame(path, tk, train, tconf["layers"], encoder)
        target, _ = read_frame(evaluation, vk, test, vconf["layers"], encoder, blinded=True)
        pred, plan = scoring.predict(development, target, lock["scope"] == "first", lock["primary"], record["epsilon_u"])
        save_npz(datafile, **pred)
        write_json(planfile, dict(signature=signature, sha256=file_sha256(datafile), plan=plan))
        return
    saved = json.loads(planfile.read_bytes())
    if saved["signature"] != signature or file_sha256(datafile) != saved["sha256"]:
        raise ValueError("prediction or input integrity failure")
    with np.load(datafile, allow_pickle=False) as z:
        pred = dict(z)
    plan = saved["plan"]
    if (lock["primary"] == "Q1") != ("pair" in pred):
        raise ValueError("unexpected primary contrast")
    frame, screen = read_frame(evaluation, vk, test, vconf["layers"], encoder, blinded=args.action == "c1")
    if "scope" in pred:
        expected = frame.steps == 1 if lock["scope"] == "first" else np.ones(len(frame.steps), bool)
        if not np.array_equal(pred["scope"], expected):
            raise ValueError("different step scope")
    if args.action == "c1":
        scoring.verify_plan(frame, pred, plan, record["epsilon_u"], Sample(test))
        if not plan["run"]:
            print("C1 skipped by frozen coverage rule")
            return
        if not (work / "branches.sha256.json").exists():
            branch = run_branches(args, model, mf, test, vconf, dict(train=path, test=evaluation),
                                  dict(train=tk, test=vk), pred["coeff"], pred["scope"], frame, digest(saved))
            write_json(branchfile, dict(predictions=digest(saved), **branch))
            write_json(work / "branches.sha256.json", dict(sha256=file_sha256(branchfile)))
    branches = None
    if plan["run"]:
        if file_sha256(branchfile) != json.loads((work / "branches.sha256.json").read_bytes())["sha256"]:
            raise ValueError("C1 checkpoint changed")
        branch = json.loads(branchfile.read_bytes())
        if branch["predictions"] != digest(saved) or not c1.repeat_ok(branch["checks"]):
            raise ValueError("C1 repeat or prediction mismatch")
        branches = c1.read_parts(work / "c1", digest(saved), branch["parts"],
                                 frame.layout.subset(pred["scope"]), pred["coeff"])
    if args.action == "c1":
        print(f"Verified {len(branches)} required C1 draws")
        return
    return dict(screen=screen, signature=signature,
                **scoring.score_model(frame, pred, plan, record["epsilon_u"], branches))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=("b1-pilot", "predict", "c1", "score"))
    ap.add_argument("--record", required=True, type=Path)
    ap.add_argument("--freeze", type=Path)
    ap.add_argument("--freeze-sha256", help="Optional independent registration digest")
    ap.add_argument("--model", choices=list(MODELS))
    ap.add_argument("--design", choices=("A1", "A2"))
    ap.add_argument("--temperature", choices=(.7, 1.), type=float)
    ap.add_argument("--root", type=Path, default=ROOT / "runs/or2")
    ap.add_argument("--hub", type=Path, default=ROOT / ".cache/huggingface/hub")
    ap.add_argument("--discrepancy")
    args = ap.parse_args()
    if not __debug__ or (args.action != "score" and not args.model) or (args.action == "score" and args.model):
        ap.error("enable assertions and specify one model except for joint scoring")
    try:
        record = json.loads(args.record.read_bytes())
        validate_record(record)
    except (OSError, ValueError) as exc:
        ap.error(str(exc))
    source = source_hash()
    mf, train = train_manifest()
    lock = test = None
    if args.action == "b1-pilot":
        if args.design is None or args.temperature is None:
            ap.error("identify the training collection with --design and --temperature")
    else:
        if not args.freeze:
            ap.error("registered evaluation manifest required")
        lock, test, args.freeze_sha256 = load_freeze(args.freeze, args.root, record, mf, train,
                                                    expected=args.freeze_sha256)
    output = args.root / "confirmation/results.json"
    if output.exists():
        raise FileExistsError("already scored")
    encoder = HFEncoder(str(snapshot(args.hub, ENCODER)), None)
    with threadpool_limits(limits=1):
        if args.action == "score":
            results = {m: process(args, record, mf, train, source, m, encoder, lock, test) for m in MODELS}
            report = scoring.conclude(results, lock["primary"])
            report.update(freeze=args.freeze_sha256, registration=digest(record), source=source,
                          epsilon_q=record["epsilon_q"], epsilon_u=record["epsilon_u"],
                          design=lock["design"], scope=lock["scope"], temperature=lock["temperature"],
                          bootstrap=dict(reps=2000, seed=0))
            json.dumps(report, allow_nan=False)
            for model, row in results.items():
                for key in ("b1", "b1_tuned"):
                    if key in row:
                        b1.calibration_plot(row[key], output.parent / model / (key+"-calibration.svg"))
            write_json(output, report)
        else:
            process(args, record, mf, train, source, args.model, encoder, lock, test)


if __name__ == "__main__":
    main()
