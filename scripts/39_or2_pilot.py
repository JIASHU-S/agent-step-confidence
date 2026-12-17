"""OR2 development only. No test split, unmask option, answer rollouts or remote downloads."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(key, "1")
os.environ["HF_HUB_OFFLINE"] = os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np
import sklearn
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agentconf.io import write_json
from agentconf.openrun import DATASETS, MODELS
from agentconf.or2.collector import collect_questions, collect_split, folder, gpu_config, identity
from agentconf.or2.frames import read_frame, bundle_hash
from agentconf.or2.plan import (ENCODER, collection_declaration, digest, pilot_source_hash, snapshot, source_hash,
                                train_manifest, validate_collection, validate_record)
from agentconf.or2.review import saved_decision, review
from agentconf.or2.training import Infeasible, Pilot, assignments
from agentconf.textbase import HFEncoder, HashEncoder


def collect(args, record, mf):
    path = folder(args.root, args.model, args.design, args.temperature)
    cfg = identity(collection_declaration(record), args.model, args.design, args.temperature)
    collect_split(path, args.hub, gpu_config(args.root, args.hub, cfg), mf)


def train(path, key, universe, layers, encoder, synthetic=False, reduced=False):
    if reduced and not synthetic:
        raise ValueError("reduced fitting grid is for synthetic checks only")
    meta = dict(synthetic=synthetic, reduced_grid=reduced, masked=True, numpy=np.__version__, sklearn=sklearn.__version__,
                collection=key, scopes={})
    try:
        frame, meta["screen"] = read_frame(path, key, universe, layers, encoder)
        pilot = Pilot(frame, smoke=reduced)
    except Infeasible as exc:
        meta["scopes"] = {s: dict(infeasible=str(exc)) for s in ("all", "first")}
        return meta
    meta["prefixes"] = len(frame.steps)
    meta["fold_sha256"] = digest(sorted((str(d), str(q), int(k)) for (d, q), k in assignments(universe).items()))
    with threadpool_limits(limits=1):
        for scope in ("all", "first"):
            extra = dict(sizes=[(12, 12, 12)]) if synthetic else {}
            meta["scopes"][scope] = review(pilot, scope, **extra)
    return meta


def dry_run(args):
    from agentconf.or2.fixture import fixture

    with tempfile.TemporaryDirectory(prefix="or2-dry-") as tmp:
        path = Path(tmp)
        runtime, pool, support, records, universe = fixture(args.design)
        key = digest(["synthetic", args.design, source_hash()])
        for ds in DATASETS:
            gold = {q["id"]: support for q in records[ds]}
            collect_questions(path, key, runtime, ds, records[ds], pool, gold)
            if collect_questions(path, key, runtime, ds, records[ds], pool, gold) != len(records[ds]):
                raise RuntimeError("resume did not verify every record")
        enc = HFEncoder(str(snapshot(args.hub, ENCODER)), None) if args.minilm else HashEncoder(16)
        result = train(path, key, universe, runtime.layers, enc, synthetic=True, reduced=not args.full_grid)
        if any("infeasible" in s for s in result["scopes"].values()):
            raise RuntimeError("synthetic training did not exercise both scopes")
        result.update(design=args.design, encoder=ENCODER[0] if args.minilm else "synthetic hash",
                      resume_verified=len(universe.question))
        variant = "full" if args.full_grid else "quick"
        dest = args.root / "synthetic" / f"{args.design}-{variant}-masked.json"
        write_json(dest, result)
        print(f"Synthetic checks passed. Masked report saved to {dest}")


def verify_config(path, expected):
    config = json.loads((path / "collection.json").read_bytes())
    if any(config.get(k) != v for k, v in expected.items()):
        raise ValueError("collection record mismatch")
    return config


def fit_train(args, record, universe):
    path = folder(args.root, args.model, args.design, args.temperature)
    config = verify_config(path, identity(collection_declaration(record), args.model, args.design, args.temperature))
    encoder = HFEncoder(str(snapshot(args.hub, ENCODER)), None)
    report = train(path, digest(config), universe, config["layers"], encoder)
    report.update(encoder=ENCODER, registration=digest(record), pilot_source=pilot_source_hash(),
                  train_files=bundle_hash(path, universe, digest(config)))
    write_json(path / "masked.json", report)
    print(f"Masked review saved to {path / 'masked.json'}")


def compare(root, record):
    result = saved_decision(root, record)
    write_json(root / "train/decision.json", result)
    print(result["status"])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=ROOT / "runs/or2")
    ap.add_argument("--hub", type=Path, default=ROOT / ".cache/huggingface/hub")
    sub = ap.add_subparsers(dest="action", required=True)
    dry = sub.add_parser("dry-run")
    dry.add_argument("--minilm", action="store_true")
    dry.add_argument("--full-grid", action="store_true")
    dry.add_argument("--design", choices=("A1", "A2"), default="A1")
    preflight = sub.add_parser("preflight")
    preflight.add_argument("--models", nargs="+", choices=list(MODELS), default=list(MODELS))
    preflight.add_argument("--weights", action="store_true")
    for action in ("collect", "fit", "review"):
        cmd = sub.add_parser(action)
        cmd.add_argument("--record", type=Path, required=True)
        if action != "review":
            cmd.add_argument("--model", choices=list(MODELS), required=True)
            cmd.add_argument("--design", choices=("A1", "A2"), required=True)
            cmd.add_argument("--temperature", type=float, choices=(.7, 1.), required=True)
    args = ap.parse_args()
    if not __debug__:
        ap.error("assertions must be enabled")
    if args.action == "dry-run":
        return dry_run(args)
    if args.action == "preflight":
        for model in args.models:
            subprocess.run([sys.executable, str(ROOT / "scripts/35_or2_replay.py"), "--models", model,
                            "--hub", str(args.hub), "--out", str(args.root / "preflight"),
                            *(["--weights"] if args.weights else [])], check=True)
        return
    try:
        record = json.loads(args.record.read_bytes())
        # Collection may precede the blind repeat (RC4 amendment of 14 December 2026); fit and review may not.
        (validate_collection if args.action == "collect" else validate_record)(record)
    except (OSError, ValueError) as exc:
        ap.error(str(exc))
    if args.action == "review":
        return compare(args.root, record)
    mf, universe = train_manifest()
    if args.action == "collect":
        return collect(args, record, mf)
    return fit_train(args, record, universe)


if __name__ == "__main__":
    main()
