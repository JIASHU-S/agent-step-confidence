"""Collect only the test questions in a separately registered and reproduced OR2 freeze."""
import argparse
import json
import os
from pathlib import Path
import sys

os.environ["HF_HUB_OFFLINE"] = os.environ["TRANSFORMERS_OFFLINE"] = "1"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agentconf.openrun import MODELS
from agentconf.or2.collector import checkpoint, collect_split, folder, gpu_config, identity
from agentconf.or2.frames import bundle_hash
from agentconf.or2.plan import QUESTIONS_HASH, collection_declaration, digest, train_manifest, validate_record
from agentconf.or2.registration import evaluation_manifest, load_freeze


def collect(args):
    record = json.loads(args.record.read_bytes())
    validate_record(record)
    mf, train = train_manifest()
    lock, test, sha = load_freeze(args.freeze, args.root, record, mf, train, expected=args.freeze_sha256)
    name = args.model
    if (args.root / "confirmation" / name / "coverage.json").exists() or (
            args.root / "confirmation/results.json").exists():
        raise ValueError("evaluation predictions already sealed")
    path = folder(args.root, name, lock["design"], lock["temperature"])
    tconf, tk = checkpoint(path, "train", name, collection_declaration(record), lock, QUESTIONS_HASH)
    if bundle_hash(path, train, tk) != lock["train_files"][name]:
        raise ValueError("training inputs differ from the freeze")
    cfg = identity(collection_declaration(record), name, lock["design"], lock["temperature"], split="test", questions=sha)
    cfg = gpu_config(args.root, args.hub, cfg)
    if cfg != dict(tconf, split="test", questions=sha):
        raise ValueError("test and training collection settings differ")
    dest = args.root / "evaluation" / name
    collect_split(dest, args.hub, cfg, evaluation_manifest(mf, test))
    print(f"{name} complete, verified checkpoint digest {bundle_hash(dest, test, digest(cfg))}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", type=Path, required=True)
    parser.add_argument("--freeze", type=Path, required=True)
    parser.add_argument("--freeze-sha256", required=True, help="LF digest from the registration archive")
    parser.add_argument("--model", choices=list(MODELS), required=True)
    parser.add_argument("--root", type=Path, default=ROOT / "runs/or2")
    parser.add_argument("--hub", type=Path, default=ROOT / ".cache/huggingface/hub")
    args = parser.parse_args()
    if not __debug__:
        parser.error("enable assertions")
    try:
        collect(args)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
