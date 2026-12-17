"""Create or independently verify the RC4 Section 8 execution manifest. No model inference."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agentconf.or2.plan import train_manifest, validate_record
from agentconf.or2.registration import build, freeze_info, load_freeze, publish


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=ROOT / "runs/or2")
    parser.add_argument("--out", type=Path, required=True, help="Immutable FREEZE JSON path")
    parser.add_argument("--freeze-sha256", help="Check against the independently archived digest")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--registration", type=Path)
    group.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    try:
        if not __debug__:
            raise ValueError("enable assertions")
        if not args.verify and (args.out.exists() or args.freeze_sha256):
            raise ValueError("use --verify to check an existing freeze")
        record = json.loads(args.record.read_bytes())
        validate_record(record)
        mf, train = train_manifest()
        if args.verify:
            lock, _, sha = load_freeze(args.out, args.root, record, mf, train,
                                       expected=args.freeze_sha256, check_files=True)
        else:
            if (args.root / "evaluation").exists() or (args.root / "confirmation").exists():
                raise ValueError("cannot register after evaluation has started")
            declaration = json.loads(args.registration.read_bytes())
            lock = build(args.root, record, mf, train, declaration)
            freeze_info(lock, mf, record, lock["source"])
            sha = publish(args.out, lock)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(dict(freeze_sha256_lf=sha, primary=lock["primary"], counts=lock["counts"],
                          verified=args.verify)))


if __name__ == "__main__":
    main()
