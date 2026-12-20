"""OR2 operating controls. The frozen R4 entry points own all research computation."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import runpy
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from agentconf.openrun import DATASETS, MODELS, file_sha256, load_records
from agentconf.openpool import Pool
from agentconf.or2.collection import complete, question_path
from agentconf.or2.collector import folder, gpu_config, identity
from agentconf.or2.frames import bundle_hash
from agentconf.or2.plan import (analysis_source_hash, collection_declaration, digest,
                                train_manifest, validate_record)
from agentconf.or2.registration import load_freeze

COMMIT = "9d334cce24a0327ba6b0392cd7faa2552323ca8b"
SHA = "944cc90851675f0521e0c3a211cdc9ad5d98089f76c49872d580f5bfc2fc2eb7"
LOCK = ROOT / "manifests/open_retrieval/or2_freeze.2026-12-18.json"
RECORD = ROOT / "configs/or2/pilot_record.2026-12-17.json"
PILOT = ROOT / "results/or2_r4_checks/masked_A1_07_2026-12-17"
META = ROOT / "results/or2_r4_checks/registration_2026-12-18/reproducibility.json"
RUN = ROOT / "runs/or2_r4"
OLD = Path("/root/autodl-tmp/or2-d86f9f1")
HUB = Path("/root/autodl-tmp/huggingface/hub")
SECONDARY = Path("/root/or2-eval-9d334cc/evaluation")
ORDER = ("qwen2.5-7b", "llama3.1-8b", "qwen3-8b")
GIB = 1024**3
PROGRESS = re.compile(r"(?:hotpot|musique|2wiki) (?:[0-9]{1,3}/400|complete, [0-9]{1,3} existing records verified)")


class Stop(RuntimeError):
    pass


def need(ok, message):
    if not ok:
        raise Stop(message)


def read(path):
    return json.loads(path.read_bytes())


def release():
    need((ROOT / "COMMIT").read_text().strip() == COMMIT, "wrong Git revision")
    for line in (ROOT / "RELEASE.sha256").read_text().splitlines():
        h, name = line.split("  ", 1)
        file = ROOT / name
        need(file.resolve() == file and file.is_file() and file_sha256(file) == h,
             "release checksum mismatch: " + name)
    need(file_sha256(LOCK) == SHA, "freeze checksum mismatch")
    lock = read(LOCK)
    record = read(RECORD)
    validate_record(record)
    need(lock["source"] == analysis_source_hash() and lock["record"] == digest(record), "source or record differs")
    need((lock["primary"], lock["design"], lock["scope"], lock["temperature"], lock["counts"]) ==
         ("Q1", "A1", "all", 0.7, [400, 400, 400]), "unexpected study design")
    need(tuple(MODELS) == ORDER, "unexpected model list")
    need(lock["declaration"] == read(ROOT / "configs/or2/registration.2026-12-18.json"), "registration differs")
    return lock, record


def link_once(src, dst):
    src = src.resolve(strict=True)
    if dst.is_symlink() or dst.exists():
        need(dst.resolve(strict=True) == src, "unexpected existing link or directory: " + dst.name)
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.symlink_to(src, target_is_directory=src.is_dir())


def copy_once(src, dst):
    need(not dst.is_symlink(), "unexpected symlink for copied evidence")
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        with dst.open("xb") as out:
            out.write(src.read_bytes())
    need(file_sha256(dst) == file_sha256(src), "existing masked evidence differs")


def setup(root, previous, data_roots, lock):
    # Stage only metadata and links. Never add a file to the old training tree.
    need(not root.resolve().is_relative_to(previous.resolve()), "use a separate run root")
    inputs = []
    for label, spec in read(META)["data_files"].items():
        rel = Path(spec["local_path"]).relative_to("data")
        paths = [base / rel for base in data_roots]
        src = next((p for p in paths if p.is_file() and file_sha256(p) == spec["sha256"]), None)
        need(src is not None, "missing or mismatched data: " + label)
        inputs.append((src, ROOT / "data" / rel))
    for model in ORDER:
        old = folder(previous, model, "A1", 0.7)
        need(digest(read(old / "collection.json")) == lock["train_keys"][model], model + " training key mismatch")
        for ds in DATASETS:
            need((old / ds).is_dir(), model + " missing training directory")
    for src, dst in inputs:
        link_once(src, dst)
    for model in ORDER:
        old = folder(previous, model, "A1", 0.7)
        new = folder(root, model, "A1", 0.7)
        for name in (*DATASETS, "collection.json"):
            link_once(old / name, new / name)
        for name in ("masked.json", "b1-masked.json"):
            copy_once(PILOT / model / name, new / name)
    copy_once(PILOT / "decision.json", root / "train/decision.json")


# The pinned NumPy builds produce different last bits in the TF-IDF audit.
# Bind both full reports. No tolerance applies to IDs, groups, cutoffs or decisions.
LINUX_AUDIT = "0e4073e045f3ac3e5bf3685d6225a52266b67c56d171f08c5d291134800989b8"


def audit_report(expected, actual, annex):
    need(digest(expected) == annex["audit_digest"], "registered audit changed")
    need(actual["selection_digest"] == annex["selection_digest"] and
         actual["historical_gold_title_checks"] == annex["historical_gold_title_checks"] and
         actual["historical_sources_sha256_lf"] == annex["historical_sources_sha256_lf"],
         "historical selections or inputs changed")
    if expected == actual and digest(actual) == annex["audit_digest"]:
        return 0
    need(sys.platform == "linux" and digest(actual) == LINUX_AUDIT, "unrecognized audit digest")
    # Compare a copy, retaining the raw Linux report for independent verification.
    checked = json.loads(json.dumps(actual))
    count = 0
    for ds, comparisons in expected["comparisons"].items():
        for name, fields in comparisons.items():
            saved = fields["maximum_cosine"]
            row = checked["comparisons"][ds][name]
            value = row["maximum_cosine"]
            if value != saved:
                need(math.isfinite(value) and abs(value - saved) <= 4 * math.ulp(saved)
                     and max(saved, value) < expected["near_cutoff"] - expected["near_tolerance"],
                     "unexpected cosine or near-duplicate boundary")
                count += 1
                row["maximum_cosine"] = saved
    need(count == 26 and digest(checked) == annex["audit_digest"] and checked == expected,
         "non-numerical audit change")
    return count


def verify_history(lock):
    annex = lock["declaration"]["overlap_audit"]
    verifier = ROOT / annex["verifier"]
    saved = ROOT / annex["path"]
    need(file_sha256(verifier) == annex["verifier_sha256_lf"] and file_sha256(saved) == annex["sha256_lf"],
         "audit evidence or source changed")
    # load_freeze has already reconstructed the full registered selection. Independently
    # recompute the audit with the original script's aggregate-report mode on Linux.
    argv = [] if sys.platform == "linux" else [str(LOCK)]
    r = subprocess.run([sys.executable, "-B", str(verifier), *argv], cwd=ROOT, capture_output=True)
    need(r.returncode == 0, "historical overlap computation failed")
    actual = json.loads(r.stdout)
    count = audit_report(read(saved), actual, annex)
    print("Historical audit", digest(actual), "bounded maximum_cosine differences:", count, flush=True)


def verify(root, lock, record, check_pools=False):
    mf, train = train_manifest()
    result, universe, h = load_freeze(LOCK, root, record, mf, train, expected=SHA, check_files=True)
    need(h == SHA and result == lock, "freeze verification failed")
    print("Verified freeze, 3,600 training checkpoints and 1,200 evaluation IDs.", flush=True)
    for model in ORDER:
        path = folder(root, model, "A1", .7)
        for name in ("masked.json", "b1-masked.json"):
            need(read(path / name) == read(PILOT / model / name), "masked report mismatch")
    verify_history(lock)
    print("Verified independent grouping, historical draws and overlap audit.", flush=True)
    if check_pools:
        for ds in DATASETS:
            rows = load_records(ds, mf)
            ids = set(r["id"] for r in rows)
            need(len(ids) == len(rows) and set(lock["questions"][ds]) <= ids, ds + " question ID mismatch")
            pool = Pool(p for row in rows for p in row["paragraphs"])
            h = hashlib.sha256("\n".join(pool.ids).encode()).hexdigest()
            need(h == mf["document_pools"][ds]["ids_sha256"], ds + " document pool mismatch")
            print(ds, len(pool), "paragraph IDs, pool hash verified", flush=True)
            del pool, rows
    return universe


def expected_config(root, model, lock, record):
    cfg = read(folder(root, model, "A1", 0.7) / "collection.json")
    need(digest(cfg) == lock["train_keys"][model], model + " training identity mismatch")
    test = dict(cfg, split="test", questions=SHA)
    spec = identity(collection_declaration(record), model, "A1", 0.7, split="test", questions=SHA)
    need(all(test[k] == v for k,v in spec.items()), model + " test identity mismatch")
    return test


def inventory(path, cfg, questions):
    """Check opaque files and completion markers, without opening any trajectory."""
    meta = path / "collection.json"
    if meta.exists():
        need(read(meta) == cfg, "evaluation configuration changed")
    total = partial = 0
    for ds in DATASETS:
        planned = {question_path(path, ds, q) for q in questions[ds]}
        raw = set((path / ds).glob("*.npz"))
        markers = {p.with_suffix(".npz") for p in (path / ds).glob("*.json")}
        need((raw | markers) <= planned, "unexpected evaluation file")
        need(not raw and not markers or meta.is_file(), "missing evaluation configuration")
        need(markers <= raw, "marker without checkpoint")
        for item in markers:
            need(complete(item, digest(cfg)), "corrupt evaluation file")
        total += len(markers)
        partial += len(raw - markers)
    return total, partial


def status(root, lock, record):
    result = {}
    for model in ORDER:
        cfg = expected_config(root, model, lock, record)
        done, partial = inventory(root / "evaluation" / model, cfg, lock["questions"])
        result[model] = done
        print(model, f"{done}/1200 verified, {partial} pending marker", flush=True)
    return result

def destination(root, model):
    return root / "evaluation" / model if model == ORDER[0] else SECONDARY / model


def space_plan(root, completed):
    # Use actual per-model training bytes as an estimate and pool allowances by device.
    volumes = {}
    for model in ORDER:
        dest = destination(root, model)
        base = next(p for p in (dest, *dest.parents) if p.is_dir())
        device = base.stat().st_dev
        train = folder(root, model, "A1", .7)
        train_size = sum(f.stat().st_size for ds in DATASETS for f in (train / ds).glob("*.npz"))
        need(train_size > 0, model + " training data absent")
        expected = train_size * (1200 - completed[model]) / 1200
        entry = volumes.setdefault(device, [base, 0.0])
        entry[1] += expected
    for path, expected in volumes.values():
        free = shutil.disk_usage(path).free
        target = expected * 1.25 + 2 * GIB
        print(f"Storage {path}: {free/GIB:.2f} GiB free, {target/GIB:.2f} GiB planned including reserve")
        need(not expected or free >= target, "insufficient space for planned volume")


def check_gpu(root, lock, record, fresh, fd):
    # Reuse the original dependency/snapshot checks, never the training launcher.
    helpers = runpy.run_path(str(ROOT / "scripts/45_or2_before_repeat.py"))
    failures = helpers["environment"]()
    need(not failures, "server pin mismatch: " + ", ".join(failures))
    import torch
    need(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "BF16 CUDA unavailable")
    for model in ORDER:
        cfg = expected_config(root, model, lock, record)
        need(torch.cuda.get_device_name(0) == cfg["device"], "unexpected GPU")
        helpers["weights"](HUB, MODELS[model])
    for model in ORDER:
        if fresh:
            cmd = [sys.executable, "-B", "scripts/39_or2_pilot.py", "--root", str(root),
                   "--hub", str(HUB), "preflight", "--models", model, "--weights"]
            need(subprocess.run(cmd, cwd=ROOT, capture_output=True, pass_fds=(fd,)).returncode == 0,
                 model + " synthetic BF16 replay failed")
        spec = identity(collection_declaration(record), model, "A1", 0.7, split="test", questions=SHA)
        need(gpu_config(root, HUB, spec) == expected_config(root, model, lock, record), model + " GPU config drift")
        print(model, "verified BF16 replay and exact collection settings", flush=True)


@contextmanager
def writer(root):
    import fcntl
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".evaluation.lock").open("a") as fh:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise Stop("another launcher holds the lock") from None
        yield fh.fileno()


def collect_model(root, model, fd):
    path = destination(root, model)
    path.mkdir(parents=True, exist_ok=True)
    if model != ORDER[0]:
        link_once(path, root / "evaluation" / model)
    else:
        need(path.resolve() == path, "unexpected primary output link")
    command = [sys.executable, "-B", "-u", "scripts/43_or2_collect_test.py", "--root", str(root),
               "--hub", str(HUB), "--record", str(RECORD), "--freeze", str(LOCK),
               "--freeze-sha256", SHA, "--model", model]
    with subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, errors="replace", pass_fds=(fd,)) as child:
        try:
            for line in child.stdout:
                msg = line.rstrip()
                if PROGRESS.fullmatch(msg):
                    print(datetime.now(timezone.utc).isoformat(timespec="seconds"), model, msg, flush=True)
                    need(shutil.disk_usage(path).free >= 2*GIB, "disk reserve reached, stop and resume later")
            need(child.wait() == 0, model + " collector failed; verify inputs and retry only after diagnosis")
        except BaseException:
            if child.poll() is None:
                child.terminate()
            raise


def collect(root, lock, record, universe, done, fd):
    need(not (root / "confirmation").exists(), "prediction stage already present")
    hashes = {}
    for model in ORDER:
        dest = destination(root, model)
        current = root / "evaluation" / model
        if current.exists() or current.is_symlink():
            need(current.resolve(strict=True) == dest, model + " incorrect storage location")
        if done[model] < 1200:
            space_plan(root, done)
            collect_model(root, model, fd)
        cfg = expected_config(root, model, lock, record)
        need(inventory(current, cfg, lock["questions"]) == (1200, 0), "incomplete evaluation")
        hashes[model] = bundle_hash(current, universe, digest(cfg))
        done[model] = 1200
        print(model, "1,200 verified, bundle SHA-256", hashes[model], flush=True)
    from agentconf.io import write_json
    out = root / "evaluation-receipt.json"
    receipt = dict(commit=COMMIT, freeze=SHA, counts=done, bundle_hashes=hashes)
    if out.exists():
        need(read(out) == receipt, "a previous completion receipt differs")
    else:
        write_json(out, receipt)
    print("All 3,600 checkpoints verified. Stopped before prediction, rollouts and scoring.")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["status", "verify", "prepare", "preflight", "collect"])
    ap.add_argument("--root", type=Path, help="Read-only check of an existing local run root")
    args = ap.parse_args()
    need(__debug__, "assertions required")
    lock, record = release()
    if args.action in ("status", "verify"):
        root = (args.root or RUN).resolve()
        if args.action == "verify":
            verify(root, lock, record, check_pools=True)
        status(root, lock, record)
        return
    need(args.root is None, "only read-only commands accept --root")
    need(sys.platform == "linux" and ROOT == Path("/root/autodl-tmp/or2-eval-9d334cc"), "wrong target directory")
    need(RUN.resolve() == RUN and not (RUN / "evaluation").is_symlink(), "wrong run root")
    with writer(RUN) as fd:
        if args.action == "prepare":
            setup(RUN, OLD / "runs", [OLD / "or2-pilot/data", ROOT / "fallback/data"], lock)
        universe = verify(RUN, lock, record, check_pools=args.action == "prepare")
        done = status(RUN, lock, record)
        space_plan(RUN, done)
        if args.action == "prepare":
            print("Input checks passed. No GPU preflight or test collection started.")
            return
        check_gpu(RUN, lock, record, fresh=args.action == "preflight", fd=fd)
        if args.action == "collect":
            collect(RUN, lock, record, universe, done, fd)


if __name__ == "__main__":
    os.umask(0o077)
    try:
        main()
    except Stop as exc:
        sys.exit(str(exc))
    except (OSError, ValueError, KeyError, TypeError, AssertionError) as exc:
        sys.exit(type(exc).__name__ + ": validation failed. Check the pinned inputs without displaying item content.")
