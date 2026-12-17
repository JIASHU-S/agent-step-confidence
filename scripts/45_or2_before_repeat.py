"""Run only the RC4 Amendment 1 pre-repeat A1/0.7 sequence on the offline R4 server.

The R4 entry point still owns replay, collection, checkpoint identity and all protocol
checks. This wrapper forwards only recognised progress lines, never model output.
"""
import argparse
from contextlib import contextmanager
from importlib import metadata
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agentconf.io import write_json
from agentconf.openrun import DATASETS, MODELS, checked_path, file_sha256
from agentconf.or2.collection import complete, question_path
from agentconf.or2.collector import checkpoint, folder, gpu_config
from agentconf.or2.plan import (ENCODER, QUESTIONS_HASH, analysis_source_hash,
                                collection_declaration, digest, snapshot, train_manifest,
                                validate_collection)

ORDER = ("qwen2.5-7b", "llama3.1-8b", "qwen3-8b")
DECLARATION = "94aa645e479893befcbfd6e6b37cc693698e9e42ef49802b20858d5d2a36b555"
PROGRESS = re.compile(r"(hotpot|musique|2wiki) (?:[0-9]{1,3}/400|complete, [0-9]{1,3} existing records verified)")
GIB = 1024 ** 3


class Stop(Exception):
    """Static diagnostics safe to display while the audit is blinded."""


def record_at(path):
    if path is None:
        raise Stop("supply --record with the dated declaration")
    try:
        record = json.loads(path.read_bytes())
        validate_collection(record)
    except (OSError, ValueError, TypeError, KeyError):
        raise Stop("invalid or missing dated collection declaration") from None
    if any(record[k] is not None for k in ("repeat_completed_brisbane", "registered_brisbane")):
        raise Stop("this launcher is for the pre-repeat declaration only")
    if digest(collection_declaration(record)) != DECLARATION:
        raise Stop("declaration differs from the dated RC4 commit")
    return record


def weights(hub, spec):
    path = snapshot(hub, spec)
    index = path / "model.safetensors.index.json"
    if index.is_file():
        meta = json.loads(index.read_bytes())
        names = set(meta["weight_map"].values())
        minimum = meta.get("metadata", {}).get("total_size", 0)
    else:
        names, minimum = {"model.safetensors"}, 0
    sizes = [(path / n).stat().st_size for n in names]
    if not sizes or min(sizes) <= 0 or sum(sizes) < minimum or not (path / "config.json").is_file():
        raise Stop("incomplete pinned snapshot")
    return sum(sizes)


def verify_release():
    if analysis_source_hash() != "0b5207316180c89c08532e93291fae9c41c6263f348f08c5f48db7e42d417ad7":
        raise Stop("R4 source checksum mismatch")
    sums = ROOT / "SHA256SUMS"
    if not sums.exists():
        return  # source checkout
    if file_sha256(sums) != "d86cf7c719d40d36b1de122e0af4470b9e972a50e58354365fad4e0b2ea235ae":
        raise Stop("expected the original R4 SHA256SUMS")
    for line in sums.read_text("utf8").splitlines():
        expected, name = line.split(maxsplit=1)
        if file_sha256(ROOT / name) != expected:
            raise Stop("R4 file checksum mismatch")


def environment():
    failures = []
    if sys.version_info[:2] != (3, 10):
        failures.append("Python 3.10")
    packages = (ROOT / "configs/or2/requirements-server.txt").read_text("utf8").splitlines()
    for pin in ["torch==2.6.0", *packages]:
        if "==" not in pin or pin.startswith("#"):
            continue
        name, version = pin.split("==")
        try:
            installed = metadata.version(name).split("+")[0]
        except metadata.PackageNotFoundError:
            installed = None
        if installed != version:
            failures.append(pin)
    return failures


def inputs(mf, hub, root, *, replay_only=False):
    """Check raw file digests without loading records. Weight sizes are a readiness hint only."""
    failures = environment()
    for ds in (() if replay_only else DATASETS):
        data = mf["datasets"][ds]
        specs = [data["files"][k] for k in ("dev", "train")] if ds == "musique" else [data]
        try:
            for spec in specs:
                checked_path(spec)
        except (OSError, SystemExit):
            failures.append(ds + " input checksum")
        else:
            print(f"{ds}: {len(specs)} input checksum(s) OK", flush=True)
    for name, spec in MODELS.items():
        try:
            size = weights(hub, spec)
        except (OSError, ValueError, KeyError, TypeError, Stop):
            failures.append(name + " snapshot")
        else:
            print(f"{name}: {size/GIB:.2f} GiB of weights present", flush=True)
    if not replay_only:
        try:
            weights(hub, ENCODER)
        except (OSError, ValueError, KeyError, TypeError, Stop):
            print("MiniLM: pending (needed for full synthetic dry runs and later fitting)")
        else:
            print("MiniLM: present")
    import torch
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        failures.append("BF16 CUDA")
    else:
        free, total = torch.cuda.mem_get_info(0)
        print(f"GPU memory: {free/GIB:.2f} GiB free of {total/GIB:.2f} GiB", flush=True)
        # BF16 parameters alone occupy two bytes each, before inference workspaces.
        if total < 2 * 8_000_000_000:
            failures.append("insufficient GPU memory for full 8B BF16")
    for model in ORDER:
        path = folder(root, model, "A1", .7).resolve()
        parent = next(p for p in (path, *path.parents) if p.exists())
        print(f"{model} volume: {shutil.disk_usage(parent).free/GIB:.2f} GiB free", flush=True)
    if failures:
        raise Stop("check failed: " + ", ".join(failures))


def verify_model(root, model, record, mf):
    """Check sidecars and hash opaque bytes. Never decode a checkpoint or display its name."""
    base = folder(root, model, "A1", .7)
    meta = base / "collection.json"
    key = None
    if meta.is_file():
        try:
            _, key = checkpoint(base, "train", model, collection_declaration(record),
                                {"design": "A1", "temperature": .7}, QUESTIONS_HASH)
        except (OSError, KeyError, ValueError, TypeError):
            raise Stop(model + ": collection identity differs") from None
    counts = {}
    for ds in DATASETS:
        paths = {question_path(base, ds, q) for q in mf["splits"][ds]["train"]}
        existing = set((base / ds).glob("*.npz"))
        markers = {p.with_suffix(".npz") for p in (base / ds).glob("*.json")}
        if (existing | markers) - paths or (key is None and (existing or markers)):
            raise Stop(model + ": unexpected checkpoint set")
        try:
            count = sum(complete(p, key) for p in markers)
        except (OSError, KeyError, TypeError, ValueError):
            raise Stop(model + ": checkpoint checksum or key mismatch") from None
        counts[ds] = count
        print(f"{model} {ds}: {count}/{len(paths)} verified, {len(existing-markers)} pending marker", flush=True)
    return counts


def progress(stream, model, started, volume=None):
    for line in stream:
        message = line.rstrip("\r\n")
        if PROGRESS.fullmatch(message):
            print(f"{model} {message} elapsed={time.monotonic()-started:.0f}s", flush=True)
            if volume and shutil.disk_usage(volume).free < 2 * GIB:
                raise Stop(model + ": low disk space. Resume when space is available.")


def launch(root, hub, model, record_path=None):
    args = [sys.executable, "-B", "-u", str(ROOT / "scripts/39_or2_pilot.py"),
            "--root", str(root), "--hub", str(hub)]
    if record_path is None:
        args += ["preflight", "--weights", "--models", model]
        phase = "synthetic BF16 replay"
    else:
        args += ["collect", "--record", str(record_path), "--model", model, "--design", "A1", "--temperature", "0.7"]
        phase = "A1/0.7 collection"
    start = time.monotonic()
    print(f"{model}: starting {phase}", flush=True)
    # Both streams may include model or exception text. Never tee the raw stream to a log.
    with subprocess.Popen(args, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, encoding="utf-8", errors="replace") as proc:
        try:
            progress(proc.stdout, model, start, folder(root, model, "A1", .7) if record_path else None)
        except BaseException:
            proc.terminate()
            raise
        if proc.wait():
            raise Stop(f"{model}: {phase} failed (exit {proc.returncode}). Use synthetic inputs to diagnose.")
    print(f"{model}: {phase} finished in {time.monotonic()-start:.1f}s", flush=True)


@contextmanager
def writer(root):
    """The Linux kernel releases the exclusive lock even on an interrupted run."""
    if sys.platform != "linux":
        raise Stop("use a Linux GPU host for preflight and collection")
    import fcntl
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".before-repeat.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise Stop("another pre-repeat process owns this run root") from None
        yield


def preflight(root, hub):
    # The R4 device check needs only the model key. Check all models before the first item.
    for model in ORDER:
        spec = {"model": model}
        try:
            gpu_config(root, hub, spec)
        except (OSError, ValueError, KeyError, TypeError):
            launch(root, hub, model)
            gpu_config(root, hub, spec)
        print(f"{model}: target replay verified", flush=True)


def run(root, hub, record, mf):
    saved = root / "before-repeat.json"
    if saved.exists() and digest(record_at(saved)) != digest(record):
        raise Stop("run root bound to a different declaration")
    done = {m: sum(verify_model(root, m, record, mf).values()) for m in ORDER}
    if not saved.exists():
        write_json(saved, record)
    goal = sum(len(mf["splits"][d]["train"]) for d in DATASETS)
    if any(n != goal for n in done.values()):
        preflight(root, hub)
    for model in ORDER:
        if done[model] == goal:
            continue
        if digest(record_at(saved)) != digest(record):
            raise Stop("dated declaration changed")
        target = folder(root, model, "A1", .7)
        target.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(target).free < 2 * GIB:
            raise Stop(model + ": low disk space. Resume when space is available.")
        launch(root, hub, model, saved)
        if sum(verify_model(root, model, record, mf).values()) != goal:
            raise Stop(model + ": incomplete collection, resume with the same command")
    print(f"Verified {goal * len(ORDER)} model-question checkpoints. Stopping before fitting.", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=("check", "preflight", "run", "status"))
    ap.add_argument("--record", type=Path)
    ap.add_argument("--root", type=Path, default=os.getenv("OR2_ROOT", ROOT / "runs/or2"))
    ap.add_argument("--hub", type=Path, default=os.getenv("HF_HUB_CACHE", ROOT / ".cache/huggingface/hub"))
    args = ap.parse_args()
    if not __debug__:
        raise Stop("Python assertions must be enabled")
    root, hub = args.root.resolve(), args.hub.resolve()
    verify_release()
    mf, _ = train_manifest()
    record = record_at(args.record) if args.record or args.action == "run" else None
    if record:
        print(f"Declaration SHA-256: {digest(collection_declaration(record))}", flush=True)
    if args.action == "status":
        record = record or record_at(root / "before-repeat.json")
        for model in ORDER:
            verify_model(root, model, record, mf)
        return
    inputs(mf, hub, root, replay_only=args.action == "preflight")
    if args.action == "check":
        return
    with writer(root):
        if args.action == "preflight":
            preflight(root, hub)
        else:
            run(root, hub, record, mf)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", OMP_NUM_THREADS="1",
                      OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    try:
        main()
    except Stop as exc:
        sys.exit(str(exc))
    except KeyboardInterrupt:
        sys.exit("Interrupted. Resume with the same declaration and root.")
    except (Exception, SystemExit) as exc:
        if isinstance(exc, SystemExit) and isinstance(exc.code, int):
            raise
        sys.exit("Pre-repeat operation failed. Retain the checkpoints and use synthetic inputs to diagnose.")
