"""OR2 prediction controls. Runs the registered script 41 once per model and never displays a score."""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("or2_eval_launch", ROOT / "ops/or2_eval/launch.py")
op = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(op)
from agentconf.io import write_json
from agentconf.openrun import DATASETS, file_sha256
from agentconf.or2.frames import bundle_hash
from agentconf.or2.plan import ENCODER, digest

Stop, need, read, ORDER, GIB = op.Stop, op.need, op.read, op.ORDER, op.GIB
# The collection receipt whose 7,215 files were matched on the local machine on 18 December 2026.
RECEIPT = "c0f2a5d6be64e1b29a7f5e30266971370f25b10bf471f61e4f99aaeb3f7b3ffc"
ENCODER_TAR = ROOT / "minilm-1110a24.tar"
ENCODER_TAR_SHA = "de192afdf3da6009af0abaa6cadb03dea602da8bb91171b065f3872cbf18fb4a"
# The snapshot used by the registered masked pilot.
ENCODER_FILES = {
    "config.json": "953f9c0d463486b10a6871cc2fd59f223b2c70184f49815e7efbcab5d8908b41",
    "model.safetensors": "53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db",
    "special_tokens_map.json": "303df45a03609e4ead04bc3dc1536d0ab19b5358db685b6f3da123d05ec200e3",
    "tokenizer.json": "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
    "tokenizer_config.json": "acb92769e8195aabd29b7b2137a9e6d6e25c476a4f15aa4355c233426c61576b",
    "vocab.txt": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
}
MEMORY_PER_MODEL = 20 * GIB
MEMORY_RESERVE = 6 * GIB
DISK_RESERVE = 1 * GIB
HEARTBEAT = 600
POLL = 5


def say(*parts):
    print(datetime.now(timezone.utc).isoformat(timespec="seconds"), *parts, flush=True)


def encoder_folder(hub):
    repo, revision = ENCODER
    return Path(hub) / ("models--" + repo.replace("/", "--")) / "snapshots" / revision


def check_encoder(hub):
    folder = encoder_folder(hub)
    need(folder.is_dir(), "MiniLM is not on this machine. Upload minilm-1110a24.tar and run the encoder action")
    for name, h in ENCODER_FILES.items():
        need((folder / name).is_file() and file_sha256(folder / name) == h, "MiniLM file differs: " + name)
    print("Pinned MiniLM verified.", flush=True)


def install_encoder(hub, archive=None):
    """Unpack only the six pinned files. An existing snapshot is checked and left alone."""
    archive = archive or ENCODER_TAR
    folder = encoder_folder(hub)
    if not folder.exists():
        need(archive.is_file() and file_sha256(archive) == ENCODER_TAR_SHA, "missing or damaged " + archive.name)
        folder.parent.mkdir(parents=True, exist_ok=True)
        temp = Path(tempfile.mkdtemp(prefix=".minilm-", dir=folder.parent))
        try:
            with tarfile.open(archive) as tar:
                for name, h in ENCODER_FILES.items():
                    data = tar.extractfile(name).read()
                    need(hashlib.sha256(data).hexdigest() == h, "unexpected archive member: " + name)
                    (temp / name).write_bytes(data)
            temp.rename(folder)
        finally:
            shutil.rmtree(temp, ignore_errors=True)
    check_encoder(hub)


def _number(path):
    try:
        return int(Path(path).read_text().split()[0])
    except (OSError, ValueError, IndexError):
        return None


def memory_available(proc="/proc/meminfo", cgroup="/sys/fs/cgroup"):
    """Bytes free in the container. File cache left by the checksum pass counts as free."""
    rows = dict(line.split(":", 1) for line in Path(proc).read_text().splitlines() if ":" in line)
    free = int(rows["MemAvailable"].split()[0]) * 1024
    base = Path(cgroup)
    for folder, limit, usage, prefix in ((base, "memory.max", "memory.current", ""),
                                         (base / "memory", "memory.limit_in_bytes", "memory.usage_in_bytes", "total_")):
        top, used = _number(folder / limit), _number(folder / usage)
        if top is None or used is None:
            continue
        stat = dict(line.split() for line in (folder / "memory.stat").read_text().splitlines())
        cache = sum(int(stat.get(prefix + k, 0)) for k in ("active_file", "inactive_file"))
        free = min(free, top - used + cache)
    return free


def cores(cgroup="/sys/fs/cgroup"):
    count = float(len(os.sched_getaffinity(0)))
    base = Path(cgroup)
    try:
        quota, period = (base / "cpu.max").read_text().split()
    except (OSError, ValueError):
        quota, period = _number(base / "cpu/cpu.cfs_quota_us"), _number(base / "cpu/cpu.cfs_period_us")
    if quota not in (None, "max", -1) and period:
        count = min(count, int(quota) / int(period))
    return count


def capacity(models, cap, free, cpu):
    """One thread and one memory allowance per model."""
    jobs = min(len(models), cap, int(cpu), int((free - MEMORY_RESERVE) // MEMORY_PER_MODEL))
    need(jobs >= 1, f"not enough resources: {cpu:.1f} cores and {free/GIB:.1f} GiB free, one model needs 1 core and "
                    f"{(MEMORY_PER_MODEL+MEMORY_RESERVE)/GIB:.0f} GiB. Start the instance in its normal GPU mode")
    return jobs


def probe():
    """Digest of the registered rollout plan on synthetic scores. C1 compares the real one bit for bit."""
    import numpy as np
    from threadpoolctl import threadpool_limits
    from agentconf.or2 import c1
    from agentconf.or2.inference import Sample
    from agentconf.or2.metrics import Layout
    rng = np.random.default_rng(20261218)
    ds = np.repeat(DATASETS, 400)
    q = np.array([f"synthetic-{i}" for i in range(1200)])
    group = np.array([f"g{i // 2 if d == 'musique' else i}" for i, d in enumerate(ds)])
    universe = Layout(ds, q, group)
    n = rng.integers(0, 6, 1200)
    layout = Layout(*(np.repeat(x, n) for x in (ds, q, group)))
    base = rng.normal(size=(len(layout.dataset), 6))
    pair = np.stack([base, base + .3 * rng.normal(size=base.shape)])
    with threadpool_limits(limits=1):
        plan, coeff = c1.plan(layout, pair, rng.random(base.shape) < .97, Sample(universe, 2000), .01)
    return digest([plan, hashlib.sha256(coeff.tobytes()).hexdigest()])


def host():
    """Identify the arithmetic of this machine, using two fresh processes."""
    cmd = [sys.executable, "-B", str(Path(__file__).resolve()), "probe"]
    runs = [subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True) for _ in range(2)]
    need(all(r.returncode == 0 for r in runs) and runs[0].stdout == runs[1].stdout and runs[0].stdout.strip(),
         "synthetic plan is not repeatable on this machine")
    cpu = "unknown"
    if sys.platform == "linux":
        cpu = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                    if line.startswith("model name")), cpu)
    return dict(cpu=cpu, plan_probe=runs[0].stdout.strip())


def same_host(root, items, current):
    """Sealed predictions must come from a machine with the same arithmetic as this one."""
    if not any(items.values()):
        return
    path = root / "prediction-host.json"
    need(path.is_file(), "sealed predictions without a host record")
    need(read(path)["plan_probe"] == current["plan_probe"],
         "this machine rounds differently from the one that made the sealed predictions, so C1 would refuse them. "
         "Do not refit. Keep all files and review first")


def signature(model, lock, record, root, hashes):
    """The same identity that script 41 binds to each sealed prediction."""
    cfg = op.expected_config(root, model, lock, record)
    return digest([model, lock["train_keys"][model], digest(cfg), lock["train_files"][model], hashes[model],
                   digest(lock)])


def sealed(root, model, expected):
    """None before sealing. Otherwise verify the files and return label-free operating facts."""
    work = root / "confirmation" / model
    plan, data = work / "coverage.json", work / "private.npz"
    if not plan.exists():
        need(not any((work / n).exists() for n in ("c1", "branches.json", "branches.sha256.json")),
             model + " has C1 output without a sealed prediction")
        return None
    saved = read(plan)
    need(saved["signature"] == expected and data.is_file() and file_sha256(data) == saved["sha256"],
         model + " sealed prediction does not match its inputs")
    p = saved["plan"]
    return dict(private=saved["sha256"], coverage=file_sha256(plan), c1=bool(p["run"]), terms=int(p["terms"]),
                fit_minutes=round(p["fit_seconds"] / 60, 1), missing_fits=len(p["missing_fits"]))


def describe(model, item):
    if item is None:
        return f"{model} not sealed"
    return (f"{model} sealed, C1 {'required' if item['c1'] else 'not required'}, {item['terms']} nonzero terms, "
            f"fit {item['fit_minutes']} min, {item['missing_fits']} unavailable secondary fits, "
            f"private.npz {item['private'][:12]}")


def states(root, lock, record, hashes):
    return {m: sealed(root, m, signature(m, lock, record, root, hashes)) for m in ORDER}


def evaluation_hashes(root):
    path = root / "evaluation-receipt.json"
    need(path.is_file() and file_sha256(path) == RECEIPT, "collection receipt differs from the verified return")
    receipt = read(path)
    need((receipt["commit"], receipt["freeze"]) == (op.COMMIT, op.SHA), "collection receipt belongs to another run")
    return receipt["bundle_hashes"]


def ready(root, lock, record, hub):
    """Everything that can be checked before fitting."""
    need(not (root / "confirmation/results.json").exists(), "already scored")
    failures = runpy.run_path(str(ROOT / "scripts/45_or2_before_repeat.py"))["environment"]()
    need(not failures, "package pin mismatch: " + ", ".join(failures))
    check_encoder(hub)
    hashes = evaluation_hashes(root)
    universe = op.verify(root, lock, record)
    need(op.status(root, lock, record) == dict.fromkeys(ORDER, 1200), "incomplete evaluation data")
    for model in ORDER:
        key = digest(op.expected_config(root, model, lock, record))
        need(bundle_hash(root / "evaluation" / model, universe, key) == hashes[model], model + " evaluation data changed")
    print("All evaluation files match the collection receipt.", flush=True)
    current = host()
    items = states(root, lock, record, hashes)
    same_host(root, items, current)
    print("Repeatable plan arithmetic on", current["cpu"], current["plan_probe"][:12], flush=True)
    for model in ORDER:
        print(describe(model, items[model]), flush=True)
    return hashes, items, current


def command(root, model):
    return [sys.executable, "-B", "-u", "scripts/41_or2_confirm.py", "predict", "--root", str(root),
            "--hub", str(op.HUB), "--record", str(op.RECORD), "--freeze", str(op.LOCK),
            "--freeze-sha256", op.SHA, "--model", model]


def resident(pid):
    try:
        rows = dict(line.split(":", 1) for line in Path(f"/proc/{pid}/status").read_text().splitlines() if ":" in line)
        return f"{int(rows['VmRSS'].split()[0])/2**20:.1f} GiB now, {int(rows['VmHWM'].split()[0])/2**20:.1f} GiB peak"
    except (OSError, KeyError, ValueError):
        return "memory unknown"


def fit(root, models, jobs, fd, logs):
    """Fit models side by side. One failure leaves the others to finish. Children also hold the writer lock."""
    logs.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    extra = dict(pass_fds=(fd,)) if fd is not None else {}
    queue, live, failed, beat = list(models), {}, [], time.monotonic()
    try:
        while queue or live:
            while queue and len(live) < jobs:
                model = queue.pop(0)
                handle, name = tempfile.mkstemp(prefix=model + ".", suffix=".log", dir=logs)
                with os.fdopen(handle, "wb") as out:
                    child = subprocess.Popen(command(root, model), cwd=ROOT, stdin=subprocess.DEVNULL, stdout=out,
                                             stderr=subprocess.STDOUT, env=env, **extra)
                live[model] = child, time.monotonic(), Path(name).name
                say(model, "started, PID", child.pid, "diagnostics in", logs.name + "/" + Path(name).name)
            time.sleep(POLL)
            for model, (child, start, name) in list(live.items()):
                code = child.poll()
                if code is None:
                    continue
                del live[model]
                say(model, "finished" if code == 0 else f"failed with exit code {code}, see {logs.name}/{name}",
                    f"after {(time.monotonic()-start)/60:.0f} min")
                if code == -9:
                    say(model, "was killed, most likely for lack of memory. Rerun with --jobs 1")
                if code:
                    failed.append(model)
            if time.monotonic() - beat >= HEARTBEAT:
                beat = time.monotonic()
                for model, (child, start, _) in live.items():
                    say(model, f"running {(beat-start)/60:.0f} min,", resident(child.pid))
    except BaseException:
        # Prediction files are published atomically, so stopping never leaves a partial seal.
        for child, _, _ in live.values():
            child.terminate()
        raise
    return failed


def publish(root, items, current):
    """Receipt and checksum list for the backup. Never replaces an earlier one."""
    receipt = dict(commit=op.COMMIT, freeze=op.SHA, evaluation_receipt=RECEIPT, host=current,
                   models={m: dict(private=items[m]["private"], coverage=items[m]["coverage"], c1=items[m]["c1"])
                           for m in ORDER})
    out = root / "prediction-receipt.json"
    if out.exists():
        need(read(out) == receipt, "an earlier prediction receipt differs")
    else:
        write_json(out, receipt)
    names = ["evaluation-receipt.json", "prediction-host.json", "prediction-receipt.json",
             *(f"confirmation/{m}/{n}" for m in ORDER for n in ("coverage.json", "private.npz"))]
    lines = "".join(f"{file_sha256(root / n)}  {n}\n" for n in names).encode()
    sums = root / "prediction.sha256"
    if sums.exists():
        need(sums.read_bytes() == lines, "an earlier prediction checksum list differs")
    else:
        with sums.open("xb") as fh:
            fh.write(lines)


def predict(root, lock, record, cap, fd, logs):
    hashes, items, current = ready(root, lock, record, op.HUB)
    todo = [m for m in ORDER if items[m] is None]
    if todo:
        need(shutil.disk_usage(root).free >= DISK_RESERVE, "less than 1 GiB of disk space left")
        free, cpu = memory_available(), cores()
        jobs = capacity(todo, cap, free, cpu)
        if len(todo) == len(ORDER):
            write_json(root / "prediction-host.json", current)
        say(f"{cpu:.1f} cores, {free/GIB:.1f} GiB free, fitting {len(todo)} models, {jobs} at a time")
        failed = fit(root, todo, jobs, fd, logs)
        items = states(root, lock, record, hashes)
        for model in todo:
            say(describe(model, items[model]))
        need(not failed, "failed: " + ", ".join(failed) + ". Sealed models are kept. Read the log before rerunning")
        need(None not in items.values(), "a model finished without sealing its prediction")
    publish(root, items, read(root / "prediction-host.json"))
    say("All three predictions sealed. Stopped before C1 and scoring. Back up the files in prediction.sha256 now.")


def status(root, lock, record):
    hashes = evaluation_hashes(root)
    if sys.platform == "linux":
        try:
            with op.writer(root):
                print("No launcher is running.")
        except Stop:
            print("A launcher or prediction is still running.")
    items = states(root, lock, record, hashes)
    for model in ORDER:
        print(describe(model, items[model]))
    if any(items.values()):
        same_host(root, items, host())
        print("This machine reproduces the recorded plan arithmetic.")
    print("Receipt", "present" if (root / "prediction-receipt.json").exists() else "not written")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["check", "encoder", "predict", "status", "probe"])
    ap.add_argument("--root", type=Path, help="Read-only check of another run root")
    ap.add_argument("--hub", type=Path, help="Read-only check of another model cache")
    ap.add_argument("--jobs", type=int, choices=(1, 2, 3), default=3, help="Most models fitted at once")
    args = ap.parse_args()
    need(__debug__, "assertions required")
    if args.action == "probe":
        print(probe())
        return
    lock, record = op.release()
    root = (args.root or op.RUN).resolve()
    if args.action == "status":
        status(root, lock, record)
        return
    if args.action == "check":
        _, items, _ = ready(root, lock, record, args.hub or op.HUB)
        todo = [m for m in ORDER if items[m] is None]
        if todo and sys.platform == "linux":
            free, cpu = memory_available(), cores()
            print(f"{cpu:.1f} cores, {free/GIB:.1f} GiB free, {capacity(todo, args.jobs, free, cpu)} models at a time")
        print("Checks passed. Nothing was fitted.")
        return
    need(args.root is None and args.hub is None, "only read-only commands accept --root or --hub")
    need(sys.platform == "linux" and ROOT == Path("/root/autodl-tmp/or2-eval-9d334cc"), "wrong target directory")
    if args.action == "encoder":
        install_encoder(op.HUB)
        return
    with op.writer(op.RUN) as fd:
        predict(op.RUN, lock, record, args.jobs, fd, ROOT / "predict-logs")


if __name__ == "__main__":
    os.umask(0o077)
    try:
        main()
    except Stop as exc:
        sys.exit(str(exc))
    except (OSError, ValueError, KeyError, TypeError, AssertionError) as exc:
        sys.exit(type(exc).__name__ + ": validation failed. Check the pinned inputs without displaying item content.")
