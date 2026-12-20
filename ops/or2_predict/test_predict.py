"""Synthetic operating checks. No model, network connection or real evaluation row."""
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import predict as run

op = run.op
linux = pytest.mark.skipif(sys.platform != "linux", reason="Linux launcher")
PLAN = dict(run=True, terms=7, fit_seconds=120., missing_fits={}, delta=dict(estimate=.123456))
# Stands in for script 41. MODE decides what each model does.
CHILD = """
import hashlib, json, os, sys, time
from pathlib import Path
root, model, mode, sig, plan = Path(sys.argv[1]), *sys.argv[2:]
assert os.environ["CUDA_VISIBLE_DEVICES"] == "" and os.environ["OMP_NUM_THREADS"] == "1"
with (root / "calls.txt").open("a") as f:
    f.write(f"start {model} {time.time()}\\n")
time.sleep(1 if mode != "slow" else 3)
if mode == "fail":
    sys.exit("secret diagnostic")
if mode != "silent":
    work = root / "confirmation" / model
    work.mkdir(parents=True)
    (work / "private.npz").write_bytes(b"opaque " + model.encode())
    h = hashlib.sha256((work / "private.npz").read_bytes()).hexdigest()
    (work / "coverage.json").write_text(json.dumps(dict(signature=sig, sha256=h, plan=json.loads(plan))))
with (root / "calls.txt").open("a") as f:
    f.write(f"stop {model} {time.time()}\\n")
"""


@pytest.fixture
def trial(tmp_path, monkeypatch):
    """The real scheduler, seal checks and receipt around a stand-in fit."""
    root = tmp_path / "run"
    root.mkdir()
    (root / "evaluation-receipt.json").write_text("{}")
    modes = dict.fromkeys(run.ORDER, "ok")
    current = dict(cpu="synthetic", plan_probe="probe-a")
    hashes = dict.fromkeys(run.ORDER, "bundle")
    monkeypatch.setattr(run, "signature", lambda model, *a: "sig-" + model)
    monkeypatch.setattr(run, "command", lambda root, model: [sys.executable, "-c", CHILD, str(root), model,
                                                           modes[model], "sig-" + model, json.dumps(PLAN)])
    def ready(root, *a):
        items = run.states(root, None, None, hashes)
        run.same_host(root, items, current)
        return hashes, items, dict(current)
    monkeypatch.setattr(run, "ready", ready)
    monkeypatch.setattr(run, "POLL", .05)
    monkeypatch.setattr(run, "HEARTBEAT", .3)
    monkeypatch.setattr(run, "memory_available", lambda: 10**15, raising=False)
    monkeypatch.setattr(run, "cores", lambda: 16.)
    def go(cap=3, fd=None):
        run.predict(root, {}, {}, cap, fd, tmp_path / "logs")
    return root, modes, current, go


def calls(root, kind="start"):
    return [line.split()[1] for line in (root / "calls.txt").read_text().splitlines() if line.startswith(kind)]


def test_parallel_fit_receipt_and_no_second_fit(trial, capsys):
    root, _, _, go = trial
    go()
    events = [line.split()[0] for line in (root / "calls.txt").read_text().splitlines()]
    assert events[:3] == ["start"] * 3
    receipt = run.read(root / "prediction-receipt.json")
    assert set(receipt["models"]) == set(run.ORDER) and receipt["host"]["plan_probe"] == "probe-a"
    for line in (root / "prediction.sha256").read_text().splitlines():
        h, name = line.split("  ")
        assert run.file_sha256(root / name) == h
    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    go()
    assert before == {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    out = capsys.readouterr().out
    assert "0.123456" not in out and "C1 required" in out


def test_job_cap_runs_in_sequence(trial):
    root, _, _, go = trial
    go(cap=1)
    assert [line.split()[0] for line in (root / "calls.txt").read_text().splitlines()] == ["start", "stop"] * 3


def test_failure_keeps_others_and_resumes_only_missing(trial, capsys):
    root, modes, _, go = trial
    bad = run.ORDER[1]
    modes[bad] = "fail"
    with pytest.raises(run.Stop, match=bad):
        go()
    assert not (root / "prediction-receipt.json").exists()
    assert "secret diagnostic" not in capsys.readouterr().out
    assert "secret diagnostic" in next((root.parent / "logs").glob(bad + ".*.log")).read_text()
    modes[bad] = "ok"
    go()
    assert sorted(calls(root)) == sorted([*run.ORDER, bad])
    assert (root / "prediction-receipt.json").exists()


def test_exit_zero_without_seal_is_an_error(trial):
    root, modes, _, go = trial
    modes[run.ORDER[0]] = "silent"
    with pytest.raises(run.Stop, match="without sealing"):
        go()
    assert not (root / "prediction-receipt.json").exists()


def test_other_machine_is_refused_only_after_sealing(trial):
    root, modes, current, go = trial
    modes.update(dict.fromkeys(run.ORDER, "fail"))
    with pytest.raises(run.Stop, match="failed"):
        go()
    current["plan_probe"] = "probe-b"
    modes.update(dict.fromkeys(run.ORDER, "ok"))
    go()
    assert run.read(root / "prediction-host.json")["plan_probe"] == "probe-b"
    current["plan_probe"] = "probe-a"
    with pytest.raises(run.Stop, match="rounds differently"):
        go()


def test_changed_seal_and_stray_outputs(trial):
    root, _, _, go = trial
    go()
    model = run.ORDER[0]
    work = root / "confirmation" / model
    with pytest.raises(run.Stop, match="does not match"):
        run.sealed(root, model, "another signature")
    (work / "private.npz").write_bytes(b"changed")
    with pytest.raises(run.Stop, match="does not match"):
        go()
    (work / "coverage.json").unlink()
    assert run.sealed(root, model, "sig-" + model) is None
    (work / "branches.json").write_text("{}")
    with pytest.raises(run.Stop, match="C1 output"):
        run.sealed(root, model, "sig-" + model)


def test_capacity():
    need = run.MEMORY_RESERVE + run.MEMORY_PER_MODEL
    assert run.capacity(run.ORDER, 3, run.MEMORY_RESERVE + 3*run.MEMORY_PER_MODEL, 14.) == 3
    assert run.capacity(run.ORDER, 3, need, 14.) == 1
    assert run.capacity(run.ORDER, 3, 10**15, 2.) == 2
    assert run.capacity(run.ORDER, 2, 10**15, 14.) == 2
    for free, cpu in ((need - 1, 14.), (10**15, .5)):
        with pytest.raises(run.Stop, match="not enough"):
            run.capacity(run.ORDER, 3, free, cpu)


def test_container_memory_ignores_file_cache(tmp_path):
    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal: 900 kB\nMemAvailable: 800 kB\n")
    assert run.memory_available(meminfo, tmp_path) == 800 * 1024
    (tmp_path / "memory.max").write_text("500000\n")
    (tmp_path / "memory.current").write_text("450000\n")
    (tmp_path / "memory.stat").write_text("active_file 100000\ninactive_file 200000\nanon 1\n")
    assert run.memory_available(meminfo, tmp_path) == 350000
    (tmp_path / "memory.max").write_text("max\n")
    assert run.memory_available(meminfo, tmp_path) == 800 * 1024
    old = tmp_path / "memory"
    old.mkdir()
    (old / "memory.limit_in_bytes").write_text("300000")
    (old / "memory.usage_in_bytes").write_text("290000")
    (old / "memory.stat").write_text("total_active_file 5\ntotal_inactive_file 15\nactive_file 999999\n")
    assert run.memory_available(meminfo, tmp_path) == 10020


@linux
def test_container_core_quota(tmp_path):
    count = len(os.sched_getaffinity(0))
    assert run.cores(tmp_path) == count
    (tmp_path / "cpu.max").write_text("50000 100000\n")
    assert run.cores(tmp_path) == .5
    (tmp_path / "cpu.max").write_text("max 100000\n")
    assert run.cores(tmp_path) == count


def test_encoder_install(tmp_path, monkeypatch):
    files = {n: b"synthetic " + n.encode() for n in run.ENCODER_FILES}
    archive = tmp_path / "minilm.tar"
    def pack(content):
        with tarfile.open(archive, "w") as tar:
            for name, data in content.items():
                item = tarfile.TarInfo(name)
                item.size = len(data)
                tar.addfile(item, io.BytesIO(data))
        monkeypatch.setattr(run, "ENCODER_TAR_SHA", run.file_sha256(archive))
    pack(files)
    monkeypatch.setattr(run, "ENCODER_FILES", {n: run.hashlib.sha256(d).hexdigest() for n, d in files.items()})
    hub = tmp_path / "hub"
    with pytest.raises(run.Stop, match="not on this machine"):
        run.check_encoder(hub)
    run.install_encoder(hub, archive)
    run.install_encoder(hub, archive)
    folder = run.encoder_folder(hub)
    assert sorted(p.name for p in folder.iterdir()) == sorted(files)
    (folder / "vocab.txt").write_bytes(b"other")
    with pytest.raises(run.Stop, match="vocab.txt"):
        run.install_encoder(hub, archive)
    pack({**files, "vocab.txt": b"other"})
    with pytest.raises(run.Stop, match="unexpected archive member"):
        run.install_encoder(tmp_path / "second", archive)
    assert not run.encoder_folder(tmp_path / "second").exists()
    assert not list(run.encoder_folder(tmp_path / "second").parent.iterdir())


def test_plan_probe_repeats_in_fresh_processes():
    info = run.host()
    assert len(info["plan_probe"]) == 64


@linux
def test_fits_keep_the_lock_after_the_launcher_dies(trial, tmp_path):
    """A disconnected launcher must not allow a second fit while the first is still writing."""
    root, modes, _, _ = trial
    code = ("import sys, os; sys.path.insert(0, %r)\nimport predict as run\nrun.POLL = .05\n"
            "run.command = lambda root, model: [sys.executable, '-c', 'import time; time.sleep(3)']\n"
            "from pathlib import Path\n"
            "with run.op.writer(Path(%r)) as fd: run.fit(Path(%r), run.ORDER[:1], 1, fd, Path(%r))\n"
            % (str(Path(run.__file__).parent), str(root), str(root), str(tmp_path / "logs")))
    launcher = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
    assert "started" in launcher.stdout.readline()
    launcher.kill()
    launcher.wait()
    with pytest.raises(run.Stop):
        with op.writer(root):
            pytest.fail("lock was released with a fit still running")
    for _ in range(200):
        try:
            with op.writer(root):
                return
        except run.Stop:
            time.sleep(.05)
    pytest.fail("lock was never released")
