"""All checkpoints and identifiers here are fictional. No training files are opened."""
import importlib.util
import io
import json
from pathlib import Path
import sys
import time

import pytest

from agentconf.or2.collector import identity
from agentconf.or2.plan import validate_record

spec = importlib.util.spec_from_file_location(
    "before_repeat", Path(__file__).resolve().parents[1] / "scripts/45_or2_before_repeat.py")
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)
RECORD = gate.ROOT / "configs/or2/pilot_record.2026-12-14.json"
FRAME = {"splits": {d: {"train": ["fictional-" + d]} for d in gate.DATASETS}}


def fake_model(root, model, record):
    base = gate.folder(root, model, "A1", .7)
    cfg = identity(gate.collection_declaration(record), model, "A1", .7)
    cfg["layers"] = list(range(8))
    gate.write_json(base / "collection.json", cfg)
    for ds in gate.DATASETS:
        p = gate.question_path(base, ds, FRAME["splits"][ds]["train"][0])
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"intentionally not a readable archive")
        gate.write_json(p.with_suffix(".json"), {"key": gate.digest(cfg), "sha256": gate.file_sha256(p)})
    return p


def test_commit_and_gates(tmp_path):
    gate.verify_release()
    approved = gate.record_at(RECORD)
    with pytest.raises(ValueError):
        validate_record(approved)
    for field, value in [("epsilon_q", .02), ("epsilon_u", .02), ("q1_half_width_target", .01),
                         ("margins_declared_brisbane", None), ("seed", 1),
                         ("repeat_completed_brisbane", "2026-12-17")]:
        bad = tmp_path / "bad.json"
        gate.write_json(bad, {**approved, field: value})
        with pytest.raises(gate.Stop):
            gate.record_at(bad)


def test_silent_progress_filter(capsys):
    stream = io.StringIO("private\nhotpot 25/400 private\n2wiki 25/400\n"
                         "musique complete, 50 existing records verified\nprivate 10/400\n")
    gate.progress(stream, gate.ORDER[0], time.monotonic())
    log = capsys.readouterr().out
    assert "private" not in log and log.count("elapsed=") == 2


def test_opaque_checks_and_no_identifier_disclosure(tmp_path, capsys):
    record, model = gate.record_at(RECORD), gate.ORDER[0]
    p = fake_model(tmp_path, model, record)
    assert sum(gate.verify_model(tmp_path, model, record, FRAME).values()) == 3
    p.write_bytes(b"damaged")
    with pytest.raises(gate.Stop, match="checksum") as err:
        gate.verify_model(tmp_path, model, record, FRAME)
    p.with_suffix(".json").unlink()
    assert sum(gate.verify_model(tmp_path, model, record, FRAME).values()) == 2
    p.with_name("other.npz").write_bytes(b"unexpected")
    with pytest.raises(gate.Stop, match="unexpected"):
        gate.verify_model(tmp_path, model, record, FRAME)
    log = str(err.value) + capsys.readouterr().out
    assert p.name not in log and "fictional" not in log and "damaged" not in log


def test_no_collection_before_full_preflight(tmp_path, monkeypatch):
    starts = []
    def check(root, hub, spec):
        if spec["model"] == gate.ORDER[-1]:
            raise ValueError("no report")
    def launch(root, hub, model, record_path=None):
        starts.append((model, record_path))
        raise gate.Stop("synthetic failure")
    monkeypatch.setattr(gate, "gpu_config", check)
    monkeypatch.setattr(gate, "launch", launch)
    with pytest.raises(gate.Stop, match="synthetic failure"):
        gate.run(tmp_path, tmp_path, gate.record_at(RECORD), FRAME)
    assert starts == [(gate.ORDER[-1], None)]


def test_model_order_interruption_and_resume(tmp_path, monkeypatch):
    approved = gate.record_at(RECORD)
    calls = []
    def launch(root, hub, model, record_path=None):
        assert gate.record_at(record_path) == approved
        calls.append(model)
        if len(calls) == 2:
            raise gate.Stop("synthetic interruption")
        fake_model(root, model, approved)
    monkeypatch.setattr(gate, "launch", launch)
    monkeypatch.setattr(gate, "preflight", lambda root, hub: None)
    with pytest.raises(gate.Stop, match="synthetic interruption"):
        gate.run(tmp_path, tmp_path, approved, FRAME)
    for _ in range(2):
        gate.run(tmp_path, tmp_path, approved, FRAME)
    assert calls == [gate.ORDER[0], gate.ORDER[1], gate.ORDER[1], gate.ORDER[2]]
    with pytest.raises(gate.Stop, match="different declaration"):
        gate.run(tmp_path, tmp_path, dict(approved, seed=1), FRAME)


@pytest.mark.skipif(sys.platform != "linux", reason="target server lock")
def test_single_writer(tmp_path):
    with gate.writer(tmp_path):
        with pytest.raises(gate.Stop, match="another"):
            with gate.writer(tmp_path):
                pytest.fail("second writer")
    with gate.writer(tmp_path):
        pass
