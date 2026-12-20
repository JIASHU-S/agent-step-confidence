"""Synthetic operating checks. No model, network connection or real evaluation row."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import launch as op


@pytest.fixture
def trial(tmp_path):
    cfg = {"split": "test", "questions": op.SHA}
    questions = {ds: ["invented"] for ds in op.DATASETS}
    (tmp_path / "collection.json").write_text(json.dumps(cfg))
    p = op.question_path(tmp_path, "musique", "invented")
    p.parent.mkdir()
    p.write_bytes(b"opaque synthetic bytes")
    return tmp_path, cfg, questions, p


def mark(p, cfg):
    p.with_suffix(".json").write_text(json.dumps({"key": op.digest(cfg), "sha256": op.file_sha256(p)}))


def test_missing_marker_and_resume(trial):
    path, cfg, ids, p = trial
    assert op.inventory(path, cfg, ids) == (0, 1)
    mark(p, cfg)
    assert op.inventory(path, cfg, ids) == (1, 0)
    assert op.inventory(path, cfg, ids) == (1, 0)


def test_bad_bytes_and_keys(trial):
    path, cfg, ids, p = trial
    mark(p, cfg)
    p.write_bytes(b"changed")
    with pytest.raises(ValueError):
        op.inventory(path, cfg, ids)
    mark(p, {"other": "key"})
    with pytest.raises(ValueError):
        op.inventory(path, cfg, ids)


def test_extra_checkpoint_and_config_drift(trial):
    path, cfg, ids, p = trial
    with pytest.raises(op.Stop):
        op.inventory(path, dict(cfg, split="train"), ids)
    p.with_name("other.npz").write_bytes(b"extra")
    with pytest.raises(op.Stop):
        op.inventory(path, cfg, ids)


def test_missing_raw_and_unbound_files(trial):
    path, cfg, ids, p = trial
    (path / "collection.json").unlink()
    with pytest.raises(op.Stop):
        op.inventory(path, cfg, ids)
    (path / "collection.json").write_text(json.dumps(cfg))
    mark(p, cfg)
    p.unlink()
    with pytest.raises(op.Stop):
        op.inventory(path, cfg, ids)


def test_no_replacing_different_evidence(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.write_bytes(b"first")
    op.copy_once(a,b)
    op.copy_once(a,b)
    a.write_bytes(b"second")
    with pytest.raises(op.Stop):
        op.copy_once(a,b)
    with pytest.raises(op.Stop):
        op.link_once(a,b)
    assert b.read_bytes() == b"first"


def test_progress_is_an_allowlist():
    assert op.PROGRESS.fullmatch("hotpot 25/400")
    assert op.PROGRESS.fullmatch("2wiki complete, 12 existing records verified")
    for text in ["raw support label", "musique 100/400 other", "unknown 375/400", ""]:
        assert not op.PROGRESS.fullmatch(text)


def test_space_accounts_for_resume(tmp_path, monkeypatch):
    monkeypatch.setattr(op, "SECONDARY", tmp_path / "second")
    for model in op.ORDER:
        d = op.folder(tmp_path,model,"A1",.7) / "hotpot"
        d.mkdir(parents=True)
        (d / "example.npz").write_bytes(b"abc")
    calls = []
    def disk(path):
        calls.append(path)
        return SimpleNamespace(free=2*op.GIB+5)
    monkeypatch.setattr(op.shutil,"disk_usage",disk)
    with pytest.raises(op.Stop):
        op.space_plan(tmp_path, dict.fromkeys(op.ORDER,0))
    op.space_plan(tmp_path, dict.fromkeys(op.ORDER,1000))
    assert len(calls)==2


def test_once_complete_no_subprocess(tmp_path,monkeypatch):
    monkeypatch.setattr(op,"SECONDARY",tmp_path / "second")
    monkeypatch.setattr(op,"collect_model",lambda *a: pytest.fail("duplicate launch"))
    monkeypatch.setattr(op,"inventory",lambda *a: (1200,0))
    monkeypatch.setattr(op,"expected_config",lambda *a: {})
    monkeypatch.setattr(op,"bundle_hash",lambda *a: "abc")
    for _ in range(2):
        op.collect(tmp_path, {"questions":{}}, {}, None, dict.fromkeys(op.ORDER,1200), 0)
    assert op.read(tmp_path / "evaluation-receipt.json")["freeze"]==op.SHA
    (tmp_path / "confirmation").mkdir()
    with pytest.raises(op.Stop):
        op.collect(tmp_path, {"questions":{}}, {}, None, dict.fromkeys(op.ORDER,1200), 0)


@pytest.mark.skipif(sys.platform != "linux",reason="Linux writer")
def test_concurrent_writer(tmp_path):
    with op.writer(tmp_path), pytest.raises(op.Stop):
        with op.writer(tmp_path):
            pytest.fail("lock did not hold")


@pytest.fixture
def audit_data(monkeypatch):
    # Only artificial values, independent of the actual evaluation questions.
    import math
    left = {"selection_digest": "q", "historical_gold_title_checks": {},
            "historical_sources_sha256_lf": {}, "near_cutoff": .8, "near_tolerance": 1e-12,
            "comparisons": {"d": {str(i): {"maximum_cosine": .5, "near_pairs": 0} for i in range(26)}}}
    annex = {k:left[k] for k in ("selection_digest","historical_gold_title_checks","historical_sources_sha256_lf")}
    annex["audit_digest"] = op.digest(left)
    right = json.loads(json.dumps(left))
    for row in right["comparisons"]["d"].values():
        row["maximum_cosine"] = math.nextafter(.5, 1.)
    monkeypatch.setattr(op, "LINUX_AUDIT", op.digest(right))
    monkeypatch.setattr(op, "sys", SimpleNamespace(platform="linux"))
    return left, right, annex


def test_audit_binds_full_reports(audit_data):
    left, right, annex = audit_data
    before = op.digest(right)
    assert op.audit_report(left, left, annex) == 0
    assert op.audit_report(left, right, annex) == 26
    assert op.digest(right) == before
    right["comparisons"]["d"]["1"]["maximum_cosine"] = .5
    with pytest.raises(op.Stop):
        op.audit_report(left, right, annex)


@pytest.mark.parametrize("field,value", [("near_pairs", 1), ("maximum_cosine", .500000001)])
def test_audit_rejects_other_changes_even_with_digest(audit_data, monkeypatch, field, value):
    left, right, annex = audit_data
    right["comparisons"]["d"]["1"][field] = value
    monkeypatch.setattr(op, "LINUX_AUDIT", op.digest(right))
    with pytest.raises(op.Stop):
        op.audit_report(left, right, annex)


def test_audit_never_accepts_modified_historical_selection(audit_data, monkeypatch):
    left, right, annex = audit_data
    right["selection_digest"] = "new"
    monkeypatch.setattr(op, "LINUX_AUDIT", op.digest(right))
    with pytest.raises(op.Stop):
        op.audit_report(left, right, annex)
