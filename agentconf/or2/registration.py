"""Reproduce the masked decision and the exact Section 8 sample before any test access."""
import hashlib
import json
import os
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
import tempfile

import numpy as np

from ..openrun import DATASETS, MODELS
from . import review, selection
from .collection import INDEX_COLUMNS
from .collector import checkpoint, folder
from .frames import bundle_hash
from .metrics import Layout
from .plan import QUESTIONS_HASH, analysis_source_hash, collection_declaration, collection_source_hash, digest


def today():
    return datetime.now(timezone(timedelta(hours=10))).date()


def configuration(record, declaration, decision):
    if (declaration.get("registered") is not True or not isinstance(declaration.get("archive"), str)
            or not declaration["archive"].strip()):
        raise ValueError("a dated Section 8 declaration and archive reference are required")
    try:
        when = date.fromisoformat(declaration["date_brisbane"])
    except (KeyError, TypeError, ValueError):
        raise ValueError("invalid Section 8 date") from None
    if not date.fromisoformat(record["registered_brisbane"]) <= when <= today():
        raise ValueError("Section 8 date outside the registration window")
    if decision["status"] == "A passes":
        if declaration.get("b1") is not None:
            raise ValueError("Q1 passed, B1 cannot replace it")
        primary, choice = "Q1", decision
    elif decision["status"] == "B1 precision assessment required":
        choice = declaration.get("b1")
        if not isinstance(choice, dict) or choice.get("precision_accepted") is not True:
            raise ValueError("B1 requires a separate precision decision")
        primary = "D1"
    else:
        raise ValueError("incomplete masked pilot")
    if (tuple(choice["config"]) not in review.ORDER or tuple(choice["questions"]) not in review.SIZES
            or any(type(n) is not int or n <= 0 for n in choice["questions"])):
        raise ValueError("invalid design or sample size")
    design, scope, temp = choice["config"]
    return dict(primary=primary, design=design, scope=scope, temperature=temp, counts=choice["questions"])


def build(root, record, mf, train, declaration, *, check_files=True):
    """Re-derive choices from all applicable masked reports, including rejected configurations."""
    decision = json.loads((root / "train/decision.json").read_bytes())
    if decision != review.saved_decision(root, record):
        raise ValueError("pilot decision or masked reports changed")
    config = configuration(record, declaration, decision)
    source = analysis_source_hash()
    keys, files, b1_reports = {}, {}, {}
    for model in MODELS:
        path = folder(root, model, config["design"], config["temperature"])
        _, key = checkpoint(path, "train", model, collection_declaration(record), config, QUESTIONS_HASH)
        keys[model] = key
        masked = json.loads((path / "masked.json").read_bytes())
        files[model] = masked["train_files"]
        if check_files and files[model] != bundle_hash(path, train, key):
            raise ValueError("training data changed since the pilot fit")
        if config["primary"] == "D1":
            report = json.loads((path / "b1-masked.json").read_bytes())
            if (report["model"] != model or report["key"] != key or report["masked"] is not True
                    or report["source"] != source or report["train_files"] != files[model]
                    or report["precision"]["half_width"] is None):
                raise ValueError("missing or incompatible B1 precision report")
            b1_reports[model] = digest(report)
    sample = selection.selection_record(mf, config["counts"])
    return dict(version=1, registered=True, declaration=declaration, record=digest(record), source=source,
                collection_source=collection_source_hash(), or1_questions=QUESTIONS_HASH,
                decision=digest(decision), b1_reports=b1_reports, index_columns=list(INDEX_COLUMNS),
                train_keys=keys, train_files=files,
                **config, **sample)


def freeze_info(lock, mf, record, source):
    """Structural checks. load_freeze additionally replays the full historical selection."""
    if (lock.get("registered") is not True or lock.get("record") != digest(record)
            or lock.get("source") != source or lock.get("collection_source") != collection_source_hash()
            or lock.get("primary") not in ("Q1", "D1") or lock.get("or1_questions") != QUESTIONS_HASH
            or set(lock.get("train_keys", {})) != set(MODELS) or set(lock.get("train_files", {})) != set(MODELS)
            or set(lock.get("questions", {})) != set(DATASETS) or len(lock.get("counts", ())) != 3):
        raise ValueError("missing registration or mismatched frozen configuration")
    if lock["primary"] == "D1" and set(lock.get("b1_reports", {})) != set(MODELS):
        raise ValueError("B1 requires its own precision decision")
    rows = []
    for ds, count in zip(DATASETS, lock["counts"]):
        ids = lock["questions"][ds]
        exclude = set().union(*mf["splits"][ds].values())
        if ds == "2wiki":
            exclude.update(*mf["splits"]["2wiki_source"].values())
        if (not isinstance(ids, list) or not ids or len(ids) != count or not all(isinstance(q, str) and q for q in ids)
                or len(set(ids)) != len(ids) or exclude.intersection(ids)):
            raise ValueError("invalid or previously used evaluation IDs")
        groups = lock.get("musique_groups") if ds == "musique" else None
        if ds == "musique" and (not isinstance(groups, dict) or set(groups) != set(ids)
                                or any(not isinstance(g, str) or not g for g in groups.values())):
            raise ValueError("incomplete component map")
        rows.extend((ds, q, groups[q] if groups is not None else q) for q in ids)
    return Layout(*(np.asarray(z) for z in zip(*rows)))


def publish(path, lock):
    """Publish a complete file exactly once. A competing writer cannot replace it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(lock, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    f = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    tmp = Path(f.name)
    try:
        with f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.link(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return hashlib.sha256(payload).hexdigest()


def load_freeze(path, root, record, mf, train, *, expected=None, check_files=False):
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    sha = hashlib.sha256(raw).hexdigest()
    if expected is not None and expected != sha:
        raise ValueError("registered freeze SHA-256 mismatch")
    lock = json.loads(raw)
    universe = freeze_info(lock, mf, record, analysis_source_hash())
    reproduced = build(root, record, mf, train, lock["declaration"], check_files=check_files)
    if digest(lock) != digest(reproduced):
        raise ValueError("freeze differs from the pilot decision, historical exclusions or component map")
    return lock, universe, sha


def evaluation_manifest(mf, universe):
    """Substitute only the locked test IDs. Keep the original manifest available for verification."""
    splits = {ds: dict(split) for ds, split in mf["splits"].items()}
    for ds in DATASETS:
        splits[ds]["test"] = universe.question[universe.dataset == ds].tolist()
    groups = dict(mf["musique_group_of"], test=dict(zip(splits["musique"]["test"],
                                                        universe.group[universe.dataset == "musique"].tolist())))
    return dict(mf, splits=splits, musique_group_of=groups)
