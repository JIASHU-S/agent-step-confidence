"""Verify the pre-pilot record without opening any annotation material."""
from datetime import date, datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path

import numpy as np

from ..openrun import DATASETS, MODELS, QUESTIONS, ROOT, text_sha256
from .metrics import Layout

PROTOCOL = ROOT / "protocols/open_retrieval_v2.md"
TEMPLATE = ROOT / "configs/or2/pilot_record.example.json"
QUESTIONS_HASH = "f60f545d425a8a8cf7a254e273e67a8448378c9bbfc293624e6268373cfc303b"
ENCODER = ("sentence-transformers/all-MiniLM-L6-v2", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41")


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def collection_files():
    """Generation, retrieval, pre-retrieval features and the on-disk question schema."""
    shared = ("__init__ data env io model opendata openmethods openpool openprompts "
              "openrun sources text textbase").split()
    local = "__init__ candidates collection collector replay".split()
    return [f"agentconf/{name}.py" for name in shared] + [f"agentconf/or2/{name}.py" for name in local]


def source_files():
    """Full Section 8 analysis lock, including the collection code and both launchers."""
    local = "b1 branches c1 fixture frames inference metrics plan registration review scoring selection selector training"
    return (collection_files() + ["agentconf/heldout.py", "agentconf/metrics.py"]
            + [f"agentconf/or2/{name}.py" for name in local.split()]
            + ["scripts/26_open_questions.py", "scripts/35_or2_replay.py", "scripts/38_or2_inventory.py",
               "scripts/39_or2_pilot.py", "scripts/41_or2_confirm.py", "scripts/42_or2_freeze.py",
               "scripts/43_or2_collect_test.py"])


def collection_source_hash():
    return digest({name: text_sha256(ROOT / name) for name in collection_files()})


def pilot_source_hash():
    parts = "frames metrics review selector training".split()
    files = ["scripts/39_or2_pilot.py"] + [f"agentconf/or2/{p}.py" for p in parts]
    return digest({name: text_sha256(ROOT / name) for name in files})


def analysis_source_hash():
    return digest({name: text_sha256(ROOT / name) for name in source_files()})


source_hash = analysis_source_hash


COLLECTION_FIELDS = ("protocol_sha256_lf", "margins_declared_brisbane", "epsilon_q", "epsilon_u",
                     "q1_half_width_target", "reporting", "order", "seed")


def collection_declaration(record):
    """The part of the record a collection binds to: everything except the repeat and registration dates.

    Training collection may run before the blind repeat (RC4 amendment of 14 December 2026). The margins, seed
    and decision rules are fixed and dated first. The full record binds later through the masked reports,
    the decision and the freeze lock, and the identity check stops a run whose margins changed after collection.
    """
    return {k: record[k] for k in COLLECTION_FIELDS}


def _brisbane_today(today):
    return datetime.now(timezone(timedelta(hours=10))).date() if today is None else today


def _validate_declaration(record, today):
    template = json.loads(TEMPLATE.read_bytes())
    if set(record) != set(template) or any(record[k] != template[k] for k in ("order", "reporting")):
        raise ValueError("missing registration fields or different decision rules")
    if record["protocol_sha256_lf"] != text_sha256(PROTOCOL):
        raise ValueError("protocol digest mismatch")
    for k in ("epsilon_q", "epsilon_u", "q1_half_width_target"):
        if type(record[k]) not in (float, int) or not 0 < record[k] <= 1:
            raise ValueError(f"missing or invalid {k}")
    if type(record["seed"]) is not int or record["seed"] < 0:
        raise ValueError("invalid seed")
    try:
        declared = date.fromisoformat(record["margins_declared_brisbane"])
    except (TypeError, ValueError):
        raise ValueError("the margins need a declaration date") from None
    if not date(2026, 12, 14) <= declared <= today:
        raise ValueError("margin declaration date outside the RC4 window")
    return declared


def validate_collection(record, today=None):
    """Training collection only. The repeat and registration dates may still be empty."""
    today = _brisbane_today(today)
    _validate_declaration(record, today)
    if record["repeat_completed_brisbane"] is not None or record["registered_brisbane"] is not None:
        validate_record(record, today)


def validate_record(record, today=None):
    """Fit, review, registration and every later step: the complete record."""
    today = _brisbane_today(today)
    declared = _validate_declaration(record, today)
    try:
        repeat, registered = (date.fromisoformat(record[k]) for k in
                              ("repeat_completed_brisbane", "registered_brisbane"))
    except (TypeError, ValueError):
        raise ValueError("blind repeat and prior registration dates are required") from None
    if not date(2026, 12, 17) <= repeat <= registered <= today:
        raise ValueError("repeat or registration date outside the RC4 window")
    if declared > registered:
        raise ValueError("the margins must be declared before registration")


def train_manifest():
    if text_sha256(QUESTIONS) != QUESTIONS_HASH:
        raise ValueError("OR1 question manifest changed")
    mf = json.loads(QUESTIONS.read_bytes())
    keys = []
    for ds in DATASETS:
        splits = mf["splits"][ds]
        ids = splits["train"]
        if len(set(ids)) != 400 or len(ids) != 400 or set(ids).intersection(splits["test"] + splits["pilot"]):
            raise ValueError("unexpected training frame")
        group = mf["musique_group_of"]["train"] if ds == "musique" else None
        keys.extend((ds, q, group[q] if group is not None else q) for q in ids)
    return mf, Layout(*(np.asarray(x) for x in zip(*keys)))


def snapshot(hub, spec):
    repo, rev = spec
    folder = Path(hub) / ("models--" + repo.replace("/", "--")) / "snapshots" / rev
    if not (folder / "tokenizer.json").is_file():
        raise FileNotFoundError(f"local pinned snapshot missing for {repo} at {rev}")
    return folder


def check_replay(folder, model):
    result = json.loads((folder / f"or2_synthetic_replay_{model}.json").read_bytes())
    if (result["model"] != model or result["revision"] != MODELS[model][1]
            or not result["synthetic"] or result["tokens"]["aligned_cases"] != 26
            or not result["replay"]["passed"] or result["replay"]["cpu_offload"]
            or result["replay"]["dtype"] != "torch.bfloat16" or result.get("collection_source") != collection_source_hash()
            or result["replay"].get("replay") != "independent-v1" or result["replay"].get("batch_size") != 1):
        raise ValueError("repeat the synthetic BF16 checks on the target GPU")
    return result
