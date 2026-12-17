"""C1 coverage and sparse, independent continuations for paired F1 and EM."""
import json
import time

import numpy as np

from ..openprompts import agent_messages, render
from ..openrun import DATASETS
from ..io import write_json
from .branches import Settings, continue_branch, fork, run_c1, score
from .candidates import State
from .collection import question_path
from .inference import summary
from .metrics import shift
from .plan import digest
from .replay import Prefix, align, decode, encode


def plan(layout, scores, valid, sample, epsilon):
    coeff, delta = shift(*scores, valid)
    values, _, sigma = sample.average(layout, dict(delta=delta))
    result = summary(values["delta"])
    if result["ci"] is None:
        raise ValueError("undefined selection-shift interval")
    return dict(delta=result, conservative_half_width=1.96*float(sigma["delta"]),
                terms=int(np.count_nonzero(coeff)), epsilon_u=epsilon,
                run=run_c1(min(1., result["ci"][1]), epsilon)), coeff


def settings(runtime, revision, tokenizer_hash, pool_hash):
    import torch
    import transformers
    device = str(runtime.model.device)
    if device.startswith("cuda"):
        device += "/" + torch.cuda.get_device_name()
    return Settings(runtime.name+"@"+revision, tokenizer_hash, pool_hash, device,
                    str(runtime.model.dtype), f"{torch.__version__}/{transformers.__version__}",
                    "greedy-128", "OR1 observation", 1, "none", "one branch per call")


def reconstruct(runtime, meta, record, pool, config, t, slot):
    """Slot 0 is for the greedy repeat check. All slots use the same continuation code."""
    row = next(r for r in meta["rows"] if r["t"] == t)
    s = State.before(meta["dataset"], record["id"], record["question"], t, meta["history"])
    ids = tuple(row["prefix"] if slot else row["reference_prompt"])
    text = decode(runtime.tok, ids)
    past = render(runtime.tok, agent_messages(s.question)) + s.transcript
    if not text.startswith(past + s.marker):
        raise ValueError("branch prompt does not match the recorded reference state")
    prefix = Prefix(runtime.design if slot else "A2", ids, text[len(past):], bool(slot and row["converted"]))
    saved = row["slots"][slot]
    draw = align(runtime.tok, prefix, ids + tuple(saved["ids"]), runtime.eos, reference=slot == 0)
    if not draw.candidate.valid or draw.candidate.arg != saved["query"] or tuple(saved["action"]) != draw.action:
        raise ValueError("candidate token replay mismatch")
    return fork(s, draw, pool, config)


def generate(runtime, qid):
    def greedy(question, history, marker, config):
        prompt = encode(runtime.tok, render(runtime.tok, agent_messages(question)) + history + marker)
        # The real runtime only consumes the exact prompt. The state identifies the step for scripted fixtures.
        from types import SimpleNamespace
        state = SimpleNamespace(qid=qid, t=int(marker.split()[1][:-1]))
        ids = runtime.greedy(state, prompt)
        n = next((i for i, token in enumerate(ids) if token in runtime.eos), len(ids))
        return decode(runtime.tok, ids[:n]), ids
    return greedy


REPEAT_QUESTIONS = 5


def repeat_states(meta):
    """Reference Search steps of one development question followed by at least one recorded greedy step."""
    return [row["t"] for row in meta["rows"] if row["t"] < len(meta["history"])]


def repeat_ok(checks):
    """At least one check per dataset. Every check is stable, and a stable mismatch with the original has a cause."""
    return (set(checks) == set(DATASETS) and all(isinstance(v, list) and v for v in checks.values())
            and all(x["stable"] and (x["matches_original"] or x.get("explanation", "").strip())
                    for v in checks.values() for x in v))


def check_repeat(runtime, meta, record, pool, config, t):
    branch = reconstruct(runtime, meta, record, pool, config, t, 0)
    if not branch.remaining or len(meta["history"]) <= t:
        raise ValueError("need a development reference with a recorded suffix")
    greedy = generate(runtime, record["id"])
    first = continue_branch(branch, pool, greedy)
    second = continue_branch(branch, pool, greedy)
    if first != second:
        raise RuntimeError("C1 repeat diverged")
    original = tuple((s["t"], tuple(r["generated"]), s["text"], s["kind"], s["arg"], s["pid"])
                     for s, r in zip(meta["history"][t:], meta["reference"][t:]))
    return dict(stable=True, matches_original=first.steps == original, compared_steps=len(first.steps),
                first_difference=next((i+t+1 for i, (a, b) in enumerate(zip(first.steps, original)) if a != b),
                                      None if len(first.steps) == len(original) else t+1+min(len(first.steps),len(original))))


def rollout(runtime, meta, record, pool, config, t, coeff):
    """Exact nonzero-coefficient support. Never inspect immediate labels or use a reference suffix."""
    cache = {}
    outputs = []
    for j in np.flatnonzero(coeff):
        start = time.perf_counter()
        branch = reconstruct(runtime, meta, record, pool, config, t, int(j)+1)
        cached = branch in cache
        trace = continue_branch(branch, pool, generate(runtime, record["id"]), cache)
        elapsed = time.perf_counter()-start
        f1, em = score(trace, record["answers"])
        outputs.append(dict(draw=int(j), f1=f1, em=em, complete=bool(trace.answer), steps=len(trace.steps),
                            lookups=1+sum(s[3] == "Search" for s in trace.steps),
                            tokens=sum(len(s[1]) for s in trace.steps), cached=cached, seconds=elapsed))
    return outputs


def validate_outcomes(rows, required):
    """Require one finite paired observation per nonzero coefficient."""
    seen = set()
    for row in rows:
        key = row["prefix"], row["draw"]
        if any(type(v) is not int for v in key) or key not in required or key in seen:
            raise ValueError("duplicate or unexpected C1 branch")
        if (not 0 <= row["f1"] <= 1 or row["em"] not in (0, 1)
                or not np.isfinite(row["seconds"]) or row["seconds"] < 0
                or any(type(row[k]) is not int or row[k] < 0 for k in ("tokens", "lookups", "steps"))
                or any(type(row[k]) is not bool for k in ("cached", "complete"))):
            raise ValueError("invalid C1 outcome or latency")
        seen.add(key)
    if seen != required:
        raise ValueError("missing C1 outcomes")


def question_checkpoint(folder, signature, dataset, qid, indices, coeff, produce=None):
    """Publish a question only after all its required draws complete. With no producer, read only."""
    path = question_path(folder, dataset, qid).with_suffix(".json")
    required = {(int(i), int(j)) for i in indices for j in np.flatnonzero(coeff[i])}
    key = digest([signature, dataset, qid, sorted(required)])
    if path.exists():
        saved = json.loads(path.read_bytes())
        if saved["key"] != key or saved["sha256"] != digest([key, saved["outcomes"]]):
            raise ValueError("wrong or damaged C1 question checkpoint")
        validate_outcomes(saved["outcomes"], required)
        return saved
    if produce is None:
        raise ValueError("missing C1 question checkpoint")
    rows = list(produce())
    validate_outcomes(rows, required)
    saved = dict(key=key, outcomes=rows, sha256=digest([key, rows]))
    write_json(path, saved)
    return saved


def read_parts(folder, signature, parts, layout, coeff):
    by_question = {}
    for i in np.flatnonzero(coeff.any(axis=1)):
        ds, qid = str(layout.dataset[i]), str(layout.question[i])
        by_question.setdefault((ds, qid), []).append(i)
    if set(by_question) != {(ds, qid) for ds, qs in parts.items() for qid in qs}:
        raise ValueError("incomplete C1 question manifest")
    rows = []
    for (ds, qid), indices in by_question.items():
        part = question_checkpoint(folder, signature, ds, qid, indices, coeff)
        if part["sha256"] != parts[ds][qid]:
            raise ValueError("changed C1 question checkpoint")
        rows.extend(part["outcomes"])
    return rows
