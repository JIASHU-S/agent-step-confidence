"""OR2 reference trajectories and six attempts per Search, stored one question at a time."""
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from ..env import parse_action
from ..io import atomic_open, write_json
from ..openpool import OpenEnv
from ..openprompts import agent_messages, render
from ..openrun import file_sha256
from ..sources import fold
from ..text import normalize
from .candidates import State, lookup, visible_features
from .replay import align, decode, encode, prepare_prefix, replay_independent, sample_six

TITLE_COLUMNS = ("requery", "empty_title", "exact_title", "title_jaccard", "question_overlap")
EXTRA_COLUMNS = ("top", "gap", "returned_score", "returned_rank", "missing_return", "missing_second")
INDEX_COLUMNS = TITLE_COLUMNS + EXTRA_COLUMNS


class Runtime:
    def __init__(self, name, model, tok, layers, design, temperature, seed):
        self.name, self.model, self.tok = name, model, tok
        self.layers, self.design, self.temperature, self.seed = layers, design, temperature, seed
        eos = model.generation_config.eos_token_id
        self.eos = (eos,) if isinstance(eos, int) else tuple(eos)
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token

    def greedy(self, state, prompt):
        import torch
        ids = torch.tensor([prompt], device=self.model.device)
        with torch.inference_mode():
            seq = self.model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                    tokenizer=self.tok, stop_strings=["\nObservation", "Observation "],
                    max_new_tokens=128, do_sample=False, top_p=None, top_k=None, temperature=None,
                    repetition_penalty=1., pad_token_id=self.tok.pad_token_id)
        if not torch.equal(ids, seq[:, :ids.shape[1]]):
            raise ValueError("reference generation changed the prompt")
        return tuple(seq[0, len(prompt):].tolist())

    def sample(self, state, prefix):
        return sample_six(self.model, self.tok, self.name, state, prefix, self.temperature, self.seed)

    def features(self, draws):
        return replay_independent(self.model, draws, self.layers, self.tok.pad_token_id)


def index_metadata(pool, query, seen, label, question):
    """Only for B1. Raw BM25 precedes title overrides and read filtering."""
    start = time.perf_counter()
    title, arg, q = [normalize(fold(x or "")) for x in (label["title"], query, question)]
    t, a = set(title.split()), set(arg.split())
    flags = [int(label["requery"]), int(not title), int(bool(title) and title == arg),
             len(t & a) / max(1, len(t | a)), len(t & set(q.split())) / max(1, len(t))]
    scores = pool.scores(query)
    best = float(scores.max())
    gap = best - float(np.partition(scores, -2)[-2]) if len(scores) >= 2 else 0.
    pid = label["pid"]
    if pid in seen or (not seen and label["requery"]):
        raise ValueError("inconsistent read-set metadata")
    value, rank = 0., 0
    if pid is not None:
        i = pool._at[pid]
        value = float(scores[i])
        rank = 1 + int((scores > value).sum()) + int((scores[:i] == value).sum())
    # Exact title and skipped-read are already present in the five title controls.
    extended = [best, gap, value, rank, int(pid is None), int(len(scores) < 2)]
    return dict(title=flags, full=extended, returned=pid is not None, seconds=time.perf_counter()-start)


def _prefix(runtime, state, pool, support, prompt, new):
    tok = runtime.tok
    ref = prepare_prefix(tok, state, "A2", prompt, new)
    greedy = align(tok, ref, prompt + new, runtime.eos, reference=True)
    prefix = prepare_prefix(tok, state, runtime.design, prompt, new)
    sample_start = time.perf_counter()
    sampled = runtime.sample(state, prefix)
    sample_seconds = time.perf_counter() - sample_start
    if len(sampled) != 6 or any(d.prefix != prefix for d in sampled):
        raise ValueError("expected six attempts from one prefix")
    draws = [greedy, *sampled]
    active = [i for i, d in enumerate(draws) if d.candidate.valid]
    replay_start = time.perf_counter()
    feats = runtime.features([draws[i] for i in active])
    replay_seconds = time.perf_counter() - replay_start
    if len(feats) != len(active):
        raise ValueError("incomplete replay")
    text = [visible_features(state, draws[i].candidate) for i in active]
    hidden = np.zeros((7, len(runtime.layers), 2 * feats[0]["mean"].shape[-1]), dtype=np.float16)
    slots = [dict(ids=d.continuation, reason=d.candidate.reason, action=d.action, argument=d.argument)
             for d in draws]
    outcomes = [None] * 7
    for i, f, (tab, context) in zip(active, feats, text):
        hidden[i] = np.concatenate([f["mean"], f["last"]], axis=1)
        slots[i].update(tab=tab.tolist(), context=context, query=draws[i].candidate.arg,
                        lp=[f["lp_mean"], f["lp_min"], f["n_tokens"]],
                        action_lp=[f["action_lp_mean"], f["action_lp_min"], f["action_n_tokens"]])
    if not np.isfinite(hidden).all():
        raise FloatingPointError("nonfinite hidden states")
    # Outcomes are populated only after all sibling features are complete.
    for i in active:
        c = draws[i].candidate
        result = lookup(state, c, pool, support)
        title = None if result.pid is None else pool.titles[pool._at[result.pid]]
        outcomes[i] = dict(y=result.hit, pid=result.pid,
                           title_route=bool(title and normalize(fold(title)) == normalize(fold(c.arg))))
    return dict(t=state.t, reference_prompt=prompt, prefix=prefix.ids, converted=prefix.converted,
                empty_reference=not greedy.candidate.arg, replay_seconds=replay_seconds, sample_seconds=sample_seconds,
                replay_tokens=sum(draws[i].action[-1]+1 for i in active),
                seeds=[state.seed(runtime.name, runtime.design, j, runtime.seed) for j in range(6)],
                slots=slots, outcomes=outcomes), hidden


def episode(runtime, dataset, record, pool, support):
    """No external trajectory inputs. Each next state follows the original greedy action."""
    qid, question, tok = record["id"], record["question"], runtime.tok
    prompt_text = render(tok, agent_messages(question))
    env = OpenEnv(pool, support, record["answers"])
    history, refs, rows, vectors = [], [], [], []
    start = time.perf_counter()
    for t in range(1, 9):
        state = State.before(dataset, qid, question, t, history)
        prompt = encode(tok, prompt_text + state.transcript + state.marker)
        new = runtime.greedy(state, prompt)
        refs.append(dict(prompt=prompt, generated=new))
        end = next((j for j, v in enumerate(new) if v in runtime.eos), len(new))
        raw = state.marker + decode(tok, new[:end])
        kind, arg, stop = parse_action(raw)
        text = raw[:stop] if stop else raw.split("\nObservation")[0].split("Observation ")[0].rstrip()
        if kind == "Search":
            row, h = _prefix(runtime, state, pool, support, prompt, new)
            rows.append(row)
            vectors.append(h)
        obs, lab = env.step(kind, arg)
        if kind == "Search":
            row["index"] = index_metadata(pool, arg, state.read, lab, question)
            actual = row["outcomes"][0]
            if (actual["pid"], actual["y"]) != (lab["pid"], lab["correct"]):
                raise ValueError("reference lookup mismatch")
        history.append(dict(qid=qid, t=t, text=text, kind=kind, arg=arg, title=lab["title"], obs=obs, pid=lab["pid"]))
        if env.done:
            break
    meta = dict(dataset=dataset, qid=qid, rows=rows, reference=refs, history=history,
                seconds=time.perf_counter() - start)
    return meta, np.stack(vectors) if vectors else np.empty(0, dtype=np.float16)


def question_path(folder, ds, qid):
    return Path(folder) / ds / (hashlib.sha256(qid.encode()).hexdigest() + ".npz")


def write_question(path, key, meta, hidden):
    with atomic_open(path, "wb") as f:
        np.savez(f, meta=json.dumps(meta, allow_nan=False), hidden=hidden)
    write_json(path.with_suffix(".json"), dict(key=key, sha256=file_sha256(path)))


def complete(path, key):
    marker = path.with_suffix(".json")
    if not marker.exists():
        return False
    saved = json.loads(marker.read_bytes())
    if saved["key"] != key or not path.exists() or saved["sha256"] != file_sha256(path):
        raise ValueError(f"configuration mismatch or damaged checkpoint: {path.name}")
    return True


def read_question(path, key, ds, qid):
    if not complete(path, key):
        raise ValueError(f"missing completed question in {ds}")
    with np.load(path, allow_pickle=False) as file:
        meta = json.loads(str(file["meta"]))
        h = file["hidden"]
    if (meta["dataset"], meta["qid"]) != (ds, qid) or len(h) != len(meta["rows"]):
        raise ValueError("checkpoint identity mismatch")
    return meta, h


def read_frame(*args, **kwargs):
    """Compatibility import for existing callers. Frame construction is analysis-only."""
    from .frames import read_frame as read
    return read(*args, **kwargs)
