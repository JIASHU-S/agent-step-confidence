"""Analysis reader for immutable OR2 question files."""
from collections import Counter
import json

import numpy as np

from ..openrun import file_sha256
from .plan import digest
from ..openmethods import TAB, context_embeddings
from .collection import question_path, read_question
from .metrics import Layout
from .training import Frame, Infeasible


def _screen(rows):
    counts = Counter()
    for row in rows:
        counts["prefixes"] += 1
        # A1 prefixes re-encoded because a greedy token straddled the opening bracket. Label-free.
        counts["converted"] += int(row["converted"])
        counts["empty_reference"] += int(row["empty_reference"])
        counts["extra_index_seconds"] += row["index"]["seconds"]
        counts["sample_seconds"] += row["sample_seconds"]
        counts["replay_seconds"] += row["replay_seconds"]
        counts["replay_tokens"] += row["replay_tokens"]
        counts["candidate_tokens"] += sum(len(s["ids"]) for s in row["slots"][1:])
        valid = []
        for slot, outcome in zip(row["slots"][1:], row["outcomes"][1:]):
            counts[slot["reason"] or "valid"] += 1
            if outcome is not None:
                valid.append((slot["query"], outcome))
        for i, (a, left) in enumerate(valid):
            for b, right in valid[i+1:]:
                counts["pairs"] += 1
                counts["same_query"] += int(a == b)
                counts["same_document"] += int(left["pid"] is not None and left["pid"] == right["pid"])
                if left["y"] != right["y"]:
                    counts["discordant"] += 1
                    counts["discordant_title"] += int(left["title_route"] or right["title_route"])
    return dict(counts)


def read_frame(folder, key, universe, layers, encoder, *, blinded=False):
    """Refuse missing questions, even if their reference might have no Search."""
    rows, keys, vectors = [], [], []
    for ds, qid, group in zip(universe.dataset, universe.question, universe.group):
        meta, h = read_question(question_path(folder, ds, qid), key, ds, qid)
        if len(h):
            vectors.append(h)
        for row in meta["rows"]:
            if len(row["slots"]) != 7 or len(row["outcomes"]) != 7:
                raise ValueError("missing attempts")
            keys.append((ds, qid, group))
            rows.append(row)
    if not rows:
        raise Infeasible("no reference Search")
    hidden = np.concatenate(vectors)
    del vectors
    tab = np.zeros((len(rows), 7, len(TAB)))
    lp = np.zeros((len(rows), 7, 3))
    action_lp = np.zeros_like(lp)
    y = np.zeros((len(rows), 7), dtype=int)
    valid = np.zeros((len(rows), 7), dtype=bool)
    context = []
    for i, row in enumerate(rows):
        for j, (slot, outcome) in enumerate(zip(row["slots"], row["outcomes"])):
            if slot["reason"] is None:
                valid[i, j] = True
                tab[i, j], lp[i, j], action_lp[i, j] = slot["tab"], slot["lp"], slot["action_lp"]
                if not blinded:
                    if outcome is None or outcome["y"] not in (0, 1):
                        raise ValueError("missing or invalid retrieval outcome")
                    y[i, j] = outcome["y"]
                context.append(slot["context"])
            else:
                context.append(dict(question="", history="", current=""))
    if not valid[:, 0].all():
        raise ValueError("invalid reference")
    layout = Layout(*(np.asarray(x) for x in zip(*keys)))
    steps = np.asarray([row["t"] for row in rows])
    screen = {} if blinded else {ds: _screen([r for d, r in zip(layout.dataset, rows) if d == ds])
                                 for ds in np.unique(layout.dataset)}
    index = np.asarray([r["index"]["title"] + r["index"]["full"] for r in rows], dtype=float)
    title_route = None if blinded else np.asarray([[bool(o and o["title_route"]) for o in r["outcomes"][1:]]
                                                  for r in rows])
    del rows
    emb = context_embeddings(context, encoder)
    return Frame(universe, layout, steps, tab, lp, context, emb, hidden, tuple(layers), valid[:, 1:], y,
                 index=index, title_route=title_route, blinded=blinded, action_lp=action_lp), screen


def bundle_hash(path, universe, key):
    """Validate every completed question before publishing any scores."""
    hashes = []
    for ds, qid in zip(universe.dataset, universe.question):
        p = question_path(path, ds, qid)
        item = json.loads(p.with_suffix(".json").read_bytes())
        if item["key"] != key or file_sha256(p) != item["sha256"]:
            raise ValueError("wrong or damaged question checkpoint")
        hashes.append([str(ds), str(qid), item["sha256"]])
    return digest(hashes)
