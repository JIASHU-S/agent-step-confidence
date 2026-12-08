"""Matched source pair of the open-retrieval study (protocols/open_retrieval_v1.md, section 6).

M-query writes the next search query and M-ans answers the question. Both get the same 2Wiki question and the same
evidence, and no document titles. A query is labelled as in the agent's episodes: it is run on the full 2Wiki pool,
paragraphs already read are skipped, and it is correct when it returns a supporting paragraph.

These files are not part of openrun.COLLECTION_CODE, so trajectories collected before them stay valid.
"""
import hashlib

import numpy as np

from .openagent import _short_answer
from .opendata import gold_ids, source_hop
from .openpool import OpenEnv, Pool
from .openprompts import ANSWER_LINE
from .openrun import COLLECTION_CODE, code_sha256, load_records
from .text import f1

TASKS = ("ans", "query")
SOURCE_CODE = COLLECTION_CODE + ["agentconf/openquery.py", "scripts/32_open_query_source.py"]
ROLES = ("pilot", "main", "reserve1", "reserve2")
MIN_MINORITY = 300  # per model and task, over all collected questions
MIN_PILOT_SHARE = 0.05  # smaller class of a task in the pilot: 300 of the 6000 questions available

QUERY_SYSTEM = ("You plan searches for multi-hop questions. Given the question and the paragraphs already read, reply "
                "with one search query that finds the paragraph to read next in a large collection of Wikipedia "
                "paragraphs, with no explanation.")
ANSWER_SYSTEM = ("You answer multi-hop questions. Given the question and the paragraphs already read, reply with the "
                 "answer to the question only, as a short phrase, with no explanation.")
_FILM = "Question: What is the nationality of the director of the film Spirited Away?\n"
_READ = ("Already read:\n[Spirited Away] Spirited Away is a 2001 Japanese animated fantasy film written and directed "
         "by Hayao Miyazaki.\n")
EXAMPLES = [(_FILM, False, {"query": "Spirited Away", "ans": "Japanese"}),
            (_FILM + _READ, True, {"query": "Hayao Miyazaki", "ans": "Japanese"})]


def source_code_sha256():
    return code_sha256(SOURCE_CODE)


def source_ids(role, manifest):
    s = manifest["splits"]["2wiki_source"]
    return {"pilot": s["pilot"], "main": s["main"], "reserve1": s["reserve"][:1000], "reserve2": s["reserve"][1000:]}[role]


def load_source(manifest):
    """All 2Wiki records by ID, and the same document pool as the 2Wiki episodes."""
    records = load_records("2wiki", manifest)
    pool = Pool(p for r in records for p in r["paragraphs"])
    if hashlib.sha256("\n".join(pool.ids).encode()).hexdigest() != manifest["document_pools"]["2wiki"]["ids_sha256"]:
        raise SystemExit("the 2wiki document pool differs from the manifest")
    return {r["id"]: r for r in records}, pool


def query_messages(task, context, has_read):
    def ask(read):
        if task == "ans":
            return ANSWER_LINE
        return "What should be searched for next?" if read else "What should be searched for first?"

    msgs = [{"role": "system", "content": {"query": QUERY_SYSTEM, "ans": ANSWER_SYSTEM}[task]}]
    for text, read, answer in EXAMPLES:
        msgs += [{"role": "user", "content": text + ask(read)}, {"role": "assistant", "content": answer[task]}]
    return msgs + [{"role": "user", "content": context + ask(has_read)}]


def query_item(record, pool, hop):
    """Environment that labels the query, and the context both tasks share. For hop 2 the first supporting paragraph
    has been read."""
    gold = gold_ids(record, pool)
    env, context = OpenEnv(pool, gold, record["answers"]), f"Question: {record['question']}\n"
    if hop == 2:
        i = pool.ids.index(gold[0])
        env.read.add(gold[0])
        context += f"Already read:\n[{pool.titles[i]}] {' '.join(pool.texts[i].split()[:env.max_obs_words])}\n"
    return env, context


def run_query_item(model, tok, record, pool, layers, max_new_tokens=32):
    """Both tasks on one question. Returns (row, features); the features have a leading task axis in TASKS order."""
    hop = source_hop(record["id"])
    env, context = query_item(record, pool, hop)
    row, feats = {"id": record["id"], "hop": hop, "question": record["question"], "gold": record["answers"][0]}, []
    for task in TASKS:
        raw, ans, f = _short_answer(model, tok, query_messages(task, context, hop == 2), layers, max_new_tokens)
        if task == "ans":
            score = max(f1(ans, a) for a in record["answers"])
            lab = {"correct": int(score >= env.finish_f1), "f1": score}
        else:
            _, lab = env.step("Search", ans)
            lab = {k: lab[k] for k in ("correct", "etype", "pid", "title", "requery")}
        row[task] = {"raw": raw, "answer": ans, **lab, "lp_mean": f["lp_mean"], "n_tokens": f["n_tokens"]}
        feats.append(f)
    return row, {k: np.stack([f[k] for f in feats]) for k in ("mean", "last")}


def label_counts(rows):
    """Label counts per task, and the smaller class with its 95% Clopper-Pearson interval."""
    from scipy.stats import beta

    out, n = {"questions": len(rows)}, len(rows)
    for task in TASKS:
        c = sum(r[task]["correct"] for r in rows)
        m = min(c, n - c)
        out[task] = {"correct": c, "wrong": n - c, "minority_share": m / n,
                     "interval": [float(beta.ppf(0.025, m, n - m + 1)) if m else 0.0,
                                  float(beta.ppf(0.975, m + 1, n - m))],
                     "by_hop": {h: [sum(r[task]["correct"] for r in rows if r["hop"] == h),
                                    sum(r["hop"] == h for r in rows)] for h in (1, 2)}}
    return out
