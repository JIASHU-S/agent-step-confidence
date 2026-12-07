"""Datasets and question selection for the open-retrieval study (protocols/open_retrieval_v1.md, sections 3 and 4).

Every dataset becomes a list of records
    id, question, answers (gold answer, then aliases), paragraphs [(title, text)], gold [indices into paragraphs],
    hops (single-hop question IDs; MuSiQue only), type
and selection reads only IDs, question texts and the listed filters, never model outputs.
"""
import hashlib
from collections import defaultdict

import numpy as np

from .heldout import NEAR_DUP_COSINE, hash_order
from .io import read_jsonl
from .text import normalize

SALT = "open-retrieval-v1:"


# ---------------------------------------------------------------- records

def from_hotpot(e):
    """HotpotQA / 2Wiki record of agentconf.data -> open-retrieval record. `gold` is None when a supporting title is
    missing from the context or appears there with more than one text (the annotation cannot say which)."""
    paragraphs = [(t, " ".join(s.strip() for s in sents)) for t, sents in zip(e["titles"], e["sentences"])]
    where = defaultdict(list)
    for i, (t, _) in enumerate(paragraphs):
        where[t].append(i)
    order = e.get("supporting_ordered") or e["supporting_titles"]
    ok = all(len({paragraphs[i][1] for i in where[t]}) == 1 for t in order)
    return {"id": e["id"], "question": e["question"], "answers": [e["answer"]], "paragraphs": paragraphs,
            "gold": [where[t][0] for t in order] if ok else None, "hops": [], "type": e.get("type", "")}


def from_musique(e):
    paragraphs = [(p["title"], p["paragraph_text"]) for p in e["paragraphs"]]
    gold = [d["paragraph_support_idx"] for d in e["question_decomposition"]]
    return {"id": e["id"], "question": e["question"], "answers": [e["answer"], *e["answer_aliases"]],
            "paragraphs": paragraphs, "gold": gold if all(g is not None for g in gold) else None,
            "hops": [str(d["id"]) for d in e["question_decomposition"]], "type": e["id"].split("__")[0]}


def load_musique(path):
    return [from_musique(e) for e in read_jsonl(path)]


def gold_ids(record, pool):
    return [pool.id_of(*record["paragraphs"][i]) for i in record["gold"]]


def hop_groups(records):
    """Question ID -> group name: questions that share a single-hop question, directly or through others, form one
    group (named after its smallest question ID). Questions without hops are their own group."""
    root = {}

    def find(a):
        root.setdefault(a, a)
        while root[a] != a:
            root[a] = root[root[a]]
            a = root[a]
        return a

    for r in records:
        for h in r["hops"]:
            root[find(("hop", h))] = find(("q", r["id"]))
    members = defaultdict(list)
    for r in records:
        members[find(("q", r["id"]))].append(r["id"])
    return {q: min(ids) for ids in members.values() for q in ids}


# ---------------------------------------------------------------- selection

class Selector:
    """Greedy selection without near-duplicates across everything selected so far.

    The TF-IDF vectoriser (word 1-2 grams over normalised text) is fitted once on all candidates and references.
    A candidate is skipped when its normalised text equals, or its cosine reaches `cosine` with, a reference question
    or any question already selected by this object, so earlier calls have priority over later ones.
    """

    def __init__(self, candidates, references, cosine=NEAR_DUP_COSINE):
        """candidates: {dataset: [(id, question)]}; references: {name: [question]}"""
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.cosine, self.row, self.text = cosine, {}, []
        for ds, items in candidates.items():
            for i, q in items:
                if (ds, i) in self.row:
                    raise ValueError(f"duplicate ID {i} in {ds}")
                self.row[(ds, i)] = len(self.text)
                self.text.append(normalize(q))
        n = len(self.text)
        self.ref_rows = {}
        for name, qs in references.items():
            self.ref_rows[name] = range(len(self.text), len(self.text) + len(qs))
            self.text += [normalize(q) for q in qs]
        vec = TfidfVectorizer(ngram_range=(1, 2), token_pattern=r"(?u)\b\w+\b")
        self.V = vec.fit_transform(self.text).tocsr()
        self.blocked = np.zeros(len(self.text), bool)  # references and selected questions
        self.blocked[n:] = True
        self.seen = set(self.text[n:])
        self.selected = set()

    def _near(self, rows, others):
        """Per row: does any row in `others` (array) reach the cosine threshold?"""
        if not len(others):
            return np.zeros(len(rows), bool)
        return np.asarray((self.V[rows] @ self.V[others].T).max(axis=1).todense()).ravel() >= self.cosine - 1e-12

    def take(self, dataset, ids, n, chunk=500):
        """First n acceptable IDs of `ids` in sha256(SALT + dataset + ':' + id) order, and the skip counts."""
        order = [i for i in hash_order(ids, f"{SALT}{dataset}:") if (dataset, i) not in self.selected]
        out, report = [], {"same_text": 0, "near_duplicate": 0}
        for a in range(0, len(order), chunk):
            if len(out) == n:
                break
            part = order[a:a + chunk]
            rows = np.array([self.row[(dataset, i)] for i in part])
            near = self._near(rows, np.flatnonzero(self.blocked))
            within = (self.V[rows] @ self.V[rows].T).toarray() >= self.cosine - 1e-12
            new = []  # positions accepted in this chunk
            for k, i in enumerate(part):
                if len(out) == n:
                    break
                if self.text[rows[k]] in self.seen:
                    report["same_text"] += 1
                elif near[k] or within[k, new].any():
                    report["near_duplicate"] += 1
                else:
                    new.append(k)
                    self.seen.add(self.text[rows[k]])
                    self.selected.add((dataset, i))
                    out.append(i)
            self.blocked[rows[new]] = True
        return out, report

    def conflicts(self, pools):
        """Independent check of the result. pools: {name: (dataset, ids)}. Counts, for every pair of pools and every
        pool against every reference set, shared IDs, equal normalised texts and question pairs at or above the
        cosine threshold. Within a pool only distinct questions are compared."""
        rows = {k: np.array([self.row[(ds, i)] for i in ids], int) for k, (ds, ids) in pools.items()}
        names, out = list(pools), {}
        for x, a in enumerate(names):
            others = [(b, rows[b]) for b in names[x:]] + [(f"ref:{k}", np.array(v, int)) for k, v in self.ref_rows.items()]
            for b, rb in others:
                S = (self.V[rows[a]] @ self.V[rb].T).tocoo()
                high = S.data >= self.cosine - 1e-12
                ta = [self.text[i] for i in rows[a]]
                if a == b:
                    res = {"ids": len(pools[a][1]) - len(set(pools[a][1])), "same_text": len(ta) - len(set(ta)),
                           "near": int((high & (S.row < S.col)).sum())}
                else:
                    ids = 0
                    if b in pools and pools[a][0] == pools[b][0]:
                        ids = len(set(pools[a][1]) & set(pools[b][1]))
                    res = {"ids": ids, "same_text": len(set(ta) & {self.text[i] for i in rb}), "near": int(high.sum())}
                out[f"{a} | {b}"] = res
        return out


def source_hop(qid):
    """1 or 2, fixed per matched-source question by hash: half the items have the first paragraph already read."""
    return int(hashlib.sha256(f"{SALT}source-hop:{qid}".encode()).hexdigest()[:8], 16) % 2 + 1
