"""Open-pool retrieval environment (protocols/open_retrieval_v1.md, section 4).

All paragraphs of a dataset form one pool and the agent is not shown any titles. A paragraph has a stable ID, and
retrieval, support labels, the read set and action equivalence all use that ID, never the title.

An agent's search skips the paragraphs it has already been given and returns the next best one.

Paragraph IDs: paragraphs with the same title whose token sets have Jaccard >= SAME_PARAGRAPH are versions of one
paragraph (connected components) and share an ID. The longest version is the one returned (ties: smallest sha256).
"""
import hashlib
from collections import Counter, defaultdict

import numpy as np
from scipy import sparse

from .sources import fold
from .text import f1, normalize, tokens

SAME_PARAGRAPH = 0.5
NO_MATCH = "No matching document."


def _terms(text):
    return tokens(fold(text))


def _sha(title, text):
    return hashlib.sha256(f"{title}\n{text}".encode()).hexdigest()


def group_versions(texts, threshold=SAME_PARAGRAPH):
    """Connected components of same-title paragraph texts: a list of index lists."""
    sets = [set(_terms(t)) for t in texts]
    root = list(range(len(texts)))

    def find(i):
        while root[i] != i:
            i = root[i]
        return i

    for i in range(len(texts)):
        for j in range(i):
            union = sets[i] | sets[j]
            if not union or len(sets[i] & sets[j]) / len(union) >= threshold:
                root[find(i)] = find(j)
    groups = defaultdict(list)
    for i in range(len(texts)):
        groups[find(i)].append(i)
    return list(groups.values())


class Pool:
    """Immutable paragraph pool with exact-title-then-BM25 search. Documents are stored in ID order, so equal scores
    resolve to the smallest ID and the result does not depend on the input order."""

    def __init__(self, paragraphs, k1=1.2, b=0.75):
        by_title = defaultdict(set)
        for title, text in paragraphs:
            by_title[title].add(text)
        docs, self._id_of = [], {}
        for title, versions in by_title.items():
            versions = sorted(versions)
            for group in group_versions(versions):
                members = [versions[i] for i in group]
                text = min(members, key=lambda t: (-len(t), _sha(title, t)))
                pid = _sha(title, text)[:16]
                docs.append((pid, title, text))
                for m in members:
                    self._id_of[(title, m)] = pid
        docs.sort()
        self.ids = [d[0] for d in docs]
        if len(set(self.ids)) != len(self.ids):
            raise ValueError("paragraph ID collision")
        self._at = {pid: i for i, pid in enumerate(self.ids)}
        self.titles = [d[1] for d in docs]
        self.texts = [d[2] for d in docs]
        self.n_versions = len(self._id_of)
        self._by_title = defaultdict(list)
        for i, t in enumerate(self.titles):
            self._by_title[normalize(fold(t))].append(i)
        self._index(k1, b)

    def __len__(self):
        return len(self.ids)

    def _index(self, k1, b):
        # Titles count twice, as in env.HotpotEnv, so a query naming an entity prefers that entity's own paragraph.
        self.vocab, rows, cols, vals = {}, [], [], []
        lens = np.zeros(len(self.ids))
        for i, (title, text) in enumerate(zip(self.titles, self.texts)):
            tf = Counter(_terms(title) * 2 + _terms(text))
            lens[i] = sum(tf.values())
            for t, c in tf.items():
                rows.append(i)
                cols.append(self.vocab.setdefault(t, len(self.vocab)))
                vals.append(c)
        rows, cols, tf = np.array(rows, int), np.array(cols, int), np.array(vals, float)
        n = len(self.ids)
        df = np.bincount(cols, minlength=len(self.vocab))
        idf = np.log(1 + (n - df + 0.5) / (df + 0.5))
        w = idf[cols] * tf * (k1 + 1) / (tf + k1 * (1 - b + b * lens[rows] / max(lens.mean(), 1e-9)))
        self._w = sparse.csc_matrix((w, (rows, cols)), shape=(n, len(self.vocab)))

    def scores(self, query):
        out = np.zeros(len(self.ids))
        for t, c in sorted(Counter(_terms(query)).items()):
            j = self.vocab.get(t)
            if j is not None:
                a, b = self._w.indptr[j], self._w.indptr[j + 1]
                out[self._w.indices[a:b]] += c * self._w.data[a:b]
        return out

    def search(self, query, skip=()):
        """Index of the paragraph Search[query] returns, or None. Paragraphs whose ID is in `skip` are not returned."""
        q = normalize(fold(query))
        if not q:
            return None
        skipped = {self._at[pid] for pid in skip}
        same = [i for i in self._by_title.get(q, ()) if i not in skipped]
        if len(same) == 1:
            return same[0]
        s = self.scores(query)
        s[list(skipped)] = 0.0
        if same:
            return max(same, key=lambda i: (s[i], -i))
        best = int(np.argmax(s))
        return best if s[best] > 0 else None

    def id_of(self, title, text):
        """ID of a dataset paragraph (any version). Raises KeyError for a paragraph that is not in the pool."""
        return self._id_of[(title, text)]


def action_class(kind, arg, pool=None, skip=()):
    """Equivalence class of an action for sampling consistency and semantic entropy.

    With `pool`, two searches agree when they would return the same paragraph at this step, given the paragraphs
    already read (`skip`). This is the main P2 comparator; it looks up the index.
    Without it, they agree when the normalised query is the same, and no retrieval is done.
    """
    if kind not in ("Search", "Finish"):
        return "invalid"
    text = normalize(fold(arg or ""))
    if not text:
        return f"{kind}:<empty>"
    if kind == "Finish" or pool is None:
        return f"{kind}:text:{text}"
    i = pool.search(arg, skip)
    return "Search:<none>" if i is None else f"Search:id:{pool.ids[i]}"


class OpenEnv:
    """One episode. `gold_ids`: supporting paragraph IDs; `answers`: gold answer and aliases.

    skip_read: searches pass over paragraphs returned earlier, so every hit is new; `requery` marks a step whose query
    would have returned an earlier paragraph otherwise (a diagnostic, not a label). Without it (the matched source
    task, where a title is picked from a list) returning to an earlier paragraph is a wrong step, `search_repeat`.
    """

    def __init__(self, pool, gold_ids, answers, max_obs_words=300, finish_f1=0.5, skip_read=True):
        self.skip_read = skip_read
        self.pool, self.gold_ids, self.answers = pool, frozenset(gold_ids), list(answers)
        self.max_obs_words, self.finish_f1 = max_obs_words, finish_f1
        self.read, self.done, self.answer = set(), False, None

    def step(self, kind, arg):
        """Returns (observation, label). label: correct, etype, pid, title, and f1 for Finish."""
        base = {"correct": 0, "pid": None, "title": None, "f1": None, "requery": False}
        if kind == "Search":
            i = self.pool.search(arg)
            if self.skip_read and i is not None and self.pool.ids[i] in self.read:
                base["requery"] = True
                i = self.pool.search(arg, self.read)
            if i is None:
                return NO_MATCH, {**base, "etype": "search_nomatch"}
            pid, title = self.pool.ids[i], self.pool.titles[i]
            if pid in self.read:
                etype = "search_repeat"
            elif pid in self.gold_ids:
                etype = "search_ok"
            else:
                etype = "search_distractor"
            self.read.add(pid)
            words = self.pool.texts[i].split()
            text = " ".join(words[:self.max_obs_words]) + (" ..." if len(words) > self.max_obs_words else "")
            return f"[{title}] {text}", {**base, "correct": int(etype == "search_ok"), "etype": etype, "pid": pid,
                                         "title": title}
        if kind == "Finish":
            self.done, self.answer = True, arg
            score = max(f1(arg, a) for a in self.answers)
            ok = score >= self.finish_f1
            return "Episode finished.", {**base, "correct": int(ok), "f1": score,
                                         "etype": "finish_ok" if ok else "finish_wrong"}
        return "Invalid action. Use Search[...] or Finish[...].", {**base, "etype": "invalid"}
