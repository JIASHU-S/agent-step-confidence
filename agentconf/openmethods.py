"""Probe and text baseline of the open-retrieval study (protocols/open_retrieval_v1.md, section 5).

Both are trained by the same procedure, so neither side gets more supervision than the other:
    * Search and Finish steps have separate models. An unparsable step gets the lowest score.
    * The Search model predicts whether a new supporting paragraph is returned; the Finish model, whether the answer is
      correct. Where searches can return a paragraph again (the old environment), repeats are a third Search class.
    * The regularisation strength of each model, then the candidate (layer for the probe, feature set for the text
      baseline), is chosen by AUROC on question-grouped 5-fold out-of-fold scores of the training rows.

A candidate ("family") has `grid`, `prepare(a, b)` and `predict(state, y_a, C, k)`; everything in it, including
centring and vocabularies, is fitted on the rows `a`. Labels of the target rows are never read.
"""
import numpy as np
from scipy import sparse
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler, normalize as unit

from .metrics import auroc
from .text import normalize, tokens

SEARCH_CLASS = {"search_ok": 0, "search_distractor": 1, "search_nomatch": 1, "search_repeat": 2}
LOWEST = 1e-5


# ---------------------------------------------------------------- candidates

def _fit_proba(make, Xa, y, Xb, k):
    """Class probabilities with one column per class, also when a class is missing from the training rows."""
    out = np.zeros((Xb.shape[0], k))
    if len(set(y)) < 2:
        out[:, y[0]] = 1.0
    else:
        clf = make().fit(Xa, y)
        out[:, clf.classes_] = clf.predict_proba(Xb)
    return out


class LinearStates:
    """L2 logistic regression on centred, unit-length hidden states with all dimensions kept. The fit is done in the
    row space of the training rows, which gives the same solution as the original space."""
    grid = (0.05, 0.2, 1.0, 5.0, 20.0)

    def __init__(self, X):
        self.X = np.asarray(X, np.float32)

    def prepare(self, a, b):
        mu = self.X[a].mean(0, keepdims=True)
        A, B = unit(self.X[a] - mu).astype(np.float64), unit(self.X[b] - mu).astype(np.float64)
        if A.shape[1] <= A.shape[0]:
            return A, B
        w, U = np.linalg.eigh(A @ A.T)
        keep = w > 1e-8 * max(w.max(), 1e-12)
        s = np.sqrt(w[keep])
        return U[:, keep] * s, (B @ A.T) @ (U[:, keep] / s)

    def predict(self, state, y, C, k):
        return _fit_proba(lambda: LogisticRegression(C=C, max_iter=2000), state[0], y, state[1], k)


class Trees:
    grid = (0.01, 0.1, 1.0, 10.0)

    def __init__(self, tab):
        self.tab = tab

    def prepare(self, a, b):
        return self.tab[a], self.tab[b]

    def predict(self, state, y, C, k):
        return _fit_proba(lambda: HistGradientBoostingClassifier(
            max_iter=150, learning_rate=0.05, max_leaf_nodes=8, l2_regularization=1 / C, random_state=0),
            state[0], y, state[1], k)


class TextLogistic:
    """Logistic regression on the standardised table, optionally with TF-IDF or sentence embeddings."""
    grid = (0.01, 0.1, 1.0, 10.0)

    def __init__(self, tab, ctx=None, emb=None):
        self.tab, self.ctx, self.emb = tab, ctx, emb

    def prepare(self, a, b):
        sc = StandardScaler().fit(self.tab[a])
        A, B = [sc.transform(self.tab[a])], [sc.transform(self.tab[b])]
        if self.emb is not None:
            A.append(self.emb[a])
            B.append(self.emb[b])
        if self.ctx is None:
            return np.hstack(A), np.hstack(B)
        for part in ("question", "history", "current"):
            v = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=20000)
            texts = [self.ctx[i][part] for i in a]
            try:
                A.append(v.fit_transform(texts))
            except ValueError:  # no term occurs twice, e.g. every history is empty
                continue
            B.append(v.transform([self.ctx[i][part] for i in b]))
        return tuple(sparse.hstack([sparse.csr_matrix(x) for x in xs]).tocsr() for xs in (A, B))

    def predict(self, state, y, C, k):
        return _fit_proba(lambda: LogisticRegression(C=C, max_iter=5000), state[0], y, state[1], k)


def probe_families(mean, last, layers):
    """One candidate per stored layer: unit-length mean and last-token states side by side. mean, last: [n, L, d]."""
    return {f"layer{l}": LinearStates(np.hstack([unit(mean[:, j]), unit(last[:, j])])) for j, l in enumerate(layers)}


def text_families(tab, ctx, emb):
    return {"handcrafted": TextLogistic(tab), "tfidf": TextLogistic(tab, ctx=ctx),
            "embedding": TextLogistic(tab, emb=emb), "trees": Trees(tab)}


# ---------------------------------------------------------------- shared training procedure

def labels(steps, etypes):
    """kind, binary correctness and the class used by the model of that kind."""
    kind = np.array([s["kind"] for s in steps])
    y = np.array([int(s["correct"]) for s in steps])
    cls = np.array([SEARCH_CLASS[e] if k == "Search" else 1 - c for e, k, c in zip(etypes, kind, y)])
    return kind, y, cls  # class 0 is always "correct"


def fit_by_action(family, kind, cls, groups, tr, te, n_splits=5):
    """Returns {"oof", "pred", "cond", "C"}: out-of-fold scores on `tr`, scores on `te`, and for searches on `te` the
    probability of a supporting paragraph given that the paragraph is new."""
    oof, pred, cond = np.full(len(tr), LOWEST), np.full(len(te), LOWEST), np.full(len(te), np.nan)
    chosen = {}
    for action, k in (("Search", 3), ("Finish", 2)):
        a, b = np.flatnonzero(kind[tr] == action), np.flatnonzero(kind[te] == action)
        if not len(a):
            continue
        rows, y = tr[a], cls[tr[a]]
        n = min(n_splits, len(set(groups[rows])))
        folds = list(GroupKFold(n).split(rows, y, groups[rows])) if n > 1 else []
        states = [(i, j, family.prepare(rows[i], rows[j])) for i, j in folds]
        best = (-1.0, family.grid[0], np.full((len(a), k), 1.0 / k))
        for C in family.grid:
            p = np.zeros((len(a), k))
            for i, j, state in states:
                p[j] = family.predict(state, y[i], C, k)
            score = np.nan_to_num(auroc(p[:, 0], y == 0), nan=-1.0) if states else -1.0
            if score > best[0]:
                best = (score, C, p)
        chosen[action], oof[a] = best[1], best[2][:, 0]
        if len(b):
            p = family.predict(family.prepare(rows, te[b]), y, best[1], k)
            pred[b] = p[:, 0]
            if action == "Search":
                cond[b] = p[:, 0] / np.maximum(p[:, 0] + p[:, 1], 1e-12)
    return {"oof": oof, "pred": pred, "cond": cond, "C": chosen}


def select(families, kind, y, cls, groups, tr, te):
    """Fit every candidate and choose by out-of-fold AUROC over all training steps."""
    fits = {name: fit_by_action(f, kind, cls, groups, tr, te) for name, f in families.items()}
    for f in fits.values():
        f["oof_auroc"] = auroc(f["oof"], y[tr])
    best = max(fits, key=lambda n: np.nan_to_num(fits[n]["oof_auroc"], nan=-1.0))
    return {"selected": best, **fits[best], "candidates": fits}


def logit(p):
    p = np.clip(p, 1e-5, 1 - 1e-5)
    return np.log(p / (1 - p))


def stack(train_cols, y, test_cols, kind_tr, kind_te):
    """Logistic combination of scores with separate weights for Search and Finish, the same for every combination."""
    A, B, out = np.column_stack(train_cols), np.column_stack(test_cols), np.full(len(kind_te), LOWEST)
    for action in ("Search", "Finish"):
        a, b = kind_tr == action, kind_te == action
        if a.any() and b.any():
            out[b] = _fit_proba(lambda: LogisticRegression(C=10, max_iter=2000), A[a], y[a], B[b], 2)[:, 1]
    return out


# ---------------------------------------------------------------- what the agent can see

TAB = [f"t{t}" for t in range(2, 9)] + [
    "n_prev", "n_titles", "n_repeats", "last_was_repeat", "arg_len", "arg_in_q", "arg_new", "arg_in_thought",
    "same_query", "max_query_jaccard", "title_seen", "max_title_overlap", "max_obs_overlap", "last_obs_overlap",
    "q_covered", "answer_in_obs", "answer_in_q", "answer_yes_no"]


def _share(a, b):
    return len(a & b) / len(a) if a else 0.0


def text_table(steps, questions):
    """[n_steps, len(TAB)]. `steps` is ordered by (qid, t). Uses the question, earlier steps with what they returned
    (so also how often a paragraph came back) and the current step; never its outcome or a list of titles."""
    history, out = {}, []
    for s in steps:
        h = history.setdefault(s["qid"], {"queries": [], "titles": [], "obs": [], "repeats": 0, "last": False})
        arg, q = normalize(s.get("arg") or ""), set(tokens(questions[s["qid"]]))
        a, thought = set(arg.split()), set(tokens((s.get("text") or "").split("Action")[0]))
        obs = [set(tokens(o)) for o in h["obs"]]
        seen = set().union(q, *obs)
        f = dict.fromkeys(TAB, 0.0)
        if f"t{s['t']}" in f:
            f[f"t{s['t']}"] = 1.0
        f.update(n_prev=len(h["queries"]), n_titles=len(set(h["titles"])), n_repeats=h["repeats"],
                 last_was_repeat=h["last"], arg_len=len(a), arg_in_q=_share(a, q), arg_new=_share(a, a - seen),
                 arg_in_thought=_share(a, thought), max_obs_overlap=max((_share(a, o) for o in obs), default=0.0),
                 last_obs_overlap=_share(a, obs[-1]) if obs else 0.0, q_covered=_share(q, set().union(*obs)))
        if s["kind"] == "Search":
            f.update(same_query=arg in h["queries"], title_seen=arg in [normalize(t) for t in h["titles"]],
                     max_query_jaccard=max((len(a & set(p.split())) / max(len(a | set(p.split())), 1)
                                            for p in h["queries"]), default=0.0),
                     max_title_overlap=max((_share(set(tokens(t)), a) for t in h["titles"]), default=0.0))
            repeat = bool(s.get("title")) and (s.get("etype") == "search_repeat")
            h["queries"].append(arg)
            h["repeats"] += repeat
            h["last"] = repeat
            if s.get("title"):
                h["titles"].append(s["title"])
            h["obs"].append(s.get("obs") or "")
        elif s["kind"] == "Finish":
            f.update(answer_in_obs=bool(arg) and any(f" {arg} " in f" {normalize(o)} " for o in h["obs"]),
                     answer_in_q=bool(arg) and f" {arg} " in f" {normalize(questions[s['qid']])} ",
                     answer_yes_no=arg in ("yes", "no"))
        out.append([float(f[k]) for k in TAB])
    return np.array(out)


def context_embeddings(ctx, encoder):
    """Sentence embeddings of question, history and current step. Long histories keep their end."""
    if hasattr(encoder, "tok"):
        encoder.tok.truncation_side = "left"
    return np.hstack([encoder.encode([c[k] or "(none)" for c in ctx]) for k in ("question", "history", "current")])
