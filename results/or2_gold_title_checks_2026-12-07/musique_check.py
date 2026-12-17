import sys, json, time
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
ROOT = Path("F:/Jiashu/llm-uq-project/agent-conf"); sys.path.insert(0, str(ROOT))
from agentconf.openpool import Pool, _terms
from agentconf.io import read_jsonl
from agentconf.text import normalize
D = ROOT/"data/open_retrieval/musique/c8f4f8c9465fb69d31a8eae894c3fd509c4ca321"
dev, tr = read_jsonl(D/"musique_ans_v1.0_dev.jsonl"), read_jsonl(D/"musique_ans_v1.0_train.jsonl")
e = dev[0]; print(list(e), "\n", e["id"], e["question"], e["answer"], e["answer_aliases"], "\n", e["question_decomposition"], "\n", {k: str(v)[:80] for k, v in e["paragraphs"][0].items()})
for nm, X in (("dev", dev), ("train", tr)):
    print(nm, len(X), "hops", Counter(x["id"].split("__")[0] for x in X), "answerable", Counter(x.get("answerable") for x in X), "paras/q", Counter(len(x["paragraphs"]) for x in X).most_common(3), "yes/no", sum(x["answer"].lower() in ("yes", "no") for x in X))
    sup = [sum(p["is_supporting"] for p in x["paragraphs"]) for x in X]; hops = [len(x["question_decomposition"]) for x in X]
    print("   supporting != hops:", sum(a != b for a, b in zip(sup, hops)), " decomposition idx missing:", sum(any(d.get("paragraph_support_idx") is None for d in x["question_decomposition"]) for x in X))
hop = lambda x: {d["id"] for d in x["question_decomposition"]}
A, B = set().union(*map(hop, dev)), set().union(*map(hop, tr)); print("single-hop ids dev", len(A), "train", len(B), "shared", len(A & B))
def comps(X):
    root = {}
    def f(a):
        root.setdefault(a, a)
        while root[a] != a: root[a] = root[root[a]]; a = root[a]
        return a
    for x in X:
        h = sorted(map(str, hop(x)))
        for k in h[1:]: root[f(h[0])] = f(k)
        f(h[0])
    return Counter(f(str(sorted(map(str, hop(x)))[0])) for x in X)
c = comps(dev); print("dev components", len(c), "largest", c.most_common(5))
rng = np.random.default_rng(0); s = [dev[i] for i in rng.permutation(len(dev))[:600]]; c = comps(s); print("random 600: components", len(c), "largest", [v for _, v in c.most_common(6)])
used, n = set(), 0
for i in rng.permutation(len(dev)):
    h = hop(dev[i])
    if not h & used: used |= h; n += 1
print("greedy set with no shared single hop:", n, "(of", len(dev), ")")
P = lambda X: [(p["title"], p["paragraph_text"]) for x in X for p in x["paragraphs"]]
t = time.time(); pd_, pa = Pool(P(dev)), None; print("dev pool: versions", pd_.n_versions, "ids", len(pd_), "titles", len(set(pd_.titles)), "%.0fs" % (time.time()-t))
t = time.time(); pa = Pool(P(dev)+P(tr)); print("dev+train pool: versions", pa.n_versions, "ids", len(pa), "titles", len(set(pa.titles)), "%.0fs" % (time.time()-t))
by = defaultdict(list)
for i, ti in enumerate(pa.titles): by[ti].append(i)
print("titles with >1 id", sum(len(v) > 1 for v in by.values()), "max", max(map(len, by.values())), "| raw same-title versions merged", pa.n_versions-len(pa))
J = []
vs = defaultdict(set)
for a, b in P(dev)+P(tr): vs[a].add(b)
for v in list(vs.values()):
    v = [set(_terms(x)) for x in list(v)[:30]]; J += [len(a & b)/max(1, len(a | b)) for i, a in enumerate(v) for b in v[:i]]
J = np.array(J); print("same-title Jaccard hist", dict(zip(["<.2", ".2-.3", ".3-.4", ".4-.5", ".5-.6", ".6-.8", ">=.8"], np.histogram(J, [0, .2, .3, .4, .5, .6, .8, 1.01])[0].tolist())))
S = [dev[i] for i in rng.permutation(len(dev))[:500]]
for nm, pool in (("dev pool", pd_), ("dev+train", pa)):
    hit = tit = n = 0; qh = 0
    for x in S:
        g = {pool.id_of(p["title"], p["paragraph_text"]) for p in x["paragraphs"] if p["is_supporting"]}
        for p in x["paragraphs"]:
            if p["is_supporting"]: n += 1; i = pool.search(p["title"]); hit += pool.ids[i] in g; tit += pool.titles[i] == p["title"]
        i = pool.search(x["question"]); qh += pool.ids[i] in g
    subq = np.mean([pool.ids[pool.search(x["question_decomposition"][0]["question"])] in {pool.id_of(p["title"], p["paragraph_text"]) for p in x["paragraphs"] if p["is_supporting"]} for x in S])
    tq = np.mean([pool.ids[pool.search(x["paragraphs"][x["question_decomposition"][0]["paragraph_support_idx"]]["title"] + " " + x["question_decomposition"][0]["question"])] in {pool.id_of(p["title"], p["paragraph_text"]) for p in x["paragraphs"] if p["is_supporting"]} for x in S])
    print(nm, "gold title -> gold paragraph %.3f (same title %.3f) | question -> gold %.3f | first sub-question -> gold %.3f | title+sub-question -> gold %.3f" % (hit/n, tit/n, qh/len(S), subq, tq))
