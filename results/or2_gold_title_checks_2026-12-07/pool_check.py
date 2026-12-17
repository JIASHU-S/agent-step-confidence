# Open-pool retrieval feasibility. Uses dataset files and LEGACY TRAIN queries only.
import sys, json, hashlib
from collections import Counter
from pathlib import Path
import numpy as np
from scipy import sparse
ROOT = Path("F:/Jiashu/llm-uq-project/agent-conf"); sys.path.insert(0, str(ROOT))
from sklearn.feature_extraction.text import CountVectorizer
import pyarrow.parquet as pq
from agentconf.data import load_2wiki_parquet, _hotpot_record
from agentconf.runs import load_run
from agentconf.text import normalize, tokens
man = json.loads((ROOT/"manifests/heldout_v1/heldout_manifest.json").read_text(encoding="utf-8"))
hp = [_hotpot_record(r) for r in pq.read_table(ROOT/man["dataset"]["local_path"]).to_pylist()]
w2 = load_2wiki_parquet(ROOT/json.loads((ROOT/"manifests/source_swap/data.json").read_text())["datasets"]["2wikimultihopqa_dev"]["local_path"])
class Pool:
    def __init__(s, exs):
        s.key = {}; s.title = []; docs = []
        for e in exs:
            for t, p in zip(e["titles"], e["sentences"]):
                k = (t, " ".join(x.strip() for x in p))
                if k not in s.key: s.key[k] = len(docs); s.title.append(t); docs.append(tokens(t)*2 + tokens(k[1]))
        s.cv = CountVectorizer(analyzer=lambda d: d); tf = s.cv.fit_transform(docs).astype(float).tocsr()
        ln = np.asarray(tf.sum(1)).ravel(); n = len(docs); df = np.bincount(tf.indices, minlength=tf.shape[1]); idf = np.log(1+(n-df+.5)/(df+.5))
        r = np.repeat(np.arange(n), np.diff(tf.indptr)); tf.data = idf[tf.indices]*tf.data*2.2/(tf.data+1.2*(.25+.75*ln[r]/ln.mean())); s.W = tf.tocsc()
        s.exact = {}
        for i, t in enumerate(s.title): s.exact.setdefault(normalize(t), i)
        s.n = n; s.dup = sum(c > 1 for c in Counter(s.title).values())
    def top(s, q, k=1):
        ids = [s.cv.vocabulary_[t] for t in tokens(q) if t in s.cv.vocabulary_]
        sc = np.asarray(s.W[:, ids].sum(1)).ravel() if ids else np.zeros(s.n)
        o = list(np.argsort(-sc, kind="stable")[:k+1]); e = s.exact.get(normalize(q))
        if e is not None: o = [e]+[i for i in o if i != e]
        return [s.title[i] for i in o[:k]]
for nm, exs in (("hotpot", hp), ("2wiki", w2)):
    P = Pool(exs); rng = np.random.default_rng(0); S = [exs[i] for i in rng.choice(len(exs), 500, replace=False)]
    f = lambda k: np.mean([bool(set(P.top(e["question"], k)) & set(e["supporting_titles"])) for e in S])
    print(nm, "questions", len(exs), "unique paragraphs", P.n, "titles with >1 paragraph", P.dup, "| question as query: any gold in top1 %.3f top3 %.3f top5 %.3f" % (f(1), f(3), f(5)))
    print("   gold title as query returns it: %.3f" % np.mean([P.top(t)[0] == t for e in S for t in e["supporting_titles"]]))
    if nm == "hotpot":
        gold = {e["id"]: set(e["supporting_titles"]) for e in exs}
        for m in ("qwen7b", "llama8b"):
            _, _, st = load_run(ROOT/"runs"/m); st = [s for s in st if s["split"] == "train" and s["kind"] == "Search"]
            first = [s for s in st if s["t"] == 1]
            print("   replay", m, "first searches: closed correct %.3f open correct %.3f | all searches same paragraph %.3f" % (np.mean([s["correct"] for s in first]), np.mean([P.top(s["arg"])[0] in gold[s["qid"]] for s in first]), np.mean([P.top(s["arg"])[0] == s["title"] for s in st])))
# 2Wiki availability
