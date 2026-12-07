"""Select the questions of the open-retrieval study once (protocols/open_retrieval_v1.md, sections 3 and 4). CPU.

    python scripts/26_open_questions.py            # writes manifests/open_retrieval/questions_v1.json
    python scripts/26_open_questions.py --verify   # re-derives the selection and compares it with the saved file
    python scripts/26_open_questions.py --download # fetches the pinned dataset files that are missing (~335 MB in all)

Priority: HotpotQA, MuSiQue, 2Wiki targets (each test, train, pilot), then the matched 2Wiki source (pilot, main,
reserve). Reads question IDs and texts, the supporting-paragraph annotation and, for the source, the gold answer to
drop yes/no questions. No model output is read. The saved file has to show zero conflicts between all pools.
"""
import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agentconf.data import _hotpot_record, load_2wiki_parquet, load_trivia_parquet  # noqa: E402
from agentconf.io import write_json  # noqa: E402
from agentconf.opendata import (SALT, Selector, from_hotpot, gold_ids, hop_groups, load_musique)  # noqa: E402
from agentconf.openpool import SAME_PARAGRAPH, Pool  # noqa: E402
from agentconf.openrun import checked_path as checked, file_sha256, text_sha256  # noqa: E402
from agentconf.sources import PILOT_RESERVED, order_2wiki, select_2wiki  # noqa: E402

MUSIQUE_REV = "c8f4f8c9465fb69d31a8eae894c3fd509c4ca321"
MUSIQUE = {
    "repo": "dgslibisey/MuSiQue", "revision": MUSIQUE_REV,
    "license": "CC BY 4.0 (official repository StonyBrookNLP/musique)",
    "files": {"dev": {"local_path": f"data/open_retrieval/musique/{MUSIQUE_REV}/musique_ans_v1.0_dev.jsonl",
                      "sha256": "15fa63794d18a94ce12411aca6e2327e65b6e83b0b1490efab3f1962e48abf3b"},
              "train": {"local_path": f"data/open_retrieval/musique/{MUSIQUE_REV}/musique_ans_v1.0_train.jsonl",
                        "sha256": "83a75b1e11e4e9bb8f8308e72ac40ca617ae4431b3a0d955b61cab259248490a"}}}
SIZES = {"hotpot": {"test": 600, "train": 400, "pilot": 100}, "musique": {"test": 600, "train": 400, "pilot": 100},
         "2wiki": {"test": 600, "train": 400, "pilot": 50}}
SOURCE_SIZES = {"pilot": 100, "main": 4000, "reserve": 2000}


def load_json(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def download():
    """Missing dataset files only, from the pinned revisions; a file with the wrong hash is not kept."""
    import os

    import requests  # follows the 308 redirects of mirrors, which urllib in Python 3.10 does not

    endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")  # a mirror; hashes are checked anyway
    p0 = load_json("manifests/submission_v2/p0/dataset_verification.json")["datasets"]
    wiki = load_json("manifests/source_swap/data.json")["datasets"]["2wikimultihopqa_dev"]
    hub = "https://huggingface.co/datasets/{}/resolve/{}/{}"
    files = [(p0[k]["url"], p0[k]) for k in ("hotpotqa", "triviaqa")]
    files.append((hub.format(wiki["repo"], wiki["revision"], wiki["file"]), wiki))
    files += [(hub.format(MUSIQUE["repo"], MUSIQUE_REV, Path(f["local_path"]).name), f) for f in MUSIQUE["files"].values()]
    for url, spec in files:
        url = url.replace("https://huggingface.co", endpoint, 1)
        path = ROOT / spec["local_path"]
        if path.exists():
            checked(spec)
            print("have", spec["local_path"])
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(path.suffix + ".part")
        with requests.get(url, stream=True, timeout=60) as r, part.open("wb") as f:
            r.raise_for_status()
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
        if file_sha256(part) != spec["sha256"]:
            part.unlink()
            raise SystemExit(f"{url} does not match its recorded sha256")
        part.replace(path)
        print("downloaded", spec["local_path"])


def load_all():
    """Records per dataset, reference questions, IDs that may not be used again, and the dataset specs."""
    import pyarrow.parquet as pq

    p0 = load_json("manifests/submission_v2/p0/dataset_verification.json")["datasets"]
    heldout = load_json("manifests/heldout_v1/heldout_manifest.json")
    wiki_spec = load_json("manifests/source_swap/data.json")["datasets"]["2wikimultihopqa_dev"]
    hotpot = [_hotpot_record(r) for r in pq.read_table(checked(p0["hotpotqa"])).to_pylist()]
    wiki = load_2wiki_parquet(checked(wiki_spec))
    trivia = load_trivia_parquet(checked(p0["triviaqa"]))

    # The legacy 900 question IDs are tracked in the exported meta of either model.
    metas = [load_json(f"results/{m}/meta.json")["split"] for m in ("qwen7b", "llama8b")]
    if set(metas[0]) != set(metas[1]):
        raise SystemExit("legacy question sets differ across models")
    legacy, held = set(metas[0]), {i for s in heldout["splits"].values() for i in s}
    ordered = order_2wiki(wiki, [e["question"] for e in hotpot])
    old_source = {e["id"] for e in ordered[:PILOT_RESERVED]}
    old_source |= {e["id"] for e in select_2wiki(ordered, "wiki_search_qa", "main", 4000)}

    records = {"hotpot": [from_hotpot(e) for e in hotpot],
               "musique_dev": load_musique(checked(MUSIQUE["files"]["dev"])),
               "musique_train": load_musique(checked(MUSIQUE["files"]["train"])),
               "2wiki": [from_hotpot(e) for e in wiki]}
    used = {"hotpot": legacy | held, "2wiki": old_source}
    refs = {"hotpot_legacy": [e["question"] for e in hotpot if e["id"] in legacy],
            "hotpot_heldout_v1": [e["question"] for e in hotpot if e["id"] in held],
            "triviaqa_validation": [r["question"] for r in trivia.values()],
            "2wiki_old_source": [e["question"] for e in wiki if e["id"] in old_source]}
    specs = {"hotpot": {k: p0["hotpotqa"][k] for k in ("revision", "local_path", "sha256")},
             "2wiki": {k: wiki_spec[k] for k in ("revision", "local_path", "sha256")}, "musique": MUSIQUE}
    return records, used, refs, specs


def build():
    records, used, refs, specs = load_all()
    usable, dropped = {}, {}
    for ds, rs in records.items():
        fresh = [r for r in rs if r["id"] not in used.get(ds, ())]
        usable[ds] = [r for r in fresh if r["gold"] is not None]
        dropped[ds] = {"records": len(rs), "already_used": len(rs) - len(fresh),
                       "support_not_mapped": len(fresh) - len(usable[ds])}
    items = {ds: [(r["id"], r["question"]) for r in usable[ds]] for ds in ("hotpot", "2wiki")}
    items["musique"] = [(r["id"], r["question"]) for f in ("dev", "train") for r in usable[f"musique_{f}"]]
    sel = Selector(items, refs)

    splits, skipped, pools = {}, {}, {}
    for ds in ("hotpot", "musique", "2wiki"):
        splits[ds] = {}
        for split, n in SIZES[ds].items():
            src = ds if ds != "musique" else ("musique_dev" if split == "test" else "musique_train")
            ids, skipped[f"{ds}/{split}"] = sel.take(ds, [r["id"] for r in usable[src]], n)
            if len(ids) < n:
                raise SystemExit(f"only {len(ids)} questions for {ds}/{split}, {n} requested")
            splits[ds][split] = ids
            pools[f"{ds}/{split}"] = (ds, ids)
    candidates = [r["id"] for r in usable["2wiki"]
                  if len(r["gold"]) >= 2 and r["answers"][0].strip().lower() not in ("yes", "no")]
    splits["2wiki_source"] = {}
    for split, n in SOURCE_SIZES.items():
        ids, skipped[f"2wiki_source/{split}"] = sel.take("2wiki", candidates, n)
        if len(ids) < n and split != "reserve":  # the protocol lets the reserve shrink, nothing else
            raise SystemExit(f"only {len(ids)} questions for 2wiki_source/{split}, {n} requested")
        splits["2wiki_source"][split] = ids
        pools[f"2wiki_source/{split}"] = ("2wiki", ids)
    conflicts = sel.conflicts(pools)
    bad = {k: v for k, v in conflicts.items() if any(v.values())}
    if bad:
        raise SystemExit(f"conflicts between question pools: {bad}")

    by_id = {r["id"]: r for r in records["musique_dev"] + records["musique_train"]}
    groups = {s: hop_groups([by_id[i] for i in ids]) for s, ids in splits["musique"].items()}
    sizes = {s: Counter(g.values()) for s, g in groups.items()}
    doc_pools, support = {}, {}
    for ds, parts in {"hotpot": ["hotpot"], "musique": ["musique_dev", "musique_train"], "2wiki": ["2wiki"]}.items():
        pool = Pool(p for part in parts for r in records[part] for p in r["paragraphs"])
        doc_pools[ds] = {"paragraph_versions": pool.n_versions, "paragraph_ids": len(pool),
                         "titles": len(set(pool.titles)),
                         "ids_sha256": hashlib.sha256("\n".join(pool.ids).encode()).hexdigest()}
        chosen = {i for k, (d, ids) in pools.items() if d == ds for i in ids}
        rs = [r for part in parts for r in records[part] if r["id"] in chosen]
        support[ds] = {"questions": len(rs),
                       "gold_ids_per_question": dict(sorted(Counter(len(set(gold_ids(r, pool))) for r in rs).items())),
                       "two_hops_same_paragraph": sum(len(set(gold_ids(r, pool))) < len(r["gold"]) for r in rs)}
    return {"protocol": "protocols/open_retrieval_v1.md (draft; sections 3 and 4)",
            "rule": {"module": "agentconf/opendata.py", "salt": SALT, "near_dup_cosine": sel.cosine,
                     "same_paragraph_jaccard": SAME_PARAGRAPH,
                     "tfidf": "word 1-2 grams over normalised text, fitted once on all candidates + references"},
            "datasets": specs, "references": {k: len(v) for k, v in refs.items()}, "dropped": dropped,
            "skipped": skipped, "document_pools": doc_pools, "support": support,
            "musique_groups": {s: {"n_groups": len(c), "largest": max(c.values())} for s, c in sizes.items()},
            "musique_group_of": groups, "conflicts": conflicts,
            "sizes": {ds: {s: len(i) for s, i in v.items()} for ds, v in splits.items()}, "splits": splits}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "manifests/open_retrieval/questions_v1.json")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--download", action="store_true")
    args = ap.parse_args()
    if args.download:
        return download()
    if args.verify != args.out.exists():
        raise SystemExit(f"{args.out} " + ("does not exist" if args.verify else "exists: the selection is made once"))
    manifest = json.loads(json.dumps(build()))
    if args.verify:
        saved = json.loads(args.out.read_text(encoding="utf-8"))
        diff = [k for k in manifest if saved.get(k) != manifest[k]]
        print("manifest reproduced" if not diff else f"MISMATCH in {diff}", f"(sha256 {text_sha256(args.out)})")
        raise SystemExit(1 if diff else 0)
    write_json(args.out, manifest)
    show = {k: v for k, v in manifest.items() if k not in ("splits", "musique_group_of", "conflicts", "datasets")}
    print(json.dumps(show, indent=1), f"\npool pairs checked: {len(manifest['conflicts'])}, conflicts: 0")
    print("wrote", args.out, text_sha256(args.out))


if __name__ == "__main__":
    main()
