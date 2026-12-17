"""Recompute the RC4 sample and check historical overlap. No model outputs are read."""
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agentconf.opendata import Selector
from agentconf.openrun import DATASETS
from agentconf.or2 import selection
from agentconf.or2.plan import QUESTIONS_HASH, digest, train_manifest


def components(rows):
    """Walk the bipartite question-hop graph independently of the union-find selector."""
    hops = {r["id"]: set(r["hops"]) for r in rows}
    by_hop = defaultdict(list)
    for q, links in hops.items():
        for hop in links:
            by_hop[hop].append(q)
    assigned = {}
    for q in hops:
        if q in assigned:
            continue
        seen, stack = {q}, [q]
        while stack:
            for hop in hops[stack.pop()]:
                for other in by_hop[hop]:
                    if other not in seen:
                        seen.add(other)
                        stack.append(other)
        label = min(seen)
        assigned.update({j: label for j in seen})
    assert len(assigned) == len(rows)
    return assigned, hops


def audit():
    mf, _ = train_manifest()
    records, used, refs = selection.load_inputs(mf)
    pools, groups, meta = selection.select(records, used, refs, mf, [400, 400, 400])
    meta["reference_digest"] = digest(refs)
    meta["prior_ids_digest"] = digest({ds: sorted(q) for ds, q in used.items()})
    chosen = dict(questions=pools, musique_groups=groups, selection=meta)
    comp, hops = components(records["musique_dev"])
    old = set(mf["splits"]["musique"]["test"])
    new = set(pools["musique"])
    touched = {comp[q] for q in old}
    assert {q: comp[q] for q in new} == groups
    assert not touched.intersection(groups.values())
    restricted, _ = components([r for r in records["musique_dev"] if r["id"] in old])
    assert restricted == mf["musique_group_of"]["test"]
    assert all(comp[q] == comp[g] for q, g in restricted.items())
    other_hops = {r["id"]:set(r["hops"]) for r in records["musique_train"]}
    shared_hops = {k: len(set().union(*(hops[q] for q in new)) &
                      set().union(*(other_hops[q] for q in mf["splits"]["musique"][k])))
                   for k in ("train", "pilot")}
    hop_overlap = set().union(*(hops[q] for q in old)) & set().union(*(hops[q] for q in new))
    assert not hop_overlap
    sizes = Counter(groups.values())
    hist = {str(k): v for k, v in sorted(Counter(sizes.values()).items())}
    assert hist == meta["musique"]["available_component_sizes"]
    assert sum(sizes.values()) == len(new) == 400
    assert len(sizes) == meta["musique"]["available_components"]
    musique = dict(all_dev_questions=len(comp), all_dev_components=len(set(comp.values())),
                   or1_test_groups_within_old_split=len(set(restricted.values())),
                   or1_test_components=len(touched), or1_test_shared_components=0,
                   shared_direct_hops_with_or1_test=len(hop_overlap), shared_hop_ids_with_other_splits=shared_hops,
                   selected_components=len(sizes), selected_size_frequency=hist,
                   largest_selected_component=max(sizes.values()), selected_groups_sha256=digest(groups),
                   train_components=len(set(mf["musique_group_of"]["train"].values())),
                   train_size_frequency={str(k): v for k,v in sorted(Counter(
                       Counter(mf["musique_group_of"]["train"].values()).values()).items())})

    # Use the full reference corpus and exactly the same document frequencies as OR1.
    items = {}
    for ds in DATASETS:
        parts = ("musique_dev", "musique_train") if ds == "musique" else (ds,)
        items[ds] = [(r["id"], r["question"]) for part in parts for r in records[part]
                     if r["id"] not in used.get(ds, ()) and r["gold"] is not None]
    sel = Selector(items, refs)
    def rows(ds, ids):
        return np.array([sel.row[ds, q] for q in ids], dtype=int)
    previous = {}
    for name, splits in mf["splits"].items():
        ds = "2wiki" if name == "2wiki_source" else name
        for split, ids in splits.items():
            previous["or1/" + name + "/" + split] = ds, set(ids), rows(ds, ids)
    legacy = set(json.loads((ROOT / "results/qwen7b/meta.json").read_bytes())["split"])
    held = json.loads((ROOT / "manifests/heldout_v1/heldout_manifest.json").read_bytes())["splits"]
    held = set().union(*held.values())
    assert legacy | held == used["hotpot"]
    idrefs = dict(hotpot_legacy=("hotpot", legacy), hotpot_heldout_v1=("hotpot", held),
                  triviaqa_validation=(None, set()), **{"2wiki_old_source": ("2wiki", used["2wiki"])})
    for k, ix in sel.ref_rows.items():
        ds, ids = idrefs[k]
        assert not ids or len(ix) == len(ids)
        previous["ref/" + k] = ds, ids, np.array(ix, dtype=int)
    comparisons = {}
    for ds in DATASETS:
        ids, ix = set(pools[ds]), rows(ds, pools[ds])
        assert len(ids) == len(ix) == 400
        previous["or2/" + ds] = ds, ids, ix
        text = {sel.text[i] for i in ix}
        comparisons[ds] = {}
        for name, (other, other_ids, jx) in previous.items():
            same = name == "or2/" + ds
            mat = (sel.V[ix] @ sel.V[jx].T).tocoo()
            cosines = mat.data[mat.row < mat.col] if same else mat.data
            shared = len(ix) - len(ids) if same else len(ids & other_ids) if ds == other else None
            equal = len(ix) - len(text) if same else len(text & {sel.text[k] for k in jx})
            near = int((cosines >= sel.cosine - 1e-12).sum())
            assert not shared and equal == near == 0
            comparisons[ds][name] = dict(compared_pool_n=len(jx), shared_ids=shared,
                identical_normalized_texts=equal, near_pairs=near,
                maximum_cosine=float(np.max(cosines, initial=0.0)))
    # Recover only the row indices in the historic scripts. No historical scoring or model runs.
    evidence = ROOT / "results/or2_gold_title_checks_2026-12-07"
    doc = json.loads((evidence / "ids.json").read_bytes())
    evidence_hashes = {p: hashlib.sha256((evidence / p).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                       for p in ("ids.json", "pool_check.py", "musique_check.py")}
    all_ids, _, _ = selection.select(records, used, refs, mf)
    checks = {}
    for ds in DATASETS:
        entry = doc["datasets"][ds]
        rows0 = records["musique_dev" if ds == "musique" else ds]
        rng = np.random.default_rng(0)
        if ds == "musique":
            rng.permutation(len(rows0))
            rng.permutation(len(rows0))
            draw = rng.permutation(len(rows0))[:500]
        else:
            draw = rng.choice(len(rows0), 500, replace=False)
        historic = [rows0[int(i)]["id"] for i in draw]
        assert historic == entry["ids"]
        assert len(set(historic)) == len(historic) == entry["n"] == 500
        assert hashlib.sha256("\n".join(historic).encode()).hexdigest() == entry["ids_sha256"]
        sampled = set(historic)
        reported = entry["overlap"]
        assert reported["or2_provisional_pool_size"] == len(all_ids[ds])
        assert reported["or2_provisional_pool"] == len(sampled.intersection(all_ids[ds]))
        splits = {k: len(sampled.intersection(v)) for k, v in mf["splits"][ds].items()}
        assert all(reported["or1_" + k] == n for k, n in splits.items())
        overlap_ids = [q for q in pools[ds] if q in sampled]
        checks[ds] = dict(source=entry["script"], sampling=entry["sampling"],
            sample_n=len(historic), sample_order_sha256=entry["ids_sha256"],
            or1_overlap=splits, provisional_pool_n=len(all_ids[ds]),
            provisional_overlap=len(sampled.intersection(all_ids[ds])),
            selected_n=len(pools[ds]), selected_overlap=len(overlap_ids),
            selected_not_in_check=len(pools[ds])-len(overlap_ids),
            selected_overlap_digest=digest(overlap_ids))
        if ds == "musique":
            oldgroups = {comp[q] for q in sampled}
            shared = set(groups.values()) & oldgroups
            checks[ds].update(shared_full_dev_components=len(shared),
                selected_questions_in_shared_components=sum(g in oldgroups for g in groups.values()),
                selected_overlap_components=len({groups[q] for q in overlap_ids}))
    report = dict(questions_v1_sha256_lf=QUESTIONS_HASH, selection_digest=digest(chosen),
        ordered_ids_digest={d: digest(ids) for d, ids in pools.items()},
        selected_counts={d: len(ids) for d, ids in pools.items()},
        id_scope="Null shared_ids indicates different ID namespaces. Test text in all comparisons.",
        near_cutoff=sel.cosine, near_tolerance=1e-12, musique=musique,
        comparisons=comparisons, largest_cosine=max(v["maximum_cosine"] for x in comparisons.values()
                                                  for v in x.values()),
        historical_sources_sha256_lf=evidence_hashes, historical_gold_title_checks=checks)
    return chosen, report


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable assertions.")
    if len(sys.argv) > 2:
        raise SystemExit("usage: python scripts/or2_registration_audit_2026-12-18.py [FREEZE]")
    chosen, report = audit()
    if len(sys.argv) == 2:
        lock = json.loads(Path(sys.argv[1]).read_bytes())
        assert all(lock[k] == v for k, v in chosen.items())
        annex = lock["declaration"]["overlap_audit"]
        assert annex["historical_gold_title_checks"] == report["historical_gold_title_checks"]
        assert annex["historical_sources_sha256_lf"] == report["historical_sources_sha256_lf"]
        assert annex["audit_digest"] == digest(report)
        assert annex["selection_digest"] == digest(chosen)
        saved = (ROOT / annex["path"]).read_bytes().replace(b"\r\n", b"\n")
        assert hashlib.sha256(saved).hexdigest() == annex["sha256_lf"]
        assert json.loads(saved) == report
    print(json.dumps(report, sort_keys=True, indent=2))
