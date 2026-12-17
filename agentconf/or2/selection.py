"""One deterministic OR2 question selection for inventory, registration and independent verification."""
from collections import Counter
import runpy

import numpy as np

from ..opendata import Selector, hop_groups
from ..openrun import DATASETS, ROOT
from .plan import digest


def audit_rows(selector, occupied, pools):
    """Independent exact-text and chunked cosine check against old and new rows."""
    seen = set(selector.text[i] for i in occupied)
    previous = np.asarray(occupied, dtype=int)
    for ds, ids in pools.items():
        rows = np.array([selector.row[ds, key] for key in ids], int)
        for start in range(0, len(rows), 250):
            part = rows[start:start+250]
            for i in part:
                if selector.text[i] in seen:
                    raise ValueError("duplicate text in provisional inventory")
                seen.add(selector.text[i])
            within = selector.V[part] @ selector.V[part].T
            if np.triu(within.toarray(), 1).max() >= selector.cosine - 1e-12 or selector._near(part, previous).any():
                raise ValueError("near duplicate in provisional inventory")
            previous = np.r_[previous, part]


def select(records, used, refs, mf, counts=None):
    if counts is not None and (len(counts) != len(DATASETS) or any(type(n) is not int or n <= 0 for n in counts)):
        raise ValueError("expected three positive question counts")
    # Use the full reference corpus even when only a subset of eligible IDs is needed.
    # Component assignment before ANY filtering, including the support mapping filter.
    groups = hop_groups(records["musique_dev"])
    touched = {groups[q] for q in mf["splits"]["musique"]["test"]}
    items, candidates, exclusions = {}, {}, {}
    for ds in DATASETS:
        parts = ("musique_dev", "musique_train") if ds == "musique" else (ds,)
        items[ds] = [(r["id"], r["question"]) for part in parts for r in records[part]
                     if r["id"] not in used.get(ds, ()) and r["gold"] is not None]
        candidates[ds] = [qid for qid, _ in items[ds] if ds != "musique" or
                          (qid in groups and groups[qid] not in touched)]
        exclusions[ds] = dict(
            previous=sum(r["id"] in used.get(ds, ()) for part in parts for r in records[part]),
            unmapped=sum(r["id"] not in used.get(ds, ()) and r["gold"] is None for part in parts for r in records[part]),
            ineligible_split_or_component=len(items[ds]) - len(candidates[ds]))
    sel = Selector(items, refs)
    if mf["rule"]["near_dup_cosine"] != sel.cosine:
        raise ValueError("OR1 cosine rule changed")
    for source, splits in mf["splits"].items():
        ds = "2wiki" if source == "2wiki_source" else source
        for ids in splits.values():
            for qid in ids:
                i = sel.row[ds, qid]
                sel.blocked[i] = True
                sel.selected.add((ds, qid))
                sel.seen.add(sel.text[i])
    occupied = np.flatnonzero(sel.blocked)
    pools, summary = {}, {}
    for k, ds in enumerate(DATASETS):
        available = [q for q in candidates[ds] if (ds, q) not in sel.selected]
        n = len(available) if counts is None else counts[k]
        ids, skips = sel.take(ds, available, n)
        if counts is not None and len(ids) != n:
            raise ValueError(f"insufficient eligible questions for {ds}: {len(ids)} of {n}")
        exclusions[ds]["or1"] = len(candidates[ds]) - len(available)
        pools[ds] = ids
        summary[ds] = dict(before_similarity=len(available), excluded=skips, available=len(ids),
                           historical_gold_title_sample=500, historical_overlap=None)
    audit_rows(sel, occupied, pools)
    sizes = Counter(groups[q] for q in pools["musique"])
    if touched.intersection(sizes):
        raise ValueError("component touches OR1 test")
    report = dict(datasets=summary, exclusions=exclusions,
                musique=dict(full_dev=len(groups), excluded_components=len(touched), available_components=len(sizes),
                             available_component_sizes={str(k): v for k, v in sorted(Counter(sizes.values()).items())}),
                reference_counts={k: len(v) for k, v in refs.items()}, cosine=sel.cosine,
                historical_overlap_status="No ID lists located for the three 500-question OR1 gold-title checks.",
                similarity_recheck="passed")
    return pools, {q: groups[q] for q in pools["musique"]}, report


def inventory(records, used, refs, mf):
    return dict(status="Aggregate capacity only. No question list frozen.", **select(records, used, refs, mf)[2])


def load_inputs(mf):
    """The pinned OR1 loader also reconstructs legacy, held-out, TriviaQA and old 2Wiki exclusions."""
    load_all = runpy.run_path(str(ROOT / "scripts/26_open_questions.py"))["load_all"]
    records, used, refs, specs = load_all()
    if specs != mf["datasets"] or {k: len(v) for k, v in refs.items()} != mf["references"]:
        raise ValueError("OR1 dataset or reference change")
    return records, used, refs


def selection_record(mf, counts):
    records, used, refs = load_inputs(mf)
    ids, groups, report = select(records, used, refs, mf, counts)
    report["reference_digest"] = digest(refs)
    report["prior_ids_digest"] = digest({ds: sorted(q) for ds, q in used.items()})
    return dict(questions=ids, musique_groups=groups, selection=report)
