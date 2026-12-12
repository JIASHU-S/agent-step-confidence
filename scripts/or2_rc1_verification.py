"""Independent checks for the OR2 RC1 review, 12 December 2026.

From llm-uq-project, run agent-conf/.venv/Scripts/python.exe -B <path to this script>
with no options to print JSON. Pass --output <new file> to save the same output.
Pass --tokens-only for the 13-string synthetic check alone.

This is a retrospective calculation on stored OR1 train draws. No fitting, text
generation, test runs, human annotations or model annotations are used. Only
aggregate results and synthetic strings are reported. No fresh A1 or A2 results.
"""
import argparse
from collections import Counter, defaultdict
import gc
from itertools import combinations
import json
from math import comb, isclose, prod, sqrt
from pathlib import Path
import sys

sys.dont_write_bytecode = True
ROOT = Path.cwd() / "agent-conf"
if not ROOT.is_dir() and (Path.cwd() / "agentconf").is_dir():
    ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
import numpy as np
import tokenizers
from agentconf.io import read_jsonl
from agentconf.openrun import DATASETS, MODELS, load_targets, load_manifest, shard_dirs, file_sha256
from agentconf.sources import fold
from agentconf.text import normalize


def boundary_check():
    prefix = "Thought 1: Find a title.\nAction 1: Search["
    args = ['Alpha', ' Orange', '1234', '"Atlas"', '-20', '(test)', 'pine',
            '/alpha', '  A', '\u00c9tude', '\u6cb3', '?', '...']
    result = dict(prefix=prefix, arguments=args, suffix="]", add_special_tokens=False,
                  tokenizers=tokenizers.__version__, results={})
    for key, (repo, rev) in MODELS.items():
        path = (ROOT / ".cache/huggingface/hub" / ("models--" + repo.replace("/", "--"))
                / "snapshots" / rev / "tokenizer.json")
        entry = result["results"][key] = dict(repo=repo, revision=rev, cached=path.is_file())
        if not path.is_file():
            continue
        tok = tokenizers.Tokenizer.from_file(str(path))
        ids = tok.encode(prefix, add_special_tokens=False).ids
        changed = [s for s in args
                   if tok.encode(prefix+s+"]", add_special_tokens=False).ids[:len(ids)] != ids]
        entry.update(file_sha256=file_sha256(path), prefix_ids=ids,
                     changed=changed, n_changed=len(changed))
    return result


def six_of_ten(v, k):
    """Probability of >=2 valid, and of both outcomes, in a uniform 6-subset.

    v valid attempts comprise k hits and v-k misses. Invalid draws still consume
    slots. Conditional on >=2 valid attempts, any particular valid unordered pair
    has the same marginal probability of being selected by a uniform pair policy.
    """
    bad = 10-v
    n = comb(10, 6)
    eligible = n - comb(bad, 6) - v*comb(bad, 5)
    mixed = n - comb(10-k, 6) - comb(10-v+k, 6) + comb(bad, 6)
    assert 0 <= mixed <= eligible <= n
    return eligible/n, mixed/n


def lookup(pool, raw, seen):
    """Compare the actual route to a replay with just title priority removed."""
    norm = normalize(fold(raw))
    idx = pool.search(raw, seen)
    pid = pool.ids[idx] if idx is not None else None
    exact = bool(norm) and any(pool.ids[i] not in seen for i in pool._by_title.get(norm, ()))
    if not exact:
        return pid, False, pid
    scores = pool.scores(raw)
    for x in seen:
        scores[pool._at[x]] = 0.0
    best = int(np.argmax(scores))
    return pid, True, pool.ids[best] if scores[best] > 0 else None


def prefix_stats(rows):
    v = len(rows)
    eligible, mixed = six_of_ten(v, sum(int(r[0]) for r in rows))
    counts = Counter()
    for (a, ea, na), (b, eb, nb) in combinations(rows, 2):
        d = (a != b)
        nd = (na != nb)
        counts["discordant"] += d
        counts["no_priority_discordant"] += nd
        counts["one_exact_discordant"] += d and (ea != eb)
        counts["lost_discordance"] += d and not nd
        counts["new_discordance"] += nd and not d
        counts["reversed"] += d and nd and a != na
    n = comb(v, 2)
    # Each prefix contributes the mean over valid pairs, or zero on fallback.
    stats = {key: eligible * counts[key] / max(1, n) for key in
             ("discordant", "no_priority_discordant", "one_exact_discordant",
              "lost_discordance", "new_discordance", "reversed")}
    stats["eligible"] = eligible
    assert bool(counts["discordant"]) == bool(mixed)
    return dict(valid=v, hits=sum(int(r[0]) for r in rows), discordant=counts["discordant"], mixed=mixed, stats=stats)


def summarise(by_q, groups):
    by_group = defaultdict(list)
    flat = []
    means = Counter()
    for q, steps in by_q.items():
        for step in steps:
            flat.append(step)
            by_group[groups[q]].append(step["mixed"])
            for k, value in step["stats"].items():
                means[k] += value / len(steps) / len(by_q)
    assert isclose(means["no_priority_discordant"], means["discordant"] -
                   means["lost_discordance"] + means["new_discordance"], abs_tol=1e-12)
    return dict(questions=len(by_q), groups=len(by_group), prefixes=len(flat),
                valid_draws_10=sum(x["valid"] for x in flat),
                discordant_pairs_10=sum(x["discordant"] for x in flat),
                informative_prefixes_10=sum(x["mixed"] > 0 for x in flat),
                informative_groups_10=sum(any(ps) for ps in by_group.values()),
                expected_informative_prefixes_6=sum(x["mixed"] for x in flat),
                expected_informative_groups_6=sum(1-prod(1-p for p in ps) for ps in by_group.values()),
                expected_rates_6=dict(means))



def weight_moments(by_q, groups, rng, repeats):
    """Subsample old draws, with no access to scores from any selector.

    For each informative prefix, build the exact distribution of its discordant
    fraction after subsampling. Each entry below represents one 6-subset. A
    group mass is the contribution to the conditional denominator, summed over
    questions in a group. The common factor 1/3 cancels in the effective count.
    """
    table = defaultdict(list)
    for q, steps in by_q.items():
        for x in steps:
            if x["mixed"] > 0:
                table[groups[q]].append((x, 1/(len(by_q)*len(steps))))
    total, ss = np.zeros(repeats), np.zeros(repeats)
    for parts in table.values():
        w = np.zeros(repeats)
        for x, weight in parts:
            v, k = x["valid"], x["hits"]
            dist = []
            for h in range(7):
                for m in range(7-h):
                    mult = comb(k,h)*comb(v-k,m)*comb(10-v,6-h-m)
                    dist.extend([h*m/max(1,comb(h+m,2))] * mult)
            assert len(dist) == 210 and isclose(np.mean(dist), x["stats"]["discordant"])
            w += weight*rng.choice(dist, size=repeats)
        total += w
        ss += w**2
    return np.array([total, ss])


def sensitivity(moments):
    """Stress test under the RC1 toy model with one common sign in each group.

    Each independent group has one hypothetical contrast D with probabilities
    .1, .8, .1 on -1, 0, 1. It applies to every discordant pair in that group.
    Conditional on masses W, Var(sum(W D)/sum(W)) = .2*sum(W^2)/sum(W)^2.
    These are illustrative normal half-widths, not CIs from fitted selectors.
    """
    result = {}
    for model in MODELS:
        result[model] = {}
        for scope in ("t1", "all"):
            total, ss = sum(moments[ds+"/"+model][scope] for ds in DATASETS)
            assert np.all(ss > 0)
            neff = total**2/ss
            hw = 1.96*np.sqrt(.2/neff)
            result[model][scope] = {
                "weight_effective_count_p05_p50_p95":np.quantile(neff, [.05,.5,.95]).tolist(),
                "toy_half_width_p05_p50_p95":np.quantile(hw, [.05,.5,.95]).tolist()}
    return result


def cell(ds, model, pool, gold, groups, saved, rng, repeats):
    steps = []
    for shard in shard_dirs(ROOT / "runs/open" / model / (ds+"-train")):
        spec = json.loads((shard / "meta.json").read_bytes())
        assert (spec["split"], spec["dataset"], spec["model_key"]) == ("train", ds, model)
        for row in read_jsonl(shard / "steps.jsonl"):
            assert row["split"] == "train" and row["qid"] in gold
            if row["kind"] == "Search":
                steps.append(row)
    assert len({(s["qid"], s["t"]) for s in steps}) == len(steps)
    by_scope = {scope: defaultdict(list) for scope in ("t1", "all")}
    seen = defaultdict(set)
    b1 = Counter(returned_non_requeries=0, normalised_empty=0)
    no_priority_greedy = 0
    for s in sorted(steps, key=lambda r:(r["qid"], r["t"])):
        q = s["qid"]
        memo = {}
        def search(raw):
            if raw not in memo:
                memo[raw] = lookup(pool, raw, seen[q])
            return memo[raw]
        greedy, _, alt = search(s["arg"] or "")
        assert greedy == s["pid"] and (greedy in gold[q]) == bool(s["correct"])
        no_priority_greedy += (greedy in gold[q]) != (alt in gold[q])
        if greedy is not None and not s["requery"]:
            b1["returned_non_requeries"] += 1
            b1["normalised_empty"] += not normalize(fold(s["title"] or ""))
        assert len(s["samples"]) == 10
        rows = []
        for a in s["samples"]:
            raw = a["arg"] or ""
            if a["kind"] == "Search" and raw.strip():
                pid, exact, no_priority = search(raw)
                rows.append((pid in gold[q], exact, no_priority in gold[q]))
        x = prefix_stats(rows)
        by_scope["all"][q].append(x)
        if s["t"] == 1:
            by_scope["t1"][q].append(x)
        if greedy is not None:
            seen[q].add(greedy)
    out = {k:summarise(qs,groups) for k, qs in by_scope.items()}
    key = ds + "/" + model
    anchor = saved["pairs"][key]
    for old, new in [("prefixes","prefixes"), ("search_draws","valid_draws_10"),
                     ("pairs_orig_discordant","discordant_pairs_10"),
                     ("prefixes_orig_discordant","informative_prefixes_10")]:
        assert out["t1"][new] == anchor[old], (key,old)
    orig = saved["backend"]["no_exact/all/"+key]
    assert len(steps) == orig["n"] and no_priority_greedy == orig["gains"] + orig["losses"]
    out["b1_train"] = dict(b1)
    return out, {scope:weight_moments(qs,groups,rng,repeats) for scope,qs in by_scope.items()}


def aggregate(cells):
    result = {}
    for model in MODELS:
        result[model] = {}
        for scope in ("t1", "all"):
            rows = [cells[ds+"/"+model][scope] for ds in DATASETS]
            sums = {k:sum(r[k] for r in rows) for k in rows[0] if k != "expected_rates_6"}
            means = {k:sum(r["expected_rates_6"][k] for r in rows)/len(rows)
                     for k in rows[0]["expected_rates_6"]}
            ratios = {k:means[k]/means["discordant"]
                      for k in ("one_exact_discordant", "lost_discordance", "reversed")}
            result[model][scope] = {**sums, "expected_rates_6":means,
                                    "share_of_discordant_6":ratios}
    return result


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--tokens-only", action="store_true")
    args.add_argument("--output", type=Path)
    opts = args.parse_args()
    if not __debug__:
        raise RuntimeError("Run without -O so the consistency checks are active.")
    output = {"script_sha256":file_sha256(Path(__file__)), "boundary_check":boundary_check()}
    if not opts.tokens_only:
        ref = ROOT.parent/"report"/"or1_paired_feasibility_2026-12-12.json"
        saved = json.loads(ref.read_bytes())
        mf = load_manifest()
        output["notes"] = [
            "Post hoc OR1 train reanalysis only. Original draws vary the whole step, including the thought.",
            "Six of ten attempts sampled without replacement, independently by prefix. Keep duplicate strings.",
            "Probability of both labels per prefix uses inclusion-exclusion. The group probability is one minus the product of prefix failure probabilities.",
            "Groups are questions, except for connected MuSiQue components. Group counts are not effective sample sizes.",
            "Rates average unordered valid pairs, then prefixes, questions with Search and datasets. Fallback contributes zero disagreement.",
            "Conditional shares are ratios of expected weighted masses. No-priority keeps title tokens and the same read sets.",
            "D1 checks concern training rows only. Boundary-check strings are synthetic and intentionally varied."
        ]
        output["reference_sha256"] = file_sha256(ref)
        output["illustrative_half_width"] = {str(n):1.96*sqrt(.2/n) for n in (40,65,84,121)}
        cells = output["cells"] = {}
        moments = {}
        repeats = 5000
        rng = np.random.default_rng(seed=0)
        output["weight_sensitivity_settings"] = dict(
            seed=0, numpy=np.__version__, repetitions=repeats,
            model="One common contrast per group on all its discordant pairs. Independent across groups, probabilities .1/.8/.1 on -1/0/1.",
            statistic="Group mass W is the weighted contribution to q_A. Effective count = sum(W)^2/sum(W^2). Illustrative half-width = 1.96*sqrt(.2/effective count).",
            interpretation="Quantiles across 6-of-10 subsamples. This stress test assumes perfect within-group dependence. It is not an actual confidence interval or a bound on precision.")
        for ds in DATASETS:
            print("Building original index for", ds, file=sys.stderr, flush=True)
            _, pool, gold, groups = load_targets(ds,"train",mf)
            assert len(gold)==400 and set(gold)==set(mf["splits"][ds]["train"])
            for model in MODELS:
                key = ds+"/"+model
                cells[key], moments[key] = cell(ds, model, pool, gold, groups, saved, rng, repeats)
                print("Verified", key, file=sys.stderr, flush=True)
            del pool, gold, groups, _
            gc.collect()
        output["aggregate"] = aggregate(cells)
        output["weight_sensitivity"] = sensitivity(moments)
        output["b1_train"] = {k:sum(c["b1_train"][k] for c in cells.values())
                              for k in ("returned_non_requeries","normalised_empty")}
    payload = json.dumps(output, indent=2, ensure_ascii=True, allow_nan=False)
    if opts.output:
        with opts.output.open("x",encoding="utf-8") as f:
            f.write(payload+"\n")
    else:
        print(payload)


if __name__ == "__main__":
    main()
