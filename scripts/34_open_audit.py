"""Single-author audit of the automatic step labels of the open-retrieval study (protocols/open_retrieval_v1.md,
section 8). CPU, no model, train trajectories only.

Draw the sample once (243 steps; the 50 for the repeat coding are drawn from them at the same time):
    python scripts/34_open_audit.py sample
Code audit/or1_v1/annotate_steps.csv (codes in protocols/label_audit_guidelines.md, section "OR1"). At least five
days later, without looking at the first sheet, code audit/or1_v1/repeat/annotate_repeat.csv. Then:
    python scripts/34_open_audit.py score

Second annotator (added after the test split was scored; open_retrieval_v1_results.md, section 8): the same 50 steps
as the repeat set, with new IDs and a new order, written by
    python scripts/34_open_audit.py second
to audit/or1_v1/second/annotate_second.csv (mapping in second/key_second.json, which the annotator does not get).
`score` adds agreement and Cohen's kappa between the author's first pass and the second annotator, and between the
author's repeat and the second annotator, once that sheet holds codes.

LLM annotator (open_retrieval_v1_results.md, section 9): the 243 steps plus every other distractor step of the train
runs (Search, search_distractor, not requery), with new IDs and a new order, written by
    python scripts/34_open_audit.py llm
to audit/or1_v1/llm/annotate_llm.csv (mapping in llm/key_llm.json). `score` adds its agreement with each human
coding on the shared steps, its own distractor check on the 243, and, from all train distractors, the share coded
useful or partial per dataset and per model and dataset.

Strata (disjoint; per model x dataset, steps of other kinds are not sampled):
    distractor   Search, etype search_distractor, not requery      10 per model and dataset
    search_ok    Search, etype search_ok, not requery              5
    requery      Search with requery, whatever its label           4
    finish_mid   Finish with 0 < F1 < 1                            4
    finish_end   Finish with F1 = 0 or 1                           4
Inside every model x dataset x stratum, steps are taken in increasing order of
sha256("or1-audit-v1:<model>:<dataset>:<question id>:<step>"), which is equal-probability sampling without
replacement. A stratum with too few steps is taken whole and the shortfall is not moved elsewhere. The repeat set is
the first 50 of the 243 by sha256("or1-audit-v1-repeat:<model>:<dataset>:<question id>:<step>").

The sheets show the question, the gold answer, the earlier actions with the titles they returned, the step and the
paragraph it returned. They do not show the model, the dataset, the automatic label, the F1 or the supporting
paragraphs; those are in key.json, which the annotator does not open before scoring. No method score is read.
"""
import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agentconf.io import read_jsonl, write_json  # noqa: E402
from agentconf.openrun import shard_dirs  # noqa: E402

MODELS = ["qwen2.5-7b", "llama3.1-8b", "qwen3-8b"]
DATASETS = ["hotpot", "musique", "2wiki"]
QUOTA = {"distractor": 10, "search_ok": 5, "requery": 4, "finish_mid": 4, "finish_end": 4}  # per model and dataset
N_REPEAT = 50
SALT, REPEAT_SALT, SECOND_SALT, LLM_SALT = "or1-audit-v1", "or1-audit-v1-repeat", "or1-audit-v1-second", "or1-audit-v1-llm"
FLAG_SHARE = 0.20  # S-USEFUL + S-PARTIAL among distractors at or above this limits the reading of P3
CODES = {"Search": {"S-USEFUL": 1, "S-PARTIAL": None, "S-UNHELPFUL": 0, "S-REPEAT": 0, "UNCLEAR": None},
         "Finish": {"F-CORRECT": 1, "F-PARTIAL": None, "F-WRONG": 0, "F-GOLD-ISSUE": None, "UNCLEAR": None}}
LENIENT = {"S-PARTIAL": 1, "F-PARTIAL": 1}
FIELDS = ["item_id", "question", "gold_answer", "history", "step_text", "action", "argument", "returned_title",
          "returned_text", "code", "notes"]


def sha(*parts):
    return hashlib.sha256(":".join(map(str, parts)).encode("utf-8")).hexdigest()


def stratum(s):
    if s["kind"] == "Search":
        if s["requery"]:
            return "requery"
        return {"search_distractor": "distractor", "search_ok": "search_ok"}.get(s["etype"])
    if s["kind"] == "Finish":
        return "finish_mid" if 0 < s["f1"] < 1 else "finish_end"
    return None


def load_train(root, model, dataset):
    """Steps of one train run with `history` (earlier actions and returned titles) and `stratum` added."""
    episodes, steps = {}, []
    for d in shard_dirs(Path(root) / model / f"{dataset}-train"):
        episodes.update({e["qid"]: e for e in read_jsonl(d / "episodes.jsonl")})
        steps += read_jsonl(d / "steps.jsonl")
    if any(e.get("split") != "train" for e in episodes.values()):
        raise SystemExit(f"{model} {dataset}: the audit uses train trajectories only")
    by_q = defaultdict(list)
    for s in steps:
        by_q[s["qid"]].append(s)
    for st in by_q.values():
        st.sort(key=lambda s: s["t"])
        hist = []
        for s in st:
            s["history"] = "\n".join(hist) if hist else "(first step)"
            s["stratum"] = stratum(s)
            hist.append(f"[{s['t']}] {s['kind']}[{s.get('arg') or ''}] -> {s.get('title') or '-'}")
    return episodes, steps


def sheet_row(item_id, ep, s):
    search = s["kind"] == "Search"
    return {"item_id": item_id, "question": ep["question"], "gold_answer": ep["gold"], "history": s["history"],
            "step_text": s.get("text", ""), "action": s["kind"], "argument": s.get("arg") or "",
            "returned_title": (s.get("title") or "") if search else "", "returned_text": s.get("obs", "") if search else "",
            "code": "", "notes": ""}


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:  # BOM so spreadsheet apps read UTF-8
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def draw(root):
    """The sample of section 8: (key rows, sheet rows by item id, population sizes)."""
    key, sheet, population = [], {}, {}
    for model in MODELS:
        for dataset in DATASETS:
            episodes, steps = load_train(root, model, dataset)
            pool = defaultdict(list)
            for s in steps:
                if s["stratum"]:
                    pool[s["stratum"]].append(s)
            population[f"{model}:{dataset}"] = {st: len(pool[st]) for st in QUOTA}
            for st, quota in QUOTA.items():
                taken = sorted(pool[st], key=lambda s: sha(SALT, model, dataset, s["qid"], s["t"]))[:quota]
                for s in taken:
                    iid = sha(SALT + "-item", model, dataset, s["qid"], s["t"])[:10]
                    sheet[iid] = sheet_row(iid, episodes[s["qid"]], s)
                    key.append({"item_id": iid, "model": model, "dataset": dataset, "qid": s["qid"], "t": s["t"],
                                "kind": s["kind"], "stratum": st, "etype": s["etype"], "requery": bool(s["requery"]),
                                "auto_label": int(s["correct"]), "f1": s.get("f1"), "pid": s.get("pid"),
                                "gold_ids": episodes[s["qid"]].get("gold_ids"),
                                "n_population": len(pool[st]), "n_sampled": len(taken)})
    return key, sheet, population


def second(args):
    """Blank sheet of the 50 repeat steps for an independent second annotator; drawn from the runs again and checked."""
    key = json.loads((args.out / "key.json").read_text(encoding="utf-8"))
    path, kpath = args.out / "second" / "annotate_second.csv", args.out / "second" / "key_second.json"
    if kpath.exists() and not args.force:
        raise SystemExit(f"{kpath} exists: the second annotator's sheet is written once")
    again, sheet, _ = draw(args.runs_root)
    if [r["item_id"] for r in again] != [r["item_id"] for r in key["steps"]]:
        raise SystemExit("the runs no longer give the drawn sample")
    rows, mapping = [], []
    for r in key["repeat"]:
        sid = sha(SECOND_SALT + "-item", r["item_id"])[:10]
        mapping.append({"second_id": sid, "item_id": r["item_id"]})
        rows.append({**sheet[r["item_id"]], "item_id": sid})
    rows.sort(key=lambda r: sha(SECOND_SALT + "-order", r["item_id"]))
    write_csv(path, rows)
    write_json(kpath, {"written": date.today().isoformat(), "steps": mapping})
    print(f"{len(rows)} steps -> {path} (give the annotator this file only)")


def llm(args):
    """Blank sheet for the LLM annotator: the 243 drawn steps and all other train distractor steps."""
    key = json.loads((args.out / "key.json").read_text(encoding="utf-8"))
    path, kpath = args.out / "llm" / "annotate_llm.csv", args.out / "llm" / "key_llm.json"
    if kpath.exists() and not args.force:
        raise SystemExit(f"{kpath} exists: the LLM sheet is written once")
    again, sheet, _ = draw(args.runs_root)
    if [r["item_id"] for r in again] != [r["item_id"] for r in key["steps"]]:
        raise SystemExit("the runs no longer give the drawn sample")
    drawn = {(r["model"], r["dataset"], r["qid"], r["t"]): r["item_id"] for r in key["steps"]}
    rows, mapping = [], []
    for r in key["steps"]:
        lid = sha(LLM_SALT + "-item", r["model"], r["dataset"], r["qid"], r["t"])[:10]
        rows.append({**sheet[r["item_id"]], "item_id": lid})
        mapping.append({"llm_id": lid, "item_id": r["item_id"], **{k: r[k] for k in ("model", "dataset", "qid", "t", "kind",
                        "stratum", "etype", "requery", "auto_label", "f1")}})
    for model in MODELS:
        for dataset in DATASETS:
            episodes, steps = load_train(args.runs_root, model, dataset)
            for s in steps:
                if s["stratum"] != "distractor" or (model, dataset, s["qid"], s["t"]) in drawn:
                    continue
                lid = sha(LLM_SALT + "-item", model, dataset, s["qid"], s["t"])[:10]
                rows.append(sheet_row(lid, episodes[s["qid"]], s))
                mapping.append({"llm_id": lid, "item_id": None, "model": model, "dataset": dataset, "qid": s["qid"],
                                "t": s["t"], "kind": s["kind"], "stratum": "distractor", "etype": s["etype"],
                                "requery": False, "auto_label": int(s["correct"]), "f1": None})
    if len({m["llm_id"] for m in mapping}) != len(mapping):
        raise SystemExit("LLM item ids collide")
    rows.sort(key=lambda r: sha(LLM_SALT + "-order", r["item_id"]))
    write_csv(path, rows)
    write_json(kpath, {"written": date.today().isoformat(), "steps": mapping})
    print(f"{len(rows)} steps ({len(key['steps'])} drawn, {len(rows) - len(key['steps'])} other train distractors) -> {path}")


def sample(args):
    if (args.out / "key.json").exists() and not args.force:
        raise SystemExit(f"{args.out / 'key.json'} exists: the audit sample is drawn once")
    key, sheet, population = draw(args.runs_root)
    repeat = sorted(key, key=lambda r: sha(REPEAT_SALT, r["model"], r["dataset"], r["qid"], r["t"]))[:N_REPEAT]
    rows = [sheet[r["item_id"]] for r in sorted(key, key=lambda r: sha(SALT + "-order", r["item_id"]))]
    rep_rows, rep_key = [], []
    for r in repeat:  # new item ids and a new order, so the repeat sheet cannot be matched to the first by eye
        rid = sha(REPEAT_SALT + "-item", r["item_id"])[:10]
        rep_key.append({"repeat_id": rid, "item_id": r["item_id"]})
        rep_rows.append({**sheet[r["item_id"]], "item_id": rid})
    rep_rows.sort(key=lambda r: sha(REPEAT_SALT + "-order", r["item_id"]))
    write_csv(args.out / "annotate_steps.csv", rows)
    write_csv(args.out / "repeat" / "annotate_repeat.csv", rep_rows)
    write_json(args.out / "key.json", {"protocol": "open_retrieval_v1 section 8", "drawn": date.today().isoformat(),
                                       "quota_per_model_dataset": QUOTA, "population": population,
                                       "steps": key, "repeat": rep_key})
    short = {f"{r['model']}:{r['dataset']}:{r['stratum']}": r["n_sampled"] for r in key
             if r["n_sampled"] < QUOTA[r["stratum"]]}
    print(f"{len(rows)} steps -> {args.out / 'annotate_steps.csv'}; {len(rep_rows)} for the repeat coding -> "
          f"{args.out / 'repeat' / 'annotate_repeat.csv'}" + (f"; strata short of quota: {short}" if short else ""))


# ---------------------------------------------------------------- scoring

def wilson(k, n, z=1.96):
    if n == 0:
        return [float("nan")] * 2
    p, d = k / n, 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    r = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, float(c - r)), min(1.0, float(c + r))]


def kappa(a, b):
    if not a:
        return float("nan")
    po = float(np.mean([x == y for x, y in zip(a, b)]))
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[c] * cb[c] for c in set(a) | set(b)) / len(a) ** 2
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")


def kappa_ci(a, b, n_boot=2000, seed=0):
    """95% percentile interval of Cohen's kappa, resampling items."""
    rng, n, reps = np.random.default_rng(seed), len(a), []
    for _ in range(n_boot if n else 0):
        i = rng.integers(0, n, n)
        reps.append(kappa([a[j] for j in i], [b[j] for j in i]))
    reps = [x for x in reps if np.isfinite(x)]
    return [float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))] if reps else [float("nan")] * 2


HELPFUL = {"S-USEFUL": 1, "S-PARTIAL": 1, "S-UNHELPFUL": 0, "S-REPEAT": 0}


def compare(x, y, kinds):
    """Agreement of two codings {item: code} of the same items: all codes, and useful-or-partial on Search steps."""
    both = sorted(i for i in x if x[i] and y.get(i))
    a, b = [x[i] for i in both], [y[i] for i in both]
    srch = [i for i in both if kinds[i] == "Search" and x[i] in HELPFUL and y[i] in HELPFUL]
    ha, hb = [HELPFUL[x[i]] for i in srch], [HELPFUL[y[i]] for i in srch]
    return {"n": len(both), "agreement": share(sum(u == v for u, v in zip(a, b)), len(both)),
            "kappa": kappa(a, b), "kappa_ci95": kappa_ci(a, b),
            "search_useful_or_partial": {"n": len(srch), "agreement": share(sum(u == v for u, v in zip(ha, hb)), len(srch)),
                                         "kappa": kappa(ha, hb), "kappa_ci95": kappa_ci(ha, hb)},
            "differ": [{"item_id": i, "a": x[i], "b": y[i]} for i in both if x[i] != y[i]]}


def read_codes(path, kinds):
    """{item id: code}; refuses unknown items, changed rows and codes that do not fit the action."""
    rows = read_csv(path)
    codes = {r["item_id"]: r["code"].strip().upper() for r in rows}
    if len(rows) != len(kinds) or set(codes) != set(kinds):
        raise SystemExit(f"{path}: rows were added, removed or renamed")
    bad = [i for i, c in codes.items() if c and c not in CODES[kinds[i]]]
    if bad:
        raise SystemExit(f"{path}: codes that do not fit the action for {bad[:5]} (protocols/label_audit_guidelines.md)")
    return codes


def share(k, n):
    return {"k": k, "n": n, "share": k / n if n else float("nan"), "wilson95": wilson(k, n)}


def distractor_check(key, codes):
    """Section 8: S-USEFUL and S-PARTIAL among distractor steps, per dataset (UNCLEAR left out of the denominator)."""
    out = {}
    for dataset in DATASETS:
        c = Counter(codes[r["item_id"]] for r in key if r["dataset"] == dataset and r["stratum"] == "distractor"
                    and codes.get(r["item_id"]))
        n = sum(c.values()) - c["UNCLEAR"]
        both = c["S-USEFUL"] + c["S-PARTIAL"]
        out[dataset] = {"codes": dict(c), "n_decisive": n, "S-USEFUL": share(c["S-USEFUL"], n),
                        "S-PARTIAL": share(c["S-PARTIAL"], n), "useful_or_partial": share(both, n),
                        "with_unclear_as_useful": share(both + c["UNCLEAR"], n + c["UNCLEAR"]),
                        "limits_P3_reading": bool(n and both / n >= FLAG_SHARE)}
    return out


def auto_agreement(key, codes, lenient):
    """Agreement of the automatic label with the human code, per stratum (codes without a 0/1 reading left out)."""
    out = {}
    for st in QUOTA:
        rows = []
        for r in key:
            c = codes.get(r["item_id"])
            if r["stratum"] != st or not c:
                continue
            y = LENIENT.get(c, CODES[r["kind"]][c]) if lenient else CODES[r["kind"]][c]
            if y is not None:
                rows.append(int(y == r["auto_label"]))
        out[st] = share(sum(rows), len(rows))
    return out


def score(args):
    key_all = json.loads((args.out / "key.json").read_text(encoding="utf-8"))
    key = key_all["steps"]
    kinds = {r["item_id"]: r["kind"] for r in key}
    first_path = args.first or args.out / "annotate_steps.csv"
    codes = read_codes(first_path, kinds)
    res = {"protocol": key_all["protocol"], "drawn": key_all["drawn"], "n_items": len(key),
           "missing_codes": sorted(i for i, c in codes.items() if not c),
           "code_counts": dict(Counter(c for c in codes.values() if c)),
           "n_sampled": {f"{r['model']}:{r['dataset']}:{r['stratum']}": r["n_sampled"] for r in key},
           "distractor_check": distractor_check(key, codes),
           "auto_label_agreement": {"strict": auto_agreement(key, codes, False),
                                    "lenient": auto_agreement(key, codes, True)}}
    repeat_path = args.repeat or args.out / "repeat" / "annotate_repeat.csv"
    back = {r["repeat_id"]: r["item_id"] for r in key_all["repeat"]}
    rep = read_codes(repeat_path, {rid: kinds[iid] for rid, iid in back.items()}) if Path(repeat_path).exists() else {}
    rep = {back[rid]: c for rid, c in rep.items()}
    if any(rep.values()):  # the repeat sheet is written blank at sampling and scored once it holds codes
        res["repeat"] = {**compare(codes, rep, kinds), "missing_codes": sum(1 for c in rep.values() if not c)}
    sec = {}
    second_path = args.second or args.out / "second" / "annotate_second.csv"
    kpath = args.out / "second" / "key_second.json"
    if Path(second_path).exists() and kpath.exists():
        sback = {r["second_id"]: r["item_id"] for r in json.loads(kpath.read_text(encoding="utf-8"))["steps"]}
        sec = read_codes(second_path, {sid: kinds[iid] for sid, iid in sback.items()})
        sec = {sback[sid]: c for sid, c in sec.items()}
        if any(sec.values()):
            res["second_annotator"] = {"missing_codes": sum(1 for c in sec.values() if not c),
                                       "code_counts": dict(Counter(c for c in sec.values() if c)),
                                       "vs_first": compare(codes, sec, kinds)}
            if any(rep.values()):
                res["second_annotator"]["vs_repeat"] = compare(rep, sec, kinds)
    llm_path, lkey = args.llm or args.out / "llm" / "annotate_llm.csv", args.out / "llm" / "key_llm.json"
    if Path(llm_path).exists() and lkey.exists():
        lmap = json.loads(lkey.read_text(encoding="utf-8"))["steps"]
        lc = read_codes(llm_path, {m["llm_id"]: m["kind"] for m in lmap})
        if any(lc.values()):
            on_drawn = {m["item_id"]: lc[m["llm_id"]] for m in lmap if m["item_id"]}
            out = {"missing_codes": sum(1 for c in lc.values() if not c), "code_counts": dict(Counter(c for c in lc.values() if c)),
                   "vs_first": compare(codes, on_drawn, kinds), "distractor_check": distractor_check(key, on_drawn)}
            if any(rep.values()):
                out["vs_repeat"] = compare(rep, on_drawn, kinds)
            if res.get("second_annotator"):
                out["vs_second"] = compare(sec, on_drawn, kinds)
            pop = defaultdict(Counter)
            for m in lmap:
                c = lc[m["llm_id"]]
                if m["stratum"] == "distractor" and c:
                    for cell in (m["dataset"], f"{m['model']}:{m['dataset']}"):
                        pop[cell][c] += 1
            out["train_distractors"] = {}
            for cell, c in sorted(pop.items()):
                n = sum(c.values()) - c["UNCLEAR"]
                out["train_distractors"][cell] = {"codes": dict(c), "n_decisive": n,
                                                  "useful_or_partial": share(c["S-USEFUL"] + c["S-PARTIAL"], n),
                                                  "S-USEFUL": share(c["S-USEFUL"], n)}
            res["llm_annotator"] = out
    write_json(args.out / "audit_results.json", res)
    if res["missing_codes"]:
        print(f"{len(res['missing_codes'])} of {len(key)} steps have no code yet")
    for d, r in res["distractor_check"].items():
        u = r["useful_or_partial"]
        print(f"{d}: useful or partial {u['k']}/{u['n']} = {u['share']:.3f} "
              f"[{u['wilson95'][0]:.3f}, {u['wilson95'][1]:.3f}]" + ("  -> limits the reading of P3" if r["limits_P3_reading"] else ""))
    for name, r in [("repeat", res.get("repeat")), ("second annotator", res.get("second_annotator", {}).get("vs_first")),
                    ("LLM annotator", res.get("llm_annotator", {}).get("vs_first"))]:
        if r:
            print(f"{name}: agreement {r['agreement']['share']:.3f} on {r['n']}, kappa {r['kappa']:.3f} "
                  f"[{r['kappa_ci95'][0]:.3f}, {r['kappa_ci95'][1]:.3f}]")
    print("->", args.out / "audit_results.json")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--runs-root", type=Path, default=ROOT / "runs/open")
    s.add_argument("--out", type=Path, default=ROOT / "audit/or1_v1")
    s.add_argument("--force", action="store_true", help="draw again (only if the first draw was never shown)")
    t = sub.add_parser("second")
    t.add_argument("--runs-root", type=Path, default=ROOT / "runs/open")
    t.add_argument("--out", type=Path, default=ROOT / "audit/or1_v1")
    t.add_argument("--force", action="store_true", help="write again (only if the first sheet was never handed out)")
    m = sub.add_parser("llm")
    m.add_argument("--runs-root", type=Path, default=ROOT / "runs/open")
    m.add_argument("--out", type=Path, default=ROOT / "audit/or1_v1")
    m.add_argument("--force", action="store_true", help="write again (only if the sheet was never handed out)")
    c = sub.add_parser("score")
    c.add_argument("--out", type=Path, default=ROOT / "audit/or1_v1")
    c.add_argument("--first", type=Path, help="filled first sheet (default: annotate_steps.csv in --out)")
    c.add_argument("--repeat", type=Path, help="filled repeat sheet (default: repeat/annotate_repeat.csv in --out)")
    c.add_argument("--second", type=Path, help="second annotator's filled sheet (default: second/annotate_second.csv)")
    c.add_argument("--llm", type=Path, help="LLM annotator's filled sheet (default: llm/annotate_llm.csv)")
    args = ap.parse_args()
    {"sample": sample, "second": second, "llm": llm, "score": score}[args.cmd](args)


if __name__ == "__main__":
    main()
