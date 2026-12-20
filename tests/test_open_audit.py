"""Label audit sampler of the open-retrieval study (scripts/34_open_audit.py), on synthetic train runs."""
import csv
import hashlib
import importlib.util
import json
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest

from agentconf.io import write_json, write_jsonl

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("open_audit", ROOT / "scripts/34_open_audit.py")
au = importlib.util.module_from_spec(spec)
spec.loader.exec_module(au)


def _runs(root, n_q=40, seed=0, split="train"):
    rng = np.random.default_rng(seed)
    for m in au.MODELS:
        for d in au.DATASETS:
            for i in range(2):
                sd = root / m / f"{d}-train" / f"shard-{i}of2"
                eps, steps = [], []
                for q in range(i, n_q, 2):
                    qid = f"{d}-q{q}"
                    for t in (1, 2, 3):
                        etype = rng.choice(["search_ok", "search_distractor", "search_nomatch"], p=[.45, .45, .1])
                        steps.append({"qid": qid, "t": t, "kind": "Search", "arg": f"query {t}", "text": f"Thought {t}: x",
                                      "obs": f"[T{q}-{t}] text", "title": f"T{q}-{t}", "pid": f"p{q}-{t}",
                                      "etype": str(etype), "correct": int(etype == "search_ok"), "f1": None,
                                      "requery": bool(rng.random() < 0.25)})
                    f1 = float(rng.choice([0.0, 0.4, 0.67, 1.0]))
                    steps.append({"qid": qid, "t": 4, "kind": "Finish", "arg": "answer", "text": "Thought 4: done",
                                  "obs": "Episode finished.", "title": None, "pid": None, "f1": f1, "requery": False,
                                  "etype": "finish_ok" if f1 >= 0.5 else "finish_wrong", "correct": int(f1 >= 0.5)})
                    eps.append({"qid": qid, "question": f"question {q}?", "gold": f"gold {q}", "gold_ids": [f"p{q}-1"],
                                "n_steps": 4, "split": split})
                write_json(sd / "meta.json", {"layers": [0]})
                write_jsonl(sd / "episodes.jsonl", eps)
                write_jsonl(sd / "steps.jsonl", steps)


def _sample(tmp_path, **kw):
    _runs(tmp_path / "runs", **kw)
    out = tmp_path / "audit"
    au.sample(Namespace(runs_root=tmp_path / "runs", out=out, force=False))
    return out, json.loads((out / "key.json").read_text(encoding="utf-8"))


def _fill(path, code_of):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["code"] = code_of(r)
    au.write_csv(path, rows)


def test_quota_rule_and_blinding(tmp_path):
    out, key = _sample(tmp_path)
    steps = key["steps"]
    assert len(steps) == 243 and len({r["item_id"] for r in steps}) == 243
    for m in au.MODELS:
        for d in au.DATASETS:
            for st, q in au.QUOTA.items():
                cell = [r for r in steps if (r["model"], r["dataset"], r["stratum"]) == (m, d, st)]
                assert len(cell) == q
    # the stratum rule
    for r in steps:
        if r["stratum"] == "distractor":
            assert r["etype"] == "search_distractor" and not r["requery"]
        if r["stratum"] == "search_ok":
            assert r["etype"] == "search_ok" and not r["requery"]
        if r["stratum"] == "requery":
            assert r["kind"] == "Search" and r["requery"]
        if r["stratum"] == "finish_mid":
            assert 0 < r["f1"] < 1
        if r["stratum"] == "finish_end":
            assert r["f1"] in (0.0, 1.0)
    # the hash order of the protocol: the chosen steps come first within their cell
    au_all = {}
    for m in au.MODELS:
        for d in au.DATASETS:
            _, st = au.load_train(tmp_path / "runs", m, d)
            for s in st:
                if s["stratum"]:
                    au_all.setdefault((m, d, s["stratum"]), []).append(s)
    for (m, d, st), pool in au_all.items():
        h = lambda s: hashlib.sha256(f"or1-audit-v1:{m}:{d}:{s['qid']}:{s['t']}".encode()).hexdigest()  # noqa: E731
        want = {(s["qid"], s["t"]) for s in sorted(pool, key=h)[:au.QUOTA[st]]}
        assert {(r["qid"], r["t"]) for r in steps if (r["model"], r["dataset"], r["stratum"]) == (m, d, st)} == want
    # the sheet hides model, dataset, labels and supporting paragraphs
    header = (out / "annotate_steps.csv").read_text(encoding="utf-8-sig").splitlines()[0].split(",")
    assert header == au.FIELDS
    text = (out / "annotate_steps.csv").read_text(encoding="utf-8-sig")
    for word in au.MODELS + ["search_distractor", "requery", "finish_ok", "p1-1"]:
        assert word not in text
    # repeat: 50 of the 243 by the repeat hash, with new ids
    rep = key["repeat"]
    assert len(rep) == 50 and {r["item_id"] for r in rep} <= {r["item_id"] for r in steps}
    rh = lambda r: hashlib.sha256(f"or1-audit-v1-repeat:{r['model']}:{r['dataset']}:{r['qid']}:{r['t']}".encode()).hexdigest()  # noqa: E731
    assert [r["item_id"] for r in rep] == [r["item_id"] for r in sorted(steps, key=rh)[:50]]
    rep_ids = {r["item_id"] for r in au.read_csv(out / "repeat/annotate_repeat.csv")}
    assert rep_ids == {r["repeat_id"] for r in rep} and not rep_ids & {r["item_id"] for r in steps}


def test_drawn_once_deterministic_and_train_only(tmp_path):
    out, key = _sample(tmp_path)
    with pytest.raises(SystemExit):
        au.sample(Namespace(runs_root=tmp_path / "runs", out=out, force=False))
    au.sample(Namespace(runs_root=tmp_path / "runs", out=tmp_path / "again", force=False))
    again = json.loads((tmp_path / "again/key.json").read_text(encoding="utf-8"))
    assert again["steps"] == key["steps"] and again["repeat"] == key["repeat"]
    assert (tmp_path / "again/annotate_steps.csv").read_bytes() == (out / "annotate_steps.csv").read_bytes()
    _runs(tmp_path / "test_runs", split="test")
    with pytest.raises(SystemExit):
        au.draw(tmp_path / "test_runs")


def test_short_stratum_is_taken_whole(tmp_path):
    out, key = _sample(tmp_path, n_q=6)
    for r in key["steps"]:
        assert r["n_sampled"] == min(au.QUOTA[r["stratum"]], r["n_population"])
    assert len(key["steps"]) < 243


def test_score(tmp_path):
    out, key = _sample(tmp_path)
    info = {r["item_id"]: r for r in key["steps"]}
    first = {}

    def code(r):
        k = info[r["item_id"]]
        if k["kind"] == "Finish":
            c = "F-CORRECT" if k["auto_label"] else "F-WRONG"
        elif k["stratum"] == "distractor":
            # hotpot: 3 of 30 useful, 4 partial (7/30 >= 20%); musique 1 unclear; 2wiki all unhelpful
            n = sorted(x["item_id"] for x in key["steps"] if x["dataset"] == k["dataset"] and x["stratum"] == "distractor").index(k["item_id"])
            c = {"hotpot": "S-USEFUL" if n < 3 else "S-PARTIAL" if n < 7 else "S-UNHELPFUL",
                 "musique": "UNCLEAR" if n == 0 else "S-UNHELPFUL"}.get(k["dataset"], "S-UNHELPFUL")
        else:
            c = "S-USEFUL" if k["auto_label"] else "S-UNHELPFUL"
        first[r["item_id"]] = c
        return c

    _fill(out / "annotate_steps.csv", code)
    au.score(Namespace(out=out, first=None, repeat=None, second=None, llm=None))
    res = json.loads((out / "audit_results.json").read_text(encoding="utf-8"))
    dc = res["distractor_check"]
    assert dc["hotpot"]["useful_or_partial"]["k"] == 7 and dc["hotpot"]["n_decisive"] == 30
    assert dc["hotpot"]["limits_P3_reading"] and not dc["2wiki"]["limits_P3_reading"]
    assert dc["musique"]["n_decisive"] == 29 and dc["musique"]["with_unclear_as_useful"]["k"] == 1
    lo, hi = dc["hotpot"]["S-USEFUL"]["wilson95"]
    assert lo < 0.1 < hi
    strict = res["auto_label_agreement"]["strict"]
    assert strict["finish_mid"]["share"] == 1.0 and strict["distractor"]["k"] == 90 - 7 - 1
    lenient = res["auto_label_agreement"]["lenient"]["distractor"]
    assert lenient["n"] == 89 and lenient["k"] == 82  # partials now count as useful, against the automatic 0
    assert "repeat" not in res and not res["missing_codes"]

    back = {r["repeat_id"]: r["item_id"] for r in key["repeat"]}
    changed = sorted(back)[:5]
    _fill(out / "repeat/annotate_repeat.csv",
          lambda r: "UNCLEAR" if r["item_id"] in changed else first[back[r["item_id"]]])
    au.score(Namespace(out=out, first=None, repeat=None, second=None, llm=None))
    rep = json.loads((out / "audit_results.json").read_text(encoding="utf-8"))["repeat"]
    n_same = sum(first[back[r]] == "UNCLEAR" for r in changed)
    assert rep["n"] == 50 and rep["agreement"]["k"] == 45 + n_same and len(rep["differ"]) == 5 - n_same
    assert 0 < rep["kappa"] < 1


def test_second_annotator(tmp_path):
    out, key = _sample(tmp_path)
    ns = Namespace(runs_root=tmp_path / "runs", out=out, force=False)
    au.second(ns)
    with pytest.raises(SystemExit):
        au.second(ns)
    sheet = out / "second/annotate_second.csv"
    smap = {r["second_id"]: r["item_id"] for r in json.loads((out / "second/key_second.json").read_text(encoding="utf-8"))["steps"]}
    rows = au.read_csv(sheet)
    rep_ids = {r["repeat_id"] for r in key["repeat"]}
    # the same 50 steps as the repeat set, with ids of their own, blank, and blinded like the first sheet
    assert sorted(smap.values()) == sorted(r["item_id"] for r in key["repeat"])
    assert {r["item_id"] for r in rows} == set(smap) and not set(smap) & (rep_ids | {r["item_id"] for r in key["steps"]})
    assert all(not r["code"] and not r["notes"] for r in rows)
    first_rows = {r["item_id"]: r for r in au.read_csv(out / "annotate_steps.csv")}
    assert all({k: v for k, v in r.items() if k != "item_id"} == {k: v for k, v in first_rows[smap[r["item_id"]]].items() if k != "item_id"}
               for r in rows)
    info = {r["item_id"]: r for r in key["steps"]}
    auto = lambda iid: ("S-USEFUL" if info[iid]["auto_label"] else "S-UNHELPFUL") if info[iid]["kind"] == "Search" \
        else ("F-CORRECT" if info[iid]["auto_label"] else "F-WRONG")  # noqa: E731
    _fill(out / "annotate_steps.csv", lambda r: auto(r["item_id"]))
    flip = sorted(i for i in smap if info[smap[i]]["kind"] == "Search")[:4]  # 2 to PARTIAL, 2 to UNCLEAR
    def second_code(r):
        iid, c = smap[r["item_id"]], auto(smap[r["item_id"]])
        if r["item_id"] in flip[:2]:
            return "S-PARTIAL"
        return "UNCLEAR" if r["item_id"] in flip[2:] else c
    _fill(sheet, second_code)
    au.score(Namespace(out=out, first=None, repeat=None, second=None, llm=None))
    res = json.loads((out / "audit_results.json").read_text(encoding="utf-8"))["second_annotator"]["vs_first"]
    assert res["n"] == 50 and res["agreement"]["k"] == 46 and len(res["differ"]) == 4
    lo, hi = res["kappa_ci95"]
    assert lo <= res["kappa"] <= hi <= 1
    helpful = res["search_useful_or_partial"]
    n_search = sum(info[i]["kind"] == "Search" for i in smap.values())
    n_partial_on_useful = sum(info[smap[i]]["auto_label"] for i in flip[:2])
    assert helpful["n"] == n_search - 2 and helpful["agreement"]["k"] == n_search - 2 - (2 - n_partial_on_useful)


def test_llm_annotator(tmp_path):
    out, key = _sample(tmp_path)
    au.llm(Namespace(runs_root=tmp_path / "runs", out=out, force=False))
    with pytest.raises(SystemExit):
        au.llm(Namespace(runs_root=tmp_path / "runs", out=out, force=False))
    lmap = json.loads((out / "llm/key_llm.json").read_text(encoding="utf-8"))["steps"]
    rows = au.read_csv(out / "llm/annotate_llm.csv")
    # all 243 drawn steps plus every other non-requery train distractor, once each, under ids of their own
    pop = sum(1 for m in au.MODELS for d in au.DATASETS for s in au.load_train(tmp_path / "runs", m, d)[1] if s["stratum"] == "distractor")
    drawn_dis = sum(r["stratum"] == "distractor" for r in key["steps"])
    assert len(rows) == len(lmap) == 243 + pop - drawn_dis
    assert {m["item_id"] for m in lmap if m["item_id"]} == {r["item_id"] for r in key["steps"]}
    assert not {r["item_id"] for r in rows} & {r["item_id"] for r in key["steps"]}
    assert all(not r["code"] for r in rows) and "search_distractor" not in (out / "llm/annotate_llm.csv").read_text(encoding="utf-8-sig")
    info = {m["llm_id"]: m for m in lmap}
    auto = lambda m: ("S-USEFUL" if m["auto_label"] else "S-UNHELPFUL") if m["kind"] == "Search" else ("F-CORRECT" if m["auto_label"] else "F-WRONG")  # noqa: E731
    first_code = {m["item_id"]: auto(m) for m in lmap if m["item_id"]}
    _fill(out / "annotate_steps.csv", lambda r: first_code[r["item_id"]])
    hot = sorted(m["llm_id"] for m in lmap if m["stratum"] == "distractor" and m["dataset"] == "hotpot")
    _fill(out / "llm/annotate_llm.csv", lambda r: "S-PARTIAL" if r["item_id"] in hot[:10] else auto(info[r["item_id"]]))
    au.score(Namespace(out=out, first=None, repeat=None, second=None, llm=None))
    res = json.loads((out / "audit_results.json").read_text(encoding="utf-8"))["llm_annotator"]
    n_drawn_flip = sum(1 for i in hot[:10] if info[i]["item_id"])
    assert res["vs_first"]["n"] == 243 and res["vs_first"]["agreement"]["k"] == 243 - n_drawn_flip
    tdh = res["train_distractors"]["hotpot"]
    assert tdh["n_decisive"] == sum(m["stratum"] == "distractor" and m["dataset"] == "hotpot" for m in lmap)
    assert tdh["useful_or_partial"]["k"] == 10 and res["train_distractors"]["2wiki"]["useful_or_partial"]["k"] == 0
    assert sum(v["n_decisive"] for k, v in res["train_distractors"].items() if ":" in k) == pop
    assert res["distractor_check"]["hotpot"]["useful_or_partial"]["k"] == n_drawn_flip


def test_score_refuses_bad_sheets(tmp_path):
    out, key = _sample(tmp_path)
    sheet = out / "annotate_steps.csv"
    finish = next(r["item_id"] for r in key["steps"] if r["kind"] == "Finish")
    _fill(sheet, lambda r: "S-USEFUL" if r["item_id"] == finish else "")
    with pytest.raises(SystemExit):
        au.score(Namespace(out=out, first=None, repeat=None, second=None, llm=None))
    rows = au.read_csv(sheet)[1:]
    for r in rows:
        r["code"] = ""
    au.write_csv(sheet, rows)
    with pytest.raises(SystemExit):
        au.score(Namespace(out=out, first=None, repeat=None, second=None, llm=None))
