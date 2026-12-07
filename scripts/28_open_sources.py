"""Collect the source tasks of the open-retrieval study (protocols/open_retrieval_v1.md, section 6). GPU.

    python scripts/28_open_sources.py --model qwen2.5-7b --source matched --role pilot
    python scripts/28_open_sources.py --model qwen2.5-7b --source matched --role main
    python scripts/28_open_sources.py --model qwen2.5-7b --source trivia            # S0 reference, 2000 questions

`matched` asks two things about the same 2Wiki question with the same context: the answer (M-ans) and the document to
read next (M-doc). Roles reserve1 and reserve2 are the two extra batches of 1000, used only when the protocol's rule
for too few minority labels asks for them. Output: runs/open/<model>/source-<source>-<role>/ with items.jsonl and
feats/<id>.npz, whose arrays have a leading task axis (ans, doc).
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agentconf.checkpoints import check_config, read_meta, run_lock, valid_features  # noqa: E402
from agentconf.data import load_trivia_parquet, trivia_order  # noqa: E402
from agentconf.io import append_jsonl, recover_jsonl, save_npz, write_json, write_jsonl  # noqa: E402
from agentconf.opendata import source_hop  # noqa: E402
from agentconf.openrun import (ROOT, add_run_arguments, checked_path, load_manifest, load_records, out_dir,  # noqa: E402
                               pick, require_finite, run_config)

ROLES = ("pilot", "main", "reserve1", "reserve2")
N_TRIVIA = 2000


def source_ids(source, role, manifest, trivia):
    if source == "trivia":
        return trivia_order(trivia, seed=0)[:N_TRIVIA]
    s = manifest["splits"]["2wiki_source"]
    return {"pilot": s["pilot"], "main": s["main"], "reserve1": s["reserve"][:1000], "reserve2": s["reserve"][1000:]}[role]


def collect(args):
    from agentconf.model import load_model, select_layers
    from agentconf.openagent import run_matched_item, run_trivia_item

    out = out_dir(args, f"source-{args.source}" + (f"-{args.role}" if args.source == "matched" else ""))
    with run_lock(out):
        manifest, trivia = load_manifest(), None
        if args.source == "trivia":
            spec = read_meta(ROOT / "manifests/submission_v2/p0/dataset_verification.json")["datasets"]["triviaqa"]
            trivia = load_trivia_parquet(checked_path(spec))
        ids = pick(source_ids(args.source, args.role, manifest, trivia), args)
        tasks = ["ans", "doc"] if args.source == "matched" else ["ans"]
        config = run_config(args, source=args.source, role=args.role, tasks=tasks, ids=ids)
        meta_path = out / "meta.json"
        meta = read_meta(meta_path) if meta_path.exists() else None
        if meta is not None:
            check_config(meta, config)
        records = trivia or {r["id"]: r for r in load_records("2wiki", manifest)}
        model, tok = load_model(config["model"], load_in_4bit=args.load_4bit, revision=config["revision"])
        layers = select_layers(model.config.num_hidden_layers + 1, "auto")
        if meta is None:
            meta = {**config, "layers": layers}
            write_json(meta_path, meta)
        check_config(meta, {"layers": layers})

        done, wanted = {}, set(ids)
        for r in recover_jsonl(out / "items.jsonl"):
            if r["id"] in wanted and valid_features(out / "feats" / f"{r['id']}.npz", (len(tasks), len(layers))):
                done[r["id"]] = r
        write_jsonl(out / "items.jsonl", done.values())
        todo = [i for i in ids if i not in done]
        print(f"{out}: {len(done)} done, {len(todo)} to run; layers {layers}", flush=True)
        t0 = time.time()
        for n, i in enumerate(todo, 1):
            if args.source == "matched":
                row, feats = run_matched_item(model, tok, records[i], source_hop(i), layers)
            else:
                row, feats = run_trivia_item(model, tok, records[i], layers)
            require_finite(i, feats)
            save_npz(out / "feats" / f"{i}.npz", **feats)
            append_jsonl(out / "items.jsonl", [row])
            done[i] = row
            if n == 1 or n % 50 == 0 or n == len(todo):
                rate = (time.time() - t0) / n
                counts = {t: (sum(r[t]["correct"] for r in done.values()), len(done)) for t in tasks}
                print(f"[{len(done)}/{len(ids)}] correct {counts} ({rate:.2f}s/item, "
                      f"~{rate * (len(todo) - n) / 60:.0f} min left)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    add_run_arguments(ap)
    ap.add_argument("--source", required=True, choices=["matched", "trivia"])
    ap.add_argument("--role", choices=ROLES)
    args = ap.parse_args()
    if (args.source == "matched") != (args.role is not None):
        ap.error("--role is required for matched and not used for trivia")
    collect(args)


if __name__ == "__main__":
    main()
