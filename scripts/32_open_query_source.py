"""Collect the matched source pair of the open-retrieval study (protocols/open_retrieval_v1.md, section 6). GPU.

    python scripts/32_open_query_source.py --model qwen3-8b --role pilot
    python scripts/32_open_query_source.py --model qwen3-8b --role main

Two things are asked about the same 2Wiki question with the same evidence: the answer (M-ans) and the next search query
(M-query). Roles reserve1 and reserve2 are the two extra batches of 1000, used only when the protocol's rule for too few
minority labels asks for them. Output: runs/open/<model>/source-query-<role>/ with items.jsonl, counts.json and
feats/<id>.npz, whose arrays have a leading task axis (ans, query). Stops and resumes.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agentconf.checkpoints import check_config, read_meta, run_lock, valid_features  # noqa: E402
from agentconf.io import append_jsonl, recover_jsonl, save_npz, write_json, write_jsonl  # noqa: E402
from agentconf.openquery import (MIN_PILOT_SHARE, ROLES, TASKS, label_counts, load_source, run_query_item,  # noqa: E402
                                 source_code_sha256, source_ids)
from agentconf.openrun import add_run_arguments, load_manifest, out_dir, pick, require_finite, run_config  # noqa: E402


def collect(args):
    from agentconf.model import load_model, select_layers

    out = out_dir(args, f"source-query-{args.role}")
    with run_lock(out):
        manifest = load_manifest()
        ids = pick(source_ids(args.role, manifest), args)
        config = run_config(args, source="query", role=args.role, tasks=list(TASKS), ids=ids,
                            collection_code_sha256=source_code_sha256())
        meta_path = out / "meta.json"
        meta = read_meta(meta_path) if meta_path.exists() else None
        if meta is not None:
            check_config(meta, config)
        records, pool = load_source(manifest)
        model, tok = load_model(config["model"], load_in_4bit=args.load_4bit, revision=config["revision"])
        layers = select_layers(model.config.num_hidden_layers + 1, "auto")
        if meta is None:
            meta = {**config, "layers": layers}
            write_json(meta_path, meta)
        check_config(meta, {"layers": layers})

        done, wanted = {}, set(ids)
        for r in recover_jsonl(out / "items.jsonl"):
            if r["id"] in wanted and valid_features(out / "feats" / f"{r['id']}.npz", (len(TASKS), len(layers))):
                done[r["id"]] = r
        write_jsonl(out / "items.jsonl", done.values())
        todo = [i for i in ids if i not in done]
        print(f"{out}: {len(done)} done, {len(todo)} to run; layers {layers}; pool {len(pool)}", flush=True)
        t0 = time.time()
        for n, i in enumerate(todo, 1):
            row, feats = run_query_item(model, tok, records[i], pool, layers)
            require_finite(i, feats)
            save_npz(out / "feats" / f"{i}.npz", **feats)
            append_jsonl(out / "items.jsonl", [row])
            done[i] = row
            if n == 1 or n % 50 == 0 or n == len(todo):
                rate = (time.time() - t0) / n
                wrong = {t: sum(1 - r[t]["correct"] for r in done.values()) for t in TASKS}
                print(f"[{len(done)}/{len(ids)}] wrong {wrong} ({rate:.2f}s/item, "
                      f"~{rate * (len(todo) - n) / 60:.0f} min left)", flush=True)
        counts = label_counts([done[i] for i in ids])
        write_json(out / "counts.json", counts)
        print(json.dumps(counts, indent=1))
        if args.role == "pilot":
            low = [t for t in TASKS if counts[t]["minority_share"] < MIN_PILOT_SHARE]
            print(f"NOT MET: smaller class below {MIN_PILOT_SHARE:.0%} for {low}" if low else "source check passed")


def main():
    ap = argparse.ArgumentParser()
    add_run_arguments(ap)
    ap.add_argument("--role", required=True, choices=ROLES)
    collect(ap.parse_args())


if __name__ == "__main__":
    main()
