"""Collect open-retrieval agent trajectories (protocols/open_retrieval_v1.md, sections 4 and 5). GPU.

    python scripts/27_open_agent.py --model qwen2.5-7b --dataset musique --split pilot
    python scripts/27_open_agent.py --model qwen2.5-7b --dataset musique --split train --shard 0/3   # and 1/3, 2/3

Output: runs/open/<model>/<dataset>-<split>/ with meta.json, episodes.jsonl, steps.jsonl and feats/. Stops and resumes
per question. The test split is refused until the protocol is frozen. Nothing here computes a score.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agentconf.checkpoints import check_config, read_meta, recover_agent, run_lock, seed_question  # noqa: E402
from agentconf.io import append_jsonl, save_npz, write_json  # noqa: E402
from agentconf.openrun import (DATASETS, add_run_arguments, load_manifest, load_targets, out_dir, pick,  # noqa: E402
                               require_finite, require_frozen, run_config)


def collect(args):
    from agentconf.model import load_model, select_layers
    from agentconf.openagent import run_open_episode

    out = out_dir(args, f"{args.dataset}-{args.split}")
    with run_lock(out):
        manifest = load_manifest()
        ids = pick(manifest["splits"][args.dataset][args.split], args)
        config = run_config(args, dataset=args.dataset, split=args.split, max_steps=args.max_steps,
                            k_samples=args.k_samples, temperature=args.temperature, max_new_tokens=128,
                            sampling_seed="per_question_v1", ids=ids)
        meta_path = out / "meta.json"
        meta = read_meta(meta_path) if meta_path.exists() else None
        if meta is not None:
            check_config(meta, config)
        records, pool, gold, groups = load_targets(args.dataset, args.split, manifest)
        records = {r["id"]: r for r in records}
        model, tok = load_model(config["model"], load_in_4bit=args.load_4bit, revision=config["revision"])
        layers = select_layers(model.config.num_hidden_layers + 1, "auto")
        if meta is None:
            meta = {**config, "layers": layers}
            write_json(meta_path, meta)
        check_config(meta, {"layers": layers})
        done = recover_agent(out, layers, ids)
        todo = [i for i in ids if i not in done]
        print(f"{out}: {len(done)} done, {len(todo)} to run; layers {layers}; pool {len(pool)}", flush=True)
        t0 = time.time()
        for n, qid in enumerate(todo, 1):
            seed_question(args.seed, qid)
            ep, steps, mean, last = run_open_episode(
                model, tok, records[qid], pool, gold[qid], layers, max_steps=args.max_steps,
                k_samples=args.k_samples, temperature=args.temperature)
            require_finite(qid, {"mean": mean, "last": last})
            for row in (ep, *steps):
                row.update(dataset=args.dataset, split=args.split, group=groups[qid])
            save_npz(out / "feats" / f"{qid}.npz", mean=mean, last=last)
            append_jsonl(out / "steps.jsonl", steps)
            append_jsonl(out / "episodes.jsonl", [ep])  # written last, so a crash mid-episode reruns it
            rate = (time.time() - t0) / n
            print(f"[{len(done) + n}/{len(ids)}] {qid} steps={ep['n_steps']} finished={ep['finished']} "
                  f"({rate:.1f}s/episode, ~{rate * (len(todo) - n) / 3600:.1f}h left)", flush=True)
        if todo:
            import torch

            if torch.cuda.is_available():
                peak = torch.cuda.max_memory_reserved() / 2**30
                write_json(out / "resources.json", {"peak_reserved_gib": peak, "episodes": len(todo),
                                                    "seconds": time.time() - t0})
                print(f"peak GPU memory {peak:.1f} GiB")


def main():
    ap = argparse.ArgumentParser()
    add_run_arguments(ap)
    ap.add_argument("--dataset", required=True, choices=DATASETS)
    ap.add_argument("--split", required=True, choices=["pilot", "train", "test"])
    ap.add_argument("--max-steps", type=int, default=8)
    ap.add_argument("--k-samples", type=int, default=10)
    ap.add_argument("--temperature", type=float, default=0.7)
    args = ap.parse_args()
    if args.split == "test":
        if args.limit or args.load_4bit:
            ap.error("the test split is collected in full and in bf16")
        require_frozen("collecting the test split")
    collect(args)


if __name__ == "__main__":
    main()
