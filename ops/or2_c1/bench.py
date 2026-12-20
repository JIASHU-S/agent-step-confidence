"""A800 timing pilot. Use only train records. No predictions, test trajectories or quality metrics."""
import gc
import json
from pathlib import Path
import sys
from time import perf_counter as clock

sys.path.insert(0, str(Path.cwd()))
from ops.or2_predict import predict as pred
from agentconf.openrun import DATASETS, load_targets
from agentconf.or2 import c1
from agentconf.or2.branches import continue_branch
from agentconf.or2.collection import question_path, read_question
from agentconf.or2.collector import folder, load_runtime
from agentconf.or2.plan import train_manifest

op = pred.op


def emit(**row):
    print(json.dumps(row, allow_nan=False), flush=True)


def timed_branch(runtime, meta, record, pool, cfg, t, slot):
    begin = clock()
    branch = c1.reconstruct(runtime, meta, record, pool, cfg, t, slot)
    rebuilt = clock()
    trace = continue_branch(branch, pool, c1.generate(runtime, record["id"]))
    end = clock()
    # A scalar timing summary only. Neither score answers nor save the trajectory.
    return dict(seconds=end-begin, rebuild=rebuilt-begin, tokens=sum(len(s[1]) for s in trace.steps),
                steps=len(trace.steps), reference_tokens=sum(len(r["generated"]) for r in meta["reference"][t:]))


def bench_model(model, mf, pools, lock, record):
    import torch
    start = clock()
    cfg = op.expected_config(op.RUN, model, lock, record)
    runtime = load_runtime(op.HUB, cfg)
    torch.cuda.synchronize()
    emit(model=model, load_seconds=clock()-start)
    train = folder(op.RUN, model, "A1", 0.7)
    for ds, (records, pool) in pools.items():
        settings = c1.settings(runtime, cfg["revision"], cfg["tokenizer"], mf["document_pools"][ds]["ids_sha256"])
        rows = []
        checked = False
        for rec in records:
            meta, _ = read_question(question_path(train, ds, rec["id"]), lock["train_keys"][model], ds, rec["id"])
            states = c1.repeat_states(meta)
            if not states:
                continue
            if not checked:
                then = clock()
                result = c1.check_repeat(runtime, meta, rec, pool, settings, states[0])
                op.need(result["matches_original"] and result["stable"], "Development reference mismatch")
                emit(model=model, dataset=ds, repeat_seconds=clock()-then, stable=True, matches_original=True)
                checked = True
            # One state per question, cycling through early and later branching points.
            eligible = [r for r in meta["rows"] if r["t"] in states and
                        len({tuple(s["ids"]) for s in r["slots"][1:] if not s["reason"]}) >= 2]
            if not eligible:
                continue
            row = eligible[len(rows) % len(eligible)]
            slots = [j for j, s in enumerate(row["slots"][1:], 1) if not s["reason"]]
            slot = slots[len(rows) % len(slots)]
            rows.append(timed_branch(runtime, meta, rec, pool, settings, row["t"], slot))
            if len(rows) == 8:
                break
        op.need(checked and len(rows) == 8, "Insufficient development states")
        emit(model=model, dataset=ds, timings=rows)


def main():
    import argparse
    import torch
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=op.ORDER)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS)
    args = parser.parse_args()
    models = [args.model] if args.model else op.ORDER
    datasets = list(dict.fromkeys(args.datasets or DATASETS))
    lock, record = op.release()
    mf, _ = train_manifest()
    with op.writer(op.RUN) as fd:
        op.check_gpu(op.RUN, lock, record, False, fd)
        emit(device=torch.cuda.get_device_name(), torch=torch.__version__, bf16=torch.cuda.is_bf16_supported())
        pools = {}
        for ds in datasets:
            start = clock()
            records, pool, _, _ = load_targets(ds, "train", mf)
            pools[ds] = (records, pool)
            emit(dataset=ds, pool_seconds=clock()-start, documents=len(pool))
        for model in models:
            bench_model(model, mf, pools, lock, record)
            gc.collect()
            torch.cuda.empty_cache()
    n = len(models) * len(datasets)
    emit(complete=True, split="train", measured_branches=8*n, development_repeat_checks=n)


if __name__ == "__main__":
    main()
