"""Synthetic OR2 token and replay checks. Uses only local pinned HF snapshots.

python scripts/35_or2_replay.py
python scripts/35_or2_replay.py --weights --models qwen2.5-7b --offload-gib 7
"""
import argparse
import gc
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agentconf.openrun import MODELS, file_sha256
from agentconf.or2.candidates import State
from agentconf.or2.plan import collection_source_hash
from agentconf.or2.replay import align, decode, encode, prepare_prefix, replay, replay_independent

ARGS = ['Alpha', ' Orange', '1234', '"Atlas"', '-20', '(test)', 'pine',
        '/alpha', '  A', 'Étude', '河', '?', '...']
STEM = " Find a title.\nAction 1: Search["
STATE = State.before("synthetic", "fictional", "Where is the lunar library?", 1, [])
TOL = dict(hidden_relative_l2=1e-5, lp_absolute=1e-5)


def check_tokens(tok):
    prompt = encode(tok, STATE.marker)
    changed, converted, draws = [], [], []
    # Compare to both the original joined-string procedure and the stored-token route.
    before = encode(tok, STATE.marker + STEM)
    for arg in ARGS:
        ref = encode(tok, STEM + arg + "]")
        if encode(tok, STATE.marker + STEM + arg + "]")[:len(before)] != before:
            changed.append(arg)
        for design in ("A1", "A2"):
            p = prepare_prefix(tok, STATE, design, prompt, ref)
            if p.converted:
                converted.append(arg)
            tail = (STEM if design == "A2" else "") + arg + "]\nUnseen"
            d = align(tok, p, p.ids + encode(tok, tail))
            assert d.candidate.arg == arg.strip() and d.candidate.text.endswith("]")
            assert d.ids[:len(p.ids)] == p.ids and d.argument[0] >= len(p.ids)
            assert arg.strip() in decode(tok, [d.ids[j] for j in d.argument])
            assert "]" in decode(tok, [d.ids[j] for j in d.action])
            draws.append(d)
    assert len({d.prefix.ids for d in draws if d.prefix.design == "A2"}) == 1
    # Hold the prefix fixed across siblings. Changing the greedy query is a separate boundary test.
    siblings = []
    for design in ("A1", "A2"):
        p = prepare_prefix(tok, STATE, design, prompt, encode(tok, STEM + "Atlas]"))
        for arg in ("Atlas", "Old Maple Observatory", "河"):
            tail = (STEM if design == "A2" else "") + arg + "]"
            siblings.append(align(tok, p, p.ids + encode(tok, tail)))
    return dict(joined_prefix_changes=changed, converted_greedy_boundaries=converted,
                aligned_cases=len(draws), siblings=len(siblings)), siblings


def differences(left, right):
    h = max(float(np.linalg.norm(left[k] - right[k]) / max(np.linalg.norm(right[k]), 1e-12))
            for k in ("mean", "last"))
    lp = max(abs(left[k] - right[k]) for k in ("lp_mean", "lp_min", "action_lp_mean", "action_lp_min"))
    return dict(hidden_relative_l2=h, lp_absolute=lp)


@torch.inference_mode()
def benchmark(folder, tok, draws, offload):
    if not torch.cuda.is_available():
        raise RuntimeError("the weight benchmark needs CUDA")
    torch.cuda.reset_peak_memory_stats()
    kw = dict(device_map="auto", max_memory={0: f"{offload}GiB", "cpu": "22GiB"}) if offload else dict(device_map={"": 0})
    model = AutoModelForCausalLM.from_pretrained(folder, local_files_only=True, dtype=torch.bfloat16, **kw).eval()
    layers = sorted(set(np.rint(np.linspace(0, model.config.num_hidden_layers, 8)).astype(int).tolist()))
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    first = replay_independent(model, [draws[0]], layers, pad)[0]
    # Independent all-logits check of the shifted scores, including the first argument token.
    d = draws[0]
    ids = torch.tensor([d.ids], device=model.device)
    out = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False, output_hidden_states=True)
    hs = torch.stack([out.hidden_states[l][0, list(d.action)].float().cpu() for l in layers])
    full = torch.log_softmax(out.logits[0].float(), -1)
    expected = dict(mean=hs.mean(1).numpy(), last=hs[:, -1].numpy())
    for name, positions in (("", d.argument), ("action_", d.action)):
        lp = [full[j - 1, d.ids[j]].item() for j in positions]
        expected[name + "lp_mean"], expected[name + "lp_min"] = float(np.mean(lp)), min(lp)
    direct = differences(first, expected)
    del out, full, hs
    torch.cuda.synchronize()
    start = time.perf_counter()
    features = replay_independent(model, draws, layers, pad)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    reverse = replay_independent(model, draws[::-1], layers, pad)[::-1]
    repeated = reverse[0]
    padded = replay(model, draws, layers, pad)
    stress = [differences(x, y) for x, y in zip(features, padded)]
    diffs = [differences(a, b) for a, b in zip(features, reverse)]
    comparisons = dict(full_logits=direct, single_repeat=differences(first, repeated),
                       reorder={k: max(x[k] for x in diffs) for k in TOL})
    tokens = sum(d.action[-1] + 1 for d in draws)
    return dict(device=torch.cuda.get_device_name(), cpu_offload=any(str(v) == "cpu" for v in model.hf_device_map.values()),
                dtype=str(model.dtype), layers=layers, batch_size=1, replay="independent-v1", input_tokens=tokens,
                diagnostic_padded_batch=dict(size=len(draws), single_vs_batch={k: max(x[k] for x in stress) for k in TOL}),
                seconds=seconds, input_tokens_per_second=tokens / seconds, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                differences=comparisons, tolerances=TOL,
                passed=all(x[k] <= TOL[k] for x in comparisons.values() for k in TOL))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", choices=list(MODELS), nargs="+", default=list(MODELS))
    ap.add_argument("--hub", type=Path, default=ROOT / ".cache/huggingface/hub",
                    help="Local HF hub snapshot directory, including models--* subfolders")
    ap.add_argument("--weights", action="store_true")
    ap.add_argument("--out", type=Path, default=ROOT / "results", help="directory for synthetic JSON only")
    ap.add_argument("--offload-gib", type=int, default=0)
    opts = ap.parse_args()
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    for key in opts.models:
        repo, rev = MODELS[key]
        folder = opts.hub / ("models--" + repo.replace("/", "--")) / "snapshots" / rev
        tok = AutoTokenizer.from_pretrained(folder, local_files_only=True)
        tokens, draws = check_tokens(tok)
        data = dict(synthetic=True, model=key, revision=rev, collection_source=collection_source_hash(), torch=torch.__version__,
                    transformers=transformers.__version__, tokenizer_sha256=file_sha256(folder / "tokenizer.json"),
                    tokens=tokens)
        if opts.weights:
            data["replay"] = benchmark(folder, tok, draws, opts.offload_gib)
            # Accelerate hooks can keep the preceding model alive across iterations.
            gc.collect()
            torch.cuda.empty_cache()
        print(json.dumps(data, ensure_ascii=True), flush=True)
        kind = "replay" if opts.weights else "tokens"
        opts.out.mkdir(parents=True, exist_ok=True)
        dst = opts.out / f"or2_synthetic_{kind}_{key}.json"
        dst.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        if opts.weights and not data["replay"]["passed"]:
            raise SystemExit("numerical check failed")


if __name__ == "__main__":
    main()
