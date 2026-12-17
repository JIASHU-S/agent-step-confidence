"""One trajectory generator and one checkpoint contract for development and frozen evaluation."""
import json
import platform

from ..io import write_json
from ..openrun import DATASETS, MODELS, file_sha256, load_targets
from .collection import Runtime, complete, episode, question_path, write_question
from .plan import QUESTIONS_HASH, check_replay, collection_source_hash, digest, snapshot


def identity(record, model, design, temp, *, split="train", questions=QUESTIONS_HASH):
    if split not in ("train", "test") or (split == "train") != (questions == QUESTIONS_HASH):
        raise ValueError("wrong question manifest for split")
    return dict(record=digest(record), source=collection_source_hash(), questions=questions, split=split,
                model=model, revision=MODELS[model][1], design=design, temperature=temp, seed=record["seed"],
                reference_batch=1, candidate_batch=1, replay="independent-v1",
                attempts=6, max_new_tokens=128, max_steps=8)


def checkpoint(path, split, model, record, config, question_hash):
    cfg = json.loads((path / "collection.json").read_bytes())
    expected = identity(record, model, config["design"], config["temperature"], split=split, questions=question_hash)
    layers = cfg.get("layers", [])
    if (any(cfg.get(k) != v for k, v in expected.items()) or len(layers) != 8 or layers[0] != 0
            or sorted(set(layers)) != layers):
        raise ValueError("incompatible collection")
    key = digest(cfg)
    if split == "train" and "train_keys" in config and key != config["train_keys"][model]:
        raise ValueError("training checkpoints differ from the freeze")
    return cfg, key


def folder(root, model, design, temp):
    return root / "train" / model / f"{design}-{temp:.1f}"


def collect_questions(path, key, runtime, ds, records, pool, gold):
    skipped = 0
    for i, q in enumerate(records):
        target = question_path(path, ds, q["id"])
        if complete(target, key):
            skipped += 1
            continue
        meta, hidden = episode(runtime, ds, q, pool, gold[q["id"]])
        write_question(target, key, meta, hidden)
        if (i+1) % 25 == 0:
            print(f"{ds} {i+1}/{len(records)}", flush=True)
    return skipped


def gpu_config(root, hub, config):
    import torch
    import transformers

    name = config["model"]
    model_dir = snapshot(hub, MODELS[name])
    report = check_replay(root / "preflight", name)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise ValueError("A BF16 CUDA device is required")
    if (report["tokenizer_sha256"] != file_sha256(model_dir / "tokenizer.json")
            or report["torch"] != torch.__version__ or report["transformers"] != transformers.__version__
            or report["replay"]["device"] != torch.cuda.get_device_name(0)):
        raise ValueError("preflight environment mismatch")
    return dict(config, device=torch.cuda.get_device_name(0), torch=torch.__version__,
                transformers=transformers.__version__, python=platform.python_version(),
                tokenizer=report["tokenizer_sha256"], layers=report["replay"]["layers"])


def load_runtime(hub, config):
    import torch
    import transformers
    from ..model import select_layers

    model_dir = snapshot(hub, MODELS[config["model"]])
    tok = transformers.AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = transformers.AutoModelForCausalLM.from_pretrained(model_dir, local_files_only=True,
                dtype=torch.bfloat16, device_map={"": 0}).eval()
    if config["layers"] != select_layers(model.config.num_hidden_layers + 1):
        raise ValueError("layer schedule mismatch")
    return Runtime(config["model"], model, tok, config["layers"], config["design"], config["temperature"],
                   config["seed"])


def collect_split(path, hub, config, mf):
    split = config["split"]
    lock = path / "collection.json"
    if lock.exists():
        if json.loads(lock.read_bytes()) != config:
            raise ValueError("changed run settings, use a separate run root")
    else:
        write_json(lock, config)
    runtime = load_runtime(hub, config)
    for ds in DATASETS:
        records, pool, gold, _ = load_targets(ds, split, mf)
        if [q["id"] for q in records] != mf["splits"][ds][split]:
            raise ValueError("unexpected questions or order")
        skipped = collect_questions(path, digest(config), runtime, ds, records, pool, gold)
        print(f"{ds} complete, {skipped} existing records verified", flush=True)
        del records, pool, gold
