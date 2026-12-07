"""Shared pieces of the open-retrieval collection scripts: pinned models, question sets, run metadata, freeze check."""
import hashlib
import json
import platform
from pathlib import Path

import numpy as np

from .data import _hotpot_record, load_2wiki_parquet
from .opendata import from_hotpot, gold_ids, load_musique
from .openpool import Pool

ROOT = Path(__file__).resolve().parents[1]
QUESTIONS = ROOT / "manifests/open_retrieval/questions_v1.json"
FROZEN = ROOT / "manifests/open_retrieval/v1_frozen_inputs.json"
MODELS = {
    "qwen2.5-7b": ("Qwen/Qwen2.5-7B-Instruct", "a09a35458c702b33eeacc393d103063234e8bc28"),
    "llama3.1-8b": ("meta-llama/Llama-3.1-8B-Instruct", "0e9e39f249a16976918f6564b8830bc894c89659"),
    "qwen3-8b": ("Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218"),
}
# Everything that decides what is collected. Analysis code is frozen separately.
COLLECTION_CODE = [f"agentconf/{m}.py" for m in (
    "agent", "checkpoints", "data", "env", "io", "model", "openagent", "opendata", "openpool", "openprompts",
    "openrun", "prompts", "sources", "text")] + ["scripts/27_open_agent.py", "scripts/28_open_sources.py"]
DATASETS = ("hotpot", "musique", "2wiki")


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def text_sha256(path):
    """sha256 with line endings normalised, so a Windows and a Linux checkout of the same commit agree."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def code_sha256(files=COLLECTION_CODE):
    joined = "\n".join(f"{f}:{text_sha256(ROOT / f)}" for f in files)
    return hashlib.sha256(joined.encode()).hexdigest()


def checked_path(spec):
    path = ROOT / spec["local_path"]
    if not path.exists():
        raise SystemExit(f"{path} is missing; run: python scripts/26_open_questions.py --download")
    if file_sha256(path) != spec["sha256"]:
        raise SystemExit(f"{path} does not match its recorded sha256")
    return path


def load_manifest(path=QUESTIONS):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_records(dataset, manifest):
    """All records of a dataset file set; the pool needs every paragraph, not only the selected questions'."""
    spec = manifest["datasets"][dataset]
    if dataset == "musique":
        return [r for f in ("dev", "train") for r in load_musique(checked_path(spec["files"][f]))]
    if dataset == "2wiki":
        return [from_hotpot(e) for e in load_2wiki_parquet(checked_path(spec))]
    import pyarrow.parquet as pq

    return [from_hotpot(_hotpot_record(r)) for r in pq.read_table(checked_path(spec)).to_pylist()]


def load_targets(dataset, split, manifest):
    """Selected records in manifest order, the document pool (checked against the manifest), {qid: gold IDs} and
    {qid: bootstrap group}."""
    records = load_records(dataset, manifest)
    pool = Pool(p for r in records for p in r["paragraphs"])
    if hashlib.sha256("\n".join(pool.ids).encode()).hexdigest() != manifest["document_pools"][dataset]["ids_sha256"]:
        raise SystemExit(f"the {dataset} document pool differs from the manifest")
    by_id = {r["id"]: r for r in records}
    chosen = [by_id[i] for i in manifest["splits"][dataset][split]]
    groups = manifest["musique_group_of"][split] if dataset == "musique" else {}
    return chosen, pool, {r["id"]: gold_ids(r, pool) for r in chosen}, {r["id"]: groups.get(r["id"], r["id"]) for r in chosen}


def parse_shard(text):
    i, n = (int(x) for x in text.split("/"))
    if not 0 <= i < n:
        raise ValueError("--shard is i/n with 0 <= i < n")
    return i, n


def require_frozen(what):
    """Test trajectories may only be collected after the protocol is frozen, with the frozen code and questions."""
    if not FROZEN.exists():
        raise SystemExit(f"{what} is blocked until the protocol is frozen ({FROZEN.relative_to(ROOT)} does not exist)")
    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))
    now = {"collection_code_sha256": code_sha256(), "questions_sha256": text_sha256(QUESTIONS)}
    bad = [k for k, v in now.items() if frozen.get(k) != v]
    if bad:
        raise SystemExit(f"{what} is blocked: {bad} differ from the frozen protocol")


def run_config(args, **extra):
    """Settings that must not change when a run is resumed, including the GPU type and library versions."""
    import torch
    import transformers

    repo, revision = MODELS[args.model]
    return {"model_key": args.model, "model": repo, "revision": revision, "load_4bit": args.load_4bit,
            "dtype": "bfloat16", "seed": args.seed, "layers_spec": "auto", "limit": args.limit, "shard": args.shard,
            "questions_sha256": text_sha256(QUESTIONS), "collection_code_sha256": code_sha256(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "torch": torch.__version__, "transformers": transformers.__version__,
            "python": platform.python_version(), **extra}


def add_run_arguments(ap):
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--out-root", type=Path, default=ROOT / "runs/open")
    ap.add_argument("--shard", default="0/1", help="i/n: every n-th question starting at i; one process per shard")
    ap.add_argument("--limit", type=int, help="first questions only, written to a *-smoke folder")
    ap.add_argument("--load-4bit", action="store_true", help="local smoke tests only; formal runs use bf16")
    ap.add_argument("--seed", type=int, default=0)


def out_dir(args, name):
    i, n = parse_shard(args.shard)
    suffix = ("-smoke" if args.limit or args.load_4bit else "") + (f"/shard-{i}of{n}" if n > 1 else "")
    return args.out_root / args.model / (name + suffix)


def pick(ids, args):
    i, n = parse_shard(args.shard)
    return (ids[:args.limit] if args.limit else ids)[i::n]


def require_finite(name, feats):
    for k, v in feats.items():
        if not np.isfinite(v).all():
            raise FloatingPointError(f"non-finite {k} features for {name} (float16 overflow?)")


def shard_dirs(path):
    """A run folder, or its shard folders when it was collected in parallel."""
    path = Path(path)
    if (path / "meta.json").exists():
        return [path]
    dirs = sorted(path.glob("shard-*of*"))
    if not dirs:
        raise FileNotFoundError(f"no run in {path}")
    n = {int(d.name.split("of")[1]) for d in dirs}
    if len(n) != 1 or len(dirs) != n.pop():
        raise ValueError(f"{path}: shards are missing or come from different splits")
    return dirs
