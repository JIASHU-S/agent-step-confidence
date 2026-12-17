"""Check the December A800 return without decoding any OR2 question or computing label statistics."""
import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agentconf.openrun import DATASETS, MODELS, file_sha256
from agentconf.or2.collection import question_path
from agentconf.or2.collector import identity
from agentconf.or2.plan import (analysis_source_hash, check_replay, collection_declaration,
                                digest, train_manifest, validate_collection)

RECORD = ROOT / "configs/or2/pilot_record.2026-12-14.json"
PREFLIGHT = ROOT / "results/or2_r4_checks/a800-2026-12-14"
DECLARED = "94aa645e479893befcbfd6e6b37cc693698e9e42ef49802b20858d5d2a36b555"
R4 = "0b5207316180c89c08532e93291fae9c41c6263f348f08c5f48db7e42d417ad7"
RESUME = "before-repeat.resume.gXPc8pw1"
INITIAL = "before-repeat.log"
SAVED = "runs/before-repeat.json"
ZONE = timezone(timedelta(hours=10))


class Invalid(Exception):
    """Only supply static diagnostics. Item paths and raw log lines must remain hidden."""


def require(ok, reason):
    if not ok:
        raise Invalid(reason)


def read_sums(data, expected):
    mapping = {}
    for line in data.decode("ascii").splitlines():
        match = re.fullmatch(r"([0-9a-f]{64})  (.+)", line)
        require(match and match[2] in expected and match[2] not in mapping, "unexpected or repeated manifest entry")
        mapping[match[2]] = match[1]
    require(mapping.keys() == expected, "incomplete transfer manifest")
    return mapping


def verify_files(source, sums, *, tree=None):
    """Hash tar members or ordinary files in place. Only retain small control files in memory."""
    seen, controls, timestamps = set(), {}, {}
    total = 0

    def check(name, f, size):
        nonlocal total
        require(name in sums and name not in seen, "unlisted or duplicate file")
        if name.endswith(".npz"):
            h = hashlib.sha256()
            count = 0
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
                count += len(chunk)
            require(count == size and count > 0, "empty or truncated payload")
        else:
            require(size <= 2**20, "oversized control file")
            payload = f.read()
            require(len(payload) == size, "truncated control file")
            h = hashlib.sha256(payload)
            controls[name] = payload
        require(h.hexdigest() == sums[name], "file checksum mismatch")
        seen.add(name)
        total += size

    if tree is None:
        with tarfile.open(source, mode="r:") as archive:
            for entry in archive:
                if entry.isdir():
                    continue
                require(entry.isfile() and entry.name in sums, "unexpected archive member")
                with archive.extractfile(entry) as stream:
                    check(entry.name, stream, entry.size)
                if entry.name in (INITIAL, RESUME, SAVED):
                    timestamps[entry.name] = entry.mtime
    else:
        root = source.resolve(strict=True)
        base = root / tree
        require(base.resolve(strict=True) == base, "redirected model directory")
        for p in base.rglob("*"):
            require(not p.is_symlink() and p.resolve() == p, "linked checkpoint")
            if p.is_dir():
                continue
            name = p.relative_to(root).as_posix()
            require(p.is_file() and name in sums, "unexpected file")
            with p.open("rb") as stream:
                check(name, stream, p.stat().st_size)
    require(seen == sums.keys(), "missing files")
    return controls, timestamps, total


def load_group(folder, group, expected, *, tree=None):
    data = (folder / (group + ".sha256")).read_bytes()
    sums = read_sums(data, expected)
    source = folder / (group + ".tar" if tree is None else "verified-files")
    ctrl, times, size = verify_files(source, sums, tree=tree)
    stats = dict(files=len(sums), verified_bytes=size, manifest_sha256=hashlib.sha256(data).hexdigest())
    return ctrl, times, sums, stats


def replay_name(model):
    return "runs/preflight/or2_synthetic_replay_" + model + ".json"


def verify_meta(folder):
    names = {INITIAL, RESUME, SAVED, "synthetic-preflight.log"} | {replay_name(m) for m in MODELS}
    data, timestamps, sums, stats = load_group(folder, "metadata", names)
    rec = json.loads(data[SAVED])
    validate_collection(rec)
    declared = collection_declaration(rec)
    require(rec == json.loads(RECORD.read_bytes()) and digest(declared) == DECLARED, "changed declaration")
    require(rec["repeat_completed_brisbane"] is None and rec["registered_brisbane"] is None, "wrong stage")
    reports = {}
    for model in MODELS:
        name = replay_name(model)
        require(file_sha256(PREFLIGHT / Path(name).name) == sums[name], "different GPU replay record")
        reports[model] = check_replay(PREFLIGHT, model)
    return declared, reports, data, timestamps, stats


def verify_model(folder, model, declared, replay, mf):
    tree = PurePosixPath("runs/train") / model
    base = tree / "A1-0.7"
    config = (base / "collection.json").as_posix()
    items = [(ds, q, question_path(base, ds, q)) for ds in DATASETS for q in mf["splits"][ds]["train"]]
    names = {config} | {p.with_suffix(ext).as_posix() for _, _, p in items for ext in (".npz", ".json")}
    require(len(names) == 2401 and len(items) == 1200, "question path collision")
    tree = None if model == "qwen2.5-7b" else tree
    ctrl, _, sums, out = load_group(folder, model, names, tree=tree)
    cfg = json.loads(ctrl[config])
    expected = identity(declared, model, "A1", .7)
    expected.update(device=replay["replay"]["device"], layers=replay["replay"]["layers"],
                    python="3.10.22", tokenizer=replay["tokenizer_sha256"],
                    torch=replay["torch"], transformers=replay["transformers"])
    require(digest(cfg) == digest(expected), "configuration or environment mismatch")
    key = digest(cfg)
    counts = dict.fromkeys(DATASETS, 0)
    hashes = []
    for ds, q, path in items:
        mark = json.loads(ctrl[path.with_suffix(".json").as_posix()])
        h = sums[path.as_posix()]
        require(mark == {"key": key, "sha256": h}, "marker binding mismatch")
        hashes.append([ds, q, h])
        counts[ds] += 1
    # Same order and digest as frames.bundle_hash, without staging or loading question arrays.
    out.update(checkpoints=counts, collection_key=key, bundle_sha256=digest(hashes),
               synthetic_peak_bytes=replay["replay"]["peak_allocated_bytes"])
    return out


def phase(lines, model):
    # All three complete phases contain the 50, 75, ..., 400 marks. Drop the first 50
    # for every dataset and model, including the segment that reused 48 records.
    points = {ds: {} for ds in DATASETS}
    end, prior, finished = {}, {}, []
    for line in lines:
        body = line.removeprefix(model + " ")
        if body != line:
            tick = re.fullmatch(r"(hotpot|musique|2wiki) (\d+)/400 elapsed=(\d+)s", body)
            done = re.fullmatch(r"(hotpot|musique|2wiki) complete, (\d+) existing records verified elapsed=(\d+)s", body)
            if tick:
                ds, n, elapsed = tick[1], int(tick[2]), int(tick[3])
                require(n not in points[ds], "duplicate time marker")
                points[ds][n] = elapsed
            if done:
                require(done[1] not in end, "duplicate completion")
                prior[done[1]], end[done[1]] = int(done[2]), int(done[3])
        match = re.fullmatch(re.escape(model) + r": A1/0\.7 collection finished in ([0-9.]+)s", line)
        if match:
            finished.append(float(match[1]))
    require(list(end) == list(DATASETS) and len(finished) == 1, "incomplete collection log")
    cursor, cells = 0, {}
    for ds in DATASETS:
        marks = points[ds]
        start = prior[ds]
        require(0 <= start <= 50 and list(marks) == list(range((start // 25 + 1) * 25, 401, 25)),
                "unexpected progress sequence")
        require(min(marks.values()) >= cursor and abs(marks[400] - end[ds]) <= 1, "time marker mismatch")
        blocks = [marks[i] - marks[i - 25] for i in range(75, 401, 25)]
        require(min(blocks) > 0, "non-monotone time markers")
        cells[ds] = dict(reused=start, new=400-start, phase_seconds=end[ds]-cursor,
                         matched_seconds=sum(blocks), matched_seconds_each=round(sum(blocks)/350, 4))
        cursor = end[ds]
    require(abs(cursor - finished[0]) <= 2, "inconsistent final timing")
    return dict(finished_phase_seconds=finished[0], datasets=cells)


def timings(data, times):
    first = data[INITIAL].decode().splitlines()
    second = data[RESUME].decode().splitlines()
    require(second[-1] == "Verified 3600 model-question checkpoints. Stopping before fitting.", "missing final check")
    for lines in (first, second):
        require("Declaration SHA-256: " + DECLARED in lines, "wrong log declaration")
    phases = {}
    for model in MODELS:
        lines = first if model == "qwen2.5-7b" else second
        phases[model] = phase(lines, model)
        for ds, cell in phases[model]["datasets"].items():
            ready = f"{model} {ds}: {cell['reused']}/400 verified, 0 pending marker"
            complete = f"{model} {ds}: 400/400 verified, 0 pending marker"
            require(ready in lines and complete in lines, "resume or completion mismatch")
        require(model + ": target replay verified" in lines, "replay verification missing")
    require("llama3.1-8b: starting A1/0.7 collection" in first and
            phases["llama3.1-8b"]["datasets"]["hotpot"]["reused"] == 48, "different resume history")
    require(sum(c["reused"] for p in phases.values() for c in p["datasets"].values()) == 48, "reuse count mismatch")
    start, finish = times[SAVED], times[RESUME]
    require(start < times[INITIAL] < finish, "invalid metadata timestamps")
    seconds = finish - start
    comparable = {m: {d: v["matched_seconds"] for d, v in run["datasets"].items()} for m, run in phases.items()}
    model_means = {m: round(sum(v.values()) / 1050, 4) for m, v in comparable.items()}
    dataset_means = {ds: round(sum(v[ds] for v in comparable.values()) / 1050, 4) for ds in DATASETS}
    return dict(declaration_saved=datetime.fromtimestamp(start, ZONE).isoformat(),
                final_log=datetime.fromtimestamp(finish, ZONE).isoformat(), wall_seconds=seconds,
                overall_checkpoints_per_hour=round(3600 * 3600 / seconds, 3),
                matched=dict(first=51, last=400, checkpoints=3150,
                             seconds_each_by_model=model_means, seconds_each_by_dataset=dataset_means),
                phases=phases)


def verify(folder):
    require(analysis_source_hash() == R4, "R4 source drift")
    mf, _ = train_manifest()
    decl, replay, data, times, metadata = verify_meta(folder)
    models = {}
    for model in MODELS:
        models[model] = verify_model(folder, model, decl, replay[model], mf)
    totals = dict(verified_files=sum(r["files"] for r in models.values()) + metadata["files"],
                  verified_bytes=sum(r["verified_bytes"] for r in models.values()) + metadata["verified_bytes"],
                  checkpoints=sum(sum(v["checkpoints"].values()) for v in models.values()),
                  training_questions=sum(len(mf["splits"][ds]["train"]) for ds in DATASETS))
    require(totals["verified_files"] == 7210 and totals["checkpoints"] == 3600, "incomplete return")
    return dict(scope="OR2 RC4 Amendment 1, train A1 0.7, integrity and runtime only", analysis_source=R4,
                declaration=DECLARED, totals=totals, metadata=metadata, models=models, runtime=timings(data, times))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path, help="OR2 return containing tar files, manifests and verified-files/")
    args = ap.parse_args()
    try:
        report = verify(args.folder)
    except Invalid as exc:
        sys.exit(f"Verification stopped: {exc}")
    except Exception:
        sys.exit("Verification stopped. Check the return layout and control files using synthetic fixtures.")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
