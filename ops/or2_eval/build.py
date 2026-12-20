"""Build the small, offline OR2 evaluation release from the registered Git commit."""
import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile

REV = "9d334cce24a0327ba6b0392cd7faa2552323ca8b"
FREEZE = "944cc90851675f0521e0c3a211cdc9ad5d98089f76c49872d580f5bfc2fc2eb7"
NAME = "or2-eval-" + REV[:7]
ROOT = Path(__file__).resolve().parents[2]
MASK = "results/or2_r4_checks/masked_A1_07_2026-12-17/"
REG = "results/or2_r4_checks/registration_2026-12-18/"
LOCK = "manifests/open_retrieval/or2_freeze.2026-12-18.json"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def check(ok, why):
    if not ok:
        raise ValueError(why)


def git(*args, payload=None):
    return subprocess.run(["git", *args], cwd=ROOT, input=payload, stdout=subprocess.PIPE, check=True).stdout


def at_commit(names):
    # Binary batch read also preserves the CRLF files in the original pilot's byte manifest.
    names = sorted(set(names))
    raw = git("cat-file", "--batch", payload="".join(REV + ":" + n + "\n" for n in names).encode())
    buf = io.BytesIO(raw)
    result = {}
    for name in names:
        header = buf.readline().split()
        check(len(header) == 3 and header[1] == b"blob", "not in registered commit: " + name)
        data = buf.read(int(header[2]))
        check(buf.read(1) == b"\n", "unexpected Git response")
        result[name] = data if name.startswith(MASK) else data.replace(b"\r\n", b"\n")
    return result


def release_files():
    initial = at_commit([LOCK, REG + "reproducibility.json", MASK + "ARCHIVE.sha256"])
    check(sha(initial[LOCK]) == FREEZE, "unexpected freeze")
    lock = json.loads(initial[LOCK])
    repro = json.loads(initial[REG + "reproducibility.json"])
    evidence = lock["declaration"]["overlap_audit"]
    expected = {**repro["source_sha256_lf"], **repro["metadata_sha256_lf"],
                **repro["tests"]["sha256_lf"], **lock["declaration"]["evidence_sha256_lf"],
                evidence["path"]: evidence["sha256_lf"], evidence["verifier"]: evidence["verifier_sha256_lf"]}
    for file, h in evidence["historical_sources_sha256_lf"].items():
        expected["results/or2_gold_title_checks_2026-12-07/" + file] = h
    for line in initial[MASK + "ARCHIVE.sha256"].decode().splitlines():
        h, file = line.split("  ", 1)
        expected[MASK + file] = h
    parts = at_commit([*initial, *expected, "tests/conftest.py", "scripts/45_or2_before_repeat.py",
                       "scripts/46_or2_verify_return.py", "scripts/36_or2_synthetic.py",
                       "scripts/37_or2_bootstrap.py", "scripts/44_or2_vector_benchmark.py",
                       "configs/or2/registration.2026-12-18.json", "protocols/open_retrieval_v2_record.md",
                       lock["declaration"]["archive"], REG + "freeze.sha256", REG + "README.md"])
    for name, h in expected.items():
        check(sha(parts[name]) == h, "archived hash mismatch: " + name)
    check(json.loads(parts["configs/or2/registration.2026-12-18.json"]) == lock["declaration"],
          "registration differs from freeze")
    # New orchestration files are external to the registered analysis.
    for name in ("launch.py", "run.sh", "test_launch.py", "README.md"):
        parts["ops/or2_eval/" + name] = Path(__file__).with_name(name).read_bytes().replace(b"\r\n", b"\n")
    parts["COMMIT"] = (REV + "\n").encode()
    parts["RELEASE.sha256"] = "".join(sha(v) + "  " + n + "\n" for n, v in sorted(parts.items())).encode()
    return parts


def publish(path, data):
    if path.exists():
        check(path.read_bytes() == data, "different existing artifact, use another directory")
        return
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("xb") as fp:
        fp.write(data)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    parts = release_files()
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.GNU_FORMAT) as pack:
        for name, data in sorted(parts.items()):
            item = tarfile.TarInfo(NAME + "/" + name)
            item.mode = 0o700 if name.endswith(".sh") else 0o600
            item.size = len(data)
            pack.addfile(item, io.BytesIO(data))
    data = gzip.compress(buf.getvalue(), mtime=0)
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as pack:
        check(len(pack.getmembers()) == len(parts), "extra members")
        for name, raw in parts.items():
            check(pack.extractfile(NAME + "/" + name).read() == raw, "corrupt release")
    archive = args.output / (NAME + ".tar.gz")
    publish(archive, data)
    line = sha(data) + "  " + archive.name + "\n"
    publish(archive.with_suffix(".gz.sha256"), line.encode("ascii"))
    print(len(parts), "verified files,", len(data), "bytes")
    print(line.strip())


if __name__ == "__main__":
    main()
