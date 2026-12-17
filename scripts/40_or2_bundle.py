"""Build a portable offline OR2 pilot bundle from an explicit list of source files."""
import argparse
import gzip
import hashlib
import io
from pathlib import Path
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from agentconf.or2.plan import source_files


def build(dest):
    files = source_files() + [
        "scripts/run_or2_pilot.sh", "scripts/44_or2_vector_benchmark.py",
        "configs/or2/pilot_record.example.json", "configs/or2/registration.example.json",
        "manifests/open_retrieval/questions_v1.json", "protocols/open_retrieval_v2.md",
        "OR2_SERVER.md", "OR2_CONFIRM.md", "configs/or2/requirements-server.txt",
        "tests/conftest.py", "tests/test_or2_replay.py", "tests/test_or2_pilot.py",
        "tests/test_or2_branches.py", "tests/test_or2_metrics.py", "tests/test_or2_candidates.py",
        "tests/test_or2_confirm.py", "tests/test_or2_revisions.py",
        "tests/test_or2_inventory.py", "tests/test_or2_bridge.py",
    ]
    parts = {}
    for name in files:
        path = ROOT / name
        if path.resolve() != path or not path.is_file():
            raise ValueError(f"missing or linked file {name}")
        parts[name] = path.read_bytes().replace(b"\r\n", b"\n")
    parts["SHA256SUMS"] = "".join(f"{hashlib.sha256(v).hexdigest()}  {k}\n" for k, v in parts.items()).encode()
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as archive:
        for name, content in parts.items():
            item = tarfile.TarInfo("or2-pilot/" + name)
            item.size, item.mode = len(content), 0o755 if name.endswith(".sh") else 0o644
            archive.addfile(item, io.BytesIO(content))
    blob = gzip.compress(buf.getvalue(), mtime=0)
    if dest.exists() and dest.read_bytes() != blob:
        raise FileExistsError("choose a new output name for a changed bundle")
    if not dest.exists():
        with dest.open("xb") as f:
            f.write(blob)
    print(f"{hashlib.sha256(blob).hexdigest()}  {dest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    build(parser.parse_args().dest)
