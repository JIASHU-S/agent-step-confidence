"""Package the prediction launcher as an add-on to the deployed or2-eval-9d334cc release."""
import argparse
import gzip
import hashlib
import io
from pathlib import Path
import tarfile

HERE = Path(__file__).resolve().parent
PREFIX = "or2-eval-9d334cc/ops/or2_predict/"
FILES = ("README.md", "predict.py", "run.sh", "test_predict.py")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    parts = {n: (HERE / n).read_bytes().replace(b"\r\n", b"\n") for n in FILES}
    # Paths are relative to the release root, where run.sh checks them.
    parts["SHA256SUMS"] = "".join(f"{hashlib.sha256(v).hexdigest()}  ops/or2_predict/{n}\n"
                                  for n, v in sorted(parts.items())).encode()
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.GNU_FORMAT) as tar:
        for name, data in sorted(parts.items()):
            item = tarfile.TarInfo(PREFIX + name)
            item.mode = 0o700 if name.endswith(".sh") else 0o600
            item.size = len(data)
            tar.addfile(item, io.BytesIO(data))
    data = gzip.compress(buf.getvalue(), mtime=0)
    out = args.output / "or2-predict-9d334cc.tar.gz"
    line = f"{hashlib.sha256(data).hexdigest()}  {out.name}\n"
    for path, raw in ((out, data), (out.with_name(out.name + ".sha256"), line.encode())):
        if path.exists() and path.read_bytes() != raw:
            raise SystemExit(f"different existing artifact: {path.name}, use another directory")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    print(line.strip())


if __name__ == "__main__":
    main()
