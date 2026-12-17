"""Tests use invented byte strings and artificial progress counters only."""
import hashlib
import importlib.util
import io
from pathlib import Path
import tarfile

import pytest

spec = importlib.util.spec_from_file_location(
    "verify_return", Path(__file__).resolve().parents[1] / "scripts/46_or2_verify_return.py")
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)


def write_archive(path, items):
    with tarfile.open(path, "w") as tar:
        for name, raw in items:
            info = tarfile.TarInfo(name)
            info.size = len(raw)
            tar.addfile(info, io.BytesIO(raw))


def test_no_payload_decoding_and_no_item_in_errors(tmp_path):
    name, content = "fake/private.npz", b"not an archive"
    sums = {name: hashlib.sha256(content).hexdigest()}
    dest = tmp_path / "test.tar"
    write_archive(dest, [(name, content)])
    assert check.verify_files(dest, sums) == ({}, {}, len(content))
    for case in ([], [(name, b"bad")], [(name, content)] * 2, [("../private", content)]):
        write_archive(dest, case)
        with pytest.raises(check.Invalid) as failure:
            check.verify_files(dest, sums)
        assert "private" not in str(failure.value)


def test_ordinary_files_and_manifest_set(tmp_path):
    path = tmp_path / "fake"
    path.mkdir()
    raw = b'{"x":0}'
    (path / "a.json").write_bytes(raw)
    line = (hashlib.sha256(raw).hexdigest() + "  fake/a.json\n").encode()
    names = {"fake/a.json"}
    for entries in (b"", line*2, line.replace(b"fake", b"else")):
        with pytest.raises(check.Invalid):
            check.read_sums(entries, names)
    sums = check.read_sums(line, names)
    assert check.verify_files(tmp_path, sums, tree="fake")[0] == {"fake/a.json": raw}
    (path / "extra.json").write_bytes(raw)
    with pytest.raises(check.Invalid):
        check.verify_files(tmp_path, sums, tree="fake")


def test_matched_window_excludes_restart():
    model = "mock"
    lines = ["private"]
    elapsed = 0
    for ds in check.DATASETS:
        reused = 48 if ds == "hotpot" else 0
        for n in range(50 if reused else 25, 401, 25):
            elapsed += 300 if n <= 50 else 25
            lines.append(f"{model} {ds} {n}/400 elapsed={elapsed}s")
        lines.append(f"{model} {ds} complete, {reused} existing records verified elapsed={elapsed}s")
    lines.append(f"{model}: A1/0.7 collection finished in {elapsed}.2s")
    cells = check.phase(lines, model)["datasets"]
    assert all(c["matched_seconds"] == 350 and c["matched_seconds_each"] == 1 for c in cells.values())
    assert cells["hotpot"]["new"] == 352
    with pytest.raises(check.Invalid):
        check.phase(lines[:2] + lines[3:], model)
    with pytest.raises(check.Invalid):
        check.phase(lines + [lines[2]], model)
