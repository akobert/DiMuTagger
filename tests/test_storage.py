"""storage: local fsspec paths, and root:// with an EOS token through a fake XRootD client.

The fake stands in for an EOS area that accepts only one token. It covers what
the real client is asked to do (open with DELETE|MAKEPATH, chunked writes,
stat + chunked reads, rm/rmdir); whether EOS itself accepts it is checked on
coffea-casa with runner.probe_destination.
"""

import io
import os
import re
import sys
import types

import awkward as ak
import pandas as pd
import pytest

from dimutagger import datasets, runner, storage
from dimutagger.config import load_config

TOKEN = "zteos64:FAKE-TOKEN_abc123%3D"
DEST = "root://eos.example//eos/user/x/xuser/DiMuSkims/test"


class _Status:
    def __init__(self, ok=True, message=""):
        self.ok, self.message = ok, message


class FakeEOS:
    """In-memory EOS: files keyed by root://host//path, requests need ?authz=<token>."""

    def __init__(self, token):
        self.token, self.files, self.dirs, self.urls, self.open_flags = token, {}, set(), [], []

    def authorise(self, url):
        self.urls.append(url)
        base, _, query = url.partition("?")
        params = dict(p.split("=", 1) for p in query.split("&") if "=" in p)
        if params.get("authz") != self.token:
            return base, _Status(False, "[ERROR] Server responded with an error: [3010] permission denied; " + url)
        return base, _Status()

    def module(self):
        eos = self

        class OpenFlags:
            READ, DELETE, MAKEPATH, NEW = 1, 2, 4, 8

        class AccessMode:
            UR, UW, GR, OR = 1, 2, 4, 8

        class File:
            def open(self, url, flags=0, mode=0):
                self.base, status = eos.authorise(url)
                eos.open_flags.append(flags)
                if not status.ok:
                    return status, None
                if flags & OpenFlags.READ and self.base not in eos.files:
                    return _Status(False, "[ERROR] no such file " + url), None
                self.writing, self.buf = not flags & OpenFlags.READ, bytearray()
                if self.writing:
                    eos.dirs.add(self.base.rsplit("/", 1)[0])
                return _Status(), None

            def write(self, data, offset=0):
                assert offset == len(self.buf)
                self.buf.extend(data)
                return _Status(), None

            def stat(self):
                return _Status(), types.SimpleNamespace(size=len(eos.files[self.base]))

            def read(self, offset=0, size=0):
                return _Status(), eos.files[self.base][offset:offset + size]

            def close(self):
                if self.writing:
                    eos.files[self.base] = bytes(self.buf)
                return _Status(), None

        class FileSystem:
            def __init__(self, host):
                self.host = host

            def rm(self, path):
                base, status = eos.authorise(self.host + "/" + path)
                if status.ok:
                    del eos.files[base]
                return status, None

            def rmdir(self, path):
                base, status = eos.authorise(self.host + "/" + path)
                if status.ok:
                    assert not any(f.startswith(base + "/") for f in eos.files)
                    eos.dirs.discard(base)
                return status, None

        root = types.ModuleType("XRootD")
        client = types.ModuleType("XRootD.client")
        flags = types.ModuleType("XRootD.client.flags")
        client.File, client.FileSystem, client.flags = File, FileSystem, flags
        flags.OpenFlags, flags.AccessMode = OpenFlags, AccessMode
        root.client = client
        return {"XRootD": root, "XRootD.client": client, "XRootD.client.flags": flags}


@pytest.fixture
def eos(monkeypatch):
    fake = FakeEOS(TOKEN)
    for name, module in fake.module().items():
        monkeypatch.setitem(sys.modules, name, module)
    return fake


@pytest.fixture
def token_file(tmp_path):
    path = tmp_path / "eos_token"
    path.write_text(TOKEN + "\n")
    return str(path)


def test_join_and_authz():
    assert storage.join(DEST + "/", "ds", "/f.parquet") == DEST + "/ds/f.parquet"
    assert storage.join("/tmp/a", "b") == "/tmp/a/b"
    assert storage.with_authz("root://h//p", "T") == "root://h//p?authz=T"
    assert storage.with_authz("root://h//p?x=1", "T") == "root://h//p?x=1&authz=T"


def test_read_token(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / "tok").write_text("  %s\n" % TOKEN)
    assert storage.read_token("~/tok") == TOKEN
    for bad in ("", "two words"):
        (tmp_path / "bad").write_text(bad)
        with pytest.raises(ValueError) as err:
            storage.read_token(tmp_path / "bad")
        assert "words" not in str(err.value)
    with pytest.raises(FileNotFoundError):
        storage.read_token(tmp_path / "missing")


def test_local_round_trip(tmp_path):
    url = str(tmp_path / "a" / "b" / "f.bin")
    storage.write_bytes(url, b"hello")
    assert storage.read_bytes(url) == b"hello"
    storage.remove(url)
    storage.remove(str(tmp_path / "a" / "b"), directory=True)
    assert not (tmp_path / "a" / "b").exists()


def test_parquet_bytes_match_to_parquet(tmp_path):
    array = ak.Array({"x": [1.5, 2.5], "s": ["a", "b"]})
    ak.to_parquet(array, str(tmp_path / "direct.parquet"))
    data = storage.parquet_bytes(array)
    assert data == (tmp_path / "direct.parquet").read_bytes()
    assert list(pd.read_parquet(io.BytesIO(data))["x"]) == [1.5, 2.5]


def test_xrootd_write_read_remove(eos, monkeypatch):
    monkeypatch.setattr(storage, "XROOTD_CHUNK", 4)
    url = DEST + "/ds/f.bin"
    storage.write_bytes(url, b"0123456789", token=TOKEN)
    assert eos.files == {url: b"0123456789"}
    assert eos.open_flags[-1] == 2 | 4                              # DELETE | MAKEPATH
    assert storage.read_bytes(url, token=TOKEN) == b"0123456789"     # 3 chunked reads
    storage.remove(url, token=TOKEN)
    storage.remove(DEST + "/ds", token=TOKEN, directory=True)
    assert not eos.files and not eos.dirs
    assert all(u.endswith("?authz=" + TOKEN) for u in eos.urls)


def test_xrootd_errors_hide_token(eos):
    with pytest.raises(OSError) as err:
        storage.write_bytes(DEST + "/f.bin", b"x", token="zteos64:WRONG")
    assert "WRONG" not in str(err.value) and "<token>" in str(err.value) and DEST + "/f.bin" in str(err.value)
    with pytest.raises(OSError) as err:
        storage.read_bytes(DEST + "/missing.bin", token=TOKEN)
    assert TOKEN not in str(err.value)


def test_token_needs_root_destination(tmp_path, token_file):
    from dimutagger.processor import DiMuProcessor

    with pytest.raises(ValueError):
        storage.write_bytes(str(tmp_path / "f"), b"x", token=TOKEN)
    with pytest.raises(ValueError):
        DiMuProcessor(load_config(), skim_dest=str(tmp_path / "skims"), skim_token_file=token_file)
    assert DiMuProcessor(load_config(), skim_token_file=token_file)._skim_token is None   # no skims: not read


def test_probe_on_fake_eos(eos, token_file):
    host, rows, cleaned = runner.probe_destination(DEST, token_file=token_file)
    assert rows == 3 and cleaned and not eos.files and not eos.dirs
    assert any(re.search(r"/_probe_[0-9a-f]{8}/probe\.parquet\?authz=", u) for u in eos.urls)


def test_run_and_build_on_fake_eos(eos, token_file, synthetic_fileset, tmp_path):
    from dimutagger.processor import DiMuProcessor

    config = load_config()
    proc = DiMuProcessor(config, skim_dest=DEST, skim_token_file=token_file)
    fileset = runner.load_fileset(synthetic_fileset)
    result = runner.run(fileset, proc, runner.make_executor("iterative"), chunksize=2)
    record = runner.result_record(result, fileset, config, tag="eos", skim_dest=DEST)
    out = tmp_path / "out"
    runner.save(record, str(out / "hists.coffea"))

    written = set().union(*(o["skim_files"] for o in result["output"].values()))
    assert written and written == set(eos.files)
    assert all(u.startswith(DEST + "/") and u.endswith(".parquet") for u in written)
    for path in out.iterdir():                                       # the token is never saved
        assert TOKEN.encode() not in path.read_bytes() and b"FAKE-TOKEN" not in path.read_bytes()

    summary = datasets.load_summary(str(out / "summary.json"))
    manifest = datasets.build(summary, config, str(tmp_path / "ds"), token_file=token_file, log=lambda *a: None)
    train = pd.read_parquet(manifest["outputs"]["train"])
    validation = pd.read_parquet(manifest["outputs"]["validation"])
    assert len(train) + len(validation) > 0 and (pd.concat([train, validation])["target"] == 1).sum() == 2
    for path in (tmp_path / "ds").iterdir():
        assert b"FAKE-TOKEN" not in path.read_bytes()
    assert os.path.exists(manifest["outputs"]["train"])
