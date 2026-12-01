"""Reading and writing skim files: local paths, fsspec URLs, and root:// with an EOS token.

Without a token everything goes through fsspec (local paths, ``root://`` via
fsspec-xrootd, ``s3://``, ...). With a token the destination must be
``root://``; files are then written and read with the XRootD Python client,
adding ``?authz=<token>`` to each URL. That is how coffea-casa's Dask workers
write to a CERN EOS area (e.g. CERNBox, ``root://eosuser.cern.ch//eos/user/...``):
their own CMS token is read-only, so the EOS owner makes a token for one
directory on lxplus (see README, "Skims on EOS")::

    eos root://eosuser.cern.ch token --path /eos/user/<i>/<user>/DiMuSkims/ \\
        --permission rwx --tree --expires <unix time>

The token is read from a file in the notebook pod (``read_token``) and travels
to the workers inside the processor. URLs stored in the outputs never carry
it, and error messages show it as ``<token>``.
"""

import os
import posixpath
import re
import uuid

XROOTD_CHUNK = 8 * 1024 * 1024  # bytes per XRootD read / write call
_ROOT_URL = re.compile(r"^(root://[^/]+)/(/.*)$")


def join(base, *parts):
    """`base`/part/...: works for local paths and URLs (keeps root://host//path)."""
    out = str(base).rstrip("/")
    for part in parts:
        out += "/" + str(part).strip("/")
    return out


def read_token(path):
    """EOS token from a file (e.g. ``~/.eos_dimuskims_token``); raises if missing or empty."""
    path = os.path.expanduser(str(path))
    with open(path) as handle:
        token = handle.read().strip()
    if not token or any(c.isspace() for c in token):
        raise ValueError("%s must hold one EOS token (one line, no spaces)" % path)
    return token


def with_authz(url, token):
    """`url` with ``authz=<token>`` added to its query."""
    return "%s%sauthz=%s" % (url, "&" if "?" in url else "?", token)


def redact(text, token):
    return str(text).replace(token, "<token>") if token else str(text)


def check_destination(dest, token):
    """A token only works with a root:// destination."""
    if token and not str(dest).startswith("root://"):
        raise ValueError("an EOS token needs a root:// destination, not %r" % str(dest))


def parquet_bytes(array):
    """An awkward array as parquet bytes, identical to ``ak.to_parquet`` on a file."""
    import awkward as ak
    import fsspec

    mem = fsspec.filesystem("memory")
    path = "/dimutagger-%s.parquet" % uuid.uuid4().hex
    ak.to_parquet(array, "memory://" + path)
    try:
        return mem.cat_file(path)
    finally:
        mem.rm_file(path)


def write_bytes(url, data, storage_options=None, token=None):
    """Write `data` to `url`, creating parent directories; replaces an existing file."""
    if token:
        check_destination(url, token)
        return _xrootd_write(url, data, token)
    import fsspec

    fs, path = fsspec.core.url_to_fs(url, **(storage_options or {}))
    fs.makedirs(posixpath.dirname(path), exist_ok=True)
    with fs.open(path, "wb") as handle:
        handle.write(data)


def read_bytes(url, storage_options=None, token=None):
    if token:
        check_destination(url, token)
        return _xrootd_read(url, token)
    import fsspec

    fs, path = fsspec.core.url_to_fs(url, **(storage_options or {}))
    with fs.open(path, "rb") as handle:
        return handle.read()


def remove(url, storage_options=None, token=None, directory=False):
    """Delete a file (or an empty directory)."""
    if token:
        check_destination(url, token)
        return _xrootd_remove(url, token, directory)
    import fsspec

    fs, path = fsspec.core.url_to_fs(url, **(storage_options or {}))
    if directory:
        fs.rmdir(path)
    else:
        fs.rm_file(path)


def read_parquet(url, columns=None, storage_options=None, token=None):
    """A parquet file as a pandas DataFrame."""
    import pandas as pd

    if token:
        import io

        return pd.read_parquet(io.BytesIO(read_bytes(url, token=token)), columns=columns)
    return pd.read_parquet(url, columns=columns, storage_options=storage_options or None)


# ---------------------------------------------------------------- XRootD --
def _check(status, what, url, token):
    if not status.ok:
        raise OSError("XRootD %s failed for %s: %s" % (what, url, redact(status.message, token)))


def _xrootd_write(url, data, token):
    from XRootD import client
    from XRootD.client.flags import AccessMode, OpenFlags

    handle = client.File()
    mode = AccessMode.UR | AccessMode.UW | AccessMode.GR | AccessMode.OR
    status, _ = handle.open(with_authz(url, token), OpenFlags.DELETE | OpenFlags.MAKEPATH, mode)
    _check(status, "open for writing", url, token)
    view = memoryview(data)
    try:
        for offset in range(0, len(view), XROOTD_CHUNK):
            status, _ = handle.write(bytes(view[offset:offset + XROOTD_CHUNK]), offset)
            _check(status, "write", url, token)
    except BaseException:
        handle.close()
        raise
    status, _ = handle.close()
    _check(status, "close", url, token)


def _xrootd_read(url, token):
    from XRootD import client
    from XRootD.client.flags import OpenFlags

    handle = client.File()
    status, _ = handle.open(with_authz(url, token), OpenFlags.READ)
    _check(status, "open for reading", url, token)
    try:
        status, info = handle.stat()
        _check(status, "stat", url, token)
        parts = []
        for offset in range(0, info.size, XROOTD_CHUNK):
            status, chunk = handle.read(offset, min(XROOTD_CHUNK, info.size - offset))
            _check(status, "read", url, token)
            parts.append(chunk)
    finally:
        handle.close()
    data = b"".join(parts)
    if len(data) != info.size:
        raise OSError("XRootD read of %s returned %d of %d bytes" % (url, len(data), info.size))
    return data


def _xrootd_remove(url, token, directory):
    from XRootD import client

    match = _ROOT_URL.match(url)
    if not match:
        raise ValueError("not a root://host//path URL: %r" % url)
    fs = client.FileSystem(match.group(1))
    path = with_authz(match.group(2), token)
    status, _ = fs.rmdir(path) if directory else fs.rm(path)
    _check(status, "rmdir" if directory else "rm", url, token)
