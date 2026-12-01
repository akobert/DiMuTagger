"""Running DiMuProcessor: shared by scripts/run.py and the coffea-casa notebook."""

import copy
import fnmatch
import json
import os

from .config import REPO_DIR

DEFAULT_SCHEDULER = "tls://localhost:8786"  # coffea-casa's Dask scheduler
TREE = "Events"


def load_fileset(fileset, groups=None, roles=None, processes=None, datasets=None, max_files=None):
    """Read a fileset (path or dict) and keep the selected datasets.

    `groups`, `roles`, `processes` match the metadata exactly; `datasets` are
    fnmatch patterns on the dataset (SIDM sample) name. `max_files` keeps the
    first N files of each dataset.
    """
    if isinstance(fileset, (str, os.PathLike)):
        with open(fileset) as handle:
            fileset = json.load(handle)
    out = {}
    for name, entry in fileset.items():
        if isinstance(entry, (list, tuple)):
            entry = {"files": {f: TREE for f in entry}, "metadata": {}}
        entry = copy.deepcopy(entry)
        if isinstance(entry["files"], (list, tuple)):
            entry["files"] = {f: TREE for f in entry["files"]}
        meta = entry.setdefault("metadata", {})
        meta.setdefault("sample", name)
        if groups and meta.get("group") not in groups:
            continue
        if roles and meta.get("role") not in roles:
            continue
        if processes and meta.get("process") not in processes:
            continue
        if datasets and not any(fnmatch.fnmatchcase(name, pat) for pat in datasets):
            continue
        if max_files:
            entry["files"] = dict(list(entry["files"].items())[:max_files])
        out[name] = entry
    return out


def ship_package_to_workers(client):
    """Zip dimutagger and upload it to the Dask workers; returns the zip path.

    Workers on coffea-casa don't see your home directory. The zip goes in
    through an ``UploadFile`` worker plugin with a fixed name, so workers that
    join later get it too and a re-run after an edit replaces it.
    """
    import tempfile
    import zipfile

    from distributed.diagnostics.plugin import UploadFile

    pkg_dir = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(tempfile.mkdtemp(prefix="dimutagger-"), "dimutagger.zip")
    with zipfile.ZipFile(path, "w") as archive:
        for name in sorted(os.listdir(pkg_dir)):
            if name.endswith(".py"):
                archive.write(os.path.join(pkg_dir, name), "dimutagger/" + name)
    client.register_plugin(UploadFile(path, load=True), name="dimutagger-package")
    return path


def make_dask_client(scheduler=None, sidm_spec=None):
    """Client for coffea-casa's Dask scheduler, with sidm installed on the workers.

    Default: ``sidm.tools.scaleout.make_dask_client``, which pip-installs SIDM
    from GitHub (btcardwell/SIDM) on every worker. `sidm_spec` installs another
    pip spec instead, e.g. ``git+https://github.com/<you>/SIDM.git@<branch>``.
    """
    address = scheduler or DEFAULT_SCHEDULER
    if sidm_spec is None:
        from sidm.tools import scaleout

        return scaleout.make_dask_client(address)
    from dask.distributed import Client, PipInstall

    client = Client(address)
    client.register_plugin(PipInstall(packages=[sidm_spec], pip_options=["--upgrade", "--no-cache-dir"]))
    return client


def make_executor(kind, workers=4, scheduler=None, client=None, sidm_spec=None):
    """IterativeExecutor, FuturesExecutor(workers) or DaskExecutor(client).

    For dask, pass a `client` (whose workers can already import sidm), or a
    `scheduler` address: then ``make_dask_client`` installs sidm there.
    dimutagger itself is always shipped to the workers.
    """
    from coffea import processor

    if kind == "iterative":
        return processor.IterativeExecutor()
    if kind == "futures":
        return processor.FuturesExecutor(workers=workers)
    if kind == "dask":
        if client is None:
            client = make_dask_client(scheduler, sidm_spec)
        ship_package_to_workers(client)
        return processor.DaskExecutor(client=client)
    raise ValueError("unknown executor %r (iterative, futures, dask)" % kind)


def probe_destination(dest, storage_options=None, client=None, token_file=None):
    """Write, read back and delete a small parquet file in a new directory under `dest`.

    With a Dask `client` this runs on a worker, which is where the skims are
    written. `token_file` holds an EOS token for a root:// `dest` (see
    ``storage``); it is read here and sent to the worker. Returns
    (hostname, rows read back, cleaned up); raises if `dest` is not writable.
    Cleaning up is best effort: a leftover ``_probe_*`` directory is harmless.
    """
    from . import storage

    opts = dict(storage_options or {})
    token = storage.read_token(token_file) if token_file else None
    storage.check_destination(dest, token)

    def probe():
        import io
        import socket
        import uuid

        import awkward as ak
        import pyarrow.parquet as pq

        from dimutagger import storage

        subdir = storage.join(dest, "_probe_%s" % uuid.uuid4().hex[:8])
        url = storage.join(subdir, "probe.parquet")
        storage.write_bytes(url, storage.parquet_bytes(ak.Array({"x": [1, 2, 3]})), opts, token)
        rows = pq.read_table(io.BytesIO(storage.read_bytes(url, opts, token))).num_rows
        try:
            storage.remove(url, opts, token)
            storage.remove(subdir, opts, token, directory=True)
            cleaned = True
        except OSError:
            cleaned = False
        return socket.gethostname(), rows, cleaned

    if client is None:
        return probe()
    return client.submit(probe, pure=False).result()


def run(fileset, processor_instance, executor, chunksize=100_000, maxchunks=None,
        skipbadfiles=False, savemetrics=True):
    """Run the processor; return {"output", "metrics"}."""
    from coffea import processor

    from .schema import DiMuSchema

    runner = processor.Runner(
        executor=executor,
        schema=DiMuSchema,
        chunksize=chunksize,
        maxchunks=maxchunks,
        skipbadfiles=skipbadfiles,
        savemetrics=savemetrics,
    )
    result = runner(fileset, processor_instance=processor_instance)
    if savemetrics:
        output, metrics = result
    else:
        output, metrics = result, None
    return {"output": output, "metrics": metrics}


def result_record(run_result, fileset, config, **extra):
    """What gets saved: output plus the metadata plot.py and build_datasets.py need."""
    import coffea

    record = {
        "output": run_result["output"],
        "metrics": run_result.get("metrics"),
        "metadata": {name: dict(entry.get("metadata", {})) for name, entry in fileset.items()},
        "config": config,
        "versions": {"coffea": getattr(coffea, "__version__", "unknown"), "sidm_commit": sidm_commit()},
    }
    record.update(extra)
    return record


def summary(record):
    """JSON-able per-dataset summary (normalisation, counts, skim files)."""
    out = {}
    for name, res in record["output"].items():
        out[name] = {
            "metadata": record["metadata"].get(name, {}),
            "sumw": float(res["sumw"]),
            "sumw_runs": float(res["sumw_runs"]),
            "nevents": int(res["nevents"]),
            "cutflow": {k: int(v) for k, v in res["cutflow"].items()},
            "missing": sorted(res["missing"]),
            "skim_files": sorted(res["skim_files"]),
        }
    return {"datasets": out, "config": record.get("config"), "skim_dest": record.get("skim_dest"),
            "tag": record.get("tag"), "versions": record.get("versions")}


def sidm_commit():
    """Git commit of the imported sidm package if it is a checkout, else its version."""
    import subprocess

    try:
        import sidm

        path = os.path.dirname(os.path.abspath(sidm.__file__))
        res = subprocess.run(["git", "-C", path, "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
        if res.returncode == 0:
            return res.stdout.strip()
    except Exception:  # noqa: BLE001 - informational only
        pass
    return "unknown"


def default_output_path(tag):
    return os.path.join(REPO_DIR, "outputs", tag, "hists.coffea")


def save(record, path):
    from coffea.util import save as coffea_save

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    coffea_save(record, path)
    with open(os.path.join(os.path.dirname(os.path.abspath(path)), "summary.json"), "w") as handle:
        json.dump(summary(record), handle, indent=1, sort_keys=True, default=str)
    return path
