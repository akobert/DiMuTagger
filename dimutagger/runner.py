"""Running DiMuProcessor: shared by scripts/run.py and the coffea-casa notebook."""

import contextlib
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
    first N files of each dataset: one N, or {pattern: N} (first match wins,
    see ``samples.max_files_for``).
    """
    from .samples import max_files_for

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
        n = max_files_for(name, max_files)
        if n:
            entry["files"] = dict(list(entry["files"].items())[:n])
        out[name] = entry
    return out


SIDM_SUBPACKAGES = ("", "tools", "definitions")   # the packages sidm's setup.py installs
SIDM_DATA_DIRS = ("configs", "data")               # its package data (MANIFEST.in)


def _zip_package(pkg_dir, top, subpackages=("",), data_dirs=()):
    """The .py files of a package (and of the listed subpackages) as zip bytes, under <top>/.

    Each of `data_dirs` (relative to the package) goes in whole, every file
    but __pycache__ and .pyc.
    """
    import io
    import zipfile

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as archive:
        for sub in subpackages:
            directory = os.path.join(pkg_dir, sub)
            if not os.path.isfile(os.path.join(directory, "__init__.py")):
                continue
            for name in sorted(os.listdir(directory)):
                if name.endswith(".py"):
                    archive.write(os.path.join(directory, name), "/".join(p for p in (top, sub, name) if p))
        for sub in data_dirs:
            for root, dirs, files in os.walk(os.path.join(pkg_dir, sub)):
                dirs[:] = sorted(d for d in dirs if d != "__pycache__")
                for name in sorted(f for f in files if not f.endswith(".pyc")):
                    path = os.path.join(root, name)
                    archive.write(path, top + "/" + os.path.relpath(path, pkg_dir).replace(os.sep, "/"))
    return buf.getvalue()


def ship_package_to_workers(client):
    """Copy dimutagger to the Dask workers; returns the zip size in bytes.

    Workers on coffea-casa don't see your home directory. The package goes in
    through a worker plugin with a fixed name (``_worker_unpacker``), so
    workers that join later get it too, and a re-run after an edit replaces
    the whole package on workers already running. (Until 2026-12-10 this was
    Dask's ``UploadFile``, which reloads only the top-level package: running
    workers kept their old ``dimutagger.processor``.)
    """
    data = _zip_package(os.path.dirname(os.path.abspath(__file__)), "dimutagger")
    client.register_plugin(_worker_unpacker("dimutagger", data), name="dimutagger-package")
    return len(data)


def ship_sidm_to_workers(client):
    """Copy the sidm package imported here to the Dask workers; returns the zip size in bytes.

    This replaces pip-installing sidm from GitHub on every worker. A new
    worker sets up its plugins as part of starting, within a time limit, and
    on coffea-casa (Dec 10) workers doing that ~1 min install were lost about
    2 minutes after they started; unpacking this zip takes well under a
    second, without network. The workers then run the same sidm as the
    notebook and the scheduler.

    The Python files of sidm, sidm.tools and sidm.definitions go, with its
    configs/ and data/ files (~1 MB zipped), unpacked as real files so that
    paths from ``sidm.BASE_DIR`` work. A fixed plugin name means workers that
    join later get it too, and a re-run after an edit replaces it.
    """
    import sidm

    sidm_dir = os.path.dirname(os.path.abspath(sidm.__file__))
    data = _zip_package(sidm_dir, "sidm", SIDM_SUBPACKAGES, SIDM_DATA_DIRS)
    client.register_plugin(_worker_unpacker("sidm", data), name="sidm-package")
    return len(data)


def _worker_unpacker(name, data):
    """A worker plugin that unpacks the zip `data` of package `name` and puts it on sys.path.

    Its class is made inside this function, so it is pickled by value: workers
    load it without dimutagger. The files go under the worker's local
    directory, in a folder named by their content hash. An earlier upload (any
    copy in the worker's local directory, e.g. an ``UploadFile`` zip) is
    replaced, its modules dropped so that every submodule loads anew. A
    package the worker imports from elsewhere is left alone (e.g. installed
    there, or a LocalCluster sharing the client's process).
    """
    from distributed.diagnostics.plugin import WorkerPlugin

    class UnpackPackage(WorkerPlugin):
        def __init__(self, package, payload):
            self.package = package
            self.payload = payload

        def setup(self, worker):
            import hashlib
            import importlib
            import importlib.util
            import io
            import os
            import shutil
            import sys
            import zipfile

            name = self.package
            local = os.path.abspath(worker.local_directory)
            root = os.path.join(local, "dimutagger-packages")

            def uploaded(path):                            # a copy some upload put in the local directory
                return os.path.abspath(path or "").startswith(local + os.sep)

            def earlier(path):
                base = os.path.basename(path)
                return uploaded(path) and (base.startswith(name + "-") or base == name + ".zip")

            module = sys.modules.get(name)
            spec = getattr(module, "__spec__", None) if module is not None else importlib.util.find_spec(name)
            if spec is not None and not uploaded(spec.origin):
                return                                     # importable already, not from an earlier upload
            target = os.path.join(root, "%s-%s" % (name, hashlib.sha1(self.payload).hexdigest()[:12]))
            if not os.path.isdir(target):
                part = target + ".part"
                shutil.rmtree(part, ignore_errors=True)
                with zipfile.ZipFile(io.BytesIO(self.payload)) as archive:
                    archive.extractall(part)
                os.replace(part, target)
            sys.path[:] = [target] + [p for p in sys.path if not earlier(p)]
            for loaded in [m for m in sys.modules if m.split(".")[0] == name]:
                del sys.modules[loaded]
            importlib.invalidate_caches()
            importlib.import_module(name)                  # fails here, with the real error, if it can't be imported

    return UnpackPackage(name, data)


def ship_packages_to_scheduler(client):
    """Make dimutagger and sidm importable on the Dask scheduler; returns the packages sent.

    Recent Dask versions unpickle every task graph on the scheduler, and
    coffea's processing tasks carry the schema class (``schema.DiMuSchema``,
    built on sidm's LLPNanoAODSchema) by reference. coffea-casa's scheduler runs
    in its own pod, with coffea but without your home directory: without this
    it rejects those tasks ("Error during deserialization of the task graph")
    and the run waits forever, while preprocessing and the probe still work.

    Both packages' Python files go to the scheduler as zips on its sys.path.
    A new scheduler needs them again; ``make_executor`` sends them every time.
    """
    import sidm

    sidm_dir = os.path.dirname(os.path.abspath(sidm.__file__))
    payloads = [("dimutagger", _zip_package(os.path.dirname(os.path.abspath(__file__)), "dimutagger")),
                ("sidm", _zip_package(sidm_dir, "sidm", SIDM_SUBPACKAGES))]
    return client.run_on_scheduler(_scheduler_installer(payloads))


def _scheduler_installer(payloads):
    """A function for ``run_on_scheduler`` that puts the (name, zip bytes) payloads on sys.path.

    It is a closure, so it is pickled by value: the scheduler can load it
    without dimutagger. A package the scheduler already imports from elsewhere
    is left alone (e.g. a LocalCluster, whose scheduler shares the client's
    process). Each zip is named by its content hash, so an edited package
    replaces an earlier upload instead of reusing zipimport's cached copy.
    """

    def install():
        import hashlib
        import importlib
        import importlib.util
        import os
        import sys
        import tempfile

        target = os.path.join(tempfile.gettempdir(), "dimutagger-scheduler-%d" % os.getpid())

        def inside(path):
            return os.path.abspath(path or "").startswith(target + os.sep)

        replaced = set()
        for name, data in payloads:
            spec = importlib.util.find_spec(name) if name not in sys.modules else sys.modules[name].__spec__
            if spec is not None and not inside(spec.origin):
                continue                                   # importable already, not from an earlier upload
            os.makedirs(target, exist_ok=True)
            path = os.path.join(target, "%s-%s.zip" % (name, hashlib.sha1(data).hexdigest()[:12]))
            if not os.path.exists(path):
                with open(path + ".part", "wb") as handle:
                    handle.write(data)
                os.replace(path + ".part", path)
            sys.path[:] = [path] + [p for p in sys.path if not (inside(p) and os.path.basename(p).startswith(name + "-"))]
            replaced.add(name)
        for module in [m for m in sys.modules if m.split(".")[0] in replaced]:
            del sys.modules[module]
        importlib.invalidate_caches()
        importlib.import_module("dimutagger.schema")   # fails here, with the real error, if it can't be imported
        return sorted(replaced)

    return install


def make_dask_client(scheduler=None, sidm_spec=None):
    """Client for coffea-casa's Dask scheduler, with sidm on the workers.

    Default: the sidm imported here is copied to the workers
    (``ship_sidm_to_workers``). `sidm_spec` pip-installs a pip spec there
    instead, e.g. ``git+https://github.com/<you>/SIDM.git@<branch>``; every new
    worker then runs that install while it starts, and one that takes too long
    can get the worker shut down (see the README).
    """
    from dask.distributed import Client

    client = Client(scheduler or DEFAULT_SCHEDULER)
    if sidm_spec is None:
        ship_sidm_to_workers(client)
    else:
        from dask.distributed import PipInstall

        client.register_plugin(PipInstall(packages=[sidm_spec], pip_options=["--upgrade", "--no-cache-dir"]))
    return client


def make_executor(kind, workers=4, scheduler=None, client=None, sidm_spec=None):
    """IterativeExecutor, FuturesExecutor(workers) or DaskExecutor(client).

    For dask, pass a `client` (whose workers can already import sidm), or a
    `scheduler` address: then ``make_dask_client`` copies sidm there.
    dimutagger itself is always shipped to the workers, and dimutagger and
    sidm to the scheduler (``ship_packages_to_scheduler``).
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
        ship_packages_to_scheduler(client)
        return processor.DaskExecutor(client=client)
    raise ValueError("unknown executor %r (iterative, futures, dask)" % kind)


NO_WORKERS = ("%d Dask worker(s) connected after %g s, %d needed. The cluster is not starting workers, and "
              "every step that needs one would wait for ever. On coffea-casa, check the number of workers in "
              "the Dask panel; in a terminal, `condor_q` lists the worker jobs (they run as cms-jovyan) and "
              "`condor_q -allusers -totals` shows how busy the pool is. Run this again to wait again.")


def wait_for_workers(client, n_workers=1, timeout=600, log=print):
    """Wait until `n_workers` Dask workers are connected; return how many are.

    An adaptive cluster (coffea-casa's default) starts workers only for work,
    and may keep none while idle, so `n_workers` small tasks are queued while
    waiting and cancelled after. More than one worker then joins only if the
    cluster's minimum or its scaling gives them. `timeout`: seconds, or None to
    wait for good. If too few have joined by then, raises RuntimeError
    (``NO_WORKERS``) instead of leaving the next task to wait for ever, as
    happened on coffea-casa on 2026-12-04, when its cluster started no workers
    even for a waiting task. `log` gets one line if it has to wait.
    """
    import asyncio

    have = len(client.nthreads())
    if have >= n_workers:
        return have
    log("Waiting %s for %d Dask worker(s) (%d connected now)"
        % ("for good" if timeout is None else "up to %g s" % timeout, n_workers, have))
    nudges = [client.submit(lambda i: i, i, pure=False) for i in range(n_workers)]   # pickled by value
    try:
        client.wait_for_workers(n_workers, timeout=timeout)
    except (TimeoutError, asyncio.TimeoutError):            # distinct before Python 3.11
        raise RuntimeError(NO_WORKERS % (len(client.nthreads()), timeout, n_workers)) from None
    finally:
        client.cancel(nudges)
    return len(client.nthreads())


ALLOWED_FAILURES = 25   # workers a task may lose during a run before Dask gives up on it (its default: 3)


@contextlib.contextmanager
def tolerate_lost_workers(client, allowed_failures=ALLOWED_FAILURES, log=print):
    """Within the block, Dask gives a task up only after losing `allowed_failures` + 1 workers on it.

    Dask's scheduler fails a run with KilledWorker when the 4th worker running
    the same task disappears. On coffea-casa the adaptive cluster cancels busy
    workers itself when it scales down (``condor_rm`` by cms-jovyan, 2026-12-07
    and 10), so at the end of a stage one task can lose 4 workers in seconds.
    The scheduler reads its limit while it runs, so it is raised here and put
    back after the block. Nothing changes without a `client` or with
    `allowed_failures` None; if the scheduler refuses, `log` gets a warning and
    the block runs with the scheduler's own limit.
    """
    def swap(new, dask_scheduler=None):                    # a local function: pickled by value
        old, dask_scheduler.allowed_failures = dask_scheduler.allowed_failures, new
        return old

    old = None
    if client is not None and allowed_failures is not None:
        try:
            old = client.run_on_scheduler(swap, allowed_failures)
        except Exception as error:
            log("WARNING: could not raise how many lost workers a task may have: %s" % describe_error(error))
    try:
        yield
    finally:
        if old is not None:
            try:
                client.run_on_scheduler(swap, old)
            except Exception:                               # the run's own error matters more
                pass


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


def bad_file_errors():
    """Exceptions that mark an input file as unreadable or corrupt, for ``run(skipbadfiles=True)``.

    coffea's own ``skipbadfiles=True`` skips only OSError (a file that cannot be
    opened). A corrupt basket fails later, when decompressed or deserialised:
    cramjam's DecompressionError (lz4, zstd, lzma through cramjam), lzma.LZMAError,
    zlib.error, uproot's DeserializationError.
    """
    import lzma
    import zlib

    errors = [OSError, lzma.LZMAError, zlib.error]
    try:
        import cramjam

        errors.append(cramjam.DecompressionError)
    except (ImportError, AttributeError):
        pass
    try:
        from uproot.deserialization import DeserializationError

        errors.append(DeserializationError)
    except ImportError:
        pass
    return tuple(errors)


# coffea's Dask preprocessing opens only the files whose metadata it has not cached
# (processor.executor.DEFAULT_METADATA_CACHE, kept for the whole Python session) and
# merges their results in groups of up to 20; a group where no file opened raises this.
# Every file failing to open in a group is likely when few files are left to open: in a
# retry, or when a run is repeated in the same kernel after some files did not open.
EMPTY_REDUCTION = "Empty list provided to reduction"


def run(fileset, processor_instance, executor, chunksize=100_000, maxchunks=None,
        skipbadfiles=False, savemetrics=True, progress="auto", retry_skipped=1, check_skipped=True,
        allowed_failures=ALLOWED_FAILURES, log=print):
    """Run the processor; return {"output", "metrics", "skipped_files", "recovered_files", "skip_reasons"}.

    `skipbadfiles`: True skips input files that cannot be opened or are
    corrupt (``bad_file_errors``) once coffea's retries are used up, instead of
    stopping the run; or a tuple of exception types. Their events count
    nowhere, so ``sumw`` stays consistent. ``skipped_files``: per dataset, the
    files that gave no output (unreadable, corrupt or empty); computed only
    without `maxchunks`, which leaves files out on purpose. A file counts as
    having output if any of its chunks gave some, so a file that fails in only
    some of its chunks is not listed.

    After the whole first pass, `check_skipped` opens each file without output
    and reads the branches the first pass read (``read_branches``; every
    branch if coffea recorded none, as without `savemetrics`), with
    ``check_file``, on the Dask workers with a Dask executor. This gives
    ``skip_reasons``: {file: None if they read now, else {"error", "branch"}}.
    Reading only those branches should keep the check about as quick as
    processing the file, and a fault in a branch the processing never reads
    does not keep a file from its retry. Then, with `skipbadfiles`, up to `retry_skipped`
    (default 1) more passes run over the files that read now (all files
    without output if they were not checked). A file that fails only for a
    while (an XRootD or cache hiccup) then still counts; ``recovered_files``
    lists, per dataset, the files that worked on a retry. This matters most
    with the Dask executor: there coffea leaves retries to Dask, which never
    sees a skipped file fail, so a file is skipped at its first error. A retry
    that fails as a whole is reported through `log` and leaves the first
    pass's results as they were.

    When coffea's Dask preprocessing fails with ``EMPTY_REDUCTION`` (see
    there), a pass is run once more with no cached file metadata, so that the
    files that open are preprocessed with those that do not.
    ``skipped_report`` turns all of this into lines to print.

    With a Dask executor, a task may lose up to `allowed_failures` workers
    while each pass runs before Dask fails the run with KilledWorker (default
    ``ALLOWED_FAILURES``; None keeps the scheduler's own limit, 3 by default):
    coffea-casa's adaptive cluster cancels busy workers when it scales down
    (``tolerate_lost_workers``). `log` gets one
    line before each of these steps.

    `progress`, for the Dask executor: "line" shows only the current stage on
    one line, replaced in place (``progress.one_line``); "print" prints that
    line once a minute instead, for a notebook that does not show the live
    line; "rich" keeps coffea's bars; "auto" (default) is "line" in a Jupyter
    notebook, where coffea's bars stack up and jump, and "rich" elsewhere
    (``progress.for_setting``).
    """
    from coffea import processor

    from .progress import SETTINGS, for_setting
    from .schema import DiMuSchema

    if progress not in SETTINGS:
        raise ValueError("progress must be one of %s, not %r" % (", ".join(SETTINGS), progress))
    client = getattr(executor, "client", None)

    def one_pass(files):
        def call(**options):
            runner = processor.Runner(
                executor=executor,
                schema=DiMuSchema,
                chunksize=chunksize,
                maxchunks=maxchunks,
                skipbadfiles=bad_file_errors() if skipbadfiles is True else skipbadfiles,
                savemetrics=savemetrics,
                **options,
            )
            with for_setting(progress), tolerate_lost_workers(client, allowed_failures, log=log):
                return runner(files, processor_instance=processor_instance)

        try:
            result = call()
        except ValueError as error:
            if EMPTY_REDUCTION not in str(error):
                raise
            log("Preprocessing every file again, with no cached metadata: none of a group of the files "
                "coffea had to open opened")
            result = call(metadata_cache={})
        return result if savemetrics else (result, None)

    output, metrics = one_pass(fileset)
    out = {"output": output, "metrics": metrics, "skipped_files": None, "recovered_files": None,
           "skip_reasons": None}
    if maxchunks is not None:
        return out
    skipped, recovered, reasons = files_without_output(fileset, output), {}, None
    if skipped and check_skipped:
        reasons = check_files([f for files in skipped.values() for f in files], executor, log=log,
                              progress=progress, branches=read_branches(metrics))
    for _ in range(retry_skipped if skipbadfiles else 0):
        retry = {name: [f for f in files if reasons is None or reasons.get(f) is None]
                 for name, files in skipped.items()}
        retry = {name: files for name, files in retry.items() if files}
        if not retry:
            break
        log("Retrying %d input file(s) that %s" % (sum(map(len, retry.values())),
                                                    "gave no output" if reasons is None else "read now"))
        subset = only_files(fileset, retry)
        try:
            again, more = one_pass(subset)
        except Exception as error:                          # keep the first pass whatever happens here
            log("WARNING: the retry failed, so these files stay without output: %s" % describe_error(error))
            break
        output = processor.accumulate([output, again])
        if savemetrics and more is not None:
            metrics = processor.accumulate([metrics, more])
        still = files_without_output(subset, again)
        for name, files in retry.items():
            worked = set(files) - set(still.get(name, ()))
            if worked:
                recovered[name] = sorted(recovered.get(name, []) + sorted(worked))
                skipped[name] = [f for f in skipped[name] if f not in worked]
        skipped = {name: files for name, files in skipped.items() if files}
    if reasons is not None:
        reasons = {f: reasons.get(f) for files in skipped.values() for f in files}
    out.update(output=output, metrics=metrics, skipped_files=skipped, recovered_files=recovered,
               skip_reasons=reasons)
    return out


def only_files(fileset, keep):
    """The fileset cut down to `keep` ({dataset: [files]}), metadata unchanged."""
    out = {}
    for name, files in keep.items():
        entry, files = fileset[name], set(files)
        if not isinstance(entry, dict):
            out[name] = [f for f in entry if f in files]
            continue
        entry = dict(entry)
        if isinstance(entry["files"], dict):
            entry["files"] = {f: tree for f, tree in entry["files"].items() if f in files}
        else:
            entry["files"] = [f for f in entry["files"] if f in files]
        out[name] = entry
    return out


def describe_error(error):
    """'<type>: <first line of the message>' (uproot appends the file and object on later lines)."""
    lines = str(error).strip().splitlines()
    return "%s: %s" % (type(error).__name__, lines[0] if lines else "")


def read_branches(metrics):
    """The TTree branches a pass read, sorted, from coffea's `metrics`; None if it recorded none.

    coffea's ``metrics["columns"]`` holds "<branch>-<buffer>" for each
    buffer the processing read ("data", or "offsets" of a jagged branch).
    """
    columns = (metrics or {}).get("columns")
    return sorted({column.rsplit("-", 1)[0] for column in columns}) if columns else None


def check_file(path, treename=TREE, branches=None):
    """Why `path` gives no output: None if the branches of `treename` read now.

    `branches`: the names to read (those not in the tree are passed over);
    None reads every branch. Otherwise {"error": text, "branch": the branch
    being read, or None}. The error is "no events" for an empty tree. Reads
    each branch whole, in the tree's order, so the first corrupt basket shows
    up with its branch name.
    """
    import uproot
    from uproot.interpretation.identify import UnknownInterpretation

    wanted = None if branches is None else set(branches)
    branch = None
    try:
        with uproot.open(path) as handle:
            if treename not in handle:
                return {"error": "no %s tree" % treename, "branch": None}
            tree = handle[treename]
            if tree.num_entries == 0:
                return {"error": "no events", "branch": None}
            for item in tree.branches:
                if wanted is not None and item.name not in wanted:
                    continue
                if isinstance(item.interpretation, UnknownInterpretation):
                    continue                                # uproot cannot read it; nor does the processor
                branch = item.name
                item.array(library="ak")
    except Exception as error:
        return {"error": describe_error(error), "branch": branch}
    return None


def check_files(files, executor=None, log=print, progress="auto", branches=None):
    """{file: ``check_file(file, branches=branches)``}, on the Dask workers if `executor` has a client.

    None if that fails. `progress` as in ``run`` ("auto", "line", "print" or
    "rich"), for the Dask workers; None shows none.
    """
    client = getattr(executor, "client", None)
    log("Checking why %d input file(s) gave no output, reading %s"
        % (len(files), "every branch" if branches is None else "the %d branches processing read" % len(branches)))
    try:
        if client is not None:
            futures = client.map(check_file, files, branches=branches, pure=False)
            if progress is not None:
                try:
                    _show_progress(futures, "Checking", "file", progress)
                except Exception:                           # only the display; the results still come
                    pass
            results = client.gather(futures)
        else:
            results = [check_file(f, branches=branches) for f in files]
    except Exception as error:
        log("WARNING: could not check them: %s" % describe_error(error))
        return None
    return dict(zip(files, results))


def _show_progress(futures, stage, unit, progress):
    """Wait for Dask `futures` showing the progress as coffea does (`progress` as in ``run``)."""
    from coffea.processor import _dask

    from .progress import for_setting

    with for_setting(progress):
        _dask.progress(futures, description="[green]%s" % stage, unit=unit)


READS_NOW = "reads now: a passing read error, or an error in the processing itself"


def skipped_report(result):
    """Lines to print about the input files without output, grouped by reason, and those a retry saved.

    `result`: from ``run`` or ``result_record``.
    """
    lines = []
    for name, files in sorted((result.get("recovered_files") or {}).items()):
        lines.append("%s: %d input file(s) gave output only on a retry" % (name, len(files)))
    reasons = result.get("skip_reasons")
    for name, files in sorted((result.get("skipped_files") or {}).items()):
        if reasons is None:
            lines.append("WARNING: %s: %d input file(s) gave no output (unreadable, corrupt or empty):"
                         % (name, len(files)))
            lines += ["    " + f for f in files]
            continue
        lines.append("WARNING: %s: %d input file(s) gave no output:" % (name, len(files)))
        groups = {}
        for f in files:
            why = reasons.get(f)
            groups.setdefault(why["error"] if why else READS_NOW, []).append((f, why))
        for error, items in sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0])):
            lines.append("  %d: %s" % (len(items), error))
            for f, why in items:
                lines.append("    %s%s" % (f, "  (branch %s)" % why["branch"] if why and why["branch"] else ""))
    return lines


def files_without_output(fileset, output):
    """{dataset: [input files that gave no output]} (only datasets with some)."""
    out = {}
    for name, entry in fileset.items():
        files = entry["files"] if isinstance(entry, dict) else entry
        done = set((output or {}).get(name, {}).get("files", ()))
        missed = sorted(set(files) - done)
        if missed:
            out[name] = missed
    return out


def result_record(run_result, fileset, config, **extra):
    """What gets saved: output plus the metadata plot.py and build_datasets.py need."""
    import coffea

    record = {
        "output": run_result["output"],
        "metrics": run_result.get("metrics"),
        "metadata": {name: dict(entry.get("metadata", {})) for name, entry in fileset.items()},
        "skipped_files": run_result.get("skipped_files"),
        "recovered_files": run_result.get("recovered_files"),
        "skip_reasons": run_result.get("skip_reasons"),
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
            "files_processed": len(res.get("files", ())),
        }
    return {"datasets": out, "config": record.get("config"), "skim_dest": record.get("skim_dest"),
            "tag": record.get("tag"), "versions": record.get("versions"),
            "skipped_files": record.get("skipped_files"), "recovered_files": record.get("recovered_files"),
            "skip_reasons": record.get("skip_reasons")}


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
