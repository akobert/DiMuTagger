"""Futures and Dask executors give the same result as the iterative one.

The Dask test uses a LocalCluster whose worker processes cannot import
dimutagger from the repository, as on coffea-casa: it reaches them only through
the zip that runner.ship_package_to_workers uploads. sidm stays importable on
those workers; test_dask_workers_without_sidm has workers without it, as on
coffea-casa, where runner.make_dask_client copies it to them.

coffea-casa's scheduler also runs apart, without dimutagger or sidm, and recent
Dask unpickles task graphs there. test_dask_scheduler_without_packages starts
such a scheduler (and a worker with sidm only) as separate processes: without
runner.ship_packages_to_scheduler the processing tasks are rejected and the run
hangs after preprocessing.
"""

import concurrent.futures
import contextlib
import glob
import os
import subprocess
import sys
import time

import pytest

from dimutagger import runner
from dimutagger.config import load_config
from dimutagger.processor import DiMuProcessor


def _cutflows(output):
    return {name: dict(out["cutflow"]) for name, out in output.items()}


def _same_hist(a, b):
    if a.axes[0].traits.growth:   # growing pdgId axis: bin order depends on merge order
        return dict(zip(a.axes[0], a.values())) == dict(zip(b.axes[0], b.values()))
    return a == b


def _hide_package():
    """On a worker: drop sys.path entries that expose the repository; True if dimutagger still importable."""
    import importlib.util
    import os
    import sys

    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path[:] = [p for p in sys.path if not os.path.abspath(p or os.getcwd()).startswith(repo)]
    for name in [m for m in sys.modules if m == "dimutagger" or m.startswith("dimutagger.")]:
        del sys.modules[name]
    importlib.invalidate_caches()
    return importlib.util.find_spec("dimutagger") is not None


def _run(fileset_path, executor, skim_dest, **kwargs):
    fileset = runner.load_fileset(fileset_path)
    proc = DiMuProcessor(load_config(), skim_dest=str(skim_dest))
    return runner.run(fileset, proc, executor, chunksize=2, **kwargs)["output"]


def test_futures_matches_iterative(synthetic_fileset, iterative_run, tmp_path):
    out = _run(synthetic_fileset, runner.make_executor("futures", workers=2), tmp_path / "skims")
    ref = iterative_run["record"]["output"]
    assert _cutflows(out) == _cutflows(ref)
    for name in out:
        for hname, h in out[name]["hists"].items():
            assert _same_hist(h, ref[name]["hists"][hname]), hname


def test_dask_local_cluster(synthetic_fileset, iterative_run, tmp_path, capsys):
    distributed = pytest.importorskip("distributed")
    from coffea.processor import _dask

    original_progress = _dask.progress
    with distributed.LocalCluster(n_workers=2, threads_per_worker=1, processes=True,
                                  dashboard_address=None) as cluster, distributed.Client(cluster) as client:
        assert not any(client.run(_hide_package).values())
        assert runner.ship_packages_to_scheduler(client) == []    # in-process scheduler: left alone
        out = _run(synthetic_fileset, runner.make_executor("dask", client=client), tmp_path / "skims",
                   progress="line")
    assert _cutflows(out) == _cutflows(iterative_run["record"]["output"])
    # One line per stage, rewritten with \r, its last version kept. (Preprocessing may not show:
    # coffea caches file metadata, so it is skipped after an earlier test read the same files.)
    printed = capsys.readouterr().out
    stages = [text.split("\r")[-1] for text in printed.split("\n")[:-1]]
    assert printed.endswith("\n") and 1 <= len(stages) <= 2
    assert stages[-1].startswith("Processing done: ")
    assert _dask.progress is original_progress
    written = set().union(*(o["skim_files"] for o in out.values()))
    assert written and all(os.path.exists(p.replace("file://", "")) for p in written)
    assert len(glob.glob(str(tmp_path / "skims" / "**" / "*.parquet"), recursive=True)) == len(written)


def test_probe_destination(tmp_path):
    host, rows, cleaned = runner.probe_destination(str(tmp_path / "probe"))
    assert rows == 3 and not list((tmp_path / "probe").iterdir())


def _importable_check():
    """A function telling whether dimutagger and sidm import; nested, so the scheduler gets it by value."""

    def importable():
        import importlib.util

        return [importlib.util.find_spec(m) is not None for m in ("dimutagger", "sidm")]

    return importable


@contextlib.contextmanager
def _separate_processes(workdir, worker_path):
    """A scheduler, and a function that starts a worker, each in its own process without the tests' PYTHONPATH.

    The workers get `worker_path` as PYTHONPATH. Yields (scheduler file, start_worker).
    """
    workdir.mkdir()
    sched_file = str(workdir / "scheduler.json")
    clean = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    procs, logs = [], []

    def start(args, log_name, env):
        logs.append(open(str(workdir / log_name), "w"))
        procs.append(subprocess.Popen([sys.executable, "-m"] + args, cwd=str(workdir), env=env,
                                      stdout=logs[-1], stderr=subprocess.STDOUT))

    def start_worker():
        start(["distributed.cli.dask_worker", "--scheduler-file", sched_file, "--nthreads", "1", "--no-dashboard"],
              "worker-%d.log" % len(procs), dict(clean, PYTHONPATH=worker_path))

    try:
        start(["distributed.cli.dask_scheduler", "--scheduler-file", sched_file, "--no-dashboard", "--port", "0"],
              "scheduler.log", clean)
        for _ in range(150):
            if os.path.exists(sched_file):
                break
            time.sleep(0.2)
        yield sched_file, start_worker
    finally:
        for proc in procs:
            proc.terminate()
        for proc in procs:
            proc.wait(timeout=30)
        for log in logs:
            log.close()


@pytest.fixture
def split_cluster(tmp_path):
    """Scheduler that imports neither dimutagger nor sidm, one worker with sidm only."""
    distributed = pytest.importorskip("distributed")
    with _separate_processes(tmp_path / "cluster", os.environ.get("SIDM_PATH", "")) as (sched_file, start_worker):
        start_worker()
        with distributed.Client(scheduler_file=sched_file, timeout="30s") as client:
            client.wait_for_workers(1, timeout=60)
            yield client


def _run_or_fail(client, fileset_path, executor, skim_dest, timeout=180):
    pool = concurrent.futures.ThreadPoolExecutor(1)
    try:
        return pool.submit(_run, fileset_path, executor, skim_dest).result(timeout=timeout)
    except concurrent.futures.TimeoutError:
        errors = [m for level, m in client.get_scheduler_logs(n=200) if level == "ERROR"]
        pytest.fail("run hung; scheduler errors: %s" % errors)
    finally:
        pool.shutdown(wait=False)


def test_dask_scheduler_without_packages(split_cluster, synthetic_fileset, iterative_run, tmp_path):
    client = split_cluster
    importable = _importable_check()
    scheduler_had = client.run_on_scheduler(importable)
    assert scheduler_had[0] is False and [v[0] for v in client.run(importable).values()] == [False]
    executor = runner.make_executor("dask", client=client)
    assert client.run_on_scheduler(importable) == [True, True]
    out = _run_or_fail(client, synthetic_fileset, executor, tmp_path / "skims")
    assert _cutflows(out) == _cutflows(iterative_run["record"]["output"])
    expected = ["dimutagger"] + (["sidm"] if not scheduler_had[1] else [])
    assert runner.ship_packages_to_scheduler(client) == expected        # a re-send replaces the earlier upload
    assert client.run_on_scheduler(importable) == [True, True]


def _sidm_check():
    """A function giving where a worker's sidm comes from and whether its configs/ files are there."""

    def check():
        import os

        import sidm

        configs = os.path.join(sidm.BASE_DIR, "configs")
        return sidm.__file__, os.path.isdir(configs) and any(f.endswith(".yaml") for f in os.listdir(configs))

    return check


def test_dask_workers_without_sidm(tmp_path, synthetic_fileset, iterative_run):
    """coffea-casa's layout: neither package on the scheduler or the workers.

    make_dask_client copies sidm to the workers, with its data files, also to
    a worker that joins afterwards (it sets the copy up while it starts).
    """
    distributed = pytest.importorskip("distributed")
    importable = _importable_check()
    with _separate_processes(tmp_path / "cluster", "") as (sched_file, start_worker):
        start_worker()
        with distributed.Client(scheduler_file=sched_file, timeout="30s") as probe:
            probe.wait_for_workers(1, timeout=60)
            had = list(probe.run(importable).values())
            address = probe.scheduler.address
        if had[0][1]:
            pytest.skip("sidm is installed where the workers find it: nothing to copy")
        client = runner.make_dask_client(address)
        try:
            start_worker()
            client.wait_for_workers(2, timeout=60)
            found = list(client.run(_sidm_check()).values())
            assert len(found) == 2 and all("dimutagger-packages" in path and configs for path, configs in found)
            out = _run_or_fail(client, synthetic_fileset, runner.make_executor("dask", client=client), tmp_path / "skims")
        finally:
            client.close()
    assert _cutflows(out) == _cutflows(iterative_run["record"]["output"])


def _fake_package(tmp_path, top, init, version):
    pkg = tmp_path / ("v%d" % version) / top
    (pkg / "data" / "deep" / "__pycache__").mkdir(parents=True)
    (pkg / "__init__.py").write_text(init)
    (pkg / "sub.py").write_text("VALUE = %d\n" % version)
    (pkg / "data" / "deep" / "note.txt").write_text("version %d" % version)
    (pkg / "data" / "deep" / "__pycache__" / "x.pyc").write_text("")
    (pkg / "data" / "old.pyc").write_text("")
    (pkg / "not_listed").mkdir()
    (pkg / "not_listed" / "big.txt").write_text("")
    return runner._zip_package(str(pkg), top, data_dirs=("data",))


def _fake_check(data=True):
    def check():
        import os

        import dimutagger_fakepkg as pkg
        from dimutagger_fakepkg import sub

        if not data:                                       # inside a zip: no data files to open
            return pkg.VERSION, sub.VALUE
        with open(os.path.join(os.path.dirname(pkg.__file__), "data", "deep", "note.txt")) as handle:
            return pkg.VERSION, sub.VALUE, handle.read()

    return check


def test_zip_package_data_dirs(tmp_path):
    import io
    import zipfile

    data = _fake_package(tmp_path, "dimutagger_fakepkg", "VERSION = 1\n", 1)
    assert sorted(zipfile.ZipFile(io.BytesIO(data)).namelist()) == [
        "dimutagger_fakepkg/__init__.py", "dimutagger_fakepkg/data/deep/note.txt", "dimutagger_fakepkg/sub.py"]


def test_worker_unpacker(tmp_path):
    distributed = pytest.importorskip("distributed")
    with distributed.LocalCluster(n_workers=1, threads_per_worker=1, processes=True,
                                  dashboard_address=None) as cluster, distributed.Client(cluster) as client:
        for version in (1, 2):
            data = _fake_package(tmp_path, "dimutagger_fakepkg", "VERSION = %d\n" % version, version)
            client.register_plugin(runner._worker_unpacker("dimutagger_fakepkg", data), name="fake")
            assert list(client.run(_fake_check()).values()) == [(version, version, "version %d" % version)]  # 2 replaces 1
        cluster.scale(2)
        client.wait_for_workers(2, timeout=60)
        assert list(client.run(_fake_check()).values()) == [(2, 2, "version 2")] * 2   # a later worker gets it too
        # A package the workers import from elsewhere is left alone.
        where = client.run(_sidm_check())
        fake_sidm = _fake_package(tmp_path / "sidm", "sidm", "FAKE = True\n", 3)
        client.register_plugin(runner._worker_unpacker("sidm", fake_sidm), name="fake-sidm")
        assert client.run(_sidm_check()) == where


def test_worker_unpacker_replaces_upload_file(tmp_path):
    """A worker that loaded a package through Dask's UploadFile (DiMuTagger before 2026-12-10) gets the new one.

    UploadFile reloads only the top-level package, so a running worker kept the
    submodules it had imported; the unpacker drops them.
    """
    distributed = pytest.importorskip("distributed")
    from distributed.diagnostics.plugin import UploadFile

    old = tmp_path / "old" / "dimutagger_fakepkg.zip"
    old.parent.mkdir()
    old.write_bytes(_fake_package(tmp_path, "dimutagger_fakepkg", "VERSION = 1\n", 1))
    with distributed.LocalCluster(n_workers=1, threads_per_worker=1, processes=True,
                                  dashboard_address=None) as cluster, distributed.Client(cluster) as client:
        client.register_plugin(UploadFile(str(old), load=True), name="dimutagger-package")
        assert list(client.run(_fake_check(data=False)).values()) == [(1, 1)]
        data = _fake_package(tmp_path, "dimutagger_fakepkg", "VERSION = 2\n", 2)
        client.register_plugin(runner._worker_unpacker("dimutagger_fakepkg", data), name="dimutagger-package")
        assert list(client.run(_fake_check()).values()) == [(2, 2, "version 2")]
        cluster.scale(2)
        client.wait_for_workers(2, timeout=60)
        assert list(client.run(_fake_check()).values()) == [(2, 2, "version 2")] * 2


def test_dask_files_that_never_open(synthetic_fileset, iterative_run, tmp_path):
    """Files that never open, with Dask: checked and not retried; the run keeps its results.

    coffea's Dask preprocessing raises runner.EMPTY_REDUCTION when no file of a
    group it has to open opens. Here that happens on a repeated run (the good
    files' metadata is cached) and on a retry of only those files.
    """
    distributed = pytest.importorskip("distributed")
    fileset = runner.load_fileset(synthetic_fileset)
    bkg = next(name for name, entry in fileset.items() if entry["metadata"].get("role") == "background")
    missing = sorted(str(tmp_path / name) for name in ("missing1.root", "missing2.root"))
    for path in missing:
        fileset[bkg]["files"][path] = "Events"
    proc = DiMuProcessor(load_config())

    def cutflows(output):
        return {n: {k: v for k, v in o["cutflow"].items() if k != "skim_rows"} for n, o in output.items()}

    ref = cutflows(iterative_run["record"]["output"])
    with distributed.LocalCluster(n_workers=2, threads_per_worker=1, processes=True,
                                  dashboard_address=None) as cluster, distributed.Client(cluster) as client:
        executor = runner.make_executor("dask", client=client)
        logs = []
        for check in (True, True, False):
            logs.append([])
            result = runner.run(fileset, proc, executor, chunksize=2, skipbadfiles=True, progress="rich",
                                check_skipped=check, log=logs[-1].append)
            assert result["skipped_files"] == {bkg: missing} and result["recovered_files"] == {}
            assert cutflows(result["output"]) == ref
            if check:
                assert all(result["skip_reasons"][f]["error"].startswith("FileNotFoundError") for f in missing)
            else:
                assert result["skip_reasons"] is None
    again = "Preprocessing every file again, with no cached metadata: none of a group of the files coffea " \
            "had to open opened"
    checking = "Checking why 2 input file(s) gave no output, reading the %d branches processing read" \
               % len(runner.read_branches(result["metrics"]))
    assert logs[0] in ([checking], [again, checking])     # [again, ...] if an earlier test cached the good files
    assert logs[1] == [again, checking]                    # now they are cached: only the missing ones to open
    assert logs[2][:3] == [again, "Retrying 2 input file(s) that gave no output", again]
    assert logs[2][3].startswith("WARNING: the retry failed, so these files stay without output: ValueError: ")


def test_wait_for_workers():
    """Returns at once with enough workers, waits for one that joins later, else a RuntimeError saying why."""
    distributed = pytest.importorskip("distributed")
    with distributed.LocalCluster(n_workers=0, threads_per_worker=1, processes=False,
                                  dashboard_address=None) as cluster, distributed.Client(cluster) as client:
        logs = []
        with pytest.raises(RuntimeError, match=r"^0 Dask worker\(s\) connected after 0.5 s, 1 needed\. .*condor_q"):
            runner.wait_for_workers(client, timeout=0.5, log=logs.append)
        assert logs == ["Waiting up to 0.5 s for 1 Dask worker(s) (0 connected now)"]
        cluster.scale(1)                                    # joins while waiting (or just before)
        assert runner.wait_for_workers(client, timeout=60, log=logs.append) == 1
        assert logs[1:] in ([], ["Waiting up to 60 s for 1 Dask worker(s) (0 connected now)"])
        del logs[:]
        assert runner.wait_for_workers(client, timeout=60, log=logs.append) == 1 and logs == []
        with pytest.raises(RuntimeError, match=r"^1 Dask worker\(s\) connected after 1 s, 2 needed"):
            runner.wait_for_workers(client, n_workers=2, timeout=1, log=logs.append)
        assert logs == ["Waiting up to 1 s for 2 Dask worker(s) (1 connected now)"]


def test_wait_for_workers_adaptive():
    """An adaptive cluster with no minimum starts a worker only for work: the wait queues some, then cancels it."""
    distributed = pytest.importorskip("distributed")
    with distributed.LocalCluster(n_workers=0, threads_per_worker=1, processes=False,
                                  dashboard_address=None) as cluster, distributed.Client(cluster) as client:
        cluster.adapt(minimum=0, maximum=2, interval="200ms")
        logs = []
        assert runner.wait_for_workers(client, timeout=60, log=logs.append) >= 1
        assert logs == ["Waiting up to 60 s for 1 Dask worker(s) (0 connected now)"]
        assert not client.run_on_scheduler(lambda dask_scheduler: [k for k, ts in dask_scheduler.tasks.items()
                                                                   if ts.state != "released"])

def test_tolerate_lost_workers(synthetic_fileset, monkeypatch):
    """A run raises the scheduler's allowed failures while it runs and puts the old limit back after."""
    import contextlib

    distributed = pytest.importorskip("distributed")
    from coffea import processor

    seen = []
    real = runner.tolerate_lost_workers

    @contextlib.contextmanager
    def spy(client, allowed_failures, log=print):
        with real(client, allowed_failures, log=log):
            seen.append(client.run_on_scheduler(lambda dask_scheduler: dask_scheduler.allowed_failures))
            yield

    with distributed.LocalCluster(n_workers=1, threads_per_worker=1, processes=False,
                                  dashboard_address=None) as cluster, distributed.Client(cluster) as client:
        default = cluster.scheduler.allowed_failures
        with runner.tolerate_lost_workers(client, 25):
            assert cluster.scheduler.allowed_failures == 25
        assert cluster.scheduler.allowed_failures == default
        with pytest.raises(RuntimeError, match="run failed"):
            with runner.tolerate_lost_workers(client, 7):
                raise RuntimeError("run failed")
        assert cluster.scheduler.allowed_failures == default    # put back after an error too

        monkeypatch.setattr(runner, "tolerate_lost_workers", spy)
        runner.run(runner.load_fileset(synthetic_fileset), DiMuProcessor(load_config()),
                   processor.DaskExecutor(client=client), maxchunks=1, progress="rich")
        assert seen == [runner.ALLOWED_FAILURES] and cluster.scheduler.allowed_failures == default

    class Refuses:
        def run_on_scheduler(self, *args, **kwargs):
            raise OSError("not allowed")

    logged = []
    with real(None, 25, log=logged.append):
        logged.append("no client: block runs")
    with real(Refuses(), 25, log=logged.append):
        logged.append("refused: block runs")
    assert logged == ["no client: block runs",
                      "WARNING: could not raise how many lost workers a task may have: OSError: not allowed",
                      "refused: block runs"]


def test_task_survives_lost_workers(tmp_path):
    """Dask's default limit fails a task whose worker dies 4 times (as on coffea-casa); the raised one does not."""
    distributed = pytest.importorskip("distributed")
    marker = str(tmp_path / "deaths")

    def dies_first(times, marker):                         # kills its worker process the first `times` times
        import os
        deaths = os.path.getsize(marker) if os.path.exists(marker) else 0
        if deaths < times:
            with open(marker, "a") as handle:
                handle.write("x")
            os._exit(1)
        return deaths

    with distributed.LocalCluster(n_workers=1, threads_per_worker=1, processes=True,
                                  dashboard_address=None) as cluster, distributed.Client(cluster) as client:
        with pytest.raises(distributed.KilledWorker):
            client.submit(dies_first, 4, marker, pure=False).result(timeout=120)
        os.remove(marker)
        with runner.tolerate_lost_workers(client):
            assert client.submit(dies_first, 4, marker, pure=False).result(timeout=120) == 4
