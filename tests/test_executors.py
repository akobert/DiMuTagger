"""Futures and Dask executors give the same result as the iterative one.

The Dask test uses a LocalCluster whose worker processes cannot import
dimutagger from the repository, as on coffea-casa: it reaches them only through
the zip that runner.ship_package_to_workers uploads. sidm stays importable on
the workers (on coffea-casa, sidm's make_dask_client pip-installs it there).

coffea-casa's scheduler also runs apart, without dimutagger or sidm, and recent
Dask unpickles task graphs there. test_dask_scheduler_without_packages starts
such a scheduler (and a worker with sidm only) as separate processes: without
runner.ship_packages_to_scheduler the processing tasks are rejected and the run
hangs after preprocessing.
"""

import concurrent.futures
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


@pytest.fixture
def split_cluster(tmp_path):
    """Scheduler that imports neither dimutagger nor sidm, one worker with sidm only (coffea-casa's layout)."""
    distributed = pytest.importorskip("distributed")
    workdir = tmp_path / "cluster"
    workdir.mkdir()
    sched_file = str(workdir / "scheduler.json")
    clean = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    logs = [open(str(workdir / name), "w") for name in ("scheduler.log", "worker.log")]
    procs = [subprocess.Popen([sys.executable, "-m", "distributed.cli.dask_scheduler", "--scheduler-file", sched_file,
                               "--no-dashboard", "--port", "0"], cwd=str(workdir), env=clean,
                              stdout=logs[0], stderr=subprocess.STDOUT)]
    try:
        for _ in range(150):
            if os.path.exists(sched_file):
                break
            time.sleep(0.2)
        worker_env = dict(clean, PYTHONPATH=os.environ.get("SIDM_PATH", ""))
        procs.append(subprocess.Popen([sys.executable, "-m", "distributed.cli.dask_worker", "--scheduler-file",
                                       sched_file, "--nthreads", "1", "--no-dashboard"], cwd=str(workdir),
                                      env=worker_env, stdout=logs[1], stderr=subprocess.STDOUT))
        with distributed.Client(scheduler_file=sched_file, timeout="30s") as client:
            client.wait_for_workers(1, timeout=60)
            yield client
    finally:
        for proc in procs:
            proc.terminate()
        for proc in procs:
            proc.wait(timeout=30)
        for log in logs:
            log.close()


def test_dask_scheduler_without_packages(split_cluster, synthetic_fileset, iterative_run, tmp_path):
    client = split_cluster
    importable = _importable_check()
    scheduler_had = client.run_on_scheduler(importable)
    assert scheduler_had[0] is False and [v[0] for v in client.run(importable).values()] == [False]
    executor = runner.make_executor("dask", client=client)
    assert client.run_on_scheduler(importable) == [True, True]
    pool = concurrent.futures.ThreadPoolExecutor(1)
    try:
        out = pool.submit(_run, synthetic_fileset, executor, tmp_path / "skims").result(timeout=180)
    except concurrent.futures.TimeoutError:
        errors = [m for level, m in client.get_scheduler_logs(n=200) if level == "ERROR"]
        pytest.fail("run hung; scheduler errors: %s" % errors)
    finally:
        pool.shutdown(wait=False)
    assert _cutflows(out) == _cutflows(iterative_run["record"]["output"])
    expected = ["dimutagger"] + (["sidm"] if not scheduler_had[1] else [])
    assert runner.ship_packages_to_scheduler(client) == expected        # a re-send replaces the earlier upload
    assert client.run_on_scheduler(importable) == [True, True]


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
