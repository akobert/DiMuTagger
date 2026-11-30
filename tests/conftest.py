"""Test setup: paths (repo, tests, sidm), synthetic files and shared runs.

sidm must be importable: pip-installed, or SIDM_PATH pointing at a SIDM
checkout. PYTHONPATH is extended for the scripts run as subprocesses and for
Dask worker processes.
"""

import os
import subprocess
import sys

import pytest

TESTS = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(TESTS)


def _setup_paths():
    extra = [REPO, TESTS]
    sidm_path = os.environ.get("SIDM_PATH")
    if sidm_path:
        extra.append(sidm_path)
    for p in reversed(extra):
        if p not in sys.path:
            sys.path.insert(0, p)
    env_paths = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
    os.environ["PYTHONPATH"] = os.pathsep.join(extra + [p for p in env_paths if p not in extra])


_setup_paths()
try:
    import sidm  # noqa: F401
except ImportError:  # pragma: no cover - environment problem, not a test failure
    pytest.exit("sidm is not importable: pip install SIDM, or set SIDM_PATH to a SIDM checkout", returncode=4)

import synthetic  # noqa: E402


def run_script(name, *args):
    """Run scripts/<name> with this interpreter; fail with its output."""
    cmd = [sys.executable, os.path.join(REPO, "scripts", name)] + [str(a) for a in args]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
    assert proc.returncode == 0, "%s failed:\n%s" % (" ".join(cmd), proc.stdout)
    return proc.stdout


def write_config(path, **dataset_and_split):
    """config.yaml with overrides: split=..., dataset=... (dicts merged on top)."""
    import yaml

    from dimutagger.config import DEFAULT_CONFIG, _merge

    with open(DEFAULT_CONFIG) as handle:
        cfg = yaml.safe_load(handle)
    cfg = _merge(cfg, dataset_and_split)
    with open(path, "w") as handle:
        yaml.safe_dump(cfg, handle)
    return str(path)


@pytest.fixture(scope="session")
def synthetic_fileset(tmp_path_factory):
    return synthetic.write_all(str(tmp_path_factory.mktemp("synthetic")))


@pytest.fixture(scope="session")
def iterative_run(synthetic_fileset, tmp_path_factory):
    """scripts/run.py --executor iterative on the synthetic files, 2 events per chunk."""
    out = tmp_path_factory.mktemp("run")
    hists = out / "hists.coffea"
    skims = out / "skims"
    log = run_script("run.py", "--fileset", synthetic_fileset, "--executor", "iterative", "--chunksize", 2,
                     "--skim-dest", skims, "--output", hists)
    from coffea.util import load

    return {"record": load(str(hists)), "hists_path": hists, "summary": out / "summary.json", "skims": skims,
            "log": log, "dir": out}


@pytest.fixture(scope="session")
def all_train_datasets(iterative_run, tmp_path_factory):
    """build_datasets.py with validation_fraction 0 (every candidate in train)."""
    out = tmp_path_factory.mktemp("datasets")
    cfg = write_config(out / "config.yaml", split={"validation_fraction": 0.0})
    run_script("build_datasets.py", iterative_run["summary"], "--out", out / "ds", "--config", cfg)
    return out / "ds"
