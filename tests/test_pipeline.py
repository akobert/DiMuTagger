"""End to end: synthetic LLPNanoAOD -> scripts/run.py -> hists, cutflow, skims -> plot.py."""

import glob
import os

import awkward as ak
import hist
import numpy as np
import pytest

import synthetic
from conftest import run_script

SIG, BKG, DATA = (synthetic.FILES[k]["sample"] for k in ("signal", "background", "data"))
FIRST_EVENT = {"signal": 1000, "background": 2000, "data": 3000}


def _skim(run, key):
    files = sorted(glob.glob(os.path.join(str(run["skims"]), synthetic.FILES[key]["sample"], "*.parquet")))
    assert files, "no parquet files for %s" % key
    table = ak.concatenate([ak.from_parquet(f) for f in files])
    order = np.lexsort((ak.to_numpy(table.cand_index), ak.to_numpy(table.pair_type), ak.to_numpy(table.event)))
    return table[order], files


def _row(table, event, pair_type, cand_index):
    sel = (table.event == event) & (table.pair_type == pair_type) & (table.cand_index == cand_index)
    assert ak.sum(sel) == 1
    return table[sel][0]


def test_output_layout(iterative_run):
    rec = iterative_run["record"]
    assert set(rec["output"]) == {SIG, BKG, DATA}
    assert rec["metadata"][SIG]["role"] == "signal"
    assert rec["metadata"][BKG]["xs_pb"] == pytest.approx(378300.0)
    assert iterative_run["summary"].exists()


def test_sumw_and_cutflow(iterative_run):
    out = iterative_run["record"]["output"]
    assert out[SIG]["sumw"] == pytest.approx(3.0)       # 2 + 2 - 1, events in the file
    assert out[BKG]["sumw"] == pytest.approx(4.0)       # events in the file ...
    assert out[BKG]["sumw_runs"] == pytest.approx(8.0)  # ... the Runs tree only as a cross-check
    assert out[DATA]["sumw"] == pytest.approx(1.0)
    sig, bkg, data = (out[k]["cutflow"] for k in (SIG, BKG, DATA))
    assert (sig["events"], sig["events_with_candidate"], sig["candidates"], sig["candidates_used"]) == (3, 2, 8, 8)
    assert (sig["candidates_pat_pat"], sig["candidates_pat_dsa"], sig["candidates_dsa_dsa"]) == (2, 4, 2)
    assert (sig["cat_signal"], sig["cat_llp_partial"], sig["cat_other"], sig["cat_prompt"], sig["cat_unmatched"]) \
        == (2, 3, 1, 1, 1)
    assert (sig["legs"], sig["legs_muon"], sig["legs_dsa"], sig["legs_gen_matched"], sig["legs_dsa_gen_matched"]) \
        == (8, 4, 4, 7, 3)
    assert (sig["llp_to_mumu"], sig["llp_to_mumu_found"]) == (2, 2)
    assert sig["candidates_momenta_at_vertex"] == 8
    assert bkg["runs_genEventCount"] == 4 and sig["runs_genEventCount"] == 0
    assert (bkg["candidates"], bkg["candidates_bad_leg_index"], bkg["candidates_used"]) == (5, 1, 4)
    assert (bkg["cat_heavy_flavour"], bkg["cat_prompt"], bkg["cat_other"]) == (2, 1, 1)
    assert bkg["candidates_momenta_at_vertex"] == 0
    assert data["cat_data"] == 1 and data["skim_rows"] == 1


def test_missing_branches_reported(iterative_run):
    out = iterative_run["record"]["output"]
    assert out[SIG]["missing"] == set()
    missing = out[BKG]["missing"]
    assert "PatMuonVertexRefittedTracks" in missing
    assert "PatMuonVertex_hitsInFrontOfVert1" in missing
    assert "PatMuonVertex_vx" not in missing


@pytest.mark.parametrize("key", ["signal", "background", "data"])
def test_truth_labels_in_skim(iterative_run, key):
    table, _ = _skim(iterative_run, key)
    got = sorted((int(e) - FIRST_EVENT[key], int(p), int(c), str(lab))
                 for e, p, c, lab in zip(table.event, table.pair_type, table.cand_index, table.label))
    assert got == sorted(synthetic.EXPECTED[key])


def test_derived_quantities(iterative_run):
    table, files = _skim(iterative_run, "signal")
    assert len(files) == 1                       # 2 chunks; the second (event 2) has no candidates
    pp = _row(table, 1000, 0, 0)
    e = np.sqrt(100.0 + 0.1056583755 ** 2)
    assert pp.mass == pytest.approx(np.sqrt(4 * e * e - 200.0), rel=1e-6)
    assert pp.pt == pytest.approx(np.sqrt(200.0))
    assert pp.lxy_bs == pytest.approx(5.0, rel=1e-5)
    assert pp.vxy == pytest.approx(np.hypot(3.1, 3.95), rel=1e-5)    # stored, from the origin
    assert pp.cos_alpha_xy == pytest.approx(70.0 / (5.0 * np.sqrt(200.0)), rel=1e-5)
    assert pp.charge == 0 and pp.momenta_at_vertex == 1
    assert pp.gen_lxy == pytest.approx(5.0, rel=1e-5)
    assert pp.mu1_gen_llp_pdg == 32 and pp.mu2_gen_llp_pdg == 32
    assert pp.mu1_kind == 0 and pp.mu2_kind == 0 and pp.mu2_idx == 1
    assert pp.HLT_DoubleL2Mu23NoVtx_2Cha == 1 and pp.HLT_DoubleL2Mu23NoVtx_2Cha_CosmicSeed == 0
    assert pp.HLT_DoubleL2Mu25NoVtx_2Cha_CosmicSeed_Eta2p4 == -1 and pp.trigger_any == 1
    assert np.isnan(pp.shared_segments)
    dd = _row(table, 1000, 2, 1)
    assert dd.label == "signal"
    assert dd.lxy_bs == pytest.approx(200.0, rel=1e-5) and dd.gen_lxy == pytest.approx(200.0, rel=1e-5)
    assert dd.mu1_kind == 1 and dd.mu1_gen_dr < 0.05 and dd.mu1_gen_matched
    assert dd.dsa_common_pat == 0
    dup = _row(table, 1000, 1, 0)                 # Muon 0 paired with its own DSA copy
    assert dup.label == "other" and dup.gen_same_muon
    assert dup.shared_segments == 10 and dup.shared_segments_frac == pytest.approx(10 / 12)
    assert _row(table, 1000, 1, 1).shared_segments == 0
    assert np.isnan(dup.mu2_dxyErr) and dup.mu2_nSegments == 12      # Muon-only / DSA-only columns
    assert np.isnan(dup.mu1_nSegments) and dup.mu1_trkNumPixelHits == 4
    u = ak.to_numpy(table.split_u)
    assert np.all((u >= 0) & (u < 1))
    assert len(set(ak.to_numpy(table.split_u[table.event == 1000]))) == 1    # one value per event
    for col in ("process", "role", "sample", "group", "era", "dataset", "weight", "label_code"):
        assert col in table.fields


def test_v1_fallback(iterative_run):
    table, _ = _skim(iterative_run, "background")
    row = _row(table, 2000, 0, 0)
    assert row.momenta_at_vertex == 0 and np.isfinite(row.mass) and row.mass > 0
    assert np.isnan(row.hitsInFrontOfVert1) and np.isnan(row.mu1_refit_pt)
    assert row.label == "heavy_flavour"
    dsa = _row(table, 2002, 2, 0)
    assert np.isnan(dsa.lxy_cp)                  # dcaStatus 0: no crossing point


def test_histogram_contents(iterative_run):
    h = iterative_run["record"]["output"][SIG]["hists"]
    mass = h["mass"]
    assert mass[{"category": "signal"}].values().sum() == pytest.approx(4.0)      # 2 candidates x weight 2
    assert mass[{"category": "signal", "pair_type": hist.loc(0)}].values().sum() == pytest.approx(2.0)
    assert mass[{"category": "signal", "pair_type": hist.loc(2)}].values().sum() == pytest.approx(2.0)
    assert mass[{"category": "llp_partial", "pair_type": hist.loc(1)}].values().sum() == pytest.approx(4.0)
    assert h["charge"][{"category": "signal", "pair_type": hist.loc(0), "charge": hist.loc(0)}].value \
        == pytest.approx(2.0)
    assert h["leg_pt"][{"category": "signal"}].values().sum() == pytest.approx(8.0)
    res = h["lxy_residual"][{"method": "fit"}].project("residual")
    assert res.values().sum() == pytest.approx(4.0)
    assert res.values()[99:101].sum() == pytest.approx(4.0)   # |reco - true| < 0.1 cm (float32 rounding)
    assert h["llp_den"].values().sum() == pytest.approx(4.0)
    num = h["llp_num"]
    assert num[{"found": "any"}].values().sum() == pytest.approx(4.0)
    assert num[{"found": "pat_pat"}].values().sum() == pytest.approx(2.0)
    assert num[{"found": "dsa_dsa"}].values().sum() == pytest.approx(2.0)
    assert num[{"found": "pat_dsa"}].values().sum() == pytest.approx(0.0)
    assert h["dsa_gen_dr"].values(flow=True).sum() == 4
    assert h["n_candidates"][{"pair_type": hist.loc(1)}].values().sum() == 3     # one entry per event


def test_ancestor_histograms(iterative_run):
    h = iterative_run["record"]["output"][SIG]["hists"]
    counts = dict(zip((int(p) for p in h["ancestor_pdgid"].axes[0]), h["ancestor_pdgid"].values()))
    assert counts[32] == 5 and counts[35] == 5 and counts[23] == 2
    mothers = dict(zip((int(p) for p in h["mother_pdgid"].axes[0]), h["mother_pdgid"].values()))
    assert mothers == {32: 5, 23: 2}


def test_log_edges_same_on_every_cpu(monkeypatch):
    """Log-spaced edges survive a few-ulp difference in np.geomspace (numpy's maths differs with AVX-512).

    Unrounded, coffea-casa workers on different CPUs made histograms that could not be added.
    """
    from dimutagger import processor

    hists = processor.make_hists()
    axes = [a for h in hists.values() for a in h.axes if isinstance(a, hist.axis.Variable)]
    assert axes
    for axis in axes:
        edges = np.asarray(axis.edges)
        lo, hi, nbins = edges[1], edges[-1], len(edges) - 2
        raw = np.geomspace(lo, hi, nbins + 1)
        assert edges[0] == 0 and np.array_equal(processor._round_edges(raw), edges[1:]), axis.name
        for direction in (np.inf, -np.inf):
            shifted = raw.copy()
            for _ in range(4):
                shifted = np.nextafter(shifted, direction)
                assert np.array_equal(processor._round_edges(shifted), edges[1:]), axis.name
    # Histograms made where np.geomspace comes out one ulp higher add up with these.
    real = np.geomspace
    monkeypatch.setattr(np, "geomspace", lambda *args, **kwargs: np.nextafter(real(*args, **kwargs), np.inf))
    other = processor.make_hists()
    for name, h in hists.items():
        h += other[name]


def test_selection_options(synthetic_fileset, tmp_path):
    out = tmp_path / "h.coffea"
    run_script("run.py", "--fileset", synthetic_fileset, "--role", "background", "--maxchunks", 1,
               "--chunksize", 2, "--output", out)
    from coffea.util import load

    rec = load(str(out))
    assert set(rec["output"]) == {BKG}
    assert rec["output"][BKG]["nevents"] == 2
    assert rec["skim_dest"] is None


def test_plot(iterative_run):
    plotdir = iterative_run["dir"] / "plotout"
    log = run_script("plot.py", iterative_run["hists_path"], "--outdir", plotdir)
    assert "WARNING" not in log
    for pair in ("all", "pat_pat", "pat_dsa", "dsa_dsa"):
        assert (plotdir / "plots" / "2018" / pair / "lxy.png").stat().st_size > 10_000
    assert (plotdir / "plots" / "2018" / "pat_pat" / "lxy_residual.png").exists()
    assert not (plotdir / "plots" / "2018" / "pat_dsa" / "lxy_residual.png").exists()   # no signal pat_dsa
    assert (plotdir / "plots" / "2018" / "llp_efficiency.png").exists()
    assert not (plotdir / "plots" / "all").exists()                                     # one era only
    cutflow = (plotdir / "cutflow.md").read_text()
    assert SIG in cutflow and "Branches missing" in cutflow and "PatMuonVertexRefittedTracks" in cutflow
    ancestors = (plotdir / "ancestors.md").read_text()
    assert "| 32 |" in ancestors and "**LLP**" in ancestors


def test_inspect_file(synthetic_fileset, tmp_path):
    directory = os.path.dirname(synthetic_fileset)
    import subprocess
    import sys

    from conftest import REPO

    cmd = [sys.executable, os.path.join(REPO, "scripts", "inspect_file.py"), os.path.join(directory, "signal.root"),
           os.path.join(directory, "background.root"), "--json", str(tmp_path / "r.json")]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
    assert proc.returncode == 1, proc.stdout          # the background file has a bad leg index
    import json

    reports = json.loads((tmp_path / "r.json").read_text())
    assert reports[0]["problems"] == [] and "v2" in reports[0]["version_guess"]
    assert reports[1]["problems"] == ["PatMuonVertex: 1 bad_leg2"] and "v1" in reports[1]["version_guess"]
    assert "hitsInFrontOfVert1" in reports[1]["collections"]["PatMuonVertex"]["missing"]


def test_skim_preselection(synthetic_fileset, iterative_run, tmp_path):
    """skim.preselection: only passing candidates are written; histograms and the cutflow see them all."""
    import pandas as pd

    from dimutagger import datasets, runner
    from dimutagger.config import load_config
    from dimutagger.processor import DiMuProcessor, skim_mask

    cfg = load_config(overrides={"skim": {"preselection": ["trigger_any == 1", "pt > 0"]}})
    fileset = runner.load_fileset(synthetic_fileset)
    proc = DiMuProcessor(cfg, skim_dest=str(tmp_path / "skims"))
    result = runner.run(fileset, proc, runner.make_executor("iterative"), chunksize=2)
    record = runner.result_record(result, fileset, cfg, tag="pre", skim_dest=str(tmp_path / "skims"))
    runner.save(record, str(tmp_path / "out" / "hists.coffea"))
    ref = iterative_run["record"]["output"]
    for name, out in result["output"].items():
        written = sum(len(pd.read_parquet(f)) for f in out["skim_files"])
        assert out["cutflow"]["skim_rows"] == written
        full = sum(len(pd.read_parquet(f)) for f in ref[name]["skim_files"])
        assert written <= full
        for f in out["skim_files"]:
            assert (pd.read_parquet(f, columns=["trigger_any"])["trigger_any"] == 1).all()
        cut = {k: v for k, v in out["cutflow"].items() if k != "skim_rows"}
        assert cut == {k: v for k, v in ref[name]["cutflow"].items() if k != "skim_rows"}
        assert out["hists"]["mass"] == ref[name]["hists"]["mass"]
    total_ref = sum(o["cutflow"]["skim_rows"] for o in ref.values())
    assert 0 < sum(o["cutflow"]["skim_rows"] for o in result["output"].values()) < total_ref
    summary = datasets.load_summary(str(tmp_path / "out" / "summary.json"))
    assert datasets.skim_preselection(summary) == ["trigger_any == 1", "pt > 0"]
    manifest = datasets.build(summary, cfg, str(tmp_path / "ds"), log=lambda *a: None)
    assert "Skims written with preselection" in (tmp_path / "ds" / "manifest.md").read_text()
    assert manifest["inputs"]["skim_preselection"] == ["trigger_any == 1", "pt > 0"]

    cols = {"pt": np.array([1.0, 5.0]), "dataset": np.array(["a", "b"])}
    assert skim_mask(cols, ["pt > 2"]).tolist() == [False, True]
    assert skim_mask(cols, ["dataset in ['a']"]).tolist() == [True, False]
    with pytest.raises(ValueError):
        skim_mask(cols, ["no_such_column > 1"])
    with pytest.raises(ValueError):
        load_config(overrides={"skim": {"preselection": "trigger_any == 1"}})   # a list, not a string


def test_skip_bad_files(synthetic_fileset, iterative_run, tmp_path):
    """skipbadfiles=True: corrupt or unreadable files are skipped and listed, the rest is unchanged."""
    import cramjam
    import uproot
    from coffea import processor

    from dimutagger import runner
    from dimutagger.config import load_config
    from dimutagger.processor import DiMuProcessor

    def corrupt_basket():                                   # the error seen on coffea-casa, wrapped as coffea does
        try:
            raise cramjam.DecompressionError("lzma data error")
        except Exception as e:
            raise Exception("Failed processing file: ...") from e

    with pytest.warns(UserWarning, match="Skipping bad file"):
        assert processor.Runner.automatic_retries(0, runner.bad_file_errors(), corrupt_basket) is None
    with pytest.raises(Exception, match="Failed processing"):
        processor.Runner.automatic_retries(0, (OSError,), corrupt_basket)     # coffea's skipbadfiles=True alone

    fileset = runner.load_fileset(synthetic_fileset)
    missing = str(tmp_path / "missing.root")
    fileset[BKG]["files"][missing] = "Events"
    cfg = load_config()
    logged = []
    result = runner.run(fileset, DiMuProcessor(cfg), runner.make_executor("iterative"), chunksize=2,
                        skipbadfiles=True, log=logged.append)
    assert result["skipped_files"] == {BKG: [missing]} and result["recovered_files"] == {}
    used, every = runner.read_branches(result["metrics"]), set()                 # all datasets together
    for entry in fileset.values():
        for path in entry["files"]:
            if path != missing:
                with uproot.open(path) as handle:
                    every |= set(handle["Events"].keys())
    assert set(used) < every                                                    # not every branch
    assert logged == ["Checking why 1 input file(s) gave no output, reading the %d branches processing read"
                      % len(used)]                                             # unreadable: not retried
    why = result["skip_reasons"][missing]
    assert why["error"].startswith("FileNotFoundError") and why["branch"] is None
    assert runner.skipped_report(result) == ["WARNING: %s: 1 input file(s) gave no output:" % BKG,
                                             "  1: " + why["error"], "    " + missing]
    ref = iterative_run["record"]["output"]
    def counts(output):                                     # skim_rows: this run writes no skims
        return {n: {k: v for k, v in o["cutflow"].items() if k != "skim_rows"} for n, o in output.items()}

    assert counts(result["output"]) == counts(ref)
    summary = runner.summary(runner.result_record(result, fileset, cfg, tag="skip"))
    assert summary["skipped_files"] == {BKG: [missing]} and summary["datasets"][BKG]["files_processed"] == 1
    assert summary["skip_reasons"] == {missing: why} and summary["recovered_files"] == {}
    assert runner.files_without_output(fileset, ref) == {BKG: [missing]}
    limited = runner.run(runner.load_fileset(synthetic_fileset), DiMuProcessor(cfg), runner.make_executor("iterative"),
                         chunksize=2, maxchunks=1)
    assert limited["skipped_files"] is None                 # with maxchunks files are left out on purpose


def test_retry_recovers_passing_failure(synthetic_fileset, iterative_run, tmp_path):
    """A file that fails the first pass but reads on the retry counts in full and is listed as recovered."""
    import cramjam

    from dimutagger import runner
    from dimutagger.config import load_config
    from dimutagger.processor import DiMuProcessor

    class FailsOnce(DiMuProcessor):
        def process(self, events):
            if events.metadata["dataset"] == BKG and not os.path.exists(self.marker):
                open(self.marker, "w").close()
                raise cramjam.DecompressionError("lzma data error")
            return super().process(events)

    proc = FailsOnce(load_config())
    proc.marker = str(tmp_path / "failed_once")
    executor = runner.make_executor("iterative")
    executor.retries = 0                                    # as with Dask, where coffea itself never retries
    fileset = runner.load_fileset(synthetic_fileset)
    logged = []
    result = runner.run(fileset, proc, executor, chunksize=100_000, skipbadfiles=True, log=logged.append)
    assert os.path.exists(proc.marker)
    assert logged == ["Checking why 1 input file(s) gave no output, reading the %d branches processing read"
                      % len(runner.read_branches(result["metrics"])), "Retrying 1 input file(s) that read now"]
    assert result["skipped_files"] == {} and result["skip_reasons"] == {}
    assert result["recovered_files"] == {BKG: list(fileset[BKG]["files"])}
    assert runner.skipped_report(result) == ["%s: 1 input file(s) gave output only on a retry" % BKG]

    def counts(output):
        return {n: {k: v for k, v in o["cutflow"].items() if k != "skim_rows"} for n, o in output.items()}

    ref = iterative_run["record"]["output"]
    assert counts(result["output"]) == counts(ref)
    assert {n: o["sumw"] for n, o in result["output"].items()} == pytest.approx({n: o["sumw"] for n, o in ref.items()})
    assert result["metrics"]["entries"] == sum(o["nevents"] for o in ref.values())


def test_check_file(synthetic_fileset, tmp_path):
    """check_file names the problem, and the branch for a corrupt basket."""
    import uproot

    from dimutagger import runner

    good = next(iter(runner.load_fileset(synthetic_fileset)[BKG]["files"]))
    assert runner.check_file(good) is None
    assert runner.check_file(str(tmp_path / "missing.root"))["error"].startswith("FileNotFoundError")
    empty, other, corrupt = (str(tmp_path / name) for name in ("empty.root", "other.root", "corrupt.root"))
    with uproot.recreate(empty) as handle:
        handle.mktree("Events", {"x": "f8"})
    with uproot.recreate(other) as handle:
        handle.mktree("Other", {"x": "f8"}).extend({"x": np.ones(3)})
    assert runner.check_file(empty) == {"error": "no events", "branch": None}
    assert runner.check_file(other) == {"error": "no Events tree", "branch": None}

    with uproot.recreate(corrupt, compression=uproot.LZMA(5)) as handle:
        handle.mktree("Events", {"x": "f8", "y": "f8"}).extend(
            {"x": np.ones(100_000), "y": np.repeat(np.arange(1000.0), 100)})
    with uproot.open(corrupt) as handle:
        seek, size = (int(handle["Events"]["y"].member(m)[0]) for m in ("fBasketSeek", "fBasketBytes"))
    data = bytearray(open(corrupt, "rb").read())
    data[seek + size // 2:seek + size // 2 + 16] = b"\xff" * 16      # the middle of y's compressed basket
    with open(corrupt, "wb") as handle:
        handle.write(bytes(data))
    assert runner.check_file(corrupt) == {"error": "DecompressionError: lzma data error", "branch": "y"}
    assert runner.check_file(corrupt, branches=["x", "not_there"]) is None      # y is not read
    assert runner.check_file(corrupt, branches=["y"]) == {"error": "DecompressionError: lzma data error",
                                                          "branch": "y"}


def test_read_branches():
    """The branches behind coffea's recorded columns; None when it recorded none."""
    from dimutagger import runner

    columns = {"Muon_pt-data", "Muon_pt-offsets", "nMuon-data", "DSAMuon_dxy-data"}
    assert runner.read_branches({"columns": columns, "entries": 3}) == ["DSAMuon_dxy", "Muon_pt", "nMuon"]
    assert runner.read_branches({"entries": 3}) is None and runner.read_branches(None) is None
    assert runner.read_branches({"columns": set()}) is None


def test_check_files_on_dask_client(tmp_path):
    """With a Dask client the checks run on the workers; if that fails, no reasons and a warning."""
    from types import SimpleNamespace

    from dimutagger import runner

    calls = []

    class Client:
        def map(self, func, items, pure=True, **kwargs):
            calls.append((func, list(items), pure, kwargs))
            return [func(item, **kwargs) for item in items]

        def gather(self, futures):
            return futures

    class Broken(Client):
        def map(self, *args, **kwargs):
            raise OSError("scheduler gone")

    missing = str(tmp_path / "missing.root")
    logged = []
    reasons = runner.check_files([missing], SimpleNamespace(client=Client()), log=logged.append)
    assert calls == [(runner.check_file, [missing], False, {"branches": None})]
    assert list(reasons) == [missing] and reasons[missing]["error"].startswith("FileNotFoundError")
    assert logged == ["Checking why 1 input file(s) gave no output, reading every branch"]
    runner.check_files([missing], SimpleNamespace(client=Client()), log=logged.append, branches=["a", "b"])
    assert calls[-1][3] == {"branches": ["a", "b"]}
    assert logged[-1] == "Checking why 1 input file(s) gave no output, reading the 2 branches processing read"
    assert runner.check_files([missing], SimpleNamespace(client=Broken()), log=logged.append) is None
    assert logged[-1] == "WARNING: could not check them: OSError: scheduler gone"


def test_skipped_report():
    """Files grouped by reason (largest group first), with the branch; plain list without reasons."""
    from dimutagger import runner

    lzma = {"error": "DecompressionError: lzma data error", "branch": "Muon_pt"}
    result = {"skipped_files": {"B": ["b1", "b2", "b3"], "A": ["a1"]},
              "recovered_files": {"S": ["s1", "s2"]},
              "skip_reasons": {"b1": lzma, "b2": None, "b3": dict(lzma, branch="Jet_pt"),
                               "a1": {"error": "no events", "branch": None}}}
    assert runner.skipped_report(result) == [
        "S: 2 input file(s) gave output only on a retry",
        "WARNING: A: 1 input file(s) gave no output:",
        "  1: no events",
        "    a1",
        "WARNING: B: 3 input file(s) gave no output:",
        "  2: DecompressionError: lzma data error",
        "    b1  (branch Muon_pt)",
        "    b3  (branch Jet_pt)",
        "  1: " + runner.READS_NOW,
        "    b2"]
    result["skip_reasons"] = None
    assert runner.skipped_report(result)[1:] == [
        "WARNING: A: 1 input file(s) gave no output (unreadable, corrupt or empty):", "    a1",
        "WARNING: B: 3 input file(s) gave no output (unreadable, corrupt or empty):", "    b1", "    b2", "    b3"]
    assert runner.skipped_report({"skipped_files": None}) == []
