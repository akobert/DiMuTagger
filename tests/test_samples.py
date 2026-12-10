"""samples/samples.yaml + sidm's location YAMLs -> fileset (no file access)."""

import json
import os

import pytest

from conftest import run_script
from dimutagger import samples


def test_default_groups():
    groups = samples.load_samples()
    enabled = samples.select_groups(groups)
    assert {"sidm_4mu", "sidm_2mu2e", "qcd_muenriched", "ttbar", "drell_yan", "diboson"} == set(enabled)
    assert "data_2018" not in enabled and "drell_yan_ll" not in enabled
    assert set(samples.select_groups(groups, roles=["signal"])) == {"sidm_4mu", "sidm_2mu2e"}
    with pytest.raises(ValueError):
        samples.select_groups(groups, names=["nope"])


def test_every_pattern_matches_a_sidm_sample():
    groups = samples.load_samples()
    for name, group in groups.items():
        available = samples.sidm_sample_names(group["location_cfg"], group["ntuple_version"])
        for pattern in group["samples"]:
            assert any(__import__("fnmatch").fnmatchcase(s, pattern) for s in available), (name, pattern)


def test_build_fileset_metadata():
    groups = samples.select_groups(samples.load_samples(), names=["ttbar", "sidm_4mu"])
    fileset, problems = samples.build_fileset(groups, max_files=2, redirector="root://cmseos.fnal.gov/",
                                              sample_patterns=["TTJets", "4Mu_500GeV_1p2GeV_9p6mm"])
    assert problems == []
    assert set(fileset) == {"TTJets", "4Mu_500GeV_1p2GeV_9p6mm"}
    tt = fileset["TTJets"]
    assert len(tt["files"]) == 2
    assert all(f.startswith("root://cmseos.fnal.gov//store/group/lpcmetx/SIDM/") for f in tt["files"])
    assert tt["metadata"]["xs_pb"] == pytest.approx(477.4)
    assert tt["metadata"]["lumi_pb"] == pytest.approx(59830)
    assert tt["metadata"]["role"] == "background" and tt["metadata"]["era"] == "2018"
    sig = fileset["4Mu_500GeV_1p2GeV_9p6mm"]["metadata"]
    assert sig["xs_pb"] is None and sig["role"] == "signal" and not sig["is_data"]


def test_max_files_per_sample(synthetic_fileset):
    from dimutagger import runner

    assert samples.max_files_for("TTJets", 3) == 3 and samples.max_files_for("TTJets", None) is None
    per = {"QCD_*": 10, "4Mu_*": 1, "*": 2}
    assert [samples.max_files_for(n, per) for n in ("QCD_Pt50To80", "4Mu_500GeV_1p2GeV_9p6mm", "WW")] == [10, 1, 2]
    with pytest.raises(ValueError):
        samples.max_files_for("WW", {"QCD_*": 10})
    groups = samples.select_groups(samples.load_samples(), names=["ttbar", "qcd_muenriched", "sidm_4mu"])
    fileset, problems = samples.build_fileset(groups, max_files={"QCD_*": 3, "TTJets": None, "*": 1},
                                              sample_patterns=["TTJets", "QCD_Pt50To80", "4Mu_500GeV_1p2GeV_9p6mm"])
    assert problems == []
    assert len(fileset["QCD_Pt50To80"]["files"]) == 3 and len(fileset["4Mu_500GeV_1p2GeV_9p6mm"]["files"]) == 1
    assert len(fileset["TTJets"]["files"]) > 3                                  # None: every file
    assert fileset["QCD_Pt50To80"]["metadata"]["nfiles"] == 3
    loaded = runner.load_fileset(synthetic_fileset, max_files={"QCD_*": 1, "*": None})
    assert all(len(e["files"]) == 1 for e in loaded.values())


def test_damaged_files_left_out():
    """qcd_muenriched's census_skip (samples/damaged_files.json) drops those files; max_files counts the rest."""
    qcd = samples.load_samples()["qcd_muenriched"]
    assert os.path.isfile(qcd["census_skip"])                                   # resolved next to samples.yaml
    with open(qcd["census_skip"]) as handle:
        listed = json.load(handle)
    skip = listed["skip"]
    assert {s: len(v) for s, v in skip.items()} == {"QCD_Pt120To170": 68, "QCD_Pt800To1000": 4}
    assert all(set(listed["reasons"][s]) == set(v) for s, v in skip.items())
    picks = ["QCD_Pt120To170", "QCD_Pt800To1000"]
    fileset, problems = samples.build_fileset({"qcd_muenriched": qcd}, max_files=100, sample_patterns=picks)
    assert problems == []
    for sample, names in skip.items():
        kept = {os.path.basename(f) for f in fileset[sample]["files"]}
        assert len(kept) == 100 and not kept & set(names)
    # Without the list they are among the first files, as in the run that found them.
    plain = {k: v for k, v in qcd.items() if k != "census_skip"}
    fileset, _ = samples.build_fileset({"qcd_muenriched": plain}, max_files={"QCD_Pt120To170": 100, "*": 10},
                                       sample_patterns=picks)
    for sample, names in skip.items():
        assert set(names) <= {os.path.basename(f) for f in fileset[sample]["files"]}


def test_census_skip_path(tmp_path):
    """A census_skip file next to the samples YAML is used from there; other names are left for sidm."""
    (tmp_path / "mine.json").write_text('{"skip": {}}')
    group = "    role: background\n    process: p\n    location_cfg: backgrounds.yaml\n" \
            "    ntuple_version: llpNanoAOD_v2\n    era: 2018\n    samples: [TTJets]\n"
    (tmp_path / "s.yaml").write_text("groups:\n  a:\n" + group + "    census_skip: mine.json\n"
                                     "  b:\n" + group + "    census_skip: backgrounds_skimmed.skip.json\n")
    groups = samples.load_samples(str(tmp_path / "s.yaml"))
    assert groups["a"]["census_skip"] == str(tmp_path / "mine.json")
    assert groups["b"]["census_skip"] == "backgrounds_skimmed.skip.json"


def test_make_fileset_script(tmp_path):
    out = tmp_path / "fs.json"
    log = run_script("make_fileset.py", "--tag", "t", "--groups", "data_2018", "--max-files", 1, "--output", out)
    fileset = json.loads(out.read_text())
    meta = fileset["DoubleMuon_2018C"]["metadata"]
    assert meta["is_data"] and meta["role"] == "data" and meta["xs_pb"] is None
    assert list(fileset["DoubleMuon_2018C"]["files"])[0].startswith("root://xcache//")
    assert "DoubleMuon_2018C" in log
