"""Dataset examination: statistics and the report."""

import csv

import numpy as np
import pytest

from conftest import run_script
from dimutagger import examine


def test_weighted_auc_and_ks():
    assert examine.weighted_auc([2, 3], [1, 1], [1], [1]) == pytest.approx(1.0)
    assert examine.weighted_auc([1], [1], [1], [1]) == pytest.approx(0.5)
    assert examine.weighted_auc([1, 3], [1, 3], [2], [1]) == pytest.approx(0.75)
    assert np.isnan(examine.weighted_auc([], [], [1], [1]))
    assert examine.weighted_ks([1, 2, 3], [1, 1, 1], [1, 2, 3], [2, 2, 2]) == pytest.approx(0.0)
    assert examine.weighted_ks([1], [1], [2], [1]) == pytest.approx(1.0)


def test_weighted_correlation_pairwise():
    x = np.array([[1.0, 2.0, np.nan], [2.0, 4.0, 1.0], [3.0, 6.0, 2.0], [4.0, 8.1, 3.0]])
    corr = examine.weighted_correlation(x, np.ones(4))
    assert corr[0, 1] == pytest.approx(1.0, abs=1e-3)
    assert corr[0, 2] == pytest.approx(1.0)              # 3 rows where both are finite
    assert np.isnan(examine.weighted_correlation(x[:2], np.ones(2))).all()


def test_default_features_exclude_bookkeeping():
    import pandas as pd

    df = pd.DataFrame({"lxy_bs": [1.0], "event": [1], "train_weight": [1.0], "mu1_gen_pdg": [13],
                       "originalMuonIdx1": [0.0], "mu1_pt": [3.0], "label": ["x"], "HLT_X": [1]})
    assert examine.default_features(df) == ["lxy_bs", "mu1_pt"]


def test_examine_script(all_train_datasets, tmp_path):
    out = tmp_path / "ex"
    run_script("examine_datasets.py", all_train_datasets, "--outdir", out, "--plot-top", 3)
    report = (out / "report.md").read_text()
    assert "Composition by split, class and pair type" in report
    rows = list(csv.DictReader(open(out / "features.csv")))
    groups = {r["group"] for r in rows}
    assert {"all", "pat_pat", "pat_dsa", "dsa_dsa"} <= groups
    lxy = [r for r in rows if r["group"] == "all" and r["feature"] == "lxy_bs"][0]
    assert 0.5 <= float(lxy["auc"]) <= 1.0 and lxy["auc_on"] == "train"
    assert len(list((out / "plots" / "all").glob("*.png"))) >= 3
    assert (out / "plots" / "all" / "correlation_background.png").exists()


def test_examine_explicit_features(all_train_datasets, tmp_path):
    out = tmp_path / "ex"
    run_script("examine_datasets.py", all_train_datasets, "--outdir", out, "--features", "lxy_bs", "mass",
               "--groups", "all")
    assert sorted(p.name for p in (out / "plots" / "all").glob("*.png") if not p.name.startswith("corr")) \
        == ["lxy_bs.png", "mass.png"]
