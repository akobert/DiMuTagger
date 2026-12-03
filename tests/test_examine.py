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


def test_dataset_reads_columns(tmp_path):
    """Dataset: Arrow types from the files with rows, float64 columns with NaN, categoricals, all-empty files."""
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq

    train = pa.table({"split": ["train", "train", "train"], "target": [1, 0, 0], "pair_type": [0, 1, 0],
                      "train_weight": [1.0, 0.5, 0.5], "sample": ["s", "b", "a"], "label": ["x", "y", "y"],
                      "lxy_bs": pa.array([1, None, 3], pa.int64()), "flag": [True, False, True],
                      "event": [1, 2, 3], "process": ["p", "p", "p"]})
    pq.write_table(train, tmp_path / "train.parquet")
    pd.DataFrame({"split": [], "lxy_bs": [], "sample": []}).to_parquet(tmp_path / "validation.parquet")
    data = examine.Dataset(tmp_path)
    assert data.num_rows == 3 and len(data.files) == 1             # the empty validation file is left out
    assert examine.default_features(data.types) == ["lxy_bs", "flag"]
    np.testing.assert_array_equal(data.values("lxy_bs"), [1.0, np.nan, 3.0])
    np.testing.assert_array_equal(data.values("flag"), [1.0, 0.0, 1.0])
    meta = data.frame(examine.META, categories=examine.TEXT_META)
    assert list(meta.columns) == list(examine.META)
    assert list(meta["sample"].cat.categories) == ["a", "b", "s"]   # sorted, as groupby orders strings
    assert meta["split"].tolist() == ["train"] * 3
    with pytest.raises(KeyError):
        data.values("no_such_column")
    pd.testing.assert_frame_equal(examine.load(tmp_path, columns=["target", "lxy_bs"]),
                                  data.frame(["target", "lxy_bs"]))

    pq.write_table(train.slice(0, 0), tmp_path / "train.parquet")
    empty = examine.Dataset(tmp_path)
    assert empty.num_rows == 0 and len(empty.values("lxy_bs")) == 0 and len(empty.frame(["target"])) == 0


def test_column_at_a_time_matches_in_memory(all_train_datasets):
    """The feature table from one column at a time equals the one from the whole frame."""
    import pandas as pd

    data = examine.Dataset(all_train_datasets)
    df = data.frame()
    features = examine.default_features(data.types)
    assert features == examine.default_features(df)
    meta = data.frame(examine.META, categories=examine.TEXT_META)
    pd.testing.assert_frame_equal(pd.DataFrame(examine.feature_table(meta, features, values=data.values)),
                                  pd.DataFrame(examine.feature_table(df, features)))
    some = examine.feature_table(meta, features[:2], values=data.values, groups=["dsa_dsa", "all"])
    assert [(r["group"], r["feature"]) for r in some] == [(g, f) for g in ("all", "dsa_dsa") for f in features[:2]]
