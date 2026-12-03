"""Skims -> train/validation parquet: targets, splits, weights, preselection, downsampling."""

import json

import numpy as np
import pandas as pd
import pytest

import synthetic
from conftest import run_script, write_config

SIG, BKG = synthetic.FILES["signal"]["sample"], synthetic.FILES["background"]["sample"]


def _load(directory):
    return pd.concat([pd.read_parquet(directory / ("%s.parquet" % s)) for s in ("train", "validation")],
                     ignore_index=True)


def test_targets_and_weights(all_train_datasets):
    df = _load(all_train_datasets)
    assert (df["split"] == "train").all()
    assert set(df["sample"]) == {SIG, BKG}                      # data never used
    sig = df[df["target"] == 1]
    assert len(sig) == 2 and (sig["label"] == "signal").all()
    neg = df[(df["target"] == 0) & (df["from_signal_sample"] == 1)]
    assert sorted(neg["label"]) == ["llp_partial"] * 3 + ["other", "prompt", "unmatched"]
    phys = df[(df["target"] == 0) & (df["from_signal_sample"] == 0)]
    assert len(phys) == 4 and (phys["sample"] == BKG).all()
    # balanced classes; signal-sample negatives get 25% of the background total
    assert sig["train_weight"].sum() == pytest.approx(1.0)
    assert df.loc[df["target"] == 0, "train_weight"].sum() == pytest.approx(1.0)
    assert neg["train_weight"].sum() == pytest.approx(0.25)
    assert phys["train_weight"].to_numpy() == pytest.approx([0.1875] * 4)
    # lumi * xs / sumw * genWeight for the background, NaN for signal
    assert phys["xsec_weight"].to_numpy() == pytest.approx([59830.0 * 378300.0 / 4.0] * 4)
    assert sig["xsec_weight"].isna().all()
    assert sig["sample_weight"].sum() == pytest.approx(1.0)


def test_manifest(all_train_datasets):
    manifest = json.loads((all_train_datasets / "manifest.json").read_text())
    assert manifest["datasets"]["DoubleMuon_2018C"]["skipped"] == "role not used for training"
    assert manifest["datasets"][SIG]["used"] == 8 and manifest["datasets"][BKG]["used"] == 4
    md = (all_train_datasets / "manifest.md").read_text()
    assert "By split, target and pair type" in md and SIG in md


def test_default_split_follows_split_u(iterative_run, tmp_path):
    run_script("build_datasets.py", iterative_run["summary"], "--out", tmp_path / "ds")
    df = _load(tmp_path / "ds")
    assert len(df) == 12
    assert ((df["split_u"] < 0.3) == (df["split"] == "validation")).all()
    for _, ev in df.groupby(["sample", "event"]):
        assert ev["split"].nunique() == 1


def test_preselection_and_downsampling(iterative_run, tmp_path):
    cfg = write_config(tmp_path / "c.yaml", split={"validation_fraction": 0.0},
                       dataset={"preselection": ["pair_type == 0"], "max_background_rows_per_dataset": 2})
    run_script("build_datasets.py", iterative_run["summary"], "--out", tmp_path / "ds", "--config", cfg)
    df = _load(tmp_path / "ds")
    assert (df["pair_type"] == 0).all()
    bkg = df[df["sample"] == BKG]
    assert len(bkg) == 2
    assert bkg["weight"].sum() == pytest.approx(3.0)       # 3 pat_pat background rows of weight 1 kept in total
    manifest = json.loads((tmp_path / "ds" / "manifest.json").read_text())
    assert manifest["datasets"][BKG]["downsampled_away"] == 1


def test_skim_dir_override(iterative_run, tmp_path):
    run_script("build_datasets.py", iterative_run["summary"], "--out", tmp_path / "ds",
               "--skim-dir", iterative_run["skims"], "--dataset", SIG)
    df = _load(tmp_path / "ds")
    assert set(df["sample"]) == {SIG} and np.isfinite(df["train_weight"]).all()


def _reweight_frame(rng, n=4000):
    sig_pt = np.clip(rng.lognormal(4.5, 0.4, n), 5, 500)                  # hard signal, ~90 GeV
    bkg_pt = np.exp(rng.uniform(np.log(5), np.log(500), 3 * n))             # background over the whole range
    bkg_pt[: n // 2] = rng.uniform(1, 3, n // 2)                              # and some below every signal value
    df = pd.DataFrame({"pt": np.r_[sig_pt, bkg_pt], "pair_type": rng.integers(0, 3, 4 * n),
                       "split": np.where(rng.random(4 * n) < 0.3, "validation", "train")})
    sig = np.r_[np.ones(n, dtype=bool), np.zeros(3 * n, dtype=bool)]
    return df, sig


def test_reweight_background_matches_signal():
    from dimutagger import datasets

    df, sig = _reweight_frame(np.random.default_rng(1))
    bkg = ~sig
    w0 = np.random.default_rng(2).uniform(0.5, 1.5, len(df))
    rw = {"variable": "pt", "bins": 10, "per_pair_type": True, "max_factor": None}
    w, report = datasets.reweight_background(df, w0, sig, {"background samples": bkg}, rw)
    pt, ptype, split = df["pt"].to_numpy(), df["pair_type"].to_numpy(), df["split"].to_numpy()
    train = split == "train"
    assert [r["pair_type"] for r in report] == ["pat_pat", "pat_dsa", "dsa_dsa"]
    for t in range(3):
        p = ptype == t
        edges = datasets._reweight_edges(pt[train & p], 10)
        s = datasets._hist(pt[sig & train & p], w[sig & train & p], edges)
        b = datasets._hist(pt[bkg & train & p], w[bkg & train & p], edges)
        assert np.allclose(s / s.sum(), b / b.sum())                            # same pt shape after reweighting
        for sp in ("train", "validation"):
            rows = bkg & p & (split == sp)
            assert w[rows].sum() == pytest.approx(w0[rows].sum())               # totals kept
    assert np.all(w[sig] == w0[sig])                                            # signal untouched
    low = bkg & (pt < 3)
    assert np.all(w[low] == 0)                                                  # below every signal value: weight 0
    for r in report:
        assert r["weight_in_bins_without_signal"] > 0 and r["signal_in_bins_without_background"] == 0
        assert r["effective_rows_after"] < r["effective_rows_before"]

    capped, report = datasets.reweight_background(df, w0, sig, {"background samples": bkg}, dict(rw, max_factor=2.0))
    assert all(r["weight_in_capped_bins"] > 0 and r["max_factor"] > 2.0 for r in report)
    whole, report = datasets.reweight_background(df, w0, sig, {"background samples": bkg},
                                                 dict(rw, per_pair_type=False, bins=[1, 10, 100, 1000]))
    assert [(r["pair_type"], r["bins"]) for r in report] == [("all", 3)]


def test_reweight_in_build(iterative_run, tmp_path):
    from dimutagger import datasets
    from dimutagger.config import load_config

    with pytest.raises(ValueError):
        load_config(overrides={"dataset": {"weights": {"reweight": {"max_factor": 0.5}}}})
    cfg = load_config(overrides={"dataset": {"weights": {"reweight": {"variable": "pt", "bins": 3}}},
                                 "split": {"validation_fraction": 0.0}})   # the 2 signal candidates in train
    summary = datasets.load_summary(str(iterative_run["summary"]))
    manifest = datasets.build(summary, cfg, str(tmp_path / "ds"), log=lambda *a: None)
    done = [r for r in manifest["reweight"] if "skipped" not in r]
    assert done and {r["pair_type"] for r in manifest["reweight"]} <= {"pat_pat", "pat_dsa", "dsa_dsa"}
    assert {(r["split"], r["target"]) for r in manifest["effective_rows"]} == {("train", 0), ("train", 1)}
    text = (tmp_path / "ds" / "manifest.md").read_text()
    assert "Background reweighted to the signal's `pt`" in text and "## Effective rows" in text
    df = _load(tmp_path / "ds")
    for sp, part in df.groupby("split"):                                         # classes still balanced
        for target, cls in part.groupby("target"):
            if cls["train_weight"].sum() > 0:
                assert cls["train_weight"].sum() == pytest.approx(1.0)
    with pytest.raises(ValueError):
        bad = load_config(overrides={"dataset": {"weights": {"reweight": {"variable": "no_such_column"}}}})
        datasets.build(summary, bad, str(tmp_path / "bad"), log=lambda *a: None)


@pytest.mark.parametrize("row_group_rows", [1, 100_000])
def test_build_matches_in_memory(iterative_run, tmp_path, monkeypatch, row_group_rows):
    """The file-by-file build writes what selecting each whole dataset in memory gives."""
    import os

    from dimutagger import datasets
    from dimutagger.config import load_config

    monkeypatch.setattr(datasets, "ROW_GROUP_ROWS", row_group_rows)
    cfg = load_config(overrides={"dataset": {"max_background_rows_per_dataset": 1,
                                             "weights": {"background": "equal", "reweight": {"variable": "pt"}}}})
    summary = datasets.load_summary(str(iterative_run["summary"]))
    manifest = datasets.build(summary, cfg, str(tmp_path / "ds"), log=lambda *a: None)
    assert sorted(os.listdir(tmp_path / "ds")) == ["manifest.json", "manifest.md", "train.parquet",
                                                   "validation.parquet"]          # temporary files removed
    frames = []
    for name, info in sorted(summary["datasets"].items()):
        df, _ = datasets.select_dataset(datasets.read_parquet(info["skim_files"]), info["metadata"],
                                        float(info["sumw"]), cfg)
        if df is not None and len(df):
            frames.append(df)
    full = pd.concat(frames, ignore_index=True)
    full["train_weight"] = datasets.train_weights(full, cfg)
    for split in datasets.SPLITS:
        expected = full[full["split"] == split].reset_index(drop=True)
        pd.testing.assert_frame_equal(pd.read_parquet(manifest["outputs"][split]), expected)
