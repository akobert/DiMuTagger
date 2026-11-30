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
