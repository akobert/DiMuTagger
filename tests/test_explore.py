"""explore: skims loaded back with weights, cuts, cut tables, histograms, and the explore_skims notebook."""

import json
import os

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from conftest import REPO  # noqa: E402
from dimutagger import explore  # noqa: E402

NOTEBOOK = os.path.join(REPO, "notebooks", "explore_skims.ipynb")
pytestmark = pytest.mark.filterwarnings("ignore:FigureCanvasAgg is non-interactive")
CUTS = {"trigger": "trigger_any == 1", "opposite charge": "charge == 0"}


@pytest.fixture(scope="module")
def skims(iterative_run):
    return explore.load(str(iterative_run["summary"]), log=lambda *a: None)


def test_load(skims, iterative_run):
    summary = json.loads(iterative_run["summary"].read_text())
    rows = {name: sum(len(pd.read_parquet(f)) for f in info["skim_files"]) for name, info in summary["datasets"].items()}
    assert skims["dataset"].value_counts().to_dict() == {k: v for k, v in rows.items() if v}
    assert skims.attrs["lumi_fb"] == pytest.approx(59.83)
    by_role = skims.groupby("role", observed=True)["xsec_weight"]
    assert by_role.apply(lambda w: w.isna().all())["signal"]               # no cross section for SIDM signals
    assert (by_role.min()["data"], by_role.max()["data"]) == (1.0, 1.0)
    bkg = skims[skims["role"] == "background"]
    info = summary["datasets"]["QCD_Pt50To80"]
    expected = bkg["weight"] * info["metadata"]["xs_pb"] * info["metadata"]["lumi_pb"] / info["sumw"]
    assert np.allclose(bkg["xsec_weight"], expected)
    assert set(skims["pair_name"].astype(str)) <= {"pat_pat", "pat_dsa", "dsa_dsa"}


def test_load_subset(iterative_run, skims):
    n = int((skims["dataset"] == "QCD_Pt50To80").sum())
    part = explore.load(str(iterative_run["summary"]), datasets=["QCD*"], columns=["lxy_bs"],
                        max_rows_per_dataset=n - 1, log=lambda *a: None)
    assert len(part) == n - 1 and set(part["dataset"].astype(str)) == {"QCD_Pt50To80"}
    assert "lxy_bs" in part and "mass" not in part and "label" in part
    assert part["scale"].iloc[0] == pytest.approx(n / (n - 1))
    assert explore.weights(part, "count").sum() == pytest.approx(n)       # counts scaled back to the full dataset
    only_signal = explore.load(str(iterative_run["summary"]), roles=["signal"], log=lambda *a: None)
    assert set(only_signal["role"].astype(str)) == {"signal"}


def test_cuts_and_table(skims):
    trig = skims["trigger_any"] == 1
    assert (explore.cut_mask(skims, "trigger_any == 1") == trig).all()
    both = explore.cut_mask(skims, ["trigger_any == 1", "charge == 0"])
    assert (both == (trig & (skims["charge"] == 0))).all()
    assert explore.cut_mask(skims, None).all()

    table = explore.cut_table(skims, CUTS, by="label")
    assert list(table.index) == ["no cut", "trigger", "opposite charge"]
    assert table.loc["no cut"].sum() == len(skims) and table.loc["opposite charge"].sum() == both.sum()
    assert list(table.columns)[0] == "signal"                               # truth categories in their own order
    alone = explore.cut_table(skims, CUTS, by=None, cumulative=False)
    assert alone.loc["opposite charge", "all"] == (skims["charge"] == 0).sum()


def test_histograms(skims):
    edges = np.linspace(0, 50, 6)
    counts = explore.histograms(skims, "pt", by="label", cut="trigger_any == 1", weight="count", bin_edges=edges)
    for label, (vals, sumw2, rows) in counts.items():
        sel = (skims["label"] == label) & (skims["trigger_any"] == 1) & np.isfinite(skims["pt"])
        assert vals.sum() == rows == sel.sum()                               # out-of-range values in the end bins
    shapes = explore.histograms(skims, "pt", by="role", bin_edges=edges)
    assert all(v.sum() == pytest.approx(1.0) for v, _, _ in shapes.values())
    xsec = explore.histograms(skims, "pt", by="role", weight="xsec", bin_edges=edges)
    assert "signal" not in xsec or xsec["signal"][0].sum() == 0              # no cross section: no yield
    with pytest.raises(ValueError):
        explore.weights(skims, "no_such_column")


def test_edges():
    assert np.allclose(explore.edges([0, 1, 2, 2, 3]), [-0.5, 0.5, 1.5, 2.5, 3.5])     # integers: unit bins
    log = explore.edges(np.geomspace(1e-3, 10, 200), bins=10)
    assert len(log) == 11 and np.allclose(np.diff(np.log(log)), np.log(log[1] / log[0]))
    assert np.allclose(explore.edges([5.0], range=(0, 10), bins=5), np.linspace(0, 10, 6))
    assert explore.edges([np.nan]) is None


def test_plots(skims, tmp_path):
    import matplotlib.pyplot as plt

    ax = explore.hist(skims, "lxy_bs", by="label", cut="trigger_any == 1")
    assert ax.get_legend() is not None and ax.get_yscale() == "log"
    explore.hist(skims, "pt", by="process", weight="xsec", stack=True, cut="role != 'signal'")
    explore.hist(skims, "pt", cut="pt > 1e9")                                # nothing selected: an empty panel
    fig = explore.before_after(skims, "mass", list(CUTS.values()), by="pair_name")
    assert len(fig.axes) == 2
    ax = explore.compare_cuts(skims, "pt", CUTS, select="role != 'data'")
    assert [t.get_text().split(" (")[0] for t in ax.get_legend().get_texts()] == ["no cut", "+ trigger",
                                                                               "+ opposite charge"]
    grid = explore.grid(skims, ["pt", "mass", "lxy_bs", "normChi2"], ncols=3)
    assert sum(a.get_visible() for a in grid.axes) == 4
    path = explore.save(fig, str(tmp_path / "plots"), "before after")
    assert path.endswith("before_after.png") and os.path.exists(path)
    assert explore.save(fig, None, "x") is None
    plt.close("all")


def test_explore_notebook(iterative_run, tmp_path, monkeypatch):
    """Every code cell of explore_skims.ipynb on the synthetic skims."""
    with open(NOTEBOOK) as handle:
        nb = json.load(handle)
    monkeypatch.chdir(os.path.dirname(NOTEBOOK))
    overrides = {"SUMMARY": str(iterative_run["summary"]), "PLOT_DIR": str(tmp_path / "plots")}
    ns, seen_parameters = {}, False
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        exec(compile("".join(cell["source"]), "explore_skims.ipynb", "exec"), ns)
        if "parameters" in cell["metadata"].get("tags", []):
            ns.update(overrides)
            seen_parameters = True
    assert seen_parameters
    plots = {p.name for p in (tmp_path / "plots").iterdir()}
    for feature in ns["FEATURES"]:
        assert {"label_%s.png" % feature, "cuts_%s.png" % feature} <= plots
    assert {"pair_types_signal.png", "background_pt.png"} <= plots
    assert ns["counts"].loc["no cut"].sum() == len(ns["df"])
