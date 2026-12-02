"""Explore the per-candidate skims: histograms of any column, by group, with and without cuts.

The skims hold one parquet row per dimuon-vertex candidate (written by
DiMuProcessor), every candidate before any training preselection, with its
truth ``label``, ``pair_type`` and sample metadata (``dataset``, ``process``,
``role``, ``era``). ``load`` reads them back through the run's summary.json;
notebooks/explore_skims.ipynb uses the rest.

Cuts are pandas expressions on skim columns, as in ``dataset.preselection``:
``"trigger_any == 1"``, ``"lxy_bs_sig > 3 and normChi2 < 5"``,
``"dataset in ['TTJets', 'WW']"``. A list of expressions is ANDed; None is no cut.

Weights (``weight=``):

``"shape"``
    genWeight, each curve normalised to unit area (default).
``"count"``
    Candidates per bin; genWeight ignored.
``"xsec"``
    Expected candidates for the run's luminosity: lumi * xs / sumw * genWeight,
    summed over a curve's datasets. Data counts 1 per candidate; MC samples
    without a cross section (the SIDM signals) drop out.

Any other value is taken as a column name. With ``max_rows_per_dataset`` every
mode is scaled back up to the dataset's full size.
"""

import fnmatch
import os

import numpy as np

from . import storage
from .candidates import PAIR_NAMES

KEEP = ("dataset", "process", "role", "era", "label", "pair_type", "weight")
WEIGHT_MODES = ("shape", "count", "xsec")
NBINS = 50


# ------------------------------------------------------------------- data --

def load(summary, datasets=None, roles=None, columns=None, max_rows_per_dataset=None, skim_dir=None,
         storage_options=None, token_file=None, seed=0, log=print):
    """The skims of a run as one DataFrame, with ``xsec_weight``, ``scale`` and ``pair_name`` added.

    ``attrs``: ``lumi_fb`` and ``skim_preselection`` (the cut the skims were
    written with: candidates failing it are not in the skims at all).

    `summary`: summary.json (path or dict) from scripts/run.py or the
    coffea-casa notebook. `datasets`: fnmatch patterns on dataset names;
    `roles`: e.g. ``["signal", "background"]``. `columns`: read only these
    (``KEEP`` is always read). `max_rows_per_dataset`: keep a random subset of
    each dataset's candidates; ``scale`` (rows before / after) scales every
    weight mode back up. `skim_dir`: read ``<skim_dir>/<dataset>/*.parquet``
    instead of the files in the summary. `token_file`: EOS token for root://
    skims (read only if there are root:// files).
    """
    import pandas as pd

    from .datasets import load_summary, read_parquet, skim_files

    if isinstance(summary, (str, os.PathLike)):
        summary = load_summary(summary)
    names = []
    for name in sorted(summary["datasets"]):
        meta = summary["datasets"][name]["metadata"]
        if datasets and not any(fnmatch.fnmatchcase(name, p) for p in datasets):
            continue
        if roles and meta.get("role") not in roles:
            continue
        names.append(name)
    files = {name: skim_files(summary, name, skim_dir) for name in names}
    remote = any(str(f).startswith("root://") for fs in files.values() for f in fs)
    token = storage.read_token(token_file) if (token_file and remote) else None
    need = None if columns is None else sorted(set(columns) | set(KEEP))

    frames = []
    for name in names:
        info = summary["datasets"][name]
        meta = info["metadata"]
        df = read_parquet(files[name], columns=need, storage_options=storage_options, token=token) \
            if files[name] else None
        if df is None:
            log("  %-40s no skim rows" % name)
            continue
        rows = len(df)
        if max_rows_per_dataset and rows > max_rows_per_dataset:
            df = df.sample(n=int(max_rows_per_dataset), random_state=seed).sort_index().reset_index(drop=True)
        df["scale"] = rows / len(df)
        df["xsec_weight"] = _xsec_weight(df["weight"].to_numpy(dtype=np.float64), meta, float(info.get("sumw", 0)))
        log("  %-40s %9d candidates%s" % (name, rows, "" if len(df) == rows else " (kept %d)" % len(df)))
        frames.append(df)
    if not frames:
        raise RuntimeError("no skim rows: check the summary, `datasets` and `roles`")
    out = pd.concat(frames, ignore_index=True)
    out["pair_name"] = out["pair_type"].map(PAIR_NAMES).fillna("?")
    for col in ("dataset", "process", "role", "era", "label", "pair_name"):
        out[col] = out[col].astype("category")
    from .datasets import skim_preselection

    out.attrs["skim_preselection"] = skim_preselection(summary)
    lumis = {summary["datasets"][n]["metadata"].get("lumi_pb") for n in names} - {None}
    out.attrs["lumi_fb"] = lumis.pop() / 1000.0 if len(lumis) == 1 else None
    return out


def _xsec_weight(gen_weight, meta, sumw):
    if meta.get("role") == "data" or meta.get("is_data"):
        return np.ones_like(gen_weight)
    xs, lumi = meta.get("xs_pb"), meta.get("lumi_pb")
    if xs is None or not lumi or sumw <= 0:
        return np.full_like(gen_weight, np.nan)
    return gen_weight * float(xs) * float(lumi) / sumw


def cut_mask(df, cut):
    """Boolean mask of `cut`: None (every row), an expression, or a list of expressions (ANDed)."""
    mask = np.ones(len(df), dtype=bool)
    if cut is None:
        return mask
    for expr in [cut] if isinstance(cut, str) else cut:
        if expr:
            mask &= np.asarray(df.eval(expr), dtype=bool)
    return mask


def weights(df, mode="shape"):
    """Per-row weights for a mode (see the module docstring); NaN cross-section weights become 0."""
    scale = df["scale"].to_numpy(dtype=np.float64) if "scale" in df else np.ones(len(df))
    if mode == "count":
        return scale
    if mode == "shape":
        return df["weight"].to_numpy(dtype=np.float64) * scale
    column = "xsec_weight" if mode == "xsec" else mode
    if column not in df:
        raise ValueError("weight must be one of %s or a column name, not %r" % (", ".join(WEIGHT_MODES), mode))
    return np.nan_to_num(df[column].to_numpy(dtype=np.float64), nan=0.0) * scale


def group_order(df, by, groups=None):
    """Groups in a fixed order: truth categories, pair types, else sorted. Only groups with rows."""
    if by is None:
        return ["all"]
    present = set(df[by].astype(str).unique())
    if groups is not None:
        return [str(g) for g in groups if str(g) in present]
    if by == "label":
        from .truth import ALL_CATEGORIES

        order = list(ALL_CATEGORIES)
    elif by == "pair_name":
        order = list(PAIR_NAMES.values())
    else:
        order = []
    return [g for g in order if g in present] + sorted(present - set(order))


def cut_table(df, cuts, by="process", weight="count", cumulative=True, groups=None):
    """Candidates (or weighted sums) per group, with no cut and after each cut.

    `cuts`: {name: cut}, applied in order; `cumulative=False` applies each one
    alone. Divide by the first row for efficiencies.
    """
    import pandas as pd

    w = weights(df, weight)
    keys = df[by].astype(str).to_numpy() if by else np.full(len(df), "all")
    cols = group_order(df, by, groups)
    rows, index = [], []
    mask = np.ones(len(df), dtype=bool)
    for name, cut in [("no cut", None)] + list(cuts.items()):
        m = (mask & cut_mask(df, cut)) if cumulative else cut_mask(df, cut)
        if cumulative:
            mask = m
        rows.append([w[m & (keys == g)].sum() for g in cols])
        index.append(name)
    table = pd.DataFrame(rows, index=index, columns=cols)
    return table.round(0).astype(np.int64) if weight == "count" else table


# ------------------------------------------------------------- histograms --

def edges(values, bins=NBINS, range=None, log_x=None):
    """Bin edges: from `bins` if it is a sequence, else `bins` bins over `range` or the 0.5-99.5% range.

    Integer-valued columns with few values get unit bins. Log-spaced bins when
    `log_x`, or (with `log_x` None) for a positive range spanning over 1e3.
    """
    if np.ndim(bins):
        return np.asarray(bins, dtype=np.float64)
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    if range is not None:
        lo, hi = map(float, range)
    elif not len(v):
        return None
    else:
        uniq = np.unique(v)
        if len(uniq) <= 30 and np.allclose(uniq, np.round(uniq)):
            return np.arange(uniq.min() - 0.5, uniq.max() + 1.5)
        lo, hi = np.quantile(v, [0.005, 0.995])
    if hi <= lo:
        lo, hi = lo - 0.5, hi + 0.5
    if log_x is None:
        log_x = lo > 0 and hi / lo > 1e3
    if log_x and lo > 0:
        return np.geomspace(lo, hi, int(bins) + 1)
    return np.linspace(lo, hi, int(bins) + 1)


def histograms(df, feature, by="label", cut=None, weight="shape", bin_edges=None, groups=None):
    """{group: (values, sum of squared weights, rows)} on `bin_edges`; out-of-range values go to the end bins.

    "shape" curves are normalised to unit area. NaN values are left out.
    """
    m = cut_mask(df, cut)
    x = df[feature].to_numpy(dtype=np.float64)
    w = weights(df, weight)
    if bin_edges is None:
        bin_edges = edges(x[m])
    out = {}
    if bin_edges is None:
        return out
    keys = df[by].astype(str).to_numpy() if by else np.full(len(df), "all")
    clipped = np.clip(x, bin_edges[0], bin_edges[-1])
    for g in group_order(df[m], by, groups):
        sel = m & (keys == g) & np.isfinite(x)
        if not sel.any():
            continue
        vals, _ = np.histogram(clipped[sel], bins=bin_edges, weights=w[sel])
        sumw2, _ = np.histogram(clipped[sel], bins=bin_edges, weights=w[sel] ** 2)
        if weight == "shape":
            total = vals.sum()
            if total <= 0:
                continue
            vals, sumw2 = vals / total, sumw2 / total ** 2
        out[g] = (vals, sumw2, int(sel.sum()))
    return out


def _style(by, group, index):
    if by == "label":
        from .plotting import CATEGORY_STYLE

        if group in CATEGORY_STYLE:
            return dict(CATEGORY_STYLE[group])
    import matplotlib.pyplot as plt

    colors = plt.get_cmap("tab10" if index < 10 else "tab20").colors
    return {"color": colors[index % len(colors)], "linestyle": "-", "linewidth": 1.8}


def _ylabel(weight, lumi_fb=None):
    if weight == "shape":
        return "fraction per bin"
    if weight == "count":
        return "candidates per bin"
    if weight == "xsec":
        return "expected candidates per bin" + (" (%.0f fb$^{-1}$)" % lumi_fb if lumi_fb else "")
    return "sum of %s per bin" % weight


def _title(cut):
    if cut is None or (not isinstance(cut, str) and not len(cut)):
        return "no cut"
    return cut if isinstance(cut, str) else " & ".join(cut)


def hist(df, feature, by="label", cut=None, weight="shape", groups=None, bins=NBINS, range=None, log_x=None,
         log_y=True, stack=False, errors=True, ax=None, title=None):
    """Histogram of `feature` after `cut`, one curve per value of column `by` (None: one curve).

    `stack` stacks the curves (for "count" or "xsec"), except a group called
    "data", drawn as points. Error bars are the weighted statistical
    uncertainty. Returns the Axes.
    """
    import matplotlib.pyplot as plt

    m = cut_mask(df, cut)
    x = df[feature].to_numpy(dtype=np.float64)
    bin_edges = edges(x[m], bins, range, log_x)
    if ax is None:
        _, ax = plt.subplots(figsize=(7.5, 5))
    hists = histograms(df, feature, by, cut, weight, bin_edges, groups) if bin_edges is not None else {}
    _draw(ax, hists, bin_edges, by, weight, stack, errors)
    if bin_edges is not None and (log_x or (log_x is None and _is_log(bin_edges))):
        ax.set_xscale("log")
    if log_y and hists:
        ax.set_yscale("log")
    ax.set_xlabel(feature)
    ax.set_ylabel(_ylabel(weight, df.attrs.get("lumi_fb")))
    ax.set_title(title if title is not None else _title(cut), fontsize="small")
    if hists:
        ax.legend(fontsize="x-small", title=by, title_fontsize="x-small")
    else:
        ax.text(0.5, 0.5, "no candidates", ha="center", va="center", transform=ax.transAxes)
    return ax


def _is_log(bin_edges):
    d = np.diff(bin_edges)
    return bin_edges[0] > 0 and len(d) > 1 and not np.allclose(d, d[0])


def _draw(ax, hists, bin_edges, by, weight, stack, errors):
    base = np.zeros(len(bin_edges) - 1) if bin_edges is not None else None
    centers = None if bin_edges is None else 0.5 * (bin_edges[:-1] + bin_edges[1:])
    stacked = {}
    for i, (g, (vals, sumw2, rows)) in enumerate(hists.items()):
        style = _style(by, g, i)
        total = vals.sum()
        label = "%s (%s cand.)" % (g, format(rows, ",")) if weight in ("shape", "count") else \
            "%s (%.3g)" % (g, total)
        if stack and g == "data":                     # data: points on top of the stack, never stacked
            ax.errorbar(centers, vals, yerr=np.sqrt(sumw2), fmt="o", color="black", markersize=4, label=label)
            continue
        if stack:
            stacked[g] = sumw2
            ax.stairs(base + vals, bin_edges, baseline=base, fill=True, color=style["color"], alpha=0.8, label=label)
            base = base + vals
            continue
        ax.stairs(vals, bin_edges, label=label, color=style["color"], linestyle=style.get("linestyle", "-"),
                  linewidth=style.get("linewidth", 1.8))
        if errors:
            ax.errorbar(centers, vals, yerr=np.sqrt(sumw2), fmt="none", ecolor=style["color"], alpha=0.5,
                        linewidth=1)
    if stack and errors and stacked:
        ax.errorbar(centers, base, yerr=np.sqrt(sum(stacked.values())), fmt="none", ecolor="black", alpha=0.6,
                    linewidth=1)


def before_after(df, feature, cut, by="label", weight="shape", groups=None, bins=NBINS, range=None, log_x=None,
                 log_y=True, select=None, title=None):
    """Two panels with the same bins: `feature` by `by` without and with `cut` (both after `select`).

    Returns the Figure.
    """
    import matplotlib.pyplot as plt

    base = [] if select is None else ([select] if isinstance(select, str) else list(select))
    extra = [] if cut is None else ([cut] if isinstance(cut, str) else list(cut))
    m = cut_mask(df, base)
    bin_edges = edges(df[feature].to_numpy(dtype=np.float64)[m], bins, range, log_x)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=weight == "shape")
    for ax, c, name in ((axes[0], base, "without the cut"), (axes[1], base + extra, "with " + _title(extra))):
        hist(df, feature, by=by, cut=c or None, weight=weight, groups=groups,
             bins=bin_edges if bin_edges is not None else bins, log_x=log_x, log_y=log_y, ax=ax,
             title=name if not base else "%s: %s" % (_title(base), name))
    if title:
        fig.suptitle(title, fontsize="medium")
    fig.tight_layout()
    return fig


def compare_cuts(df, feature, cuts, select=None, weight="count", cumulative=True, bins=NBINS, range=None,
                 log_x=None, log_y=True, errors=True, ax=None, title=None):
    """`feature` for one selection (`select`), one curve with no cut and one after each of `cuts`.

    `cuts`: {name: cut}, applied in order (`cumulative=False`: each alone).
    "count" (default) shows what each cut removes; "shape" compares shapes.
    Returns the Axes.
    """
    import matplotlib.pyplot as plt

    base = cut_mask(df, select)
    x = df[feature].to_numpy(dtype=np.float64)
    bin_edges = edges(x[base], bins, range, log_x)
    if ax is None:
        _, ax = plt.subplots(figsize=(7.5, 5))
    w = weights(df, weight)
    hists, mask = {}, base.copy()
    if bin_edges is not None:
        clipped = np.clip(x, bin_edges[0], bin_edges[-1])
        for name, cut in [("no cut", None)] + list(cuts.items()):
            m = (mask & cut_mask(df, cut)) if cumulative else (base & cut_mask(df, cut))
            if cumulative:
                mask = m
            sel = m & np.isfinite(x)
            vals, _ = np.histogram(clipped[sel], bins=bin_edges, weights=w[sel])
            sumw2, _ = np.histogram(clipped[sel], bins=bin_edges, weights=w[sel] ** 2)
            if weight == "shape" and vals.sum() > 0:
                vals, sumw2 = vals / vals.sum(), sumw2 / vals.sum() ** 2
            hists[("+ " if cumulative and name != "no cut" else "") + name] = (vals, sumw2, int(sel.sum()))
    _draw(ax, hists, bin_edges, None, weight, False, errors)
    if bin_edges is not None and (log_x or (log_x is None and _is_log(bin_edges))):
        ax.set_xscale("log")
    if log_y and any(v.sum() > 0 for v, _, _ in hists.values()):
        ax.set_yscale("log")
    ax.set_xlabel(feature)
    ax.set_ylabel(_ylabel(weight))
    ax.set_title(title if title is not None else (_title(select) if select is not None else "all candidates"),
                 fontsize="small")
    if hists:
        ax.legend(fontsize="x-small")
    return ax


def grid(df, features, by="label", cut=None, weight="shape", ncols=3, **kwargs):
    """`hist` of each feature on one figure. Returns the Figure."""
    import matplotlib.pyplot as plt

    nrows = max(1, -(-len(features) // ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 4 * nrows), squeeze=False)
    for ax, feature in zip(axes.flat, features):
        hist(df, feature, by=by, cut=cut, weight=weight, ax=ax, title=feature if cut is None else None, **kwargs)
    for ax in list(axes.flat)[len(features):]:
        ax.set_visible(False)
    fig.tight_layout()
    return fig


def show(fig, directory=None, name=None):
    """Save `fig` (if `directory`), display it and close it; returns the saved path."""
    import matplotlib.pyplot as plt

    path = save(fig, directory, name) if name else None
    plt.show()
    plt.close(fig)
    return path


def save(fig, directory, name):
    """Save `fig` as <directory>/<name>.png (nothing if `directory` is None); returns the path."""
    if not directory:
        return None
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, "%s.png" % name.replace("/", "_").replace(" ", "_"))
    fig.savefig(path, bbox_inches="tight", dpi=110)
    return path
