"""Examine the training / validation datasets (train.parquet, validation.parquet).

Writes into ``<outdir>``:

    report.md                 composition tables and the per-feature table
    features.csv              per feature and pair-type group: NaN fraction per class,
                              weighted mean per class, single-feature ROC AUC
                              (signal vs background; train split, or both splits
                              if train lacks a class: column auc_on), and the
                              weighted Kolmogorov-Smirnov distance between train and
                              validation per class
    plots/<group>/<feature>.png   signal vs background, train (solid) and
                              validation (dashed), normalised with train_weight
    plots/<group>/correlation_<class>.png   correlation matrix of the top features

``group`` is ``all`` or a pair type (pat_pat, pat_dsa, dsa_dsa).

Features: every numeric column except bookkeeping, weights and truth
(``EXCLUDE``), unless a list is given. The AUC is a quick ranking of single
variables, not a tagger: 0.5 is no separation, it is reported as max(AUC, 1-AUC).

Memory: ``run`` holds the bookkeeping columns (``META``) and reads the features
one at a time (``Dataset``), never the whole dataset; at most the ``top_corr``
features of one pair-type group are held together, for its correlation plots.
"""

import fnmatch
import os

import numpy as np

from .candidates import PAIR_NAMES

EXCLUDE = (
    "run", "luminosityBlock", "event", "split_u", "cand_index", "pair_type", "target", "from_signal_sample",
    "label_code", "weight", "xsec_weight", "sample_weight", "train_weight",
    "gen_*", "mu?_gen_*", "*Idx*", "mu?_idx", "mu?_kind", "isDSAMuon?", "isValid", "mu?_muonMatch?idx",
    "HLT_*", "n*Vertex", "dcax", "dcay", "dcaz", "vx", "vy", "vz", "t", "tErr",
)
CLASS_STYLE = {
    1: {"label": "signal", "color": "#2a78d6"},
    0: {"label": "background", "color": "#eb6834"},
}
GROUPS = {"all": None} | {name: t for t, name in PAIR_NAMES.items()}
META = ("split", "target", "pair_type", "train_weight", "sample", "label")   # held in memory by run
TEXT_META = ("split", "sample", "label")                                     # read as categoricals


class Dataset:
    """train.parquet then validation.parquet, read a few columns at a time.

    ``types``: {column: Arrow type}, in file order. ``frame(columns)``: those
    columns as one pandas frame; ``values(column)``: one column as float64
    (NaN for nulls). A file with no rows is left out (it can have other types,
    e.g. null), unless every file is empty.
    """

    def __init__(self, directory):
        import pyarrow as pa
        import pyarrow.parquet as pq

        paths = [p for p in (os.path.join(directory, "%s.parquet" % s) for s in ("train", "validation"))
                 if os.path.exists(p)]
        if not paths:
            raise FileNotFoundError("no train.parquet / validation.parquet in %s" % directory)
        files = [pq.ParquetFile(p) for p in paths]
        keep = [i for i, f in enumerate(files) if f.metadata.num_rows] or [0]
        self.paths = [paths[i] for i in keep]
        self.files = [files[i] for i in keep]
        self.num_rows = sum(f.metadata.num_rows for f in self.files)
        self.types = {}
        for f in self.files:
            for field in f.schema_arrow:
                if pa.types.is_null(self.types.get(field.name, pa.null())):
                    self.types[field.name] = field.type

    def _check(self, columns):
        unknown = [c for c in columns if c not in self.types]
        if unknown:
            raise KeyError("no column(s) %s in %s" % (", ".join(unknown), os.path.dirname(self.paths[0])))

    def frame(self, columns=None, categories=()):
        """`columns` (default: all) as one frame, read as one Arrow table and converted in place.

        `categories`: string columns to read as pandas categoricals (categories
        sorted, so groupby orders them as it would the strings).
        """
        import pyarrow as pa
        import pyarrow.parquet as pq

        columns = list(self.types) if columns is None else list(columns)
        self._check(columns)
        tables = []
        for path, f in zip(self.paths, self.files):
            names = f.schema_arrow.names
            text = [c for c in categories if c in columns and c in names
                    and (pa.types.is_string(f.schema_arrow.field(c).type)
                         or pa.types.is_large_string(f.schema_arrow.field(c).type))]
            tables.append(pq.read_table(path, columns=[c for c in columns if c in names], read_dictionary=text))
        try:
            table = pa.concat_tables(tables, promote_options="default")
        except TypeError:                                          # pyarrow < 14
            table = pa.concat_tables(tables, promote=True)
        del tables
        df = table.to_pandas(split_blocks=True, self_destruct=True)
        for c in categories:
            if c in df.columns and hasattr(df[c], "cat"):
                df[c] = df[c].cat.set_categories(sorted(df[c].cat.categories))
        return df

    def values(self, column):
        """One column as a float64 array over all rows (NaN for nulls)."""
        import pyarrow as pa

        self._check([column])
        parts = []
        for f in self.files:
            if column not in f.schema_arrow.names:
                parts.append(np.full(f.metadata.num_rows, np.nan))
                continue
            data = f.read(columns=[column]).column(0).cast(pa.float64(), safe=False)
            parts += [chunk.to_numpy(zero_copy_only=False) for chunk in data.chunks]
        return np.concatenate(parts) if parts else np.zeros(0)


def load(directory, columns=None, categories=()):
    """train.parquet then validation.parquet as one frame (``Dataset.frame``).

    All columns take about the dataset's size in memory (~4 GB for 1.6M
    candidates); pass `columns` to read only some.
    """
    return Dataset(directory).frame(columns, categories)


def _numeric(arrow_type):
    import pyarrow as pa

    return pa.types.is_integer(arrow_type) or pa.types.is_floating(arrow_type) or pa.types.is_boolean(arrow_type)


def default_features(columns):
    """The numeric columns not in ``EXCLUDE``: of a frame, or of {column: Arrow type} (``Dataset.types``)."""
    if hasattr(columns, "dtypes"):
        numeric = [c for c in columns.columns
                   if np.issubdtype(columns[c].dtype, np.number) or columns[c].dtype == bool]
    else:
        numeric = [c for c, t in columns.items() if _numeric(t)]
    return [c for c in numeric if not any(fnmatch.fnmatchcase(c, pat) for pat in EXCLUDE)]


# ------------------------------------------------------------- statistics --

def weighted_auc(x_sig, w_sig, x_bkg, w_bkg):
    """P(x_sig > x_bkg) with weights (ties count 1/2); NaN if a class is empty."""
    x_sig, x_bkg = np.asarray(x_sig, dtype=np.float64), np.asarray(x_bkg, dtype=np.float64)
    w_sig, w_bkg = np.asarray(w_sig, dtype=np.float64), np.asarray(w_bkg, dtype=np.float64)
    ws, wb = w_sig.sum(), w_bkg.sum()
    if len(x_sig) == 0 or len(x_bkg) == 0 or ws <= 0 or wb <= 0:
        return np.nan
    values, inv = np.unique(np.concatenate([x_sig, x_bkg]), return_inverse=True)
    sig_w = np.bincount(inv[:len(x_sig)], weights=w_sig, minlength=len(values))
    bkg_w = np.bincount(inv[len(x_sig):], weights=w_bkg, minlength=len(values))
    bkg_below = np.cumsum(bkg_w) - bkg_w
    return float(np.sum(sig_w * (bkg_below + 0.5 * bkg_w)) / (ws * wb))


def weighted_ks(x1, w1, x2, w2):
    """Max distance between the weighted ECDFs of two samples; NaN if one is empty."""
    x1, x2 = np.asarray(x1, dtype=np.float64), np.asarray(x2, dtype=np.float64)
    w1, w2 = np.asarray(w1, dtype=np.float64), np.asarray(w2, dtype=np.float64)
    if len(x1) == 0 or len(x2) == 0 or w1.sum() <= 0 or w2.sum() <= 0:
        return np.nan
    values, inv = np.unique(np.concatenate([x1, x2]), return_inverse=True)
    c1 = np.cumsum(np.bincount(inv[:len(x1)], weights=w1, minlength=len(values))) / w1.sum()
    c2 = np.cumsum(np.bincount(inv[len(x1):], weights=w2, minlength=len(values))) / w2.sum()
    return float(np.max(np.abs(c1 - c2)))


def weighted_mean(x, w):
    return float(np.sum(x * w) / np.sum(w)) if len(x) and np.sum(w) > 0 else np.nan


def group_masks(df, groups=None):
    """{group: rows of `df` in it (None: all rows)}, for the non-empty groups among `groups` (default all)."""
    pair_type = df["pair_type"].to_numpy()
    out = {}
    for group, ptype in GROUPS.items():
        if groups is not None and group not in groups:
            continue
        mask = None if ptype is None else pair_type == ptype
        if len(df) and (mask is None or mask.any()):
            out[group] = mask
    return out


def feature_table(df, features, weight="train_weight", values=None, groups=None):
    """One row per (group, feature) with NaN fractions, means, AUC and KS, group by group.

    `df` needs split, target, pair_type and `weight`. `values(feature)` gives
    the feature's values for the rows of `df` (default: ``df[feature]``); each
    feature is read once, for all groups.
    """
    values = values or (lambda feat: df[feat].to_numpy(dtype=np.float64))
    tr_all = (df["split"] == "train").to_numpy()
    target_all = df["target"].to_numpy()
    w_all = df[weight].to_numpy(dtype=np.float64)
    prepared = []
    for group, mask in group_masks(df, groups).items():
        tr, target, w = (a if mask is None else a[mask] for a in (tr_all, target_all, w_all))
        # AUC on the train split; on both splits if train lacks a class
        on_train = (target[tr] == 1).any() and (target[tr] == 0).any()
        use = tr if on_train else np.ones(len(tr), dtype=bool)
        prepared.append((group, mask, tr, target, w, use, "train" if on_train else "all"))
    rows = {}
    for feat in features:
        x_all = values(feat)
        for group, mask, tr, target, w, use, auc_on in prepared:
            x = x_all if mask is None else x_all[mask]
            fin = np.isfinite(x)
            row = {"group": group, "feature": feat}
            for cls, name in ((1, "sig"), (0, "bkg")):
                m = target == cls
                row["nan_frac_" + name] = float(1 - fin[m].mean()) if m.any() else np.nan
                mm = m & tr & fin
                row["mean_" + name] = weighted_mean(x[mm], w[mm])
                row["ks_train_val_" + name] = weighted_ks(x[m & tr & fin], w[m & tr & fin],
                                                          x[m & ~tr & fin], w[m & ~tr & fin])
            s, b = (target == 1) & use & fin, (target == 0) & use & fin
            auc = weighted_auc(x[s], w[s], x[b], w[b])
            row["auc"] = max(auc, 1 - auc) if np.isfinite(auc) else np.nan
            row["auc_on"] = auc_on
            rows[group, feat] = row
    return [rows[group, feat] for group, *_ in prepared for feat in features]


# ------------------------------------------------------------------ plots --

def _binning(values, nbins=50):
    """(edges, log_x) from the 0.5-99.5% range; integer features get unit bins."""
    v = values[np.isfinite(values)]
    if not len(v):
        return None, False
    lo, hi = np.quantile(v, [0.005, 0.995])
    uniq = np.unique(v)
    if len(uniq) <= 30 and np.allclose(uniq, np.round(uniq)):
        return np.arange(uniq.min() - 0.5, uniq.max() + 1.5), False
    if hi <= lo:
        return np.linspace(lo - 0.5, hi + 0.5, nbins + 1), False
    if lo > 0 and hi / lo > 1e3:
        return np.geomspace(lo, hi, nbins + 1), True
    return np.linspace(lo, hi, nbins + 1), False


def feature_plot(df, feature, path, weight="train_weight", title=None, values=None):
    """Signal vs background of `feature`, train and validation; `values`: its values for the rows of `df`."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import mplhep as hep

    x = df[feature].to_numpy(dtype=np.float64) if values is None else np.asarray(values, dtype=np.float64)
    edges, log_x = _binning(x)
    if edges is None:
        return None
    w = df[weight].to_numpy(dtype=np.float64)
    target = df["target"].to_numpy()
    hep.style.use("CMS")
    fig, ax = plt.subplots(figsize=(10, 8))
    drawn = 0
    for cls in (1, 0):
        for sp, ls in (("train", "-"), ("validation", (0, (4, 2)))):
            m = (target == cls) & (df["split"] == sp).to_numpy() & np.isfinite(x)
            if not m.any() or w[m].sum() <= 0:
                continue
            vals, _ = np.histogram(np.clip(x[m], edges[0], edges[-1]), bins=edges, weights=w[m])
            sumw2, _ = np.histogram(np.clip(x[m], edges[0], edges[-1]), bins=edges, weights=w[m] ** 2)
            tot = vals.sum()
            if tot <= 0:
                continue
            hep.histplot(vals / tot, edges, yerr=np.sqrt(sumw2) / tot, ax=ax, histtype="step", linestyle=ls,
                         linewidth=2.2 if sp == "train" else 1.6, color=CLASS_STYLE[cls]["color"],
                         label="%s, %s" % (CLASS_STYLE[cls]["label"], sp))
            drawn += 1
    if not drawn:
        plt.close(fig)
        return None
    if log_x:
        ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(feature)
    ax.set_ylabel("fraction per bin (train_weight)")
    ax.legend(title=title, fontsize="small", title_fontsize="small")
    hep.cms.label(text="Private Work", data=False, rlabel="(13 TeV)", ax=ax)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def weighted_correlation(x, w, min_rows=3):
    """Pairwise-complete weighted Pearson correlation matrix of the columns of x.

    Each pair uses the rows where both columns are finite (Muon-only and
    DSA-only leg variables are NaN on the other leg type); NaN with fewer than
    `min_rows` such rows or zero variance.
    """
    x = np.asarray(x, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    n = x.shape[1]
    corr = np.full((n, n), np.nan)
    fin = np.isfinite(x) & (w > 0)[:, None]
    for i in range(n):
        for j in range(i, n):
            ok = fin[:, i] & fin[:, j]
            if ok.sum() < min_rows:
                continue
            a, b, ww = x[ok, i], x[ok, j], w[ok]
            da, db = a - np.average(a, weights=ww), b - np.average(b, weights=ww)
            va, vb = np.sum(ww * da * da), np.sum(ww * db * db)
            if va > 0 and vb > 0:
                corr[i, j] = corr[j, i] = np.sum(ww * da * db) / np.sqrt(va * vb)
    return corr


def correlation_plot(df, features, path, weight="train_weight", title=None, matrix=None):
    """Weighted Pearson correlation of `features` (pairwise-complete rows).

    `matrix`: their values for the rows of `df`, one column per feature
    (default: ``df[features]``).
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if len(features) < 2 or len(df) < 3:
        return None
    x = df[features].to_numpy(dtype=np.float64) if matrix is None else matrix
    corr = weighted_correlation(x, df[weight].to_numpy(dtype=np.float64))
    if not np.isfinite(corr).any():
        return None
    fig, ax = plt.subplots(figsize=(1 + 0.45 * len(features), 1 + 0.45 * len(features)))
    im = ax.imshow(corr, vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set_xticks(range(len(features)))
    ax.set_xticklabels(features, rotation=90, fontsize=8)
    ax.set_yticks(range(len(features)))
    ax.set_yticklabels(features, fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="weighted correlation")
    if title:
        ax.set_title(title, fontsize=10)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


# ----------------------------------------------------------------- report --

def composition(df):
    """Rows and train_weight per split x class x pair type, and per sample x label."""
    by_type =(df.groupby(["split", "target", "pair_type"], observed=True)
                 .agg(rows=("train_weight", "size"), train_weight=("train_weight", "sum")).reset_index())
    by_type["pair_type"] = by_type["pair_type"].map(PAIR_NAMES)
    by_sample = (df.groupby(["sample", "label", "split"], observed=True)
                   .agg(rows=("train_weight", "size"), train_weight=("train_weight", "sum")).reset_index())
    return by_type, by_sample


def run(directory, outdir=None, features=None, groups=None, plots=True, top_corr=20, plot_top=40, log=print):
    """Everything above; returns the feature table rows.

    Plots: every feature in an explicit `features` list; otherwise the
    `plot_top` features per group with the highest single-feature AUC
    (plot_top=None: all). The tables always cover every feature.
    """
    explicit = features is not None
    import csv

    from .plotting import markdown_table

    outdir = outdir or os.path.join(directory, "examine")
    data = Dataset(directory)
    meta = data.frame(META, categories=TEXT_META)
    features = features or default_features(data.types)
    groups = groups or list(GROUPS)
    rows = feature_table(meta, features, values=data.values, groups=groups)
    os.makedirs(outdir, exist_ok=True)
    header = ["group", "feature", "auc", "auc_on", "nan_frac_sig", "nan_frac_bkg", "mean_sig", "mean_bkg",
              "ks_train_val_sig", "ks_train_val_bkg"]
    with open(os.path.join(outdir, "features.csv"), "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=header, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    written = []
    if plots:
        masks = group_masks(meta, groups)
        subs = {group: meta if mask is None else meta[mask] for group, mask in masks.items()}
        to_plot, tops = {}, {}
        for group in masks:
            ranked = sorted((r for r in rows if r["group"] == group and np.isfinite(r["auc"])),
                            key=lambda r: -r["auc"])
            for feat in features if (explicit or plot_top is None) else [r["feature"] for r in ranked[:plot_top]]:
                to_plot.setdefault(feat, []).append(group)
            tops[group] = [r["feature"] for r in ranked[:top_corr]]
        for feat, plot_groups in to_plot.items():                  # each feature read once
            x = data.values(feat)
            for group in plot_groups:
                mask = masks[group]
                p = feature_plot(subs[group], feat, os.path.join(outdir, "plots", group, "%s.png" % feat),
                                 title="%s candidates" % group, values=x if mask is None else x[mask])
                if p:
                    written.append(p)
        for group, mask in masks.items():
            sub, top = subs[group], tops[group]
            if len(top) < 2:
                continue
            train, target = (sub["split"] == "train").to_numpy(), sub["target"].to_numpy()
            select = {cls: train & (target == cls) for cls in (1, 0)}
            matrix = {cls: np.empty((int(sel.sum()), len(top))) for cls, sel in select.items()}
            for j, feat in enumerate(top):
                x = data.values(feat)
                x = x if mask is None else x[mask]
                for cls, sel in select.items():
                    matrix[cls][:, j] = x[sel]
            for cls, name in ((1, "signal"), (0, "background")):
                p = correlation_plot(sub[select[cls]], top,
                                     os.path.join(outdir, "plots", group, "correlation_%s.png" % name),
                                     title="%s, %s (train)" % (group, name), matrix=matrix[cls])
                if p:
                    written.append(p)
            del matrix

    by_type, by_sample = composition(meta)
    lines = ["# Dataset examination", "", "Input: `%s`. %d candidates, %d features examined." % (
        directory, len(meta), len(features)), "",
        "## Composition by split, class and pair type", "",
        markdown_table(list(by_type.columns), by_type.to_dict("records")), "",
        "## Composition by sample and truth label", "",
        markdown_table(list(by_sample.columns), by_sample.to_dict("records")), ""]
    for group in groups:
        ranked = sorted((r for r in rows if r["group"] == group), key=lambda r: -(r["auc"] if np.isfinite(r["auc"])
                                                                                  else -1))
        if not ranked:
            continue
        lines += ["## Features, %s candidates (ranked by single-feature AUC)" % group, "",
                  markdown_table(header[1:], ranked), ""]
    with open(os.path.join(outdir, "report.md"), "w") as handle:
        handle.write("\n".join(lines) + "\n")
    log("wrote %s, features.csv and %d plots" % (os.path.join(outdir, "report.md"), len(written)))
    return rows
