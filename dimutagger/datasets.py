"""Per-candidate skims -> training and validation datasets.

Input: ``summary.json`` written next to ``hists.coffea`` by scripts/run.py
(per-dataset metadata, genWeight sums and skim files). Output, in one
directory::

    train.parquet, validation.parquet   one row per candidate, all skim columns plus
                                        target, split, xsec_weight, sample_weight,
                                        train_weight
    manifest.json, manifest.md          inputs, config, counts and weight sums

Per dataset (SIDM sample):

1. Read its skim files; apply ``dataset.preselection`` (pandas query strings).
2. Target: in ``signal`` datasets, labels in ``signal_labels`` -> 1 and labels
   in ``signal_sample_negatives`` -> 0 (the rest are dropped); in
   ``background_roles`` datasets every candidate -> 0. Data is never used.
3. Split by event: ``split_u < split.validation_fraction`` -> validation, else
   train (all candidates of an event share split_u).
4. Weights:
   - ``weight``: genWeight (from the skim)
   - ``xsec_weight``: lumi * xs / sumw * genWeight, NaN without a cross section
   - ``sample_weight``: genWeight / its sum over the dataset's rows of the same
     target and split (each dataset sums to 1)
   - ``train_weight``: the default training weight from ``dataset.weights``
     (see config.yaml), with each class summing to 1 per split when
     ``balance_classes``.
"""

import fnmatch
import glob
import json
import os
import subprocess
import time

import numpy as np

from . import storage
from .config import REPO_DIR

SPLITS = ("train", "validation")


def load_summary(path):
    with open(path) as handle:
        return json.load(handle)


def skim_files(summary, name, skim_dir=None):
    """Skim files of a dataset: from the summary, or every parquet under skim_dir/<name>/."""
    if skim_dir:
        return sorted(glob.glob(os.path.join(skim_dir, name, "**", "*.parquet"), recursive=True))
    return list(summary["datasets"][name]["skim_files"])


def read_parquet(files, columns=None, storage_options=None, token=None):
    """Concatenated skim files (None if all are empty); `token`: EOS token for root:// files."""
    import pandas as pd

    frames = [storage.read_parquet(f, columns=columns, storage_options=storage_options, token=token) for f in files]
    frames = [f for f in frames if len(f)]
    if not frames:
        return None
    return pd.concat(frames, ignore_index=True)


def _group_norm(df, mask, keys):
    """genWeight / sum(genWeight) within groups of `keys`, for rows in mask (NaN elsewhere)."""
    out = np.full(len(df), np.nan)
    sub = df.loc[mask, keys + ["weight"]]
    if len(sub):
        sums = sub.groupby(keys)["weight"].transform("sum").to_numpy()
        vals = sub["weight"].to_numpy(dtype=np.float64)
        out[np.asarray(mask)] = np.where(sums != 0, vals / np.where(sums != 0, sums, 1), 0.0)
    return out


def _downsample(df, max_rows, seed, name):
    """Keep at most max_rows rows per split (reproducible); rescale weights to the same totals."""
    import zlib

    keep = np.ones(len(df), dtype=bool)
    rng = np.random.default_rng([int(seed) & 0xFFFFFFFF, zlib.crc32(name.encode())])
    order = rng.random(len(df))
    scale = np.ones(len(df))
    for split in SPLITS:
        idx = np.nonzero((df["split"] == split).to_numpy())[0]
        if len(idx) <= max_rows:
            continue
        chosen = idx[np.argsort(order[idx])[:max_rows]]
        drop = np.setdiff1d(idx, chosen)
        keep[drop] = False
        w = df["weight"].to_numpy(dtype=np.float64)
        before, after = w[idx].sum(), w[chosen].sum()
        scale[chosen] = before / after if after != 0 else 1.0
    return keep, scale


def select_dataset(df, meta, sumw, cfg):
    """Target, split and per-dataset weights for one dataset's candidates.

    Returns (frame with new columns, counts dict). Rows not used are dropped.
    """
    counts = {"skim_rows": len(df)}
    df, counts["after_preselection"] = _select_rows(df, meta, sumw, cfg)
    if df is None:
        return None, dict(counts, used=0)
    _, df, more = _dataset_weights(df, meta, cfg)
    counts.update(more)
    return df, counts


def _select_rows(df, meta, sumw, cfg):
    """Preselection, target, split and xsec_weight: every step is per row, so `df` can be any part of a
    dataset's skims (one file). Returns (frame or None if the role is not used, rows after the preselection)."""
    ds = cfg["dataset"]
    for expr in ds["preselection"]:
        df = df.query(expr)
    after_preselection = len(df)
    role = meta.get("role")
    label = df["label"].astype(str)
    if role == "signal":
        sig = label.isin(ds["signal_labels"])
        neg = label.isin(ds["signal_sample_negatives"])
        df = df[sig | neg].copy()
        df["target"] = np.where(sig[sig | neg], 1, 0).astype(np.int8)
        df["from_signal_sample"] = np.int8(1)
    elif role in ds["background_roles"]:
        df = df.copy()
        df["target"] = np.int8(0)
        df["from_signal_sample"] = np.int8(0)
    else:
        return None, after_preselection
    frac = float(cfg["split"]["validation_fraction"])
    df["split"] = np.where(df["split_u"].to_numpy() < frac, "validation", "train")
    xs, lumi = meta.get("xs_pb"), meta.get("lumi_pb")
    if xs is not None and lumi and sumw > 0:
        df["xsec_weight"] = df["weight"].to_numpy(dtype=np.float64) * float(xs) * float(lumi) / sumw
    else:
        df["xsec_weight"] = np.nan
    return df, after_preselection


def _dataset_weights(df, meta, cfg):
    """Downsampling and sample_weight: they need all of a dataset's selected rows (only the columns
    split, target, weight and xsec_weight are used).

    Returns (keep mask over `df`, kept rows with weights rescaled and sample_weight, counts dict).
    """
    ds = cfg["dataset"]
    counts = {}
    keep = np.ones(len(df), dtype=bool)
    if meta.get("role") != "signal" and ds["max_background_rows_per_dataset"]:
        keep, scale = _downsample(df, int(ds["max_background_rows_per_dataset"]), cfg["split"]["seed"],
                                  meta.get("sample", ""))
        counts["downsampled_away"] = int((~keep).sum())
        df = df[keep].copy()
        for col in ("weight", "xsec_weight"):
            df[col] = df[col].to_numpy(dtype=np.float64) * scale[keep]
    else:
        df = df.copy()
    df["sample_weight"] = _group_norm(df, np.ones(len(df), dtype=bool), ["target", "split"])
    counts["used"] = len(df)
    return keep, df, counts


def train_weights(df, cfg):
    """Default training weight (see config.yaml dataset.weights)."""
    return _train_weights(df, cfg)[0]


def _train_weights(df, cfg):
    """(training weights, background reweighting report or None)."""
    w = cfg["dataset"]["weights"]
    out = np.zeros(len(df))
    target = df["target"].to_numpy()
    from_sig = df["from_signal_sample"].to_numpy() == 1
    gen_w = df["weight"].to_numpy(dtype=np.float64)
    sample_w = df["sample_weight"].to_numpy(dtype=np.float64)

    def mode_weight(mode, mask):
        if mode == "equal":
            return sample_w[mask]
        if mode == "xsec":
            return np.nan_to_num(df["xsec_weight"].to_numpy(dtype=np.float64)[mask], nan=0.0)
        return gen_w[mask]

    sig = target == 1
    out[sig] = mode_weight(w["signal"], sig)
    bkg_phys = (target == 0) & ~from_sig
    out[bkg_phys] = mode_weight(w["background"], bkg_phys)
    neg = (target == 0) & from_sig
    out[neg] = mode_weight("equal" if w["signal"] == "equal" else "unit", neg)

    report = None
    rw = w.get("reweight") or {}
    if rw.get("variable"):
        out, report = reweight_background(df, out, sig, {"background samples": bkg_phys, "signal-sample negatives": neg},
                                          rw)

    split = df["split"].to_numpy()
    frac = float(w["signal_sample_negatives_fraction"])
    for s in SPLITS:
        in_s = split == s
        phys, negs = bkg_phys & in_s, neg & in_s
        tot_phys, tot_neg = out[phys].sum(), out[negs].sum()
        if tot_neg > 0 and tot_phys > 0:
            out[negs] *= frac * tot_phys / ((1.0 - frac) * tot_neg)
        if w["balance_classes"]:
            for cls in (sig & in_s, (target == 0) & in_s):
                tot = out[cls].sum()
                if tot != 0:
                    out[cls] /= tot
    return out, report


# Same as candidates.PAIR_NAMES (not imported: candidates needs awkward, this module only pandas).
_PAIR_NAMES = {0: "pat_pat", 1: "pat_dsa", 2: "dsa_dsa"}


def reweight_background(df, weights, sig, groups, rw):
    """Scale background weights so the background's distribution of one column matches the signal's.

    `groups`: {name: mask} of background rows, each reweighted on its own and
    keeping its total weight per split (and pair type, if ``per_pair_type``),
    so shares between groups and pair types are unchanged. Per bin, the factor
    is (signal fraction) / (background fraction), from weighted histograms of
    the train split; both splits get the same factors, so the validation split
    shows how well they carry over. Bins without signal get factor 0; factors
    above ``max_factor`` are capped. Values outside the bins count in the end
    bins; rows where the column is NaN keep their weight.

    Returns (new weights, report: one dict per pair type and group).
    """
    var = rw["variable"]
    if var not in df:
        raise ValueError("dataset.weights.reweight.variable %r is not a skim column" % var)
    x = df[var].to_numpy(dtype=np.float64)
    finite = np.isfinite(x)
    split = df["split"].to_numpy()
    train = split == "train"
    ptype = df["pair_type"].to_numpy()
    if rw.get("per_pair_type", True):
        pairs = {_PAIR_NAMES.get(int(t), str(t)): ptype == t for t in np.unique(ptype)}
    else:
        pairs = {"all": np.ones(len(df), dtype=bool)}
    any_bkg = np.zeros(len(df), dtype=bool)
    for mask in groups.values():
        any_bkg |= mask
    cap = rw.get("max_factor")
    out = np.asarray(weights, dtype=np.float64).copy()
    report = []
    for pname, in_p in pairs.items():
        s_rows = sig & train & in_p & finite
        s_tot = out[s_rows].sum()
        if s_tot <= 0:
            report.append({"pair_type": pname, "skipped": "no signal in the train split"})
            continue
        edges = _reweight_edges(x[(sig | any_bkg) & train & in_p & finite], rw.get("bins", 20))
        s_frac = _hist(x[s_rows], out[s_rows], edges) / s_tot
        for gname, g in groups.items():
            b_rows = g & train & in_p & finite
            b_hist = _hist(x[b_rows], out[b_rows], edges)
            if not b_rows.any() or b_hist.sum() <= 0:
                continue
            b_frac = b_hist / b_hist.sum()
            factor = np.where(b_frac > 0, s_frac / np.where(b_frac > 0, b_frac, 1.0), 0.0)
            capped = (factor > cap) if cap else np.zeros(len(factor), dtype=bool)
            if cap:
                factor = np.minimum(factor, cap)
            totals = {s: out[g & in_p & (split == s)].sum() for s in SPLITS}
            n_eff_before = _n_eff(out[b_rows])
            apply = g & in_p & finite
            out[apply] *= factor[_bin_index(x[apply], edges)]
            for s in SPLITS:
                rows = g & in_p & (split == s)
                tot = out[rows].sum()
                if tot > 0 and totals[s] > 0:
                    out[rows] *= totals[s] / tot
            report.append({
                "pair_type": pname, "group": gname, "bins": len(edges) - 1,
                "edges": [float(edges[0]), float(edges[-1])],
                "max_factor": float(np.max(np.where(b_frac > 0, s_frac / np.where(b_frac > 0, b_frac, 1.0), 0.0))),
                "weight_in_capped_bins": float(b_frac[capped].sum()),
                "weight_in_bins_without_signal": float(b_frac[(s_frac == 0) & (b_frac > 0)].sum()),
                "signal_in_bins_without_background": float(s_frac[b_frac <= 0].sum()),
                "effective_rows_before": n_eff_before, "effective_rows_after": _n_eff(out[b_rows]),
            })
    return out, report


def _reweight_edges(values, bins):
    """Bin edges: `bins` if a sequence, else `bins` bins over the 0.5-99.5% range (log-spaced if positive
    and spanning a factor of 10 or more)."""
    if np.ndim(bins):
        return np.asarray(bins, dtype=np.float64)
    lo, hi = np.quantile(values, [0.005, 0.995]) if len(values) else (0.0, 1.0)
    if hi <= lo:
        lo, hi = lo - 0.5, hi + 0.5
    if lo > 0 and hi / lo >= 10:
        return np.geomspace(lo, hi, int(bins) + 1)
    return np.linspace(lo, hi, int(bins) + 1)


def _bin_index(x, edges):
    return np.clip(np.searchsorted(edges, x, side="right") - 1, 0, len(edges) - 2)


def _hist(x, w, edges):
    out = np.zeros(len(edges) - 1)
    np.add.at(out, _bin_index(x, edges), w)
    return out


def _n_eff(w):
    """Effective number of rows, (sum w)^2 / sum w^2."""
    w = np.asarray(w, dtype=np.float64)
    s2 = (w ** 2).sum()
    return float(w.sum() ** 2 / s2) if s2 > 0 else 0.0


def build(summary, cfg, outdir, skim_dir=None, datasets=None, columns=None, storage_options=None, token_file=None,
          log=print):
    """Build train/validation parquet files; returns the manifest dict.

    `token_file`: file holding the EOS token for skims on a root:// EOS area
    (default ``cfg["skim"]["token_file"]``; not used with `skim_dir`).

    Memory stays small whatever the size of the skims: they are read one file
    at a time, the selected rows go to temporary files in ``<outdir>/.parts``,
    and only the columns the weights need (LIGHT_COLUMNS) are kept for all
    rows. The outputs are then written from the temporary files, one at a time.
    """
    import shutil

    token_file = token_file if token_file is not None else cfg["skim"].get("token_file")
    token = storage.read_token(token_file) if (token_file and not skim_dir) else None

    names = sorted(summary["datasets"])
    if datasets:
        names = [n for n in names if any(fnmatch.fnmatchcase(n, p) for p in datasets)]
    os.makedirs(outdir, exist_ok=True)
    tmp = os.path.join(outdir, ".parts")
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    try:
        parts, keep, full, per_dataset = _select_all(summary, names, cfg, tmp, skim_dir, columns, storage_options,
                                                     token, log)
        full["train_weight"], reweight = _train_weights(full, cfg)
        for r in reweight or []:
            if "skipped" in r:
                log("  reweighting %s: skipped, %s" % (r["pair_type"], r["skipped"]))
            else:
                log("  reweighting %-8s %-24s effective rows %9.0f -> %9.0f, max factor %.3g" % (
                    r["pair_type"], r["group"], r["effective_rows_before"], r["effective_rows_after"],
                    r["max_factor"]))
        outputs = _write_splits(parts, keep, full, outdir)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    log("  peak memory of this Python process so far: %.2f GB" % _peak_memory_gb())
    manifest = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dimutagger_commit": git_commit(REPO_DIR),
        "inputs": {"tag": summary.get("tag"), "skim_dir": skim_dir, "versions": summary.get("versions"),
                   "skim_preselection": skim_preselection(summary)},
        "config": {"dataset": cfg["dataset"], "split": cfg["split"]},
        "outputs": outputs,
        "datasets": per_dataset,
        "counts": counts_table(full),
        "effective_rows": effective_rows(full),
        "reweight": reweight,
    }
    with open(os.path.join(outdir, "manifest.json"), "w") as handle:
        json.dump(manifest, handle, indent=1, sort_keys=True, default=str)
    with open(os.path.join(outdir, "manifest.md"), "w") as handle:
        handle.write(manifest_markdown(manifest))
    return manifest


# Columns kept in memory for every selected row: what the weights, counts_table and effective_rows use.
LIGHT_COLUMNS = ("split", "target", "from_signal_sample", "pair_type", "sample", "label", "weight", "xsec_weight")
ROW_GROUP_ROWS = 100_000       # rows per parquet row group in train/validation.parquet


def _select_all(summary, names, cfg, tmp, skim_dir, columns, storage_options, token, log):
    """Read and select every dataset, one skim file at a time.

    Returns (parts, keep, full, per_dataset): the temporary parquet files of
    selected rows, in order; a mask over all their rows (False: downsampled
    away); the light columns of the kept rows, with sample_weight and the
    rescaled weights; per-dataset counts for the manifest.
    """
    import pandas as pd

    variable = (cfg["dataset"]["weights"].get("reweight") or {}).get("variable")
    light = list(LIGHT_COLUMNS) + ([variable] if variable and variable not in LIGHT_COLUMNS else [])
    parts, keeps, kept, per_dataset = [], [], [], {}
    for name in names:
        info = summary["datasets"][name]
        meta = info["metadata"]
        files = skim_files(summary, name, skim_dir)
        if meta.get("role") not in ("signal",) + tuple(cfg["dataset"]["background_roles"]):
            per_dataset[name] = {"role": meta.get("role"), "skipped": "role not used for training"}
            continue
        sumw = float(info["sumw"])
        counts = {"skim_rows": 0, "after_preselection": 0}
        pieces = []
        for f in files:
            df = storage.read_parquet(f, columns=columns, storage_options=storage_options, token=token)
            if not len(df):
                continue
            counts["skim_rows"] += len(df)
            if variable and variable not in df:
                raise ValueError("dataset.weights.reweight.variable %r is not a skim column" % variable)
            df, n = _select_rows(df, meta, sumw, cfg)
            counts["after_preselection"] += n
            if df is None or not len(df):
                continue
            path = os.path.join(tmp, "%06d.parquet" % len(parts))
            df.to_parquet(path, index=False)
            parts.append(path)
            pieces.append(df[light])
            del df
        if not counts["skim_rows"]:
            per_dataset[name] = {"role": meta.get("role"), "skipped": "no skim rows", "files": len(files)}
            log("  %-50s no skim rows" % name)
            continue
        rows = pd.concat(pieces, ignore_index=True) if pieces else pd.DataFrame({c: [] for c in light})
        keep, rows, more = _dataset_weights(rows, meta, cfg)
        counts.update(more)
        per_dataset[name] = dict(counts, role=meta.get("role"), files=len(files), sumw=sumw, xs_pb=meta.get("xs_pb"))
        log("  %-50s %8d skim rows -> %8d used" % (name, counts["skim_rows"], counts["used"]))
        if pieces:
            keeps.append(keep)
            kept.append(rows)
    if not parts or not sum(len(k) for k in kept):
        raise RuntimeError("no candidates selected: check the skims, roles and dataset.preselection")
    full = pd.concat(kept, ignore_index=True)
    for col in ("sample", "label"):                     # few distinct values: much less memory
        full[col] = full[col].astype("category")
    return parts, np.concatenate(keeps), full, per_dataset


def _write_splits(parts, keep, full, outdir):
    """train.parquet and validation.parquet from the temporary files, with the weights from `full`."""
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq

    added = [pa.field("sample_weight", pa.float64()), pa.field("train_weight", pa.float64())]
    schema = _unify_schemas([pq.read_schema(p).remove_metadata() for p in parts])
    for field in added:
        schema = schema.append(field) if field.name not in schema.names else schema
    position = np.cumsum(keep) - 1                      # row in `full` of each kept row
    values = {c: full[c].to_numpy(dtype=np.float64) for c in ("weight", "xsec_weight", "sample_weight",
                                                               "train_weight")}
    outputs = {s: os.path.join(outdir, "%s.parquet" % s) for s in SPLITS}
    writers = {s: _SplitWriter(outputs[s], schema) for s in SPLITS}
    try:
        start = 0
        for path in parts:
            df = pd.read_parquet(path)
            stop = start + len(df)
            mask = keep[start:stop]
            df = df[mask].reset_index(drop=True)
            rows = position[start:stop][mask]
            start = stop
            for col, vals in values.items():
                df[col] = vals[rows]
            split = df["split"].to_numpy()
            for s in SPLITS:
                part = df[split == s]
                if len(part):
                    writers[s].add(_conform(pa.Table.from_pandas(part, preserve_index=False), schema))
            del df
    finally:
        for writer in writers.values():
            writer.close()
    return outputs


def _unify_schemas(schemas):
    """One schema for all temporary files (e.g. int32 and int64 -> int64, like pandas.concat)."""
    import pyarrow as pa

    try:
        return pa.unify_schemas(schemas, promote_options="permissive")
    except TypeError:                                   # pyarrow < 14: no type promotion
        return pa.unify_schemas(schemas)


def _conform(table, schema):
    """`table` with the columns and types of `schema` (missing columns as nulls)."""
    import pyarrow as pa

    cols = []
    for field in schema:
        if field.name in table.column_names:
            col = table[field.name]
            cols.append(col if col.type == field.type else col.cast(field.type))
        else:
            cols.append(pa.nulls(len(table), field.type))
    return pa.Table.from_arrays(cols, schema=schema)


class _SplitWriter:
    """Parquet file written in row groups of about ROW_GROUP_ROWS rows."""

    def __init__(self, path, schema):
        import pyarrow.parquet as pq

        self.writer = pq.ParquetWriter(path, schema)
        self.tables, self.rows = [], 0

    def add(self, table):
        self.tables.append(table)
        self.rows += len(table)
        if self.rows >= ROW_GROUP_ROWS:
            self.flush()

    def flush(self):
        import pyarrow as pa

        if self.tables:
            self.writer.write_table(pa.concat_tables(self.tables))
        self.tables, self.rows = [], 0

    def close(self):
        self.flush()
        self.writer.close()


def _peak_memory_gb():
    """Peak resident memory of this process (Linux: kB, macOS: bytes)."""
    import resource
    import sys

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1024.0 ** 3 if sys.platform == "darwin" else 1024.0 ** 2)


def counts_table(df):
    """Rows and weight sums per split x target x pair_type x sample x label."""
    keys = ["split", "target", "pair_type", "sample", "label"]
    g = df.groupby(keys, observed=True)
    table = g.agg(rows=("weight", "size"), weight=("weight", "sum"), train_weight=("train_weight", "sum"))
    return [dict(zip(keys, idx), **{k: (float(v) if k != "rows" else int(v)) for k, v in row.items()})
            for idx, row in table.iterrows()]


def skim_preselection(summary):
    """The skim.preselection the run wrote its skims with ([] if none or unknown)."""
    return list(((summary.get("config") or {}).get("skim") or {}).get("preselection") or [])


def effective_rows(df, weight="train_weight"):
    """Rows and effective rows, (sum w)^2 / sum w^2, per split and target."""
    out = []
    for (split, target), sub in df.groupby(["split", "target"], observed=True):
        w = sub[weight].to_numpy(dtype=np.float64)
        out.append({"split": split, "target": int(target), "rows": len(sub), "effective_rows": round(_n_eff(w), 1)})
    return out


def manifest_markdown(manifest):
    from .plotting import markdown_table

    weights = manifest["config"]["dataset"]["weights"]
    lines = ["# Training / validation datasets", "",
             "Created %s from tag `%s` (DiMuTagger %s). Config: preselection %s, validation fraction %s, "
             "weights: signal %s, background %s, signal-sample negatives %s of the background." % (
                 manifest["created_utc"], manifest["inputs"].get("tag"), manifest["dimutagger_commit"],
                 manifest["config"]["dataset"]["preselection"] or "none",
                 manifest["config"]["split"]["validation_fraction"],
                 weights["signal"], weights["background"], weights["signal_sample_negatives_fraction"])]
    skim_pre = manifest["inputs"].get("skim_preselection")
    if skim_pre:
        lines[-1] += " Skims written with preselection %s." % skim_pre
    rw = weights.get("reweight") or {}
    if rw.get("variable"):
        lines[-1] += (" Background reweighted to the signal's `%s` (%s bins%s, factors capped at %s)." % (
            rw["variable"], rw.get("bins"), ", per pair type" if rw.get("per_pair_type", True) else "",
            rw.get("max_factor")))
    lines.append("")
    rows = manifest["counts"]
    summary = {}
    for r in rows:
        key = (r["split"], r["target"], r["pair_type"])
        s = summary.setdefault(key, {"split": r["split"], "target": r["target"], "pair_type": r["pair_type"],
                                     "rows": 0, "train_weight": 0.0})
        s["rows"] += r["rows"]
        s["train_weight"] += r["train_weight"]
    lines += ["## By split, target and pair type", "",
              markdown_table(["split", "target", "pair_type", "rows", "train_weight"],
                             [summary[k] for k in sorted(summary)]), ""]
    ds_rows = []
    for name, info in sorted(manifest["datasets"].items()):
        ds_rows.append({"dataset": name, "role": info.get("role", ""), "files": info.get("files", 0),
                        "skim_rows": info.get("skim_rows", 0), "after_preselection": info.get("after_preselection", 0),
                        "used": info.get("used", 0), "note": info.get("skipped", "")})
    if manifest.get("effective_rows"):
        lines += ["## Effective rows", "",
                  "(sum of train_weight)^2 / sum of train_weight^2: how many equally weighted rows the weights are "
                  "worth.", "",
                  markdown_table(["split", "target", "rows", "effective_rows"], manifest["effective_rows"]), ""]
    if manifest.get("reweight"):
        cols = ["pair_type", "group", "bins", "max_factor", "weight_in_capped_bins", "weight_in_bins_without_signal",
                "signal_in_bins_without_background", "effective_rows_before", "effective_rows_after"]
        rows = [dict({c: "" for c in cols}, pair_type=r["pair_type"], group="skipped: " + r["skipped"])
                if "skipped" in r else {c: round(r[c], 4) if isinstance(r[c], float) else r[c] for c in cols}
                for r in manifest["reweight"]]
        lines += ["## Background reweighting (train split)", "",
                  "Fractions of the background (or signal) weight per pair type and group; effective rows of that "
                  "background before and after.", "", markdown_table(cols, rows), ""]
    lines += ["## By dataset", "", markdown_table(["dataset", "role", "files", "skim_rows", "after_preselection",
                                                   "used", "note"], ds_rows)]
    return "\n".join(lines) + "\n"


def git_commit(path):
    res = subprocess.run(["git", "-C", path, "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    dirty = subprocess.run(["git", "-C", path, "status", "--porcelain"], capture_output=True, text=True)
    if res.returncode != 0:
        return "unknown"
    return res.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")
