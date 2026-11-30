"""Plots and tables from a saved run (outputs/<tag>/hists.coffea).

- Shape comparisons per era (and all eras together, if several) and per pair
  type (and all pair types): every candidate histogram, one normalised curve
  per (role, truth category), see SHAPE_CURVES. Within a role, datasets are
  combined with weight lumi*xs/sumw when the dataset has a cross section
  (backgrounds), else 1/sumw (signal: each sample counts the same per
  processed event).
- Lxy residual (reco - true) for signal candidates, per pair type.
- Reconstruction efficiency of gen LLP -> mu mu decays vs true Lxy, per pair
  type: which candidate collection finds the signal at which displacement.
- Cutflow table and ancestor-pdgId table per dataset.
"""

import csv
import os

import numpy as np

from . import truth
from .candidates import PAIR_NAMES
from .processor import CANDIDATE_AXES, LEG_AXES, LLP_EFF_TYPES

# One fixed colour per category (colour follows the category, never its rank),
# plus a line style so identity is not colour-only.
CATEGORY_STYLE = {
    "signal":        {"color": "#2a78d6", "linestyle": "-", "linewidth": 2.6},
    "llp_partial":   {"color": "#eb6834", "linestyle": (0, (6, 2)), "linewidth": 1.8},
    "heavy_flavour": {"color": "#1baf7a", "linestyle": (0, (2, 1.5)), "linewidth": 1.8},
    "prompt":        {"color": "#eda100", "linestyle": (0, (6, 2, 1.5, 2)), "linewidth": 1.8},
    "unmatched":     {"color": "#e87ba4", "linestyle": (0, (1, 1.5)), "linewidth": 1.8},
    "other":         {"color": "#008300", "linestyle": (0, (4, 1.5, 1, 1.5, 1, 1.5)), "linewidth": 1.8},
    "data":          {"color": "#0b0b0b", "linestyle": "-", "linewidth": 1.8},
}
EFF_STYLE = {
    "any": {"color": "#0b0b0b", "linestyle": "-", "linewidth": 2.4, "marker": "o"},
    "pat_pat": {"color": "#2a78d6", "linestyle": (0, (6, 2)), "linewidth": 1.8, "marker": "s"},
    "pat_dsa": {"color": "#eb6834", "linestyle": (0, (2, 1.5)), "linewidth": 1.8, "marker": "^"},
    "dsa_dsa": {"color": "#1baf7a", "linestyle": (0, (6, 2, 1.5, 2)), "linewidth": 1.8, "marker": "D"},
}
LOG_X = {"mass", "pt", "lxy", "lxy_sig", "vxy", "lxy_cp", "dca", "iso04_max", "leg_pt", "leg_dxy_sig"}
LOG_Y = {"lxy", "lxy_sig", "vxy", "lxy_cp", "dca", "leg_dxy_sig", "norm_chi2", "iso04_max"}
ALL = "all"
PAIR_GROUPS = {ALL: list(PAIR_NAMES)} | {name: [t] for t, name in PAIR_NAMES.items()}


def load(path):
    from coffea.util import load as coffea_load

    return coffea_load(path)


def era_groups(record, eras=None):
    """{era: [datasets]} plus 'all' (every dataset)."""
    groups = {}
    for name in record["output"]:
        era = record["metadata"].get(name, {}).get("era", "unknown")
        groups.setdefault(era, []).append(name)
    if eras:
        groups = {e: d for e, d in groups.items() if e in eras}
    out = {e: sorted(groups[e]) for e in sorted(groups)}
    if len(out) > 1:
        out[ALL] = sorted(n for names in groups.values() for n in names)
    return out


def dataset_scale(record, name):
    """lumi*xs/sumw for datasets with a cross section, else 1/sumw (0 if sumw <= 0)."""
    out = record["output"][name]
    meta = record["metadata"].get(name, {})
    sumw = out["sumw"]
    if sumw <= 0:
        return 0.0
    xs, lumi = meta.get("xs_pb"), meta.get("lumi_pb")
    if xs is not None and lumi:
        return float(xs) * float(lumi) / sumw
    return 1.0 / sumw


def combined(record, name, datasets):
    """Sum of hists[name] over datasets, each scaled by dataset_scale."""
    total = None
    for ds in datasets:
        h = record["output"][ds]["hists"][name] * dataset_scale(record, ds)
        total = h if total is None else total + h
    return total


def _project(h, var, category=None, pair_types=None):
    sel = {}
    if category is not None:
        sel["category"] = category
    sub = h[sel] if sel else h
    if pair_types is not None and "pair_type" in sub.axes.name:
        import hist

        sub = sub[{"pair_type": [hist.loc(t) for t in pair_types]}]
        sub = sub[{"pair_type": sum}]
    return sub.project(var)


def _edges(axis):
    if hasattr(axis, "edges") and axis.traits.continuous:
        return np.asarray(axis.edges)
    return np.arange(len(axis) + 1) - 0.5


def _style_axes(ax, axis, var, edges):
    if var in LOG_X:
        ax.set_xscale("log")
        ax.set_xlim(max(edges[1], 1e-12), edges[-1])
    if not axis.traits.continuous:
        ax.set_xticks(np.arange(len(axis)))
        ax.set_xticklabels([str(v) for v in axis])
    if var in LOG_Y:
        ax.set_yscale("log")
    ax.set_xlabel(axis.label)


def _figure():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import mplhep as hep

    hep.style.use("CMS")
    fig, ax = plt.subplots(figsize=(10, 8))
    return plt, hep, fig, ax


def _save(plt, fig, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


# Curves of a shape plot: (role, category, legend label). Each curve comes from
# datasets of one role only, so signal-sample and background-sample candidates
# (weights differing by many orders of magnitude) are never summed together.
SHAPE_CURVES = (
    ("signal", "signal", "signal"),
    ("signal", "llp_partial", "llp_partial (signal MC)"),
    ("background", "heavy_flavour", "heavy_flavour"),
    ("background", "prompt", "prompt"),
    ("background", "other", "other"),
    ("background", "unmatched", "unmatched"),
    ("background", "llp_partial", "llp_partial (background MC)"),
    ("data", "data", "data"),
)


def shape_plot(record, var, datasets, label, path, pair_types=None):
    """One normalised curve per non-empty (role, category); returns path or None."""
    by_role = {}
    for ds in datasets:
        by_role.setdefault(record["metadata"].get(ds, {}).get("role", "background"), []).append(ds)
    hists = {role: combined(record, var, names) for role, names in by_role.items()}
    hists = {r: h for r, h in hists.items() if h is not None}
    if not hists:
        return None
    axis = next(iter(hists.values())).axes[var]
    edges = _edges(axis)
    plt, hep, fig, ax = _figure()
    drawn = 0
    for role, cat, curve_label in SHAPE_CURVES:
        if role not in hists:
            continue
        sub = _project(hists[role], var, cat, pair_types)
        values, variances = sub.values(), sub.variances()
        total = values.sum()
        if total <= 0:
            continue
        err = np.sqrt(np.abs(variances)) / total if variances is not None else None
        hep.histplot(values / total, edges, yerr=err, ax=ax, histtype="step", label=curve_label,
                     **CATEGORY_STYLE.get(cat, {}))
        drawn += 1
    if not drawn:
        plt.close(fig)
        return None
    _style_axes(ax, axis, var, edges)
    ax.set_ylabel("fraction of candidates per bin")
    ax.legend(title="%s\ntruth category" % label, fontsize="small", title_fontsize="small")
    hep.cms.label(text="Private Work", data=False, rlabel="(13 TeV)", ax=ax)
    return _save(plt, fig, path)


def residual_plot(record, datasets, label, path, pair_types=None):
    h = combined(record, "lxy_residual", datasets)
    if h is None or h.values().sum() <= 0:
        return None
    plt, hep, fig, ax = _figure()
    styles = {"fit": CATEGORY_STYLE["signal"], "crossing": CATEGORY_STYLE["llp_partial"]}
    drawn = 0
    for method in ("fit", "crossing"):
        sub = h[{"method": method}]
        sub = _project(sub, "residual", None, pair_types)
        total = sub.values().sum()
        if total <= 0:
            continue
        hep.histplot(sub.values() / total, sub.axes[0].edges, ax=ax, histtype="step",
                     label={"fit": "vertex fit", "crossing": "DCA crossing point"}[method], **styles[method])
        drawn += 1
    if not drawn:
        plt.close(fig)
        return None
    ax.set_xlabel(h.axes["residual"].label)
    ax.set_ylabel("fraction of signal candidates per bin")
    ax.set_yscale("log")
    ax.legend(title="%s, signal" % label, fontsize="small", title_fontsize="small")
    hep.cms.label(text="Private Work", data=False, rlabel="(13 TeV)", ax=ax)
    return _save(plt, fig, path)


def efficiency_plot(record, datasets, label, path):
    """Fraction of gen LLP -> mu mu decays with a signal candidate, vs true Lxy."""
    den = combined(record, "llp_den", datasets)
    num = combined(record, "llp_num", datasets)
    if den is None or den.values().sum() <= 0:
        return None
    edges = den.axes[0].edges
    d, dvar = den.values(), den.variances()
    centers = np.sqrt(np.maximum(edges[:-1], edges[1] * 0.5) * edges[1:])
    ok = d > 0
    # binomial error with the effective number of entries d^2 / var(d)
    n_eff = np.where(ok & (dvar > 0), d * d / np.where(dvar > 0, dvar, 1), np.nan)
    plt, hep, fig, ax = _figure()
    for found in LLP_EFF_TYPES:
        n = num[{"found": found}].values()
        eff = np.where(ok, n / np.where(ok, d, 1), np.nan)
        err = np.sqrt(np.clip(eff * (1 - eff), 0, None) / n_eff)
        style = dict(EFF_STYLE[found], linestyle="none")
        ax.errorbar(centers[ok], eff[ok], yerr=err[ok], label=found, capsize=3, **style)
    ax.set_xscale("log")
    ax.set_ylim(0, 1.05)
    ax.set_xlabel(den.axes[0].label)
    ax.set_ylabel(r"fraction of LLP$\to\mu\mu$ with a signal candidate")
    ax.legend(title="%s\ncandidate collection" % label, fontsize="small", title_fontsize="small")
    hep.cms.label(text="Private Work", data=False, rlabel="(13 TeV)", ax=ax)
    return _save(plt, fig, path)


def all_plots(record, outdir, eras=None, formats=("png",)):
    """Every shape, residual and efficiency plot; returns the written paths."""
    written = []
    variables = list(CANDIDATE_AXES) + list(LEG_AXES)
    for era, datasets in era_groups(record, eras).items():
        era_label = "all eras" if era == ALL else era
        sig = [d for d in datasets if record["metadata"].get(d, {}).get("role") == "signal"]
        for fmt in formats:
            for pair, types in PAIR_GROUPS.items():
                label = "%s, %s" % (era_label, "all pair types" if pair == ALL else pair)
                for var in variables:
                    if var == "momenta_at_vertex" and pair != ALL:
                        continue
                    p = shape_plot(record, var, datasets, label,
                                   os.path.join(outdir, era, pair, "%s.%s" % (var, fmt)), pair_types=types)
                    if p:
                        written.append(p)
                p = residual_plot(record, datasets, label, os.path.join(outdir, era, pair, "lxy_residual.%s" % fmt),
                                  pair_types=types)
                if p:
                    written.append(p)
            if sig:
                p = efficiency_plot(record, sig, era_label + ", signal samples",
                                    os.path.join(outdir, era, "llp_efficiency.%s" % fmt))
                if p:
                    written.append(p)
    return written


# ------------------------------------------------------------------ tables --

CUTFLOW_COLUMNS = (
    "events", "sumw", "sumw_runs", "runs_genEventCount", "events_with_candidate", "candidates",
) + tuple("candidates_" + PAIR_NAMES[t] for t in sorted(PAIR_NAMES)) + (
    "candidates_bad_leg_index", "candidates_used", "candidates_momenta_at_vertex",
) + tuple("cat_" + c for c in truth.ALL_CATEGORIES) + (
    "legs_gen_matched", "legs_dsa", "legs_dsa_gen_matched", "llp_to_mumu", "llp_to_mumu_found", "skim_rows")


def cutflow_rows(record):
    rows = []
    for name in sorted(record["output"]):
        out = record["output"][name]
        meta = record["metadata"].get(name, {})
        row = {"dataset": name, "role": meta.get("role", ""), "process": meta.get("process", ""),
               "era": meta.get("era", "")}
        for col in CUTFLOW_COLUMNS:
            row[col] = out.get(col, 0.0) if col.startswith("sumw") else out["cutflow"].get(col, 0)
        rows.append(row)
    return rows


def markdown_table(header, rows):
    def fmt(value):
        return "%.6g" % value if isinstance(value, float) else str(value)
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(fmt(row[h]) for h in header) + " |" for row in rows]
    return "\n".join(lines) + "\n"


def write_cutflow(record, outdir):
    rows = cutflow_rows(record)
    header = ["dataset", "role", "process", "era"] + list(CUTFLOW_COLUMNS)
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, "cutflow.csv"), "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=header, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    text = ("# Cutflow\n\nRaw counts. `sumw` is the genWeight sum over the events in the files (the "
            "normalisation); `sumw_runs` and `runs_genEventCount` come from the Runs tree, a cross-check only (SIDM signal files hold cumulative or undercounting Runs entries).\n\n"
            + markdown_table(header, rows))
    missing = {name: sorted(out.get("missing", ())) for name, out in record["output"].items() if out.get("missing")}
    if missing:
        text += "\n## Branches missing from the input\n\n"
        for name in sorted(missing):
            text += "- **%s**: %s\n" % (name, ", ".join(missing[name]))
    with open(os.path.join(outdir, "cutflow.md"), "w") as handle:
        handle.write(text)
    return rows


def ancestor_rows(record, top=12):
    """Per dataset: the most frequent ancestor |pdgId|s of gen-matched muons."""
    from .config import llp_pdgid_list

    llp_ids = set(llp_pdgid_list(record["config"])) if record.get("config") else set()
    out = {}
    for name in sorted(record["output"]):
        res = record["output"][name]
        h = res["hists"]["ancestor_pdgid"]
        mothers = res["hists"]["mother_pdgid"]
        nlegs = res["cutflow"].get("legs_gen_matched", 0)
        mother_counts = dict(zip((int(v) for v in mothers.axes[0]), mothers.values()))
        entries = [(int(pdg), float(count)) for pdg, count in zip(h.axes[0], h.values())]
        entries.sort(key=lambda e: (-e[1], e[0]))
        out[name] = {
            "role": record["metadata"].get(name, {}).get("role", ""),
            "legs": nlegs,
            "llp_found": sorted(p for p, c in entries if p in llp_ids and c > 0),
            "rows": [{"pdgid": p, "count": c, "fraction": c / nlegs if nlegs else 0.0,
                      "as_mother": float(mother_counts.get(p, 0.0)), "configured_llp": p in llp_ids}
                     for p, c in entries[:top]],
        }
    return out


def write_ancestors(record, outdir, top=12):
    from .config import llp_pdgid_list

    table = ancestor_rows(record, top)
    llp_ids = llp_pdgid_list(record["config"]) if record.get("config") else []
    lines = ["# Ancestors of gen-matched muons", "",
             "Configured LLP pdgIds: %s. `fraction` = ancestor entries / gen-matched legs; copies of the same "
             "particle count once. **LLP** marks configured LLP pdgIds." % (", ".join(map(str, llp_ids)) or "none"),
             ""]
    warnings = []
    for name, info in table.items():
        lines += ["## %s" % name, "", "gen-matched legs: %d, role: %s" % (info["legs"], info["role"] or "?"), ""]
        header = ["pdgid", "count", "fraction", "as_mother", "configured_llp"]
        rows = [dict(r, configured_llp="**LLP**" if r["configured_llp"] else "") for r in info["rows"]]
        lines.append(markdown_table(header, rows))
        if info["role"] == "signal" and not info["llp_found"]:
            warnings.append(name)
    if warnings:
        lines += ["## Warning", "", "Signal datasets with no configured LLP pdgId among the muon ancestors "
                  "(fix truth.llp_pdgids in config.yaml, or check GenPart pruning):", ""]
        lines += ["- %s" % w for w in warnings]
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, "ancestors.md"), "w") as handle:
        handle.write("\n".join(lines) + "\n")
    return table, warnings
