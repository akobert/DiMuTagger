"""samples/samples.yaml -> coffea fileset, via the sidm package.

File lists come from ``sidm.tools.utilities.make_fileset`` (SIDM location
YAMLs, honouring files commented out there and optional census skip lists).
Cross sections and luminosity come from ``sidm.tools.utilities.get_xs`` /
``get_lumi``. Dataset names are SIDM sample names.

Each dataset's metadata (``events.metadata`` in the processor)::

    sample, group, role, process, era, year, is_data, skim_factor,
    xs_pb (None for signal and unknown samples), lumi_pb, location_cfg,
    ntuple_version, nfiles
"""

import fnmatch
import json
import os

from .config import DEFAULT_SAMPLES

ROLES = ("signal", "background", "data")
XCACHE = "root://xcache//"


def load_samples(path=None):
    import yaml

    with open(path or DEFAULT_SAMPLES) as handle:
        cfg = yaml.safe_load(handle) or {}
    groups = cfg.get("groups", {})
    for name, group in groups.items():
        for key in ("role", "process", "location_cfg", "ntuple_version", "era", "samples"):
            if key not in group:
                raise ValueError("samples group %s: missing %r" % (name, key))
        if group["role"] not in ROLES:
            raise ValueError("samples group %s: role must be one of %s" % (name, ", ".join(ROLES)))
        group["era"] = str(group["era"])
        skip = group.get("census_skip")
        if skip:                                   # a file next to samples.yaml, else a name sidm resolves
            here = os.path.join(os.path.dirname(os.path.abspath(path or DEFAULT_SAMPLES)), skip)
            if os.path.isfile(here):
                group["census_skip"] = here
    return groups


def select_groups(groups, names=None, roles=None):
    """Enabled groups, or exactly `names` if given; optionally only `roles`."""
    if names:
        unknown = sorted(set(names) - set(groups))
        if unknown:
            raise ValueError("unknown sample groups: %s (have %s)" % (", ".join(unknown), ", ".join(groups)))
        chosen = {n: groups[n] for n in names}
    else:
        chosen = {n: g for n, g in groups.items() if g.get("enabled", True)}
    if roles:
        chosen = {n: g for n, g in chosen.items() if g["role"] in roles}
    return chosen


def sidm_sample_names(location_cfg, ntuple_version):
    """Sample names available in a SIDM location YAML."""
    from sidm import BASE_DIR
    from sidm.tools.utilities import load_yaml

    cfg = load_yaml(os.path.join(BASE_DIR, "configs", "ntuples", location_cfg))
    if ntuple_version not in cfg:
        raise KeyError("%s has no %r (has %s)" % (location_cfg, ntuple_version, ", ".join(cfg)))
    return list(cfg[ntuple_version]["samples"])


def cross_section(sample, role):
    """Cross section in pb from sidm's cross_sections.yaml; None for signal or unknown."""
    if role != "background":
        return None
    from sidm.tools.utilities import get_xs

    try:
        return float(get_xs(sample))
    except KeyError:
        return None


def luminosity(era):
    from sidm.tools.utilities import get_lumi

    try:
        return float(get_lumi(str(era)))
    except KeyError:
        return None


def max_files_for(sample, max_files):
    """Files to take for `sample` (None or 0: all).

    `max_files` is one count for every sample, or {fnmatch pattern: count}
    where the first matching pattern wins, e.g. ``{"QCD_*": 10, "*": 1}``.
    """
    if not isinstance(max_files, dict):
        return max_files
    for pattern, count in max_files.items():
        if fnmatch.fnmatchcase(sample, pattern):
            return count
    raise ValueError("no max_files pattern matches sample %s; add a '*' entry" % sample)


def build_fileset(groups, max_files=None, redirector=None, sample_patterns=None):
    """Fileset {sample: {"files": {path: "Events"}, "metadata": {...}}}.

    `max_files`: per sample, one count or {pattern: count} (``max_files_for``).
    `redirector` replaces ``root://xcache//`` (coffea-casa) in every path, e.g.
    ``root://cmseos.fnal.gov//`` on LPC. `sample_patterns` further restricts
    sample names (fnmatch). Returns (fileset, problems).
    """
    from sidm.tools.utilities import make_fileset

    fileset, problems = {}, []
    for gname, group in groups.items():
        available = sidm_sample_names(group["location_cfg"], group["ntuple_version"])
        names = [s for s in available if any(fnmatch.fnmatchcase(s, p) for p in group["samples"])]
        if sample_patterns:
            names = [s for s in names if any(fnmatch.fnmatchcase(s, p) for p in sample_patterns)]
        for pattern in group["samples"]:
            if not any(fnmatch.fnmatchcase(s, pattern) for s in available):
                problems.append("group %s: pattern %r matches no sample in %s/%s" % (
                    gname, pattern, group["location_cfg"], group["ntuple_version"]))
        if not names:
            continue
        counts = {name: max_files_for(name, max_files) for name in names}
        most = -1 if not all(counts.values()) else max(counts.values())
        part = make_fileset(names, group["ntuple_version"], max_files=most,
                            location_cfg=group["location_cfg"], census_skip=group.get("census_skip"))
        lumi = luminosity(group["era"])
        for sample, entry in part.items():
            if sample in fileset:
                problems.append("sample %s claimed by two groups (kept the first)" % sample)
                continue
            files = list(entry["files"])
            if counts.get(sample):
                files = files[:counts[sample]]
            if redirector:
                files = [f.replace(XCACHE, redirector.rstrip("/") + "//", 1) for f in files]
            if not files:
                problems.append("sample %s: no files%s" % (sample, " left after census_skip" if group.get("census_skip") else ""))
                continue
            sidm_meta = entry.get("metadata", {})
            is_data = bool(sidm_meta.get("is_data", False)) or group["role"] == "data"
            meta = {
                "sample": sample,
                "group": gname,
                "role": group["role"],
                "process": group["process"],
                "era": group["era"],
                "year": str(sidm_meta.get("year", group["era"])),
                "is_data": is_data,
                "skim_factor": float(sidm_meta.get("skim_factor", 1.0)),
                "xs_pb": None if is_data else cross_section(sample, group["role"]),
                "lumi_pb": lumi,
                "location_cfg": group["location_cfg"],
                "ntuple_version": group["ntuple_version"],
                "nfiles": len(files),
            }
            if group["role"] == "background" and meta["xs_pb"] is None:
                problems.append("background %s has no cross section in sidm cross_sections.yaml" % sample)
            fileset[sample] = {"files": {f: "Events" for f in files}, "metadata": meta}
    return fileset, problems


def write_fileset(fileset, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w") as handle:
        json.dump(fileset, handle, indent=1, sort_keys=True)
    return path
