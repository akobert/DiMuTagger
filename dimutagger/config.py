"""Load and validate config.yaml (paths, defaults, merging)."""

import copy
import os

PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(PACKAGE_DIR)
DEFAULT_CONFIG = os.path.join(REPO_DIR, "config.yaml")
DEFAULT_SAMPLES = os.path.join(REPO_DIR, "samples", "samples.yaml")

DEFAULTS = {
    "truth": {
        "llp_pdgids": {},
        "max_depth": 32,
        "prompt_quarkonia": True,
        "dsa_match": {"max_dr": 0.3, "same_charge": False},
    },
    "event": {"hlt_paths": []},
    "split": {"seed": 0, "validation_fraction": 0.3},
    "skim": {"dest": None, "storage_options": {}, "token_file": None, "preselection": []},
    "dataset": {
        "preselection": [],
        "signal_labels": ["signal"],
        "signal_sample_negatives": [],
        "background_roles": ["background"],
        "weights": {"signal": "equal", "background": "xsec", "signal_sample_negatives_fraction": 0.25,
                    "balance_classes": True,
                    "reweight": {"variable": None, "bins": 20, "per_pair_type": True, "max_factor": 50.0}},
        "max_background_rows_per_dataset": None,
    },
}

WEIGHT_MODES = {"signal": ("equal", "unit"), "background": ("xsec", "equal", "unit")}


def _merge(base, override):
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_config(path=None, overrides=None):
    """DEFAULTS, then the YAML file (default config.yaml), then `overrides`.

    Returns a plain dict, so a processor holding it pickles cleanly to Dask
    workers.
    """
    import yaml

    with open(path or DEFAULT_CONFIG) as handle:
        user = yaml.safe_load(handle) or {}
    cfg = _merge(_merge(DEFAULTS, user), overrides)
    validate(cfg)
    return cfg


def validate(cfg):
    truth = cfg["truth"]
    if not isinstance(truth["llp_pdgids"], dict):
        raise ValueError("truth.llp_pdgids must map process name -> list of pdgIds")
    for name, ids in truth["llp_pdgids"].items():
        if not isinstance(ids, (list, tuple)) or not all(isinstance(i, int) for i in ids):
            raise ValueError("truth.llp_pdgids.%s must be a list of integers" % name)
    if int(truth["max_depth"]) < 1:
        raise ValueError("truth.max_depth must be >= 1")
    if float(truth["dsa_match"]["max_dr"]) <= 0:
        raise ValueError("truth.dsa_match.max_dr must be > 0")
    frac = float(cfg["split"]["validation_fraction"])
    if not 0.0 <= frac < 1.0:
        raise ValueError("split.validation_fraction must be in [0, 1)")
    if not isinstance(cfg["skim"]["storage_options"], dict):
        raise ValueError("skim.storage_options must be a mapping")
    if cfg["skim"]["token_file"] is not None and not isinstance(cfg["skim"]["token_file"], str):
        raise ValueError("skim.token_file must be a path (the file holding an EOS token) or null")
    pre = cfg["skim"]["preselection"]
    if not isinstance(pre, (list, tuple)) or not all(isinstance(e, str) for e in pre):
        raise ValueError("skim.preselection must be a list of expressions")
    ds = cfg["dataset"]
    if not isinstance(ds["preselection"], (list, tuple)):
        raise ValueError("dataset.preselection must be a list of expressions")
    for cls, modes in WEIGHT_MODES.items():
        if ds["weights"][cls] not in modes:
            raise ValueError("dataset.weights.%s must be one of %s" % (cls, ", ".join(modes)))
    if not 0.0 <= float(ds["weights"]["signal_sample_negatives_fraction"]) < 1.0:
        raise ValueError("dataset.weights.signal_sample_negatives_fraction must be in [0, 1)")
    rw = ds["weights"]["reweight"]
    if not isinstance(rw, dict):
        raise ValueError("dataset.weights.reweight must be a mapping (variable, bins, per_pair_type, max_factor)")
    if rw["variable"] is not None and not isinstance(rw["variable"], str):
        raise ValueError("dataset.weights.reweight.variable must be a skim column name or null")
    bins = rw["bins"]
    if isinstance(bins, (list, tuple)):
        if len(bins) < 2 or any(b >= a for a, b in zip(bins[1:], bins[:-1])):
            raise ValueError("dataset.weights.reweight.bins as a list must be increasing bin edges")
    elif not isinstance(bins, int) or bins < 1:
        raise ValueError("dataset.weights.reweight.bins must be a number of bins (>= 1) or a list of edges")
    if rw["max_factor"] is not None and not float(rw["max_factor"]) > 1.0:
        raise ValueError("dataset.weights.reweight.max_factor must be > 1 or null")


def llp_pdgid_list(cfg):
    """Sorted union of all configured LLP pdgIds (absolute values)."""
    ids = set()
    for values in cfg["truth"]["llp_pdgids"].values():
        ids.update(abs(int(v)) for v in values)
    return sorted(ids)
