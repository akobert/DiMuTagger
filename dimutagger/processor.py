"""DiMuProcessor: histograms, cutflow and per-candidate parquet skims.

Output of ``process`` (accumulated over chunks by coffea)::

    {dataset: {
        "hists":     {name: hist.Hist},   # most have category and pair_type axes
        "cutflow":   {step: int},
        "sumw":      float,   # sum of genWeight over the events in the files
        "sumw_runs": float,   # Runs-tree genEventSumw (cross-check only)
        "nevents":   int,
        "skim_files": set of str,
        "files":     set of str,  # input files that gave output (runner.run lists the others)
        "missing":   set of str,  # branches/collections absent from the files
    }}

Normalisation: LLPNanoAOD keeps every processed event (no event filter), so
``sumw`` is the genWeight sum over the events in the files, as in SIDM. The
Runs-tree counters are unreliable in SIDM signal files: the census found them
undercounting (sidm/configs/census/README.md, "runs-anomaly"), and the 2018
v10 signal file checked here holds one *cumulative* entry per merged job, so
their sum overcounts ~10x. ``sumw_runs`` and the cutflow's
``runs_genEventCount`` are therefore cross-checks only. With --maxchunks,
``sumw`` covers only the chunks that ran, like the skims and histograms.

Candidates come from PatMuonVertex, PatDSAMuonVertex and DSAMuonVertex (see
candidates.py); truth labels from truth.py.
"""

import hashlib
import re

import awkward as ak
import hist
import numpy as np
import uproot
from coffea import processor

from . import candidates as cands
from . import schema  # noqa: F401  (installs SIDM's local2global patch, also on workers)
from . import storage, truth
from .config import llp_pdgid_list, load_config

EVENT_FIELDS = ("run", "luminosityBlock", "event")
METADATA_COLUMNS = ("sample", "group", "process", "role", "era")
TRUTH_LEG_COLUMNS = ("matched", "pdg", "mother_pdg", "llp_pdg", "open_hf", "prompt", "gen_lxy", "gen_l3d", "dr")
PAIR_TYPES = tuple(sorted(cands.PAIR_NAMES))
LLP_EFF_TYPES = ("any",) + tuple(cands.PAIR_NAMES[t] for t in PAIR_TYPES)


# ------------------------------------------------------------- histograms --

EDGE_DIGITS = 12   # significant digits kept in log-spaced bin edges


def _round_edges(values):
    """`values` rounded to EDGE_DIGITS significant digits.

    np.geomspace's last bit depends on the CPU: numpy picks different maths
    routines with and without AVX-512. Histograms whose edges differ at all
    can't be added ("axes not mergable"), so a Dask run on mixed machines
    failed when merging chunks (coffea-casa, 2026-12-10). Rounded, every
    machine gets the same edges.
    """
    return np.array([float("%.*g" % (EDGE_DIGITS, v)) for v in values])


def _log_axis(lo, hi, nbins, name, label):
    """Log-spaced bins from lo to hi, plus a first bin [0, lo)."""
    edges = np.concatenate([[0.0], _round_edges(np.geomspace(lo, hi, nbins + 1))])
    return hist.axis.Variable(edges, name=name, label=label)


def _category_axis():
    return hist.axis.StrCategory(list(truth.ALL_CATEGORIES), name="category", label="truth category")


def _pair_axis():
    return hist.axis.IntCategory(list(PAIR_TYPES), name="pair_type",
                                 label="pair type (0 Muon-Muon, 1 Muon-DSA, 2 DSA-DSA)")


def _leg_axis():
    return hist.axis.IntCategory([1, 2], name="leg", label="leg")


# name -> value axis, for histograms with a (category, pair_type, value) layout
CANDIDATE_AXES = {
    "mass": lambda: _log_axis(0.1, 500, 80, "mass", r"$m_{\mu\mu}$ [GeV]"),
    "pt": lambda: _log_axis(1, 2000, 70, "pt", r"$p_{T}^{\mu\mu}$ [GeV]"),
    "lxy": lambda: _log_axis(1e-4, 1e3, 70, "lxy", r"$L_{xy}$ (vertex - beam spot) [cm]"),
    "lxy_sig": lambda: _log_axis(1e-2, 1e4, 60, "lxy_sig", r"$L_{xy}/\sigma_{L_{xy}}$"),
    "vxy": lambda: _log_axis(1e-4, 1e3, 70, "vxy", r"$v_{xy}$ (from origin, as stored) [cm]"),
    "lxy_cp": lambda: _log_axis(1e-4, 1e3, 70, "lxy_cp", r"$L_{xy}$ (DCA crossing point) [cm]"),
    "norm_chi2": lambda: hist.axis.Regular(100, 0, 20, name="norm_chi2", label=r"vertex $\chi^2$/ndof"),
    "cos_alpha_xy": lambda: hist.axis.Regular(100, -1, 1, name="cos_alpha_xy", label=r"$\cos\alpha_{xy}$"),
    "dca": lambda: _log_axis(1e-5, 1e2, 70, "dca", "two-track DCA [cm]"),
    "delta_r": lambda: hist.axis.Regular(100, 0, 5, name="delta_r", label=r"$\Delta R(\mu,\mu)$"),
    "dr_prox": lambda: hist.axis.Regular(100, 0, 5, name="dr_prox", label=r"proximity $\Delta R(\mu,\mu)$"),
    "charge": lambda: hist.axis.IntCategory([-2, 0, 2], name="charge", label="dimuon charge"),
    "iso04_max": lambda: _log_axis(1e-3, 1e3, 60, "iso04_max", "max displaced track iso (0.4, excl. other leg)"),
    "hits_in_front_max": lambda: hist.axis.Regular(20, 0, 20, name="hits_in_front_max",
                                                   label="max tracker hits in front of vertex"),
    "miss_hits_after_max": lambda: hist.axis.Regular(20, 0, 20, name="miss_hits_after_max",
                                                     label="max missing hits after vertex"),
    "momenta_at_vertex": lambda: hist.axis.IntCategory([0, 1], name="momenta_at_vertex",
                                                       label="momenta from refitted tracks"),
    "shared_segments_frac": lambda: hist.axis.Regular(22, -0.05, 1.05, name="shared_segments_frac",
                                                      label="DSA segments shared with the Muon leg (fraction)"),
}
LEG_AXES = {
    "leg_pt": lambda: _log_axis(1, 2000, 70, "leg_pt", r"leg $p_{T}$ [GeV]"),
    "leg_eta": lambda: hist.axis.Regular(60, -3, 3, name="leg_eta", label=r"leg $\eta$"),
    "leg_dxy_sig": lambda: _log_axis(1e-2, 1e4, 60, "leg_dxy_sig", r"leg $|d_{xy}|/\sigma_{d_{xy}}$ (beam spot)"),
}


def make_hists():
    w = hist.storage.Weight()
    out = {name: hist.Hist(_category_axis(), _pair_axis(), axis(), storage=w) for name, axis in CANDIDATE_AXES.items()}
    out.update({name: hist.Hist(_category_axis(), _pair_axis(), _leg_axis(), axis(), storage=w)
                for name, axis in LEG_AXES.items()})
    out["lxy_residual"] = hist.Hist(
        _pair_axis(),
        hist.axis.StrCategory(["fit", "crossing"], name="method", label="reco Lxy"),
        _log_axis(1e-3, 1e3, 30, "gen_lxy", r"true $L_{xy}$ [cm]"),
        hist.axis.Regular(200, -10, 10, name="residual", label=r"$L_{xy}^{reco} - L_{xy}^{true}$ [cm]"),
        storage=w,
    )
    # Gen LLPs decaying to >= 2 final-state muons, and those with a signal
    # candidate (any pair type, or of the given type): efficiency vs true Lxy.
    out["llp_den"] = hist.Hist(_log_axis(1e-3, 1e3, 30, "gen_lxy", r"true $L_{xy}$ [cm]"), storage=w)
    out["llp_num"] = hist.Hist(hist.axis.StrCategory(list(LLP_EFF_TYPES), name="found", label="signal candidate"),
                               _log_axis(1e-3, 1e3, 30, "gen_lxy", r"true $L_{xy}$ [cm]"), storage=w)
    # Unweighted diagnostics
    out["n_candidates"] = hist.Hist(_pair_axis(), hist.axis.Integer(0, 50, name="n", label="candidates per event"))
    out["dsa_gen_dr"] = hist.Hist(_log_axis(1e-4, 10, 50, "dr", r"$\Delta R$(DSA, nearest gen muon)"))
    out["ancestor_pdgid"] = hist.Hist(hist.axis.IntCategory([], growth=True, name="pdgid", label="|pdgId| of ancestor"))
    out["mother_pdgid"] = hist.Hist(hist.axis.IntCategory([], growth=True, name="pdgid", label="|pdgId| of mother"))
    return out


CUTFLOW_STEPS = (
    "events", "events_with_candidate", "candidates",
) + tuple("candidates_" + cands.PAIR_NAMES[t] for t in PAIR_TYPES) + (
    "candidates_bad_leg_index", "candidates_bad_refit_index", "candidates_used", "candidates_momenta_at_vertex",
    "legs", "legs_muon", "legs_dsa", "legs_gen_matched", "legs_dsa_gen_matched", "legs_walk_truncated",
    "llp_to_mumu", "llp_to_mumu_found",
) + tuple("cat_" + c for c in truth.ALL_CATEGORIES) + ("skim_rows", "runs_genEventCount")


# -------------------------------------------------------------- utilities --

_RUNS_CACHE = {}  # filename -> (genEventSumw, genEventCount) or None; per worker


def runs_counts(filename):
    """(sum of genEventSumw, sum of genEventCount) from a file's Runs tree, or None."""
    if filename not in _RUNS_CACHE:
        counts = None
        try:
            with uproot.open(filename) as handle:
                if "Runs" in handle:
                    runs = handle["Runs"]
                    if {"genEventSumw", "genEventCount"} <= set(runs.keys()):
                        counts = (float(np.sum(runs["genEventSumw"].array(library="np"))),
                                  int(np.sum(runs["genEventCount"].array(library="np"))))
        except OSError:
            counts = None
        _RUNS_CACHE[filename] = counts
    return _RUNS_CACHE[filename]


def _safe_path(name):
    parts = [re.sub(r"[^A-Za-z0-9._+-]", "_", p) for p in str(name).split("/") if p not in ("", ".", "..")]
    return "/".join(parts) or "dataset"


def _nanmax2(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    out = np.fmax(a, b)   # ignores a NaN on one side
    return out


# -------------------------------------------------------------- processor --

class DiMuProcessor(processor.ProcessorABC):
    """LLPNanoAOD dimuon-vertex candidates: truth labels, histograms and skims.

    Parameters
    ----------
    config : dict, str or None
        Config dict (``load_config``), a YAML path, or None for config.yaml.
    skim_dest : str or None
        fsspec URL / path for parquet skims; overrides ``config["skim"]["dest"]``.
    skim_storage_options : dict or None
        Overrides ``config["skim"]["storage_options"]``.
    skim_token_file : str or None
        File holding an EOS token for a ``root://`` skim_dest (``storage``);
        overrides ``config["skim"]["token_file"]``. Read here, in the client
        process; the token reaches the workers inside this object only.
    """

    def __init__(self, config=None, skim_dest=None, skim_storage_options=None, skim_token_file=None):
        if config is None or isinstance(config, str):
            config = load_config(config)
        self.config = config
        self.llp_pdgids = llp_pdgid_list(config)
        tcfg = config["truth"]
        self.max_depth = int(tcfg["max_depth"])
        self.prompt_quarkonia = bool(tcfg["prompt_quarkonia"])
        self.dsa_max_dr = float(tcfg["dsa_match"]["max_dr"])
        self.dsa_same_charge = bool(tcfg["dsa_match"]["same_charge"])
        self.hlt_paths = list(config["event"]["hlt_paths"])
        self.split_seed = int(config["split"]["seed"])
        self.skim_dest = skim_dest if skim_dest is not None else config["skim"]["dest"]
        self.skim_preselection = list(config["skim"].get("preselection") or [])
        self.skim_storage_options = dict(
            skim_storage_options if skim_storage_options is not None else config["skim"]["storage_options"])
        token_file = skim_token_file if skim_token_file is not None else config["skim"].get("token_file")
        self._skim_token = storage.read_token(token_file) if (token_file and self.skim_dest) else None
        if self.skim_dest:
            storage.check_destination(self.skim_dest, self._skim_token)

    # ------------------------------------------------------------ process --
    def process(self, events):
        md = events.metadata
        dataset = md["dataset"]
        out = {
            "hists": make_hists(),
            "cutflow": dict.fromkeys(CUTFLOW_STEPS, 0),
            "sumw": 0.0,
            "sumw_runs": 0.0,
            "nevents": 0,
            "skim_files": set(),
            "files": {md["filename"]} if md.get("filename") else set(),
            "missing": set(),
        }
        cut, hists, missing = out["cutflow"], out["hists"], out["missing"]
        nev = len(events)
        is_mc = "GenPart" in events.fields and not md.get("is_data", False)
        w_evt = cands.np_(events.genWeight, np.float64) if (is_mc and "genWeight" in events.fields) else np.ones(nev)
        out["nevents"] = cut["events"] = nev
        out["sumw"] = float(w_evt.sum())
        runs = runs_counts(md["filename"]) if (is_mc and md.get("filename")) else None
        if runs is not None and md.get("entrystart", 0) == 0:   # the file's first chunk counts the whole file
            out["sumw_runs"], cut["runs_genEventCount"] = runs

        legs, layout = cands.build_legs(events, missing)
        cut["legs"] = len(legs["kind"])
        cut["legs_muon"] = int((legs["kind"] == 0).sum())
        cut["legs_dsa"] = int((legs["kind"] == 1).sum())
        c = cands.build_candidates(events, legs, layout, missing)
        if c is None:
            return {dataset: out}
        for t in PAIR_TYPES:
            sel = c["pair_type"] == t
            cut["candidates_" + cands.PAIR_NAMES[t]] = int(sel.sum())
            per_event = np.bincount(c["evt"][sel], minlength=nev)
            hists["n_candidates"].fill(pair_type=np.full(nev, t), n=per_event)
        cut["candidates"] = len(c["evt"])
        cut["events_with_candidate"] = int(len(np.unique(c["evt"])))
        cut["candidates_bad_leg_index"] = int(c["bad_leg_index"].sum())
        cut["candidates_bad_refit_index"] = int(c["bad_refit_index"].sum())
        keep = ~c["bad_leg_index"]
        c = {k: v[keep] for k, v in c.items()}
        cut["candidates_used"] = len(c["evt"])

        bs = cands.per_event_point(events, "BS", nev, missing)
        pv = cands.per_event_point(events, "PV", nev, missing)
        d = cands.derive(c, legs, bs, pv)
        cut["candidates_momenta_at_vertex"] = int(d["momenta_at_vertex"].sum())
        weight = w_evt[c["evt"]]
        p1, p2 = c["mu1_pos"], c["mu2_pos"]

        # ---- truth
        if is_mc:
            lt, walk, llp_info = self._leg_truth(events, legs, layout, missing)
            cut["legs_gen_matched"] = int(lt["matched"].sum())
            cut["legs_dsa_gen_matched"] = int((lt["matched"] & (legs["kind"] == 1)).sum())
            cut["legs_walk_truncated"] = int((walk["truncated"] & lt["matched"]).sum())
            t1 = {k: a[p1] for k, a in lt.items()}
            t2 = {k: a[p2] for k, a in lt.items()}
            codes, same_muon = truth.label_pairs(t1, t2)
            self._fill_ancestors(hists, lt, walk)
            dsa_dr = lt["dr"][legs["kind"] == 1]
            hists["dsa_gen_dr"].fill(dr=dsa_dr[np.isfinite(dsa_dr)])
            gen_lxy = truth.pair_mean(t1["gen_lxy"], t2["gen_lxy"])
            self._fill_llp_efficiency(hists, cut, llp_info, codes, t1, c["pair_type"], w_evt)
        else:
            t1 = t2 = None
            codes = np.full(len(c["evt"]), truth.CODES[truth.DATA_CATEGORY], dtype=np.int8)
            same_muon = np.zeros(len(c["evt"]), dtype=bool)
            gen_lxy = np.full(len(c["evt"]), np.nan)
        labels = truth.code_names(codes)
        for name in truth.ALL_CATEGORIES:
            cut["cat_" + name] = int((codes == truth.CODES[name]).sum())

        self._fill(hists, c, d, legs, labels, weight, codes, gen_lxy)

        if self.skim_dest and len(c["evt"]):
            table = self._skim_table(events, md, c, d, legs, t1, t2, labels, codes, same_muon, weight, gen_lxy)
            if table is not None:
                out["skim_files"].add(self._write_skim(table, md))
            cut["skim_rows"] = 0 if table is None else len(table)
        return {dataset: out}

    def postprocess(self, accumulator):
        return accumulator

    # ------------------------------------------------------------- truth --
    def _leg_truth(self, events, legs, layout, missing):
        gp = events.GenPart
        nev = len(events)
        gen_counts = cands.np_(ak.num(gp, axis=1), np.int64)
        gen_starts = truth.event_starts(gen_counts)
        mother = truth.mother_table(cands.flat(gp.genPartIdxMother, np.int64), gen_counts)
        pdg = cands.flat(gp.pdgId, np.int64)
        abs_pdg = np.abs(pdg)
        flags = cands.flat(gp.statusFlags, np.int64)
        status = cands.flat(gp.status, np.int64)
        coords = [(cands.flat(gp[k], np.float64) if k in gp.fields else None) for k in ("vx", "vy", "vz")]
        if coords[0] is None:
            missing.add("GenPart_vx")   # no extended GenPart: no true Lxy

        gen = np.full(len(legs["kind"]), -1, dtype=np.int64)
        dr = np.full(len(legs["kind"]), np.nan)
        # Muon legs: NanoAOD's gen match
        mu = layout["colls"][0]
        if mu is not None and "genPartIdx" in mu.fields and len(layout["pos"][0]):
            local = cands.flat(mu.genPartIdx, np.int64)
            gen[layout["pos"][0]] = truth.globalise(local, layout["evt"][0], gen_starts, gen_counts)
        # DSA legs: nearest final-state gen muon in Delta R
        dsa = layout["colls"][1]
        if dsa is not None and len(layout["pos"][1]):
            gmu = (abs_pdg == 13) & (status == 1)
            gen_evt = np.repeat(np.arange(nev), gen_counts)
            g_global = np.nonzero(gmu)[0]
            g_counts = np.bincount(gen_evt[gmu], minlength=nev)
            geta, gphi = cands.flat(gp.eta, np.float64)[gmu], cands.flat(gp.phi, np.float64)[gmu]
            gq = -np.sign(pdg[gmu])
            n_dsa = layout["n"][1]
            match, best_dr = truth.match_by_dr(
                legs["eta"][layout["pos"][1]], legs["phi"][layout["pos"][1]], legs["charge"][layout["pos"][1]],
                n_dsa, geta, gphi, gq, g_global, g_counts, self.dsa_max_dr, self.dsa_same_charge)
            gen[layout["pos"][1]] = match
            dr[layout["pos"][1]] = np.where(np.isfinite(best_dr), best_dr, np.nan)

        walk = truth.walk_ancestors(gen, mother, abs_pdg, self.llp_pdgids, self.max_depth)
        lt = truth.leg_truth(gen, walk, flags, abs_pdg, *coords, prompt_quarkonia=self.prompt_quarkonia)
        lt["dr"] = dr

        # gen LLPs with >= 2 final-state muon descendants (for the efficiency)
        gmu_all = np.nonzero((abs_pdg == 13) & (status == 1))[0]
        gwalk = truth.walk_ancestors(gmu_all, mother, abs_pdg, self.llp_pdgids, self.max_depth)
        gtruth = truth.leg_truth(gmu_all, gwalk, flags, abs_pdg, *coords, prompt_quarkonia=False)
        has = gwalk["llp"] >= 0
        llps, first, n_mu = np.unique(gwalk["llp"][has], return_index=True, return_counts=True)
        two = n_mu >= 2
        gen_evt_all = np.repeat(np.arange(nev), gen_counts)
        llp_info = {"llp": llps[two], "gen_lxy": gtruth["gen_lxy"][has][first][two],
                    "evt": gen_evt_all[llps[two]]}
        return lt, walk, llp_info

    @staticmethod
    def _fill_ancestors(hists, lt, walk):
        matched = lt["matched"]
        keep = matched[walk["anc_item"]]
        hists["ancestor_pdgid"].fill(pdgid=walk["anc_pdg"][keep])
        hists["mother_pdgid"].fill(pdgid=walk["mother_pdg"][matched & (walk["mother_pdg"] > 0)])

    @staticmethod
    def _fill_llp_efficiency(hists, cut, info, codes, t1, pair_type, w_evt):
        llp, lxy = info["llp"], info["gen_lxy"]
        w = w_evt[info["evt"]]
        ok = np.isfinite(lxy)
        cut["llp_to_mumu"] = len(llp)
        hists["llp_den"].fill(gen_lxy=lxy[ok], weight=w[ok])
        sig = codes == truth.CODES["signal"]
        found_any = np.isin(llp, t1["llp"][sig])
        cut["llp_to_mumu_found"] = int(found_any.sum())
        sel = ok & found_any
        hists["llp_num"].fill(found="any", gen_lxy=lxy[sel], weight=w[sel])
        for t in PAIR_TYPES:
            found = np.isin(llp, t1["llp"][sig & (pair_type == t)])
            sel = ok & found
            hists["llp_num"].fill(found=cands.PAIR_NAMES[t], gen_lxy=lxy[sel], weight=w[sel])

    # ------------------------------------------------------------- hists --
    @staticmethod
    def _fill(h, c, d, legs, labels, weight, codes, gen_lxy):
        ptype = c["pair_type"].astype(np.int64)

        def fill(name, values, mask=None, **extra):
            values = np.asarray(values, dtype=np.float64)
            sel = np.isfinite(values)
            if mask is not None:
                sel &= mask
            vals = values[sel]
            if isinstance(h[name].axes[name], hist.axis.IntCategory):
                vals = np.rint(vals).astype(np.int64)
            h[name].fill(category=labels[sel], pair_type=ptype[sel], weight=weight[sel],
                         **{name: vals}, **{k: (v[sel] if isinstance(v, np.ndarray) else v)
                                            for k, v in extra.items()})

        fill("mass", d["mass"])
        fill("pt", d["pt"])
        fill("lxy", d["lxy_bs"])
        fill("lxy_sig", d["lxy_bs_sig"])
        fill("vxy", c["vxy"])
        fill("lxy_cp", d["lxy_cp"])
        fill("norm_chi2", c["normChi2"])
        fill("cos_alpha_xy", d["cos_alpha_xy"])
        fill("dca", c["dca"], c["dca"] >= 0)
        fill("delta_r", c["dR"])
        fill("dr_prox", c["dRprox"], c["dRprox"] >= 0)
        fill("charge", d["charge"], np.isin(d["charge"], (-2, 0, 2)))
        fill("iso04_max", _nanmax2(c["displacedTrackIso04Dimuon1"], c["displacedTrackIso04Dimuon2"]))
        fill("hits_in_front_max", _nanmax2(c["hitsInFrontOfVert1"], c["hitsInFrontOfVert2"]))
        fill("miss_hits_after_max", _nanmax2(c["missHitsAfterVert1"], c["missHitsAfterVert2"]))
        fill("momenta_at_vertex", d["momenta_at_vertex"])
        fill("shared_segments_frac", d["shared_segments_frac"])
        for i, leg in enumerate(("mu1", "mu2"), start=1):
            pos = c[leg + "_pos"]
            fill("leg_pt", legs["pt"][pos], leg=i)
            fill("leg_eta", legs["eta"][pos], leg=i)
            fill("leg_dxy_sig", cands._ratio(np.abs(legs["dxyBS"][pos]), legs["dxyBSErr"][pos]), leg=i)

        sig = codes == truth.CODES["signal"]
        for method, reco in (("fit", d["lxy_bs"]), ("crossing", d["lxy_cp"])):
            mask = sig & np.isfinite(reco) & np.isfinite(gen_lxy)
            h["lxy_residual"].fill(pair_type=ptype[mask], method=method, gen_lxy=gen_lxy[mask],
                                   residual=(reco - gen_lxy)[mask], weight=weight[mask])

    # ------------------------------------------------------------- skims --
    def _skim_table(self, events, md, c, d, legs, t1, t2, labels, codes, same_muon, weight, gen_lxy):
        n = len(c["evt"])
        evt = c["evt"]
        nev = len(events)
        cols = {}
        ev = {}
        for name in EVENT_FIELDS:
            ev[name] = (cands.np_(events[name]) if name in events.fields else np.zeros(nev, dtype=np.int64))
            cols[name] = ev[name][evt]
        cols["split_u"] = cands.split_u(ev["run"], ev["luminosityBlock"], ev["event"], self.split_seed)[evt]
        for coll in ("Muon", "DSAMuon") + tuple(name for _, name, _, _ in cands.PAIR_COLLECTIONS):
            cols["n" + coll] = cands.counts(cands.collection(events, coll), nev)[evt]
        npv = (cands.np_(events.PV.npvsGood, np.int64) if "PV" in events.fields and "npvsGood" in events.PV.fields
               else np.full(nev, -1, dtype=np.int64))
        cols["PV_npvsGood"] = npv[evt]
        trig_any = np.zeros(nev, dtype=bool)
        hlt = events.HLT if "HLT" in events.fields else None
        for path in self.hlt_paths:
            if hlt is not None and path in hlt.fields:
                bit = cands.np_(hlt[path], bool)
                trig_any |= bit
                cols["HLT_" + path] = bit.astype(np.int8)[evt]
            else:
                cols["HLT_" + path] = np.full(n, -1, dtype=np.int8)
        cols["trigger_any"] = trig_any.astype(np.int8)[evt]

        cols["pair_type"] = c["pair_type"]
        cols["cand_index"] = c["cand_index"]
        for name in cands.VERTEX_FIELDS:
            cols[name] = c[name].astype(np.float32)
        for name in cands.DERIVED_FIELDS:
            cols[name] = d[name]
        for leg in ("mu1", "mu2"):
            pos = c[leg + "_pos"]
            for name in cands.LEG_FEATURES:
                cols["%s_%s" % (leg, name)] = legs[name][pos]
            cols[leg + "_kind"] = legs["kind"][pos]
            cols[leg + "_idx"] = legs["idx"][pos]
            for name in cands.REFIT_FEATURES:
                cols["%s_refit_%s" % (leg, name)] = c["%s_refit_%s" % (leg, name)].astype(np.float32)
        cols["label"] = labels.astype(str)
        cols["label_code"] = codes
        cols["weight"] = weight
        for leg, t in (("mu1", t1), ("mu2", t2)):
            for name in TRUTH_LEG_COLUMNS:
                if t is None:
                    fill = np.nan if name in ("gen_lxy", "gen_l3d", "dr") else 0
                    cols["%s_gen_%s" % (leg, name)] = np.full(n, fill)
                else:
                    cols["%s_gen_%s" % (leg, name)] = t[name]
        cols["gen_lxy"] = gen_lxy
        cols["gen_same_muon"] = same_muon
        cols["dataset"] = np.full(n, md["dataset"], dtype=object).astype(str)
        for name in METADATA_COLUMNS:
            cols[name] = np.full(n, str(md.get(name, "")), dtype=object).astype(str)
        if self.skim_preselection:
            keep = skim_mask(cols, self.skim_preselection)
            if not keep.any():
                return None              # nothing to write (awkward also cannot zip empty string columns)
            cols = {k: np.asarray(a)[keep] for k, a in cols.items()}
        return ak.zip({k: ak.Array(np.asarray(a)) for k, a in cols.items()}, depth_limit=1)

    def _write_skim(self, table, md):
        """Write one chunk's skim to <skim_dest>/<dataset>/<file>_<start>-<stop>.parquet; return its URL."""
        stem = md.get("fileuuid") or hashlib.sha1(md["filename"].encode()).hexdigest()[:16]
        if isinstance(stem, bytes):
            stem = stem.hex()
        url = storage.join(self.skim_dest, _safe_path(md["dataset"]),
                           "%s_%d-%d.parquet" % (stem, md["entrystart"], md["entrystop"]))
        storage.write_bytes(url, storage.parquet_bytes(table), self.skim_storage_options, self._skim_token)
        return url


def skim_mask(cols, expressions):
    """Rows of a skim table ({column: array}) passing every expression (pandas eval, like dataset.preselection).

    Each expression is evaluated on a frame of only the columns it names.
    """
    import pandas as pd

    n = len(next(iter(cols.values())))
    mask = np.ones(n, dtype=bool)
    for expr in expressions:
        names = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", expr)) & set(cols)
        if not names:
            raise ValueError("skim.preselection %r names no skim column" % expr)
        frame = pd.DataFrame({k: np.asarray(cols[k]) for k in names})
        mask &= np.asarray(frame.eval(expr), dtype=bool)
    return mask
