#!/usr/bin/env python3
"""Check LLPNanoAOD files against what DiMuTagger reads (uproot only, no coffea).

    python3 scripts/inspect_file.py examples/*.root
    python3 scripts/inspect_file.py root://xcache//store/group/lpcmetx/SIDM/... --json report.json

For each file: Events/Runs entries; which collections DiMuTagger uses exist
and how many rows they have; which expected branches are missing (e.g.
refitted tracks and hit-pattern branches in LLPnanoAODv1); the branch types of
the index columns; and index sanity (vertex legs and refitted-track indices
within their collections) over the first --entries events.
"""

import argparse
import json
import os
import sys

import _bootstrap  # noqa: F401
import numpy as np  # noqa: E402

from dimutagger import candidates as cands  # noqa: E402

EXTRA = {
    "GenPart": ("pdgId", "status", "statusFlags", "genPartIdxMother", "pt", "eta", "phi", "vx", "vy", "vz"),
    "BS": ("x", "y", "z"),
    "PV": ("x", "y", "z", "npvsGood"),
}


def inspect(path, entries=1000):
    import awkward as ak
    import uproot

    report = {"file": path, "problems": []}
    with uproot.open(path) as handle:
        report["trees"] = sorted({k.split(";")[0] for k in handle.keys()})
        if "Events" not in handle:
            report["problems"].append("no Events tree")
            return report
        tree = handle["Events"]
        report["entries"] = tree.num_entries
        keys = set(tree.keys())
        if "Runs" in handle:
            runs = handle["Runs"]
            report["runs_entries"] = runs.num_entries
            for b in ("genEventCount", "genEventSumw"):
                if b in runs.keys():
                    report["runs_" + b] = float(np.sum(runs[b].array(library="np")))
        expected = {}
        for _, name, _, _ in cands.PAIR_COLLECTIONS:
            expected[name] = cands.VERTEX_FIELDS
            expected[name + "RefittedTracks"] = ("idx", "isDSAMuon", "originalMuonIdx") + cands.REFIT_FEATURES
        expected["Muon"] = cands.LEG_EXPECTED[0] + ("genPartIdx",)
        expected["DSAMuon"] = cands.LEG_EXPECTED[1]
        expected.update(EXTRA)
        colls = {}
        for coll, fields in expected.items():
            present = [f for f in fields if "%s_%s" % (coll, f) in keys]
            missing = [f for f in fields if "%s_%s" % (coll, f) not in keys]
            counter = "n" + coll
            colls[coll] = {"present": len(present), "missing": missing, "has_counter": counter in keys}
            if counter in keys:
                n = tree[counter].array(library="np", entry_stop=entries)
                colls[coll]["mean_rows"] = float(n.mean()) if len(n) else 0.0
        report["collections"] = colls
        report["has_DSAMuon_mass"] = "DSAMuon_mass" in keys
        report["has_genWeight"] = "genWeight" in keys
        report["hlt_paths"] = sorted(k[4:] for k in keys if k.startswith("HLT_DoubleL2Mu"))
        index_types = {}
        for _, name, _, _ in cands.PAIR_COLLECTIONS:
            for f in ("originalMuonIdx1", "refittedTrackIdx1"):
                b = "%s_%s" % (name, f)
                if b in keys:
                    index_types[b] = str(tree[b].interpretation)
        report["index_types"] = index_types
        report["version_guess"] = ("LLPnanoAODv2-like (refitted tracks)"
                                   if "PatMuonVertexRefittedTracks_pt" in keys else "LLPnanoAODv1-like (no refitted tracks)")

        # index sanity on the first `entries` events
        sanity = {}
        n_leg = {0: tree["nMuon"].array(library="np", entry_stop=entries) if "nMuon" in keys else None,
                 1: tree["nDSAMuon"].array(library="np", entry_stop=entries) if "nDSAMuon" in keys else None}
        for _, name, k1, k2 in cands.PAIR_COLLECTIONS:
            if "n" + name not in keys:
                continue
            arrs = tree.arrays([b for b in ("%s_originalMuonIdx1" % name, "%s_originalMuonIdx2" % name,
                                            "%s_refittedTrackIdx1" % name, "%s_refittedTrackIdx2" % name)
                                if b in keys], entry_stop=entries)
            res = {"rows": int(ak.sum(tree["n" + name].array(entry_stop=entries)))}
            for leg, kind in (("1", k1), ("2", k2)):
                b = "%s_originalMuonIdx%s" % (name, leg)
                if b in arrs.fields and n_leg[kind] is not None:
                    idx = arrs[b]
                    nmax = ak.Array(n_leg[kind])[:, None] * ak.ones_like(idx)
                    bad = ak.sum((idx < 0) | (idx >= nmax))
                    res["bad_leg%s" % leg] = int(bad)
                b = "%s_refittedTrackIdx%s" % (name, leg)
                rc = "n%sRefittedTracks" % name
                if b in arrs.fields and rc in keys:
                    nref = ak.Array(tree[rc].array(library="np", entry_stop=entries))
                    idx = arrs[b]
                    bad = ak.sum((idx < 0) | (idx >= nref[:, None] * ak.ones_like(idx)))
                    res["bad_refit%s" % leg] = int(bad)
            sanity[name] = res
            for k, v in res.items():
                if k.startswith("bad") and v:
                    report["problems"].append("%s: %d %s" % (name, v, k))
        report["index_sanity"] = sanity
    for coll in ("PatMuonVertex", "Muon", "BS"):
        if not report["collections"].get(coll, {}).get("has_counter"):
            report["problems"].append("missing collection %s" % coll)
    return report


def print_report(r):
    print("=" * 100)
    print(r["file"])
    if "entries" not in r:
        print("  problems:", r["problems"])
        return
    print("  Events: %d   %s   genWeight: %s   DSAMuon_mass: %s" % (
        r["entries"], r["version_guess"], r["has_genWeight"], r["has_DSAMuon_mass"]))
    if "runs_entries" in r:
        print("  Runs: %d entries, genEventCount %s, genEventSumw %s" % (
            r["runs_entries"], r.get("runs_genEventCount"), r.get("runs_genEventSumw")))
    print("  HLT DoubleL2Mu paths: %s" % (", ".join(r["hlt_paths"]) or "none"))
    print("  %-34s %8s %9s  missing branches" % ("collection", "present", "rows/evt"))
    for coll, info in r["collections"].items():
        rows = "%.2f" % info["mean_rows"] if "mean_rows" in info else ("-" if not info["has_counter"] else "")
        miss = info["missing"]
        txt = ", ".join(miss[:8]) + (" ... (+%d)" % (len(miss) - 8) if len(miss) > 8 else "")
        print("  %-34s %8d %9s  %s" % (coll, info["present"], rows, txt))
    print("  index column types: %s" % r["index_types"])
    print("  index sanity: %s" % r["index_sanity"])
    print("  problems: %s" % (r["problems"] or "none"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="+")
    parser.add_argument("--entries", type=int, default=1000, help="events used for row counts and index checks")
    parser.add_argument("--json", help="also write the reports to this JSON file")
    args = parser.parse_args(argv)
    reports = []
    for path in args.files:
        try:
            r = inspect(path, args.entries)
        except Exception as exc:  # noqa: BLE001 - report and continue with the next file
            r = {"file": path, "problems": ["%s: %s" % (type(exc).__name__, exc)]}
        reports.append(r)
        print_report(r)
    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)) or ".", exist_ok=True)
        with open(args.json, "w") as handle:
            json.dump(reports, handle, indent=1, default=str)
    return 1 if any(r["problems"] for r in reports) else 0


if __name__ == "__main__":
    sys.exit(main())
