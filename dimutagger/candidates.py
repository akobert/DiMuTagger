"""Dimuon-vertex candidates from LLPNanoAOD, as flat numpy arrays per chunk.

A candidate is one row of a LLPNanoAOD muon-vertex table
(LLPnanoAOD/plugins/MuonVertexTableProducer.cc):

    pair_type  collection          leg 1     leg 2
    0          PatMuonVertex       Muon      Muon
    1          PatDSAMuonVertex    Muon      DSAMuon
    2          DSAMuonVertex       DSAMuon   DSAMuon

Facts about those tables that shape this module:

- A row exists only if the Kalman fit is valid and the two-track DCA is
  <= 15 cm (or could not be computed), so ``isValid`` is always 1.
- ``originalMuonIdx1/2`` index Muon or DSAMuon by the table (leg 1 of
  PatDSAMuonVertex is always the Muon). All columns are floats, indices too.
- ``vxy`` is measured from (0, 0), not from the beam spot; ``vxySigma`` ignores
  the x-y covariance. ``lxy_bs`` here is recomputed from ``vx, vy`` and the
  ``BS`` table, with the same error approximation.
- There is no dimuon mass, pT or pointing angle. They are computed from the
  refitted tracks (``<table>RefittedTracks``, rows ``refittedTrackIdx1/2``:
  momenta at the vertex) and fall back to the legs' own momenta, flagged by
  ``momenta_at_vertex = 0``, when a file has no refitted tracks.

Legs: Muon and DSAMuon are concatenated per event, so leg ``k`` of event ``e``
is ``Muon[k]`` for ``k < nMuon`` and ``DSAMuon[k - nMuon]`` otherwise.
Branches a file lacks are NaN and reported in ``missing``.
"""

import awkward as ak
import numpy as np

from . import truth

MUON_MASS = 0.1056583755

# (pair_type, vertex table, leg-1 kind, leg-2 kind); kind 0 = Muon, 1 = DSAMuon
PAIR_COLLECTIONS = (
    (0, "PatMuonVertex", 0, 0),
    (1, "PatDSAMuonVertex", 0, 1),
    (2, "DSAMuonVertex", 1, 1),
)
PAIR_NAMES = {0: "pat_pat", 1: "pat_dsa", 2: "dsa_dsa"}
LEG_COLLECTIONS = {0: "Muon", 1: "DSAMuon"}

# Vertex-table columns copied to the candidate under their own names.
VERTEX_FIELDS = (
    "isValid", "vxy", "vxySigma", "vxyz", "vxyzSigma", "chi2", "ndof", "normChi2",
    "vx", "vy", "vz", "vxErr", "vyErr", "vzErr", "t", "tErr",
    "dR", "dRprox", "dca", "dcaStatus", "dcax", "dcay", "dcaz",
    "hitsInFrontOfVert1", "hitsInFrontOfVert2", "missHitsAfterVert1", "missHitsAfterVert2",
    "displacedTrackIso03Dimuon1", "displacedTrackIso04Dimuon1",
    "displacedTrackIso03Dimuon2", "displacedTrackIso04Dimuon2",
    "displacedTrackIso03Muon1", "displacedTrackIso04Muon1",
    "displacedTrackIso03Muon2", "displacedTrackIso04Muon2",
    "refittedTrackIso03Dimuon1", "refittedTrackIso04Dimuon1",
    "refittedTrackIso03Dimuon2", "refittedTrackIso04Dimuon2",
    "refittedTrackIso03Muon1", "refittedTrackIso04Muon1",
    "refittedTrackIso03Muon2", "refittedTrackIso04Muon2",
    "originalMuonIdx1", "originalMuonIdx2", "isDSAMuon1", "isDSAMuon2",
    "refittedTrackIdx1", "refittedTrackIdx2",
)
# hitsInFrontOfVert*, missHitsAfterVert* and refittedTrack* are absent from
# LLPnanoAODv1 files: they become NaN and are reported, never an error.

# Leg variables (float32 in the skims; NaN where the leg's collection lacks it).
LEG_COMMON = (
    "pt", "ptErr", "eta", "phi", "charge", "dxy", "dz", "normChi2",
    "trkNumPlanes", "trkNumHits", "trkNumDTHits", "trkNumCSCHits", "outerEta", "outerPhi",
    "dzPV", "dzPVErr", "dxyPVTraj", "dxyPVTrajErr", "dxyPVSigned", "dxyPVSignedErr",
    "ip3DPVSigned", "ip3DPVSignedErr", "dxyBS", "dxyBSErr", "dzBS", "dzBSErr",
    "dxyBSTraj", "dxyBSTrajErr", "dxyBSSigned", "dxyBSSignedErr", "ip3DBSSigned", "ip3DBSSignedErr",
)
LEG_MUON_ONLY = (
    "dxyErr", "dzErr", "trkPt", "trkPtErr", "trkNumPixelHits", "trkNumTrkLayers",
    "isGlobal", "isTracker", "isStandalone", "isPFcand", "looseId", "mediumId", "tightId", "softId",
    "pfRelIso04_all", "tkRelIso", "sip3d", "nStations", "nTrackerLayers", "segmentComp",
    "innerVx", "innerVy", "innerVz",
)
LEG_DSA_ONLY = (
    "etaErr", "phiErr", "displacedID", "nSegments", "nDTSegments", "nCSCSegments",
    "muonMatch1", "muonMatch1idx", "muonMatch2", "muonMatch2idx", "muonMatch3", "muonMatch3idx",
    "muonMatch4", "muonMatch4idx", "muonMatch5", "muonMatch5idx",
)
LEG_FEATURES = LEG_COMMON + LEG_MUON_ONLY + LEG_DSA_ONLY
LEG_EXPECTED = {0: LEG_COMMON + LEG_MUON_ONLY, 1: LEG_COMMON + LEG_DSA_ONLY}

REFIT_FEATURES = (
    "pt", "ptErr", "px", "py", "pz", "eta", "phi", "charge", "normChi2", "ndof",
    "dxyBS", "dxyBSErr", "dzBS", "dzBSErr", "dxyPVSigned", "dxyPVSignedErr",
    "ip3DPVSigned", "ip3DPVSignedErr", "dzPV", "dzPVErr",
)

DERIVED_FIELDS = (
    "lxy_bs", "lxy_bs_err", "lxy_bs_sig", "lxy_pv", "lxy_pv_err", "lxy_pv_sig",
    "l3d_pv", "l3d_pv_err", "l3d_pv_sig", "lxy_cp",
    "mass", "pt", "eta", "phi", "charge", "momenta_at_vertex", "cos_alpha_xy", "cos_alpha_3d",
    "shared_segments", "shared_segments_frac", "dsa_common_pat",
)


# -------------------------------------------------------------- helpers --

def np_(array, dtype=None):
    out = ak.to_numpy(array)
    return out if dtype is None else out.astype(dtype)


def flat(array, dtype=None):
    return np_(ak.flatten(array, axis=1), dtype)


def counts(collection, nev):
    if collection is None:
        return np.zeros(nev, dtype=np.int64)
    return np_(ak.num(collection, axis=1), np.int64)


def collection(events, name):
    return events[name] if name in events.fields else None


def _column(coll, name, missing, label, n, dtype=np.float64):
    """Flat column `name` of `coll`, or NaN (and `label_name` added to missing)."""
    if coll is not None and name in coll.fields:
        return flat(coll[name], dtype)
    if coll is not None:
        missing.add("%s_%s" % (label, name))
    return np.full(n, np.nan, dtype=dtype)


def _ratio(num, den):
    num = np.asarray(num, dtype=np.float64)
    den = np.asarray(den, dtype=np.float64)
    out = np.full(len(num), np.nan)
    ok = np.isfinite(num) & np.isfinite(den) & (den > 0)
    out[ok] = num[ok] / den[ok]
    return out


def _int_index(values):
    """Float index column -> int64, NaN -> -1."""
    values = np.asarray(values, dtype=np.float64)
    return np.where(np.isfinite(values), np.rint(values), -1).astype(np.int64)


def per_event_point(events, name, nev, missing):
    """(x, y, z) per event of the BS table (one row) or the PV record; zeros if absent."""
    if name not in events.fields:
        missing.add(name)
        return np.zeros(nev), np.zeros(nev), np.zeros(nev)
    coll = events[name]
    out = []
    for c in ("x", "y", "z"):
        if c not in coll.fields:
            missing.add("%s_%s" % (name, c))
            out.append(np.zeros(nev))
            continue
        arr = coll[c]
        if arr.ndim > 1:   # BS is a one-row collection (nBS = 1)
            arr = ak.fill_none(ak.firsts(arr, axis=1), 0.0)
        out.append(np_(arr, np.float64))
    return tuple(out)


# ------------------------------------------------------------------ split --

def _splitmix64(x):
    x = np.asarray(x, dtype=np.uint64)
    with np.errstate(over="ignore"):
        x = x + np.uint64(0x9E3779B97F4A7C15)
        z = x
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return z ^ (z >> np.uint64(31))


def split_u(run, lumi, event, seed=0):
    """Reproducible uniform number in [0, 1) per (run, lumi, event, seed)."""
    h = _splitmix64(np.full(len(run), int(seed) & 0xFFFFFFFFFFFFFFFF, dtype=np.uint64)
                    ^ np.asarray(run, dtype=np.uint64))
    h = _splitmix64(h ^ np.asarray(lumi, dtype=np.uint64))
    h = _splitmix64(h ^ np.asarray(event, dtype=np.uint64))
    return (h >> np.uint64(11)).astype(np.float64) * (2.0 ** -53)


# ------------------------------------------------------------------- legs --

def build_legs(events, missing):
    """Flat leg arrays (Muon then DSAMuon per event) and their layout."""
    nev = len(events)
    colls = {kind: collection(events, name) for kind, name in LEG_COLLECTIONS.items()}
    if colls[1] is None:
        missing.add("DSAMuon")
    n = {kind: counts(colls[kind], nev) for kind in colls}
    n_legs = n[0] + n[1]
    leg_start = truth.event_starts(n_legs)
    total = int(n_legs.sum())
    pos, local, evt = {}, {}, {}
    for kind in (0, 1):
        evt[kind] = np.repeat(np.arange(nev), n[kind])
        local[kind] = np.arange(len(evt[kind])) - truth.event_starts(n[kind])[evt[kind]]
        pos[kind] = leg_start[evt[kind]] + local[kind] + (n[0][evt[kind]] if kind == 1 else 0)

    legs = {}
    for name in LEG_FEATURES:
        out = np.full(total, np.nan, dtype=np.float32)
        for kind in (0, 1):
            if colls[kind] is None or name not in LEG_EXPECTED[kind]:
                continue
            out[pos[kind]] = _column(colls[kind], name, missing, LEG_COLLECTIONS[kind], len(pos[kind]))
        legs[name] = out
    legs["kind"] = np.zeros(total, dtype=np.int8)
    legs["kind"][pos[1]] = 1
    legs["idx"] = np.zeros(total, dtype=np.int64)
    for kind in (0, 1):
        legs["idx"][pos[kind]] = local[kind]
    legs["evt"] = np.repeat(np.arange(nev), n_legs)
    layout = {"n": n, "n_legs": n_legs, "leg_start": leg_start, "pos": pos, "local": local, "evt": evt,
              "colls": colls}
    return legs, layout


# ------------------------------------------------------------- candidates --

def build_candidates(events, legs, layout, missing):
    """All candidates of the chunk: dict of flat arrays, one entry per candidate.

    Candidates whose leg or refitted-track index is out of range keep NaN leg
    variables and are flagged in ``bad_leg_index`` / ``bad_refit_index``.
    """
    nev = len(events)
    n, leg_start = layout["n"], layout["leg_start"]
    parts = []
    for ptype, cname, k1, k2 in PAIR_COLLECTIONS:
        vtx = collection(events, cname)
        if vtx is None:
            missing.add(cname)
            continue
        nv = counts(vtx, nev)
        evt = np.repeat(np.arange(nev), nv)
        m = len(evt)
        c = {"evt": evt, "cand_index": np.arange(m) - truth.event_starts(nv)[evt],
             "pair_type": np.full(m, ptype, dtype=np.int8)}
        for name in VERTEX_FIELDS:
            c[name] = _column(vtx, name, missing, cname, m)
        bad = np.zeros(m, dtype=bool)
        for leg, kind in (("mu1", k1), ("mu2", k2)):
            idx = _int_index(c["originalMuonIdx%s" % leg[-1]])
            ok = (idx >= 0) & (idx < n[kind][evt])
            bad |= ~ok
            c[leg + "_pos"] = np.where(ok, leg_start[evt] + idx + (n[0][evt] if kind == 1 else 0), -1)
            c[leg + "_kind"] = np.full(m, kind, dtype=np.int8)
        c["bad_leg_index"] = bad

        refit = collection(events, cname + "RefittedTracks")
        nr = counts(refit, nev)
        r_start = truth.event_starts(nr)
        rcols = {name: _column(refit, name, missing, cname + "RefittedTracks", int(nr.sum()))
                 for name in REFIT_FEATURES} if refit is not None else None
        if refit is None:
            missing.add(cname + "RefittedTracks")
        bad_refit = np.zeros(m, dtype=bool)
        for leg in ("mu1", "mu2"):
            ridx = _int_index(c["refittedTrackIdx%s" % leg[-1]])
            have = rcols is not None
            ok = (ridx >= 0) & (ridx < nr[evt]) if have else np.zeros(m, dtype=bool)
            if have:
                bad_refit |= ~ok & np.isfinite(c["refittedTrackIdx%s" % leg[-1]])
            rpos = np.where(ok, r_start[evt] + ridx, 0)
            for name in REFIT_FEATURES:
                out = np.full(m, np.nan, dtype=np.float64)
                if have and len(rcols[name]):
                    out[ok] = rcols[name][rpos[ok]]
                c["%s_refit_%s" % (leg, name)] = out
        c["bad_refit_index"] = bad_refit
        parts.append(c)

    if not parts:
        return None
    return {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}


def leg_values(legs, pos, name, fill=np.nan):
    """legs[name] at candidate leg positions (-1 -> fill)."""
    arr = legs[name]
    out = np.full(len(pos), fill, dtype=np.float64 if np.issubdtype(arr.dtype, np.floating) else arr.dtype)
    ok = pos >= 0
    out[ok] = arr[pos[ok]]
    return out


def derive(c, legs, bs, pv):
    """Candidate quantities computed from the vertex, the BS/PV and the momenta."""
    evt = c["evt"]
    vx, vy, vz = c["vx"], c["vy"], c["vz"]
    ex, ey, ez = c["vxErr"], c["vyErr"], c["vzErr"]
    d = {}

    def displacement(ref, three_d):
        dx, dy = vx - ref[0][evt], vy - ref[1][evt]
        dz = vz - ref[2][evt] if three_d else np.zeros_like(dx)
        dist = np.sqrt(dx * dx + dy * dy + dz * dz)
        var = (dx * ex) ** 2 + (dy * ey) ** 2 + ((dz * ez) ** 2 if three_d else 0.0)
        err = _ratio(np.sqrt(var), dist)
        return dx, dy, dz, dist, err

    bx, by, _, d["lxy_bs"], d["lxy_bs_err"] = displacement(bs, False)
    d["lxy_bs_sig"] = _ratio(d["lxy_bs"], d["lxy_bs_err"])
    _, _, _, d["lxy_pv"], d["lxy_pv_err"] = displacement(pv, False)
    d["lxy_pv_sig"] = _ratio(d["lxy_pv"], d["lxy_pv_err"])
    px3, py3, pz3, d["l3d_pv"], d["l3d_pv_err"] = displacement(pv, True)
    d["l3d_pv_sig"] = _ratio(d["l3d_pv"], d["l3d_pv_err"])
    cp_ok = c["dcaStatus"] == 1
    d["lxy_cp"] = np.where(cp_ok, np.hypot(c["dcax"] - bs[0][evt], c["dcay"] - bs[1][evt]), np.nan)

    # Momenta: both legs' refitted tracks (at the vertex) if both exist, else
    # both legs' own momenta (at their point of closest approach).
    at_vertex = np.ones(len(evt), dtype=bool)
    for leg in ("mu1", "mu2"):
        for k in ("px", "py", "pz"):
            at_vertex &= np.isfinite(c["%s_refit_%s" % (leg, k)])
    mom = {}
    for leg in ("mu1", "mu2"):
        pt, eta, phi, lq = (leg_values(legs, c[leg + "_pos"], k) for k in ("pt", "eta", "phi", "charge"))
        rq = c["%s_refit_charge" % leg]
        mom[leg] = (np.where(at_vertex, c[leg + "_refit_px"], pt * np.cos(phi)),
                    np.where(at_vertex, c[leg + "_refit_py"], pt * np.sin(phi)),
                    np.where(at_vertex, c[leg + "_refit_pz"], pt * np.sinh(eta)),
                    np.where(at_vertex & np.isfinite(rq), rq, lq))
    px = mom["mu1"][0] + mom["mu2"][0]
    py = mom["mu1"][1] + mom["mu2"][1]
    pz = mom["mu1"][2] + mom["mu2"][2]
    energy = sum(np.sqrt(m[0] ** 2 + m[1] ** 2 + m[2] ** 2 + MUON_MASS ** 2) for m in mom.values())
    p2 = px * px + py * py + pz * pz
    d["mass"] = np.sqrt(np.maximum(energy * energy - p2, 0.0))
    d["pt"] = np.hypot(px, py)
    p = np.sqrt(p2)
    d["eta"] = np.where(d["pt"] > 0, np.arcsinh(_ratio(pz, d["pt"])), np.nan)
    d["phi"] = np.arctan2(py, px)
    d["charge"] = mom["mu1"][3] + mom["mu2"][3]
    d["momenta_at_vertex"] = at_vertex.astype(np.int8)
    d["cos_alpha_xy"] = _ratio(bx * px + by * py, d["lxy_bs"] * d["pt"])
    d["cos_alpha_3d"] = _ratio(px3 * px + py3 * py + pz3 * pz, d["l3d_pv"] * p)

    # Muon-DSA pairs: segments the DSA leg shares with the Muon leg (a muon
    # paired with its own DSA copy shares most of them)
    ptype = c["pair_type"]
    shared = np.full(len(evt), np.nan)
    is_pd = ptype == 1
    pat_idx = leg_values(legs, c["mu1_pos"], "idx", fill=-1)
    best = np.zeros(len(evt))
    for k in range(1, 6):
        nmatch = leg_values(legs, c["mu2_pos"], "muonMatch%d" % k)
        midx = leg_values(legs, c["mu2_pos"], "muonMatch%didx" % k)
        hit = np.isfinite(nmatch) & (midx == pat_idx)
        best = np.where(hit, np.maximum(best, nmatch), best)
    shared[is_pd] = best[is_pd]
    d["shared_segments"] = shared
    d["shared_segments_frac"] = _ratio(shared, leg_values(legs, c["mu2_pos"], "nSegments"))
    # DSA-DSA pairs: both legs' best segment match is the same Muon
    common = np.full(len(evt), np.nan)
    is_dd = ptype == 2
    m1, i1 = (leg_values(legs, c["mu1_pos"], k) for k in ("muonMatch1", "muonMatch1idx"))
    m2, i2 = (leg_values(legs, c["mu2_pos"], k) for k in ("muonMatch1", "muonMatch1idx"))
    same = (m1 > 0) & (m2 > 0) & (i1 == i2) & (i1 >= 0)
    common[is_dd] = same[is_dd].astype(np.float64)
    known = is_dd & np.isfinite(m1) & np.isfinite(m2)
    common[is_dd & ~known] = np.nan
    d["dsa_common_pat"] = common
    return d
