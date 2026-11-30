"""Synthetic LLPNanoAOD files with hand-built events and known truth.

Branches follow the LLPNanoAOD producers (LLPnanoAOD/plugins/*.cc) and the
standard NanoAOD Muon/GenPart/PV/HLT branches: every LLPNanoAOD column is a
float (indices included), BS is a one-row collection, PV a singleton. Files are
TTrees with nX counters (uproot mktree + extend).

signal (4Mu_500GeV_1p2GeV_9p6mm, LLPnanoAODv2-like: refitted tracks present)
    ev 0  Bs(35) -> Zd_a Zd_b (pdgId 32, each with a copy).
          Zd_a -> mu- mu+ at Lxy 5 cm from the PV: Muon 0, Muon 1; Muon 0 is
                  also reconstructed as DSAMuon 0 (12 segments, 10 shared).
          Zd_b -> mu- mu+ at Lxy 200 cm: DSAMuon 1, DSAMuon 2 only.
          PatMuonVertex    (M0, M1)  -> signal
          PatDSAMuonVertex (M0, D0)  -> other (same gen muon)
                           (M0, D1)  -> llp_partial
                           (M1, D2)  -> llp_partial
          DSAMuonVertex    (D0, D1)  -> llp_partial
                           (D1, D2)  -> signal
    ev 1  Z -> mu mu (prompt) + a DSA muon far from any gen muon
          PatMuonVertex    (M0, M1)  -> prompt
          PatDSAMuonVertex (M0, D0)  -> unmatched
    ev 2  no muons, no candidates

background (QCD_Pt50To80, LLPnanoAODv1-like: no refitted tracks, no
            hitsInFrontOfVert / missHitsAfterVert / refittedTrack* columns)
    Runs tree: genEventCount 4, genEventSumw 8 (Events has 4 events, weight 1
    -> sumw 4; the Runs value is only a cross-check).
    ev 0  b -> B0 -> mu D-, D- -> mu ; plus an unmatched muon
          PatMuonVertex (0,1) heavy_flavour, (0,2) heavy_flavour
    ev 1  one muon; PatMuonVertex (0, 5) -> dropped (bad leg index)
    ev 2  K+ -> mu, pi- -> mu decays in flight, as DSA muons -> other
    ev 3  prompt J/psi -> mu mu -> prompt

data (DoubleMuon_2018C): no GenPart, no genWeight; one Muon-Muon candidate.
"""

import json
import os

import awkward as ak
import numpy as np
import uproot

PV = (0.02, -0.01, 1.5)        # gen primary vertex (cm)
BS = (0.10, -0.05, 0.3)        # reco beam spot (cm), off the origin on purpose
RECO_PV = (0.11, -0.04, 1.49)  # reco PV

PROMPT = 1 << 0
HADRON_DECAY = 1 << 6
LAST_COPY = 1 << 13

HLT_PATHS = ("DoubleL2Mu23NoVtx_2Cha", "DoubleL2Mu23NoVtx_2Cha_CosmicSeed",
             "DoubleL2Mu25NoVtx_2Cha_Eta2p4", "DoubleL2Mu25NoVtx_2Cha_CosmicSeed_Eta2p4")

GEN_FIELDS = {
    "pdgId": np.int32, "status": np.int32, "statusFlags": np.uint16, "genPartIdxMother": np.int16,
    "pt": np.float32, "eta": np.float32, "phi": np.float32, "mass": np.float32,
    "vx": np.float32, "vy": np.float32, "vz": np.float32,
    # GenParticlesExtendedProducer also writes px, py, pz (renamed by DiMuSchema)
    "px": np.float32, "py": np.float32, "pz": np.float32,
}
IP_FIELDS = ("dzPV", "dzPVErr", "dxyPVTraj", "dxyPVTrajErr", "dxyPVSigned", "dxyPVSignedErr", "ip3DPVSigned",
             "ip3DPVSignedErr", "dxyBS", "dxyBSErr", "dzBS", "dzBSErr", "dxyBSTraj", "dxyBSTrajErr",
             "dxyBSSigned", "dxyBSSignedErr", "ip3DBSSigned", "ip3DBSSignedErr")
MUON_FIELDS = dict(
    {"pt": np.float32, "eta": np.float32, "phi": np.float32, "mass": np.float32, "charge": np.int32,
     "ptErr": np.float32, "dxy": np.float32, "dxyErr": np.float32, "dz": np.float32, "dzErr": np.float32,
     "isGlobal": np.bool_, "isTracker": np.bool_, "isStandalone": np.bool_, "isPFcand": np.bool_,
     "looseId": np.bool_, "mediumId": np.bool_, "tightId": np.bool_, "softId": np.bool_,
     "pfRelIso04_all": np.float32, "tkRelIso": np.float32, "sip3d": np.float32, "segmentComp": np.float32,
     "nStations": np.uint8, "nTrackerLayers": np.uint8, "genPartIdx": np.int16, "genPartFlav": np.uint8},
    # MuonExtendedTableProducer (all float)
    **{k: np.float32 for k in ("idx", "trkPt", "trkPtErr") + IP_FIELDS + (
        "trkNumPlanes", "trkNumHits", "trkNumDTHits", "trkNumCSCHits", "normChi2", "trkNumPixelHits",
        "trkNumTrkLayers", "outerEta", "outerPhi", "innerVx", "innerVy", "innerVz", "innerPt", "innerEta",
        "innerPhi") + tuple("dsaMatch%d%s" % (k, s) for k in range(1, 6) for s in ("", "idx"))},
)
DSA_FIELDS = {k: np.float32 for k in (
    "idx", "pt", "ptErr", "eta", "etaErr", "phi", "phiErr", "charge", "dxy", "dz", "vx", "vy", "vz", "chi2",
    "ndof", "trkNumPlanes", "trkNumHits", "trkNumDTHits", "trkNumCSCHits", "normChi2", "outerEta", "outerPhi")
    + IP_FIELDS + ("displacedID",) + tuple("muonMatch%d%s" % (k, s) for k in range(1, 6) for s in ("", "idx"))
    + ("nSegments", "nDTSegments", "nCSCSegments")}
VTX_V2 = (
    "isValid", "vxy", "vxySigma", "vxyz", "vxyzSigma", "chi2", "ndof", "normChi2", "vx", "vy", "vz", "t",
    "vxErr", "vyErr", "vzErr", "tErr", "dR", "originalMuonIdx1", "originalMuonIdx2", "isDSAMuon1", "isDSAMuon2",
    "displacedTrackIso03Dimuon1", "displacedTrackIso04Dimuon1", "displacedTrackIso03Dimuon2",
    "displacedTrackIso04Dimuon2", "displacedTrackIso03Muon1", "displacedTrackIso04Muon1",
    "displacedTrackIso03Muon2", "displacedTrackIso04Muon2", "dRprox", "dca", "dcaStatus", "dcax", "dcay", "dcaz",
    "hitsInFrontOfVert1", "hitsInFrontOfVert2", "missHitsAfterVert1", "missHitsAfterVert2",
    "refittedTrackIdx1", "refittedTrackIdx2", "refittedTrackIso03Dimuon1", "refittedTrackIso04Dimuon1",
    "refittedTrackIso03Dimuon2", "refittedTrackIso04Dimuon2", "refittedTrackIso03Muon1", "refittedTrackIso04Muon1",
    "refittedTrackIso03Muon2", "refittedTrackIso04Muon2",
)
VTX_V1 = tuple(f for f in VTX_V2 if not f.startswith(("refittedTrack", "hitsInFront", "missHitsAfter")))
REFIT_FIELDS = ("idx", "isDSAMuon", "originalMuonIdx", "pt", "ptErr", "px", "py", "pz", "eta", "etaErr", "phi",
                "phiErr", "charge", "normChi2", "ndof", "chi2") + IP_FIELDS
VERTEX_TABLES = ("PatMuonVertex", "PatDSAMuonVertex", "DSAMuonVertex")


# ---------------------------------------------------------------- builders --

def gen(pdg, mother, status=1, flags=0, pt=10.0, eta=0.5, phi=0.1, mass=0.0, vtx=(0.0, 0.0, 0.0)):
    """GenPart row; `vtx` is the production vertex relative to the gen PV."""
    if mass == 0.0 and abs(pdg) == 13:
        mass = 0.10566
    return {"pdgId": pdg, "status": status, "statusFlags": flags, "genPartIdxMother": mother,
            "pt": pt, "eta": eta, "phi": phi, "mass": mass,
            "vx": PV[0] + vtx[0], "vy": PV[1] + vtx[1], "vz": PV[2] + vtx[2],
            "px": pt * np.cos(phi), "py": pt * np.sin(phi), "pz": pt * np.sinh(eta)}


def muon(idx, pt, gen_idx, charge=-1, eta=0.5, phi=0.1, dxy_bs=0.001, dsa_match=None):
    row = {k: 0.0 for k in MUON_FIELDS}
    row.update(pt=pt, eta=eta, phi=phi, mass=0.10566, charge=charge, ptErr=0.02 * pt, dxy=dxy_bs, dxyErr=0.002,
               dz=0.01, dzErr=0.003, isGlobal=True, isTracker=True, isStandalone=True, isPFcand=True,
               looseId=True, mediumId=True, tightId=gen_idx >= 0, softId=False, pfRelIso04_all=0.05,
               tkRelIso=0.02, sip3d=1.0, segmentComp=0.9, nStations=3, nTrackerLayers=12,
               genPartIdx=gen_idx, genPartFlav=1 if gen_idx >= 0 else 0,
               idx=idx, trkPt=pt, trkPtErr=0.02 * pt, dxyBS=dxy_bs, dxyBSErr=0.002, trkNumPlanes=3,
               trkNumHits=30, trkNumDTHits=20, trkNumCSCHits=10, normChi2=1.0, trkNumPixelHits=4,
               trkNumTrkLayers=12, outerEta=eta, outerPhi=phi)
    for k in range(1, 6):
        row["dsaMatch%didx" % k] = -1.0
    if dsa_match:
        row["dsaMatch1"], row["dsaMatch1idx"] = dsa_match
    return row


def dsa(idx, pt, charge=-1, eta=0.6, phi=0.2, dxy_bs=1.0, match=None, nseg=12):
    row = {k: 0.0 for k in DSA_FIELDS}
    row.update(idx=idx, pt=pt, ptErr=0.1 * pt, eta=eta, etaErr=0.01, phi=phi, phiErr=0.01, charge=charge,
               dxy=dxy_bs, dz=1.0, chi2=20.0, ndof=18.0, trkNumPlanes=3, trkNumHits=24, trkNumDTHits=14,
               trkNumCSCHits=10, normChi2=1.1, outerEta=eta, outerPhi=phi, dxyBS=dxy_bs, dxyBSErr=0.5,
               displacedID=1.0, nSegments=nseg, nDTSegments=nseg / 2, nCSCSegments=nseg / 2)
    for k in range(1, 6):
        row["muonMatch%didx" % k] = -1.0
    if match:
        row["muonMatch1"], row["muonMatch1idx"] = match
    return row


def vtx(i1, i2, rel_vtx, dsa1=0, dsa2=0, refit=None, normchi2=1.0, dca=0.01, dr=0.4, dca_status=1, iso=0.1):
    """Vertex-table row at BS + rel_vtx; refit = (row1, row2) refitted-track indices."""
    row = {k: 0.0 for k in VTX_V2}
    vx, vy, vz = BS[0] + rel_vtx[0], BS[1] + rel_vtx[1], BS[2] + rel_vtx[2]
    vxy = float(np.hypot(vx, vy))
    row.update(isValid=1.0, vx=vx, vy=vy, vz=vz, vxErr=0.05, vyErr=0.05, vzErr=0.1, vxy=vxy, vxySigma=0.05,
               vxyz=float(np.sqrt(vx * vx + vy * vy + vz * vz)), vxyzSigma=0.1, chi2=normchi2, ndof=1.0,
               normChi2=normchi2, dR=dr, dRprox=dr, dca=dca, dcaStatus=dca_status,
               dcax=vx + 0.01, dcay=vy, dcaz=vz, originalMuonIdx1=i1, originalMuonIdx2=i2,
               isDSAMuon1=dsa1, isDSAMuon2=dsa2, displacedTrackIso04Dimuon1=iso, displacedTrackIso04Dimuon2=iso / 2,
               hitsInFrontOfVert1=0, hitsInFrontOfVert2=1, missHitsAfterVert1=2, missHitsAfterVert2=0,
               refittedTrackIdx1=-1.0, refittedTrackIdx2=-1.0)
    if refit:
        row["refittedTrackIdx1"], row["refittedTrackIdx2"] = refit
    return row


def refit_track(idx, p, charge, is_dsa=0, orig=0):
    row = {k: 0.0 for k in REFIT_FIELDS}
    px, py, pz = p
    pt = float(np.hypot(px, py))
    row.update(idx=idx, isDSAMuon=is_dsa, originalMuonIdx=orig, px=px, py=py, pz=pz, pt=pt, ptErr=0.02 * pt,
               eta=float(np.arcsinh(pz / pt)), phi=float(np.arctan2(py, px)), charge=charge, normChi2=1.0,
               ndof=10.0, chi2=10.0, dxyBS=0.5, dxyBSErr=0.01)
    return row


# ------------------------------------------------------------------ events --

ZD_A = (3.0, 4.0, 2.0)       # Lxy 5 cm from the gen PV
ZD_B = (120.0, 160.0, 30.0)  # Lxy 200 cm


def signal_events():
    flags = PROMPT | LAST_COPY
    ev0 = {
        "GenPart": [
            gen(21, -1, status=21, pt=0.0),                       # 0
            gen(35, 0, status=22, pt=20.0, mass=500.0),            # 1 bound state
            gen(32, 1, status=22, pt=200.0, mass=1.2),             # 2 Zd_a
            gen(32, 2, status=2, pt=200.0, mass=1.2),              # 3 Zd_a last copy
            gen(32, 1, status=22, pt=150.0, mass=1.2),             # 4 Zd_b
            gen(32, 4, status=2, pt=150.0, mass=1.2),              # 5 Zd_b last copy
            gen(13, 3, flags=flags, pt=120.0, eta=0.5, phi=0.10, vtx=ZD_A),   # 6
            gen(-13, 3, flags=flags, pt=80.0, eta=0.52, phi=0.12, vtx=ZD_A),  # 7
            gen(13, 5, flags=flags, pt=90.0, eta=1.0, phi=2.0, vtx=ZD_B),     # 8
            gen(-13, 5, flags=flags, pt=60.0, eta=1.2, phi=2.3, vtx=ZD_B),    # 9
        ],
        "Muon": [muon(0, 120.0, 6, charge=-1, eta=0.5, phi=0.10, dxy_bs=1.5, dsa_match=(10.0, 0.0)),
                 muon(1, 80.0, 7, charge=+1, eta=0.52, phi=0.12, dxy_bs=2.0)],
        "DSAMuon": [dsa(0, 118.0, charge=-1, eta=0.502, phi=0.101, match=(10.0, 0.0)),
                    dsa(1, 88.0, charge=-1, eta=1.01, phi=2.02, dxy_bs=40.0),
                    dsa(2, 61.0, charge=+1, eta=1.19, phi=2.31, dxy_bs=50.0)],
        "PatMuonVertex": [vtx(0, 1, (3.0, 4.0, 2.0), refit=(0, 1), normchi2=1.3)],
        "PatMuonVertexRefittedTracks": [refit_track(0, (10.0, 0.0, 0.0), -1), refit_track(1, (0.0, 10.0, 0.0), +1, orig=1)],
        "PatDSAMuonVertex": [vtx(0, 0, (3.0, 4.1, 2.0), dsa2=1, refit=(0, 1), dca=0.001),
                             vtx(0, 1, (60.0, 30.0, 10.0), dsa2=1, refit=(2, 3), normchi2=9.0, dca=5.0, dr=1.6),
                             vtx(1, 2, (70.0, 50.0, 10.0), dsa2=1, refit=(4, 5), normchi2=7.0, dca=4.0, dr=1.7)],
        "PatDSAMuonVertexRefittedTracks": [refit_track(i, (10.0 + i, 5.0, 1.0), (-1) ** (i + 1)) for i in range(6)],
        "DSAMuonVertex": [vtx(0, 1, (50.0, 40.0, 5.0), dsa1=1, dsa2=1, refit=(0, 1), normchi2=8.0, dca=6.0, dr=1.5),
                          vtx(1, 2, (120.0, 160.0, 30.0), dsa1=1, dsa2=1, refit=(2, 3), normchi2=2.0, dca=0.5,
                              dr=0.36)],
        "DSAMuonVertexRefittedTracks": [refit_track(i, (5.0, 10.0 + i, 2.0), (-1) ** (i + 1), is_dsa=1)
                                        for i in range(4)],
        "genWeight": 2.0,
        "HLT": (True, False, True, False),
    }
    ev1 = {
        "GenPart": [
            gen(23, -1, status=62, pt=5.0, mass=91.2),
            gen(13, 0, flags=PROMPT | LAST_COPY, pt=45.0, eta=0.5, phi=0.1),
            gen(-13, 0, flags=PROMPT | LAST_COPY, pt=40.0, eta=-0.3, phi=3.0),
        ],
        "Muon": [muon(0, 45.0, 1, charge=-1), muon(1, 40.0, 2, charge=+1, eta=-0.3, phi=3.0)],
        "DSAMuon": [dsa(0, 10.0, charge=+1, eta=-2.0, phi=-2.5)],
        "PatMuonVertex": [vtx(0, 1, (0.001, 0.0, 0.0), refit=(0, 1), dr=2.9)],
        "PatMuonVertexRefittedTracks": [refit_track(0, (45.0, 0.0, 0.0), -1), refit_track(1, (-40.0, 0.0, 0.0), +1)],
        "PatDSAMuonVertex": [vtx(0, 0, (0.8, 0.0, 0.0), dsa2=1, refit=(0, 1), normchi2=4.0)],
        "PatDSAMuonVertexRefittedTracks": [refit_track(0, (45.0, 0.0, 0.0), -1), refit_track(1, (0.0, 10.0, 0.0), +1)],
        "DSAMuonVertex": [], "DSAMuonVertexRefittedTracks": [],
        "genWeight": 2.0,
        "HLT": (False, False, False, False),
    }
    ev2 = {"GenPart": [gen(21, -1, status=21)], "Muon": [], "DSAMuon": [],
           **{t: [] for t in VERTEX_TABLES}, **{t + "RefittedTracks": [] for t in VERTEX_TABLES},
           "genWeight": -1.0, "HLT": (False, False, False, False)}
    return [ev0, ev1, ev2]


def background_events():
    b_decay = (0.03, 0.04, 0.05)
    d_decay = (0.06, 0.08, 0.10)
    empty = {t: [] for t in VERTEX_TABLES}
    ev0 = {
        "GenPart": [
            gen(5, -1, status=23, pt=20.0),
            gen(511, 0, status=2, pt=18.0, mass=5.28),
            gen(-411, 1, status=2, pt=9.0, mass=1.87, vtx=b_decay),
            gen(13, 1, flags=HADRON_DECAY | LAST_COPY, pt=12.0, vtx=b_decay),
            gen(-13, 2, flags=HADRON_DECAY | LAST_COPY, pt=8.0, vtx=d_decay),
        ],
        "Muon": [muon(0, 12.0, 3, charge=-1, dxy_bs=0.05), muon(1, 8.0, 4, charge=+1, dxy_bs=0.09),
                 muon(2, 5.0, -1)],
        "DSAMuon": [],
        **empty,
        "PatMuonVertex": [vtx(0, 1, (0.05, 0.05, 0.1)), vtx(0, 2, (0.1, 0.2, 0.1))],
        "genWeight": 1.0, "HLT": (False, True, False, False),
    }
    ev1 = {"GenPart": [gen(2212, -1, status=4, pt=0.0)], "Muon": [muon(0, 6.0, -1, charge=+1)], "DSAMuon": [],
           **empty, "PatMuonVertex": [vtx(0, 5, (0.0, 0.1, 0.0))], "genWeight": 1.0,
           "HLT": (False, False, False, False)}
    ev2 = {
        "GenPart": [
            gen(21, -1, status=21),
            gen(321, 0, status=2, pt=15.0, mass=0.494),
            gen(-211, 0, status=2, pt=10.0, mass=0.140),
            gen(-13, 1, flags=HADRON_DECAY | LAST_COPY, pt=14.0, eta=0.3, phi=1.0, vtx=(30.0, 20.0, 5.0)),
            gen(13, 2, flags=HADRON_DECAY | LAST_COPY, pt=9.0, eta=-0.4, phi=-1.0, vtx=(-40.0, 10.0, 8.0)),
        ],
        "Muon": [],
        "DSAMuon": [dsa(0, 14.0, charge=+1, eta=0.31, phi=1.01), dsa(1, 9.0, charge=-1, eta=-0.41, phi=-0.99)],
        **empty,
        "DSAMuonVertex": [vtx(0, 1, (35.0, 25.0, 5.0), dsa1=1, dsa2=1, normchi2=12.0, dca=12.0, dca_status=0)],
        "genWeight": 1.0, "HLT": (False, False, False, False),
    }
    ev3 = {
        "GenPart": [
            gen(21, -1, status=21),
            gen(443, 0, status=2, pt=12.0, mass=3.097),
            gen(13, 1, flags=HADRON_DECAY | LAST_COPY, pt=7.0),
            gen(-13, 1, flags=HADRON_DECAY | LAST_COPY, pt=6.0),
        ],
        "Muon": [muon(0, 7.0, 2, charge=-1), muon(1, 6.0, 3, charge=+1)],
        "DSAMuon": [],
        **empty,
        "PatMuonVertex": [vtx(0, 1, (0.003, 0.0, 0.0))],
        "genWeight": 1.0, "HLT": (False, False, False, False),
    }
    return [ev0, ev1, ev2, ev3]


def data_events():
    ev0 = {"Muon": [muon(0, 30.0, -1, charge=-1), muon(1, 20.0, -1, charge=+1)], "DSAMuon": [],
           **{t: [] for t in VERTEX_TABLES}, **{t + "RefittedTracks": [] for t in VERTEX_TABLES},
           "HLT": (True, True, False, False)}
    ev0["PatMuonVertex"] = [vtx(0, 1, (0.2, 0.0, 0.0), refit=(0, 1))]
    ev0["PatMuonVertexRefittedTracks"] = [refit_track(0, (30.0, 0.0, 0.0), -1), refit_track(1, (0.0, 20.0, 0.0), 1)]
    return [ev0]


# Expected labels of the candidates that survive, per file: (event, pair_type, cand_index, label).
EXPECTED = {
    "signal": [(0, 0, 0, "signal"), (0, 1, 0, "other"), (0, 1, 1, "llp_partial"), (0, 1, 2, "llp_partial"),
               (0, 2, 0, "llp_partial"), (0, 2, 1, "signal"), (1, 0, 0, "prompt"), (1, 1, 0, "unmatched")],
    "background": [(0, 0, 0, "heavy_flavour"), (0, 0, 1, "heavy_flavour"), (2, 2, 0, "other"), (3, 0, 0, "prompt")],
    "data": [(0, 0, 0, "data")],
}
FILES = {
    "signal": {"events": signal_events, "sample": "4Mu_500GeV_1p2GeV_9p6mm", "group": "sidm_4mu",
               "role": "signal", "process": "sidm_4mu", "refit": True, "vtx_fields": VTX_V2},
    "background": {"events": background_events, "sample": "QCD_Pt50To80", "group": "qcd_muenriched",
                   "role": "background", "process": "qcd_muenriched", "refit": False, "vtx_fields": VTX_V1,
                   "runs": {"genEventCount": 4, "genEventSumw": 8.0}, "xs_pb": 378300.0},
    "data": {"events": data_events, "sample": "DoubleMuon_2018C", "group": "data_2018", "role": "data",
             "process": "data", "refit": True, "vtx_fields": VTX_V2, "data": True},
}


# ----------------------------------------------------------------- writing --

def _collection(events, key, fields):
    counts = np.array([len(ev.get(key, [])) for ev in events], dtype=np.int64)
    columns = {}
    for name, dtype in fields.items():
        flat = np.array([row[name] for ev in events for row in ev.get(key, [])], dtype=dtype)
        columns[name] = ak.unflatten(flat, counts)
    return ak.zip(columns)


def write_file(path, events, first_event=1, runs=None, refit=True, vtx_fields=VTX_V2, data=False):
    n = len(events)
    branches = {
        "run": np.ones(n, dtype=np.uint32),
        "luminosityBlock": np.full(n, 7, dtype=np.uint32),
        "event": np.arange(first_event, first_event + n, dtype=np.uint64),
        "Muon": _collection(events, "Muon", MUON_FIELDS),
        "DSAMuon": _collection(events, "DSAMuon", DSA_FIELDS),
        "BS": ak.zip({k: ak.unflatten(np.full(n, v, dtype=np.float32), np.ones(n, dtype=np.int64))
                      for k, v in zip(("x", "y", "z"), BS)}),
        "PV_x": np.full(n, RECO_PV[0], dtype=np.float32),
        "PV_y": np.full(n, RECO_PV[1], dtype=np.float32),
        "PV_z": np.full(n, RECO_PV[2], dtype=np.float32),
        "PV_npvsGood": np.full(n, 20, dtype=np.uint8),
    }
    for i, path_name in enumerate(HLT_PATHS[:3]):   # the 4th path is absent on purpose
        branches["HLT_" + path_name] = np.array([ev["HLT"][i] for ev in events], dtype=np.bool_)
    if not data:
        branches["genWeight"] = np.array([ev["genWeight"] for ev in events], dtype=np.float32)
        branches["GenPart"] = _collection(events, "GenPart", GEN_FIELDS)
    for table in VERTEX_TABLES:
        branches[table] = _collection(events, table, {k: np.float32 for k in vtx_fields})
        if refit:
            branches[table + "RefittedTracks"] = _collection(events, table + "RefittedTracks",
                                                             {k: np.float32 for k in REFIT_FIELDS})
    types = {k: (v.type if isinstance(v, ak.Array) else v.dtype) for k, v in branches.items()}
    with uproot.recreate(path) as handle:
        tree = handle.mktree("Events", types)
        tree.extend(branches)
        if runs:
            tree = handle.mktree("Runs", {"run": np.uint32, "genEventCount": np.int64, "genEventSumw": np.float64})
            tree.extend({"run": np.ones(1, np.uint32), "genEventCount": np.array([runs["genEventCount"]], np.int64),
                         "genEventSumw": np.array([runs["genEventSumw"]], np.float64)})
    return path


def write_all(directory, tag="synthetic"):
    """Write the three files and a fileset JSON (as scripts/make_fileset.py would); return its path."""
    os.makedirs(directory, exist_ok=True)
    fileset = {}
    for i, (key, spec) in enumerate(FILES.items()):
        path = write_file(os.path.join(directory, "%s.root" % key), spec["events"](), first_event=1000 * (i + 1),
                          runs=spec.get("runs"), refit=spec["refit"], vtx_fields=spec["vtx_fields"],
                          data=spec.get("data", False))
        fileset[spec["sample"]] = {
            "files": {os.path.abspath(path): "Events"},
            "metadata": {"sample": spec["sample"], "group": spec["group"], "role": spec["role"],
                         "process": spec["process"], "era": "2018", "year": "2018",
                         "is_data": bool(spec.get("data", False)), "skim_factor": 1.0,
                         "xs_pb": spec.get("xs_pb"), "lumi_pb": 59830.0, "location_cfg": "synthetic",
                         "ntuple_version": tag, "nfiles": 1},
        }
    out = os.path.join(directory, "%s.json" % tag)
    with open(out, "w") as handle:
        json.dump(fileset, handle, indent=1)
    return out


if __name__ == "__main__":
    import sys

    print(write_all(sys.argv[1] if len(sys.argv) > 1 else "synthetic"))
