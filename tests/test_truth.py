"""Unit tests: ancestry walk, label precedence (as in DiMuonTagger), DSA Delta R matching, split hash."""

import numpy as np
import pytest

from dimutagger import candidates, truth


def test_hadron_class():
    pdg = np.array([511, 421, 5122, 4122, 541, 443, 553, 100443, 211, 321, 2212, 13, 22, 32, 35, 6000113, 25, 23])
    open_hf, onium = truth.hadron_class(pdg)
    assert list(pdg[open_hf]) == [511, 421, 5122, 4122, 541]
    assert list(pdg[onium]) == [443, 553, 100443]


def test_mother_table_handles_bad_indices():
    mother_local = np.array([-1, 0, 7, -1, 1])   # 7 out of range; event 1 row 1 points to itself
    mother = truth.mother_table(mother_local, np.array([3, 2]))
    assert list(mother) == [-1, 0, -1, -1, -1]


def test_globalise():
    starts, counts = np.array([0, 3]), np.array([3, 2])
    out = truth.globalise(np.array([2, -1, 1, 2]), np.array([0, 0, 1, 1]), starts, counts)
    assert list(out) == [2, -1, 4, -1]


def _chain():
    """0 Bs(35), 1 Zd(32), 2 Zd copy, 3 mu, 4 mu copy (FSR) -> 3, 5 B0, 6 D-, 7 mu <- D-."""
    pdg = np.array([35, 32, 32, 13, 13, 511, 411, 13])
    mother = np.array([-1, 0, 1, 2, 3, -1, 5, 6])
    return pdg, mother


def test_walk_llp_top_copy_and_mother_pdg():
    pdg, mother = _chain()
    walk = truth.walk_ancestors(np.array([3, 4, 7, -1]), mother, pdg, [32], max_depth=10)
    assert list(walk["llp"]) == [1, 1, -1, -1]            # top of the Zd copies
    assert list(walk["mother_pdg"]) == [32, 32, 411, 0]
    assert list(walk["open_hf"]) == [False, False, True, False]
    assert not walk["truncated"].any()


def test_walk_max_depth():
    pdg, mother = _chain()
    walk = truth.walk_ancestors(np.array([4]), mother, pdg, [32], max_depth=2)
    assert walk["llp"][0] == 2
    assert walk["truncated"][0]


def _leg(gen, llp=-1, hf=False, prompt=False):
    gen = np.atleast_1d(gen)
    return {"gen": gen, "matched": gen >= 0, "llp": np.atleast_1d(llp),
            "open_hf": np.atleast_1d(hf), "prompt": np.atleast_1d(prompt)}


@pytest.mark.parametrize("leg1, leg2, expected", [
    (_leg(1, llp=9), _leg(2, llp=9), "signal"),
    (_leg(1, llp=9), _leg(2, llp=8), "llp_partial"),
    (_leg(1, llp=9), _leg(-1), "llp_partial"),
    (_leg(1, hf=True), _leg(-1), "heavy_flavour"),
    (_leg(1, prompt=True), _leg(2, prompt=True), "prompt"),
    (_leg(1, prompt=True), _leg(-1), "unmatched"),
    (_leg(1), _leg(2, prompt=True), "other"),
    (_leg(1, llp=9), _leg(1, llp=9), "other"),        # both legs are the same gen muon
])
def test_label_precedence(leg1, leg2, expected):
    codes, _ = truth.label_pairs(leg1, leg2)
    assert truth.code_names(codes)[0] == expected


def test_match_by_dr():
    # event 0: 2 reco, 2 gen; event 1: 1 reco, 0 gen; event 2: 1 reco, 1 gen far away
    reco_eta = np.array([0.50, 1.00, 0.0, -2.0])
    reco_phi = np.array([0.10, 3.10, 0.0, 0.0])
    reco_q = np.array([-1, 1, 1, 1])
    gen_eta = np.array([0.52, 1.02, 2.0])
    gen_phi = np.array([0.11, -3.13, 1.0])     # -3.13 is 0.05 from 3.10 across the phi boundary
    gen_q = np.array([1, 1, 1])
    gen_global = np.array([5, 9, 20])
    idx, dr = truth.match_by_dr(reco_eta, reco_phi, reco_q, [2, 1, 1], gen_eta, gen_phi, gen_q, gen_global,
                                [2, 0, 1], max_dr=0.3)
    assert list(idx) == [5, 9, -1, -1]
    assert dr[0] == pytest.approx(np.hypot(0.02, 0.01))
    assert dr[1] == pytest.approx(np.hypot(0.02, 2 * np.pi - 6.23), abs=1e-9)
    assert np.isinf(dr[2]) and dr[3] > 0.3
    idx, _ = truth.match_by_dr(reco_eta, reco_phi, reco_q, [2, 1, 1], gen_eta, gen_phi, gen_q, gen_global,
                               [2, 0, 1], max_dr=0.3, same_charge=True)
    assert list(idx) == [-1, 9, -1, -1]       # reco 0 has the wrong charge


def test_split_u_reproducible_and_uniform():
    n = 20000
    run = np.ones(n, dtype=np.int64)
    lumi = np.repeat(np.arange(20), n // 20)
    event = np.arange(n)
    u1 = candidates.split_u(run, lumi, event, seed=7)
    u2 = candidates.split_u(run, lumi, event, seed=7)
    u3 = candidates.split_u(run, lumi, event, seed=8)
    assert np.array_equal(u1, u2) and not np.array_equal(u1, u3)
    assert u1.min() >= 0 and u1.max() < 1
    assert abs((u1 < 0.3).mean() - 0.3) < 0.02
