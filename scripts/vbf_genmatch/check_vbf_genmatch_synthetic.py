#!/usr/bin/env python3
"""
Synthetic edge-case check of src/vbf_genmatch.py (VBF gen-matching stage-1 columns, docs/vbf_genmatch.md):
events with 0 / 1 / 2 / 3 outgoing quarks, 0-3 jets, no GenJets, a genJetIdx past the GenJet list, and two quarks
competing for one jet (one-to-one), and the genacc GenJet acceptance (pT/eta, muon cleaning, no HE/HF pT cut).
Asserts every column has a concrete type and the expected values, that the three
three_quark_rule options run, and that a misspelled threshold key raises. No input files; exits non-zero on failure.

How to run (repo root, default pixi env):
    ./run_in_pixi.sh default python scripts/vbf_genmatch/check_vbf_genmatch_synthetic.py

Example:
    ./run_in_pixi.sh default python scripts/vbf_genmatch/check_vbf_genmatch_synthetic.py
"""

import awkward as ak
import numpy as np

from src.vbf_genmatch import build_vbf_genmatch_vars, genjet_acceptance  # noqa: E402


def P(pid, st, pt, eta, phi, m=0.0):
    return {"pdgId": pid, "status": st, "pt": pt, "eta": eta, "phi": phi, "mass": m}


def J(pt, eta, phi, gidx=-1):
    return {"pt": pt, "eta": eta, "phi": phi, "mass": 5.0, "genJetIdx": gidx}


def G(pt, eta, phi):
    return {"pt": pt, "eta": eta, "phi": phi, "mass": 5.0}


inc = [P(2, -1, 0.0, 1e11, 0.0), P(21, -1, 0.0, -1e11, 0.0)]
lhe = [
    [],                                                                                 # e0: nothing
    inc + [P(2, 1, 50, 1.0, 0.0), P(21, 1, 30, -1.0, 1.0)],                             # e1: 1 quark + gluon
    inc + [P(1, 1, 60, -2.0, 3.0), P(2, 1, 100, 2.0, 0.0), P(21, 1, 20, 0.0, 1.5)],     # e2: 2q + g (unsorted on purpose)
    inc + [P(1, 1, 120, 3.0, 0.0), P(-3, 1, 20, 0.5, 1.5), P(2, 1, 80, -3.0, 3.0)],     # e3: 3 quarks
    inc + [P(1, 1, 50, 0.0, 0.0), P(2, 1, 45, 0.25, 0.0)],                              # e4: clash
    inc + [P(1, 1, 45, 0.05, 0.0), P(2, 1, 42, 3.52, 1.0)],                             # e5: muon GenJet, HF GenJet
]
jets = [
    [],
    [J(55, 1.05, 0.0, 0)],
    [J(110, 2.05, 0.05, -1), J(58, -2.1, 3.0, 0)],                                       # gidx 0 but no GenJet saved
    [J(118, 3.02, 0.01, 0), J(85, -3.05, 3.02, 1), J(25, 0.55, 1.52, 2)],
    [J(48, 0.05, 0.0, 0), J(46, 0.5, 0.0, 1)],
    [J(44, 3.5, 1.0, 1)],
]
genjets = [
    [],
    [G(52, 1.0, 0.02), G(10, 3.0, 2.0)],
    [],
    [G(119, 3.01, 0.0), G(82, -3.02, 3.01), G(22, 0.52, 1.5)],                           # 3rd below acceptance pT 25
    [G(49, 0.02, 0.0), G(45, 0.48, 0.0)],
    [G(40, 0.0, 0.0), G(40, 3.5, 1.0), G(40, 2.8, -2.0)],                                # muon, HF, HE GenJets
]
# selected muons (eta, phi) per event: far from everything except in e5, where mu1 sits on GenJet 0
far = [(-1.5, -1.5), (1.5, -1.5)]
mus = [far] * 5 + [[(0.0, 0.0), (-1.0, 2.0)]]
muons = [(ak.Array([m[k][0] for m in mus]), ak.Array([m[k][1] for m in mus])) for k in (0, 1)]
muons_far = [(ak.Array([far[k][0]] * 6), ak.Array([far[k][1]] * 6)) for k in (0, 1)]
events = ak.zip({"LHEPart": ak.Array(lhe), "GenJet": ak.Array(genjets)}, depth_limit=1)
cfg = {"dr_max": 0.4, "dpt_rel_max": 0.5, "three_quark_rule": "maxmqq"}
gj = events.GenJet
acc = genjet_acceptance(gj, muons, 25.0, 4.7)                         # pT/eta + muon cleaning
acc_none = genjet_acceptance(gj, muons_far, 25.0, 4.7)                # pT/eta only, nothing to clean
assert ak.to_list(acc[5]) == [False, True, True], ak.to_list(acc[5])  # 40 GeV HF and HE GenJets kept (no HE/HF cut)
assert ak.to_list(acc_none[5]) == [True, True, True]

# direct acceptance cases, one event each: (GenJets, mu1 (eta, phi), mu2 (eta, phi), expected mask)
acc_cases = [
    # boundaries: pT == cut and |eta| == eta cut fail; 40 GeV GenJets at |eta| 2.5, 3.0 (HE), 3.01 (HF) pass
    ([G(25.0, 0.0, 0.0), G(30, 4.7, 0.0), G(40, 2.5, 1.0), G(40, 3.0, 2.0), G(40, -3.01, 3.0)],
     (-1.5, -1.5), (1.5, -1.5), [False, False, True, True, True]),
    # dR == 0.4 to mu1 is cleaned (jet_loop: dR <= 0.4); phi wrap-around near mu1; GenJet on mu2
    ([G(40, 0.4, 3.1), G(40, 0.0, -3.1), G(40, 1.0, 1.0), G(40, -2.0, 2.0)],
     (0.0, 3.1), (1.0, 1.0), [False, False, False, True]),
    # missing mu1 removes nothing; mu2 still cleans
    ([G(40, 0.0, 0.0), G(40, 2.0, 2.0)], (None, None), (2.0, 2.0), [True, False]),
]
for i, (g, m1, m2, want) in enumerate(acc_cases):
    mu = [(ak.Array([m[0]]), ak.Array([m[1]])) for m in (m1, m2)]
    got = genjet_acceptance(ak.Array([g]), mu, 25.0, 4.7)
    assert str(ak.type(got)) == "1 * var * bool", (i, ak.type(got))
    assert ak.to_list(got[0]) == want, (i, ak.to_list(got[0]), want)
assert ak.to_list(acc[:5]) == ak.to_list(acc_none[:5])  # e0-e4 have no muon overlap
out = build_vbf_genmatch_vars(events, ak.Array(jets), cfg, acc)

for k, v in out.items():
    assert len(v) == 6, k
    assert "unknown" not in str(ak.type(v)), (k, ak.type(v))
L = {k: ak.to_list(v) for k, v in out.items()}


def eq(k, exp):
    assert L[k] == exp, f"{k}: {L[k]} != {exp}"


eq("vbfq_category", [0, 0, 2, 3, 1, 1])
eq("lhe_nOutQuarks", [0, 1, 2, 3, 2, 2])
eq("lhe_nOutGluons", [0, 1, 1, 0, 0, 0])
eq("lhe_nInGluons", [0, 1, 1, 1, 1, 1])
eq("lhe_out1_pt", [None, 50, 100, 120, 50, 45])
eq("lhe_out2_pdgId", [None, 21, 1, 2, 2, 2])  # e3 pT order: 120 (d), 80 (u), 20 (s~)
eq("lhe_out1_jetidx_reco_dr_nominal", [-1, 0, 0, 0, 0, -1])
eq("lhe_out2_jetidx_reco_dr_nominal", [-1, -1, 1, 1, 0, 0])   # e4: not one-to-one per parton -> both pick jet 0
eq("vbfq1_pt", [None, None, 100, 120, 50, 45])
eq("vbfq2_pt", [None, None, 60, 80, 45, 42])
eq("vbfq1_lheidx", [-1, -1, 0, 0, 0, 0])
eq("vbfq2_lheidx", [-1, -1, 1, 1, 1, 1])
eq("vbfq1_jetidx_reco_dr_nominal", [-1, -1, 0, 0, 0, -1])
eq("vbfq2_jetidx_reco_dr_nominal", [-1, -1, 1, 1, 1, 0])      # e4: clash, q2 (dR 0.2 > 0.05) moves to jet 1
eq("vbfq1_jetidx_reco_dpt_nominal", [-1, -1, 0, 0, 0, 0])  # e5: dpt has no angular cut, q1 takes the HF jet
eq("vbfq2_jetidx_reco_dpt_nominal", [-1, -1, 1, 1, 1, -1])
eq("vbfq1_jetidx_gen_dr_nominal", [-1, -1, -1, 0, 0, -1])      # e2: jet 0 has no GenJet
eq("vbfq2_jetidx_gen_dr_nominal", [-1, -1, -1, 1, 1, 0])      # e2: genJetIdx 0 out of range -> no match
eq("vbfq1_genjetidx_dr", [-1, -1, -1, 0, 0, -1])         # e5: the muon GenJet is cleaned away
eq("vbfq2_genjetidx_dr", [-1, -1, -1, 1, 1, 1])          # e5: 40 GeV HF GenJet passes (no HE/HF cut)
eq("jet1_vbfq_reco_dr_nominal", [0, 0, 1, 1, 1, 2])
eq("jet2_vbfq_reco_dr_nominal", [0, 0, 2, 2, 2, 0])
eq("jj_nvbfq_reco_dr_nominal", [0, 0, 2, 2, 2, 1])
eq("jj_nvbfq_gen_dr_nominal", [0, 0, 0, 2, 2, 1])
assert L["vbfq1_reco_mindr_nominal"][:2] == [None, None] and L["vbfq1_genacc_mindr"][2] is None
assert L["vbfq2_gen_mindr_nominal"][2] is None and L["vbfq2_gen_ptratio_nominal"][2] is None
assert abs(L["vbfq1_reco_mindr_nominal"][4] - 0.05) < 1e-9 and abs(L["vbfq1_reco_ptratio_nominal"][4] - 48 / 50) < 1e-9
assert abs(L["vbfq_mqq"][2] - float(np.sqrt(2 * 100 * 60 * (np.cosh(4.0) - np.cos(3.0))))) < 1e-6
for rule, exp in (("leadpt", [120, 80]), ("maxmqq", [120, 80]), ("maxdeta", [120, 80])):
    o = build_vbf_genmatch_vars(events, ak.Array(jets), {**cfg, "three_quark_rule": rule}, acc)
    assert [o["vbfq1_pt"][3], o["vbfq2_pt"][3]] == exp, rule
try:
    build_vbf_genmatch_vars(events, ak.Array(jets), {"dr_mx": 0.4, "dpt_rel_max": 0.5, "three_quark_rule": "maxmqq"}, acc)
    raise AssertionError("misspelled key accepted")
except KeyError:
    pass
o = build_vbf_genmatch_vars(events, ak.Array(jets), cfg, acc_none)
assert o["vbfq1_genjetidx_dr"][5] == 0  # without cleaning the quark next to the muon matches the muon GenJet
print(f"[ok] synthetic edge cases: {len(out)} columns, all types concrete, expected values")
