#!/usr/bin/env python3
"""
LHE- (default) or GEN-level (`level: gen`) topology comparison of ggH and VBF H->mumu production with ROOT RDataFrame.

At LHE level, reads only LHEPart_* / LHE_* / genWeight from NanoAOD (no GenPart, GenJet or reco objects) and runs:
  Study A  lepton-only: the two H->mumu muons
  Study B  the muons + one outgoing LHE parton (highest-pT and most-forward definitions)
  Study C  the full outgoing-parton topology (multiplicity, flavour, pair and VBF observables)
plus a generator-level region scan (pT_H, |y_H|, parton multiplicity/thresholds, muon fiducial).
For every variable: unit-area and sigma x B overlays with ratio panel, separation/KS, threshold and
likelihood-ratio ROC/AUC (ordering learnt on one half of the events, evaluated on the other) and
binned multi-variable likelihood-ratio baselines. Event-record content is validated in a first
pass; if the LHE record has no H->mumu muons, `decay_muons: auto|emulate` decays the LHE Higgs
isotropically (exact for a scalar, no FSR), and every Study A/B output is labelled as such.
Conventions and results: docs/lhe_topology.md.

`level: gen` in the config runs the same studies at GEN level instead (gen_columns, gen_helpers.h):
dressed GenPart H->mumu muons, cleaned AK4 GenJets (thresholds from configs/parameters for `year`),
Study C pairs incl. a GenJet<->LHE-quark truth-matched diagnostic pair, LHE->GEN migration maps;
`--phase-space full|fiducial` selects the phase space. Conventions and results: docs/gen_topology.md.

`level: reco` runs them at RECO level (reco_columns, reco_helpers.h): NanoAOD muons (stage-1 ID/iso, FSR recovery)
and AK4 PUPPI jets (Run-3 jet ID, muon cleaning, HE/HF pT cut), pileup weight, cut values from configs/parameters
and the switches YAML for `year`, plus GEN truth on the same events for resolution/migration diagnostics;
`--phase-space presel|selected` = dimuon preselection or full stage-1 event selection + stage-2 b-veto.
Conventions and results: docs/reco_topology.md.

Sample-comparison mode (`reference: <sample>` in the config instead of signal/background, any number of
samples, e.g. VBF generators): every sample is overlaid on the reference with a linear each/reference ratio
panel (`ratio_range: [lo, hi]` or automatic), and tables/compare_<study>.md list the shape chi2/ndf, p-value
and KS vs the reference; ROC/AUC and likelihood-ratio sets are not computed.

How to run (repo root, default pixi env; files are read over XRootD, so a valid VOMS proxy is
needed at the config's x509_proxy; outputs go to the config's output_dir):
    ./run_in_pixi.sh default python scripts/lhe_topology/lhe_topology.py --config <cfg.yaml> \
        [--nthreads N] [--max-files N] [--output-dir DIR] [--replot]

Example (POWHEG ggH vs POWHEG VBF, Run3Summer22; quick test with 2 files per sample):
    ./run_in_pixi.sh default python scripts/lhe_topology/lhe_topology.py \
        --config scripts/lhe_topology/configs/powheg.yaml --max-files 2 --output-dir validation/lhe_topology/test
    ./run_in_pixi.sh default python scripts/lhe_topology/lhe_topology.py \
        --config scripts/lhe_topology/configs/amcatnlo.yaml
VBF generator comparison (2024: POWHEG+Pythia8 reference, aMC@NLO+Pythia8, POWHEG+Herwig7):
    ./run_in_pixi.sh default python scripts/lhe_topology/lhe_topology.py \
        --config scripts/lhe_topology/configs/vbf_samples_2024.yaml --nthreads 56
GEN level (run once per phase space):
    ./run_in_pixi.sh default python scripts/lhe_topology/lhe_topology.py \
        --config scripts/lhe_topology/configs/gen_powheg.yaml --phase-space fiducial
RECO level (run once per phase space):
    ./run_in_pixi.sh default python scripts/lhe_topology/lhe_topology.py \
        --config scripts/lhe_topology/configs/reco_powheg.yaml --phase-space selected
--replot re-reads histograms.root from output_dir and only redoes metrics, plots and tables.
"""

import argparse
import glob
import json
import os
import shutil
import sys
import time

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, REPO)

import ROOT  # noqa: E402

import lhe_discrimination as disc  # noqa: E402
import lhe_plotting as lplot  # noqa: E402
from modules.git_utils import get_git_state  # noqa: E402

N_TOP_ROC = 8
NEG_FLAG = 0.05  # flag metrics when > 5% of the bin content was clipped from net-negative bins


def dag(m):
    return "†" if m.get("neg_clip_frac", 0) > NEG_FLAG else ""


# ------------------------------------------------------------------------------------ config
def load_yaml(path):
    with open(path) as f:
        return yaml.safe_load(f)


def find_xsec(node, key):
    """cross_section_pb of `key` anywhere in the dataset YAML."""
    if isinstance(node, dict):
        if key in node and isinstance(node[key], dict) and "cross_section_pb" in node[key]:
            return float(node[key]["cross_section_pb"])
        for v in node.values():
            r = find_xsec(v, key)
            if r is not None:
                return r
    return None


def expand_files(scfg, cfg, max_files):
    files = []
    for pat in scfg["files"]:
        files += sorted(glob.glob(pat, recursive=True)) if any(c in pat for c in "*?[") else [pat]
    if max_files:
        files = files[:max_files]
    prefix = cfg.get("xrootd_prefix")
    if prefix:
        files = [prefix.rstrip("/") + "/" + f[len("/eos/purdue"):] if f.startswith("/eos/purdue/") else f for f in files]
    if not files:
        raise SystemExit(f"no input files for {scfg['files']}")
    return files


def subst(expr, mapping):
    for k, v in mapping.items():
        expr = expr.replace("{" + k + "}", v)
    return expr


# ------------------------------------------------------------------------------------ dataframe
def base_columns(df, cfg, xsec_fb, sumw, muon_mode):
    """Object construction shared by every study (see the conventions in lhe_helpers.h)."""
    d = (
        df.Define("iH", "lhe::higgsIndex(LHEPart_pdgId, LHEPart_status)")
        .Define("has_H", "iH >= 0")
        .Define("lhe_mu_idx", f"lhe::lheDecayMuons(LHEPart_pdgId, LHEPart_status, LHEPart_pt, LHEPart_eta, LHEPart_phi, LHEPart_mass, iH, {cfg['lhe_muon_mass_tol']})")
        .Define("has_lhe_mumu", "lhe_mu_idx.size() == 2")
        .Define("n_lhe_mu", "Sum(abs(LHEPart_pdgId) == 13 && LHEPart_status == 1)")
        .Define("H", "has_H ? lhe::higgsP4(LHEPart_pdgId, LHEPart_status, LHEPart_pt, LHEPart_eta, LHEPart_phi, LHEPart_mass, LHEPart_incomingpz, iH) : "
                     "(has_lhe_mumu ? lhe::makeP4(LHEPart_pt[lhe_mu_idx[0]], LHEPart_eta[lhe_mu_idx[0]], LHEPart_phi[lhe_mu_idx[0]], LHEPart_mass[lhe_mu_idx[0]])"
                     " + lhe::makeP4(LHEPart_pt[lhe_mu_idx[1]], LHEPart_eta[lhe_mu_idx[1]], LHEPart_phi[lhe_mu_idx[1]], LHEPart_mass[lhe_mu_idx[1]]) : lhe::P4())")
        .Define("valid_H", "has_H || has_lhe_mumu")
        .Define("parton_idx", "lhe::outgoingPartons(LHEPart_pdgId, LHEPart_status, LHEPart_pt)")
        .Define("partons", "lhe::partonP4s(parton_idx, LHEPart_pt, LHEPart_eta, LHEPart_phi, LHEPart_mass)")
        .Define("n_partons", "int(parton_idx.size())")
        .Define("n_quarks", "lhe::countIf(parton_idx, LHEPart_pdgId, true)")
        .Define("n_gluons", "lhe::countIf(parton_idx, LHEPart_pdgId, false)")
        .Define("n_partons_pt30", "lhe::countAbove(parton_idx, LHEPart_pt, 30.)")
        .Define("n_fwd_partons", "lhe::nForward(partons, 20., 2.5)")
        .Define("parton_flav", "lhe::flavours(parton_idx, LHEPart_pdgId)")
        .Define("parton_pt", "lhe::takeD(LHEPart_pt, parton_idx)")
        .Define("parton_eta", "lhe::takeD(LHEPart_eta, parton_idx)")
        .Define("parton_y", "lhe::rapidities(partons)")
        .Define("parton_dphiH", "lhe::absDphiTo(partons, H)")
        .Define("max_abseta", "lhe::maxAbsEta(partons)")
        .Define("min_pt", "lhe::minPt(partons)")
        .Define("init_state", "lhe::initialState(LHEPart_pdgId, LHEPart_status)")
        # Study B parton selections
        .Define("jLead", "lhe::at(partons, 0)")
        .Define("jLead_pdg", "lhe::pdgAt(parton_idx, LHEPart_pdgId, 0)")
        .Define("jFwd_pos", "lhe::mostForward(partons)")
        .Define("jFwd", "lhe::at(partons, jFwd_pos)")
        .Define("jFwd_pdg", "lhe::pdgAt(parton_idx, LHEPart_pdgId, jFwd_pos)")
        # Study C pair definitions (positions in the pT-sorted list)
        .Define("pLead1", "lhe::at(partons, 0)")
        .Define("pLead2", "lhe::at(partons, 1)")
        .Define("mjj_pos", "lhe::maxMassPair(partons)")
        .Define("pMjj1", "lhe::at(partons, mjj_pos.size() == 2 ? mjj_pos[0] : -1)")
        .Define("pMjj2", "lhe::at(partons, mjj_pos.size() == 2 ? mjj_pos[1] : -1)")
        .Define("q_pos", "lhe::quarkPair(parton_idx, LHEPart_pdgId)")
        .Define("has_qpair", "q_pos.size() == 2")
        .Define("pQ1", "lhe::at(partons, has_qpair ? q_pos[0] : -1)")
        .Define("pQ2", "lhe::at(partons, has_qpair ? q_pos[1] : -1)")
        # normalisation: sigma x B [fb] per event; split bit for train/test
        .Define("w", f"double(genWeight) * {xsec_fb!r} / {sumw!r}")
        .Define("split", "lhe::splitBit(run, luminosityBlock, event)")
    )
    if muon_mode == "lhe":
        d = (d.Define("mum", "has_lhe_mumu ? lhe::makeP4(LHEPart_pt[lhe_mu_idx[0]], LHEPart_eta[lhe_mu_idx[0]], LHEPart_phi[lhe_mu_idx[0]], LHEPart_mass[lhe_mu_idx[0]]) : lhe::P4()")
              .Define("mup", "has_lhe_mumu ? lhe::makeP4(LHEPart_pt[lhe_mu_idx[1]], LHEPart_eta[lhe_mu_idx[1]], LHEPart_phi[lhe_mu_idx[1]], LHEPart_mass[lhe_mu_idx[1]]) : lhe::P4()")
              .Define("has_mumu", "has_lhe_mumu"))
    elif muon_mode == "emulate":
        d = (d.Define("decay", f"lhe::emulateDecay(H, run, luminosityBlock, event, {int(cfg['emulate_seed'])}ULL)")
              .Define("mum", "decay[0]").Define("mup", "decay[1]").Define("has_mumu", "valid_H"))
    else:
        d = d.Define("mum", "lhe::P4()").Define("mup", "lhe::P4()").Define("has_mumu", "false")
    return (d.Define("mu1", "mum.Pt() >= mup.Pt() ? mum : mup")
             .Define("mu2", "mum.Pt() >= mup.Pt() ? mup : mum")
             .Define("mumu", "mu1 + mu2")
             .Define("cs", f"lhe::csAngles(mum, mup, {cfg['ebeam']})"))


def gen_cuts(cfg):
    """GenJet / fiducial thresholds: analysis values for cfg['year'] from configs/parameters (overridable in cfg['gen'])."""
    jet = load_yaml("configs/parameters/jet.yaml")
    mu = load_yaml("configs/parameters/muon.yaml")
    y = str(cfg["year"])
    c = dict(jet_pt=float(jet["jet_pt_cut"][y]), jet_eta=float(jet["jet_eta_cut"][y]),
             mu_pt=float(mu["muon_pt_cut"][y]), mu_lead_pt=float(mu["muon_leading_pt"][y]), mu_eta=float(mu["muon_eta_cut"][y]))
    c.update(cfg.get("gen", {}))
    return c


def gen_columns(df, cfg, xsec_fb, sumw):
    """GEN-level objects (conventions in gen_helpers.h); LHE quantities kept as lhe_* for migrations/truth matching."""
    c = gen_cuts(cfg)
    gp = "GenPart_pt, GenPart_eta, GenPart_phi, GenPart_mass"
    gj = "GenJet_pt, GenJet_eta, GenJet_phi, GenJet_mass"
    fid = (f"has_mumu && mu1.Pt() > {c['mu_lead_pt']} && mu2.Pt() > {c['mu_pt']} && std::abs(mu1.Eta()) < {c['mu_eta']} && "
           f"std::abs(mu2.Eta()) < {c['mu_eta']} && mumu.M() > {c['m_lo']} && mumu.M() < {c['m_hi']}")
    d = (
        df.Define("lhe_iH", "lhe::higgsIndex(LHEPart_pdgId, LHEPart_status)")
        .Define("lhe_H", "lhe_iH >= 0 ? lhe::higgsP4(LHEPart_pdgId, LHEPart_status, LHEPart_pt, LHEPart_eta, LHEPart_phi, LHEPart_mass, LHEPart_incomingpz, lhe_iH) : lhe::P4()")
        .Define("lhe_parton_idx", "lhe::outgoingPartons(LHEPart_pdgId, LHEPart_status, LHEPart_pt)")
        .Define("lhe_partons", "lhe::partonP4s(lhe_parton_idx, LHEPart_pt, LHEPart_eta, LHEPart_phi, LHEPart_mass)")
        .Define("lhe_n_partons", "int(lhe_parton_idx.size())")
        .Define("lhe_n_partons_pt30", "lhe::countAbove(lhe_parton_idx, LHEPart_pt, 30.)")
        .Define("lhe_quarks", "gen::select(lhe_partons, lhe::quarkPair(lhe_parton_idx, LHEPart_pdgId))")
        .Define("iH", "gen::higgsLast(GenPart_pdgId, GenPart_statusFlags)")
        .Define("has_H", "iH >= 0")
        .Define("valid_H", "has_H")
        .Define("H", f"gen::partP4(iH, {gp})")
        .Define("bare_idx", "gen::higgsMuons(GenPart_pdgId, GenPart_genPartIdxMother, GenPart_status, false)")
        .Define("born_idx", "gen::higgsMuons(GenPart_pdgId, GenPart_genPartIdxMother, GenPart_status, true)")
        .Define("has_mumu", "bare_idx.size() == 2")
        .Define("has_born", "born_idx.size() == 2")
        .Define("mum_bare", f"gen::partP4(has_mumu ? bare_idx[0] : -1, {gp})")
        .Define("mup_bare", f"gen::partP4(has_mumu ? bare_idx[1] : -1, {gp})")
        .Define("mum_born", f"gen::partP4(has_born ? born_idx[0] : -1, {gp})")
        .Define("mup_born", f"gen::partP4(has_born ? born_idx[1] : -1, {gp})")
        .Define("mum", f"gen::dress(mum_bare, GenPart_pdgId, GenPart_status, GenPart_pt, GenPart_eta, GenPart_phi, {c['dress_cone']})")
        .Define("mup", f"gen::dress(mup_bare, GenPart_pdgId, GenPart_status, GenPart_pt, GenPart_eta, GenPart_phi, {c['dress_cone']})")
        .Define("mumu_bare", "mum_bare + mup_bare")
        .Define("mumu_born", "mum_born + mup_born")
        .Define("mu1", "mum.Pt() >= mup.Pt() ? mum : mup")
        .Define("mu2", "mum.Pt() >= mup.Pt() ? mup : mum")
        .Define("mumu", "mu1 + mu2")
        .Define("cs", f"lhe::csAngles(mum, mup, {cfg['ebeam']})")
        .Define("fid", fid)
        .Define("jet_idx", f"gen::cleanJets({gj}, mu1, mu2, {c['jet_pt']}, {c['jet_eta']}, {c['jet_mu_cone']})")
        .Define("jets", f"lhe::partonP4s(jet_idx, {gj})")
        .Define("n_jets", "int(jet_idx.size())")
        .Define("n_jets_pt30", "lhe::countAbove(jet_idx, GenJet_pt, 30.)")
        .Define("n_jets_cleaned", f"gen::nCleanedAway(GenJet_pt, GenJet_eta, {c['jet_pt']}, {c['jet_eta']}, n_jets)")
        .Define("n_fwd_jets", f"lhe::nForward(jets, {c['jet_pt']}, 2.5)")
        .Define("jet_flav", "gen::flavoursAt(jet_idx, GenJet_partonFlavour)")
        .Define("jet_pt", "lhe::takeD(GenJet_pt, jet_idx)")
        .Define("jet_eta", "lhe::takeD(GenJet_eta, jet_idx)")
        .Define("jet_y", "lhe::rapidities(jets)")
        .Define("jet_dphiH", "lhe::absDphiTo(jets, mumu)")
        .Define("gen_ht", "Sum(jet_pt)")
        .Define("max_abseta", "lhe::maxAbsEta(jets)")
        .Define("min_pt", "lhe::minPt(jets)")
        .Define("jLead", "lhe::at(jets, 0)")
        .Define("jLead_pdg", "lhe::pdgAt(jet_idx, GenJet_partonFlavour, 0)")
        .Define("jFwd_pos", "lhe::mostForward(jets)")
        .Define("jFwd", "lhe::at(jets, jFwd_pos)")
        .Define("jFwd_pdg", "lhe::pdgAt(jet_idx, GenJet_partonFlavour, jFwd_pos)")
        .Define("pLead1", "lhe::at(jets, 0)")
        .Define("pLead2", "lhe::at(jets, 1)")
        .Define("lead_pos", "n_jets >= 2 ? ROOT::RVecI{0, 1} : ROOT::RVecI{}")
        .Define("mjj_pos", "lhe::maxMassPair(jets)")
        .Define("pMjj1", "lhe::at(jets, mjj_pos.size() == 2 ? mjj_pos[0] : -1)")
        .Define("pMjj2", "lhe::at(jets, mjj_pos.size() == 2 ? mjj_pos[1] : -1)")
        .Define("truth_pos", f"gen::truthPair(jets, lhe_quarks, {c['jet_mu_cone']})")
        .Define("has_truthpair", "truth_pos.size() == 2")
        .Define("pT1", "lhe::at(jets, has_truthpair ? truth_pos[0] : -1)")
        .Define("pT2", "lhe::at(jets, has_truthpair ? truth_pos[1] : -1)")
        .Define("vbf_like", f"n_jets >= 2 && pLead1.Pt() > {c['vbf_j1_pt']} && (pLead1 + pLead2).M() > {c['vbf_mjj']} && "
                            f"std::abs(pLead1.Eta() - pLead2.Eta()) > {c['vbf_deta']}")
        .Define("w", f"double(genWeight) * {xsec_fb!r} / {sumw!r}")
        .Define("split", "lhe::splitBit(run, luminosityBlock, event)")
    )
    return d


def book_validation_gen(df, runs_df):
    """Pass 1 (level: gen): muon finding, Higgs consistency with HTXS, dressing vs GenDressedLepton, jet cleaning."""
    d = (df.Define("neg", "int(genWeight < 0)").Define("i_has_H", "int(has_H)").Define("i_has_mumu", "int(has_mumu)")
         .Define("i_has_born", "int(has_born)").Define("i_fid", "int(fid)")
         .Define("dpt_htxs", "has_H ? std::abs(H.Pt() - HTXS_Higgs_pt) : -1.")
         .Define("i_fsr", "int(has_mumu && has_born && std::abs(mumu_bare.M() - mumu_born.M()) > 0.1)")
         .Define("i_dressed_gain", "int(has_mumu && (mum.E() - mum_bare.E() + mup.E() - mup_bare.E()) > 1e-3)")
         .Define("nano_ratio", "ROOT::VecOps::Concatenate(gen::nanoDressedRatio(mum, 13, GenDressedLepton_pdgId, GenDressedLepton_pt, GenDressedLepton_eta, GenDressedLepton_phi),"
                               " gen::nanoDressedRatio(mup, -13, GenDressedLepton_pdgId, GenDressedLepton_pt, GenDressedLepton_eta, GenDressedLepton_phi))")
         .Define("n_nano_match", "int(nano_ratio.size())")
         .Define("n_mu_in_nano_acc", "int(has_mumu) * (int(mum.Pt() > 20 && std::abs(mum.Eta()) < 2.4) + int(mup.Pt() > 20 && std::abs(mup.Eta()) < 2.4))")
         .Define("n_nano_match_acc", "int(has_mumu) * (int(mum.Pt() > 20 && std::abs(mum.Eta()) < 2.4 && gen::nanoDressedRatio(mum, 13, GenDressedLepton_pdgId, GenDressedLepton_pt, GenDressedLepton_eta, GenDressedLepton_phi).size() == 1)"
                                   " + int(mup.Pt() > 20 && std::abs(mup.Eta()) < 2.4 && gen::nanoDressedRatio(mup, -13, GenDressedLepton_pdgId, GenDressedLepton_pt, GenDressedLepton_eta, GenDressedLepton_phi).size() == 1))")
         .Define("nano_ratio_bad", "int(Sum(abs(nano_ratio - 1.) > 0.01))")
         .Define("i_cleaned", "int(n_jets_cleaned > 0)")
         .Define("i_truth", "int(has_truthpair)")
         .Define("i_lhe2q", "int(lhe_quarks.size() == 2)")
         .Define("mjj_is_truth", "gen::samePair(mjj_pos, truth_pos)")
         .Define("lead_is_truth", "gen::samePair(lead_pos, truth_pos)")
         .Define("mumu_born_m", "mumu_born.M()").Define("mumu_bare_m", "mumu_bare.M()").Define("mumu_m_d", "mumu.M()"))
    dm = d.Filter("has_mumu")
    return dict(
        n=d.Count(), n_neg=d.Sum("neg"), n_has_H=d.Sum("i_has_H"), n_has_mumu=d.Sum("i_has_mumu"), n_has_born=d.Sum("i_has_born"),
        sumw_fid=d.Filter("fid").Sum("genWeight"), sumw_events=d.Sum("genWeight"),
        dpt_htxs_max=d.Filter("has_H").Max("dpt_htxs"), n_dpt_htxs_gt=d.Filter("dpt_htxs > 0.5").Count(),
        n_fsr=d.Sum("i_fsr"), n_dressed_gain=d.Sum("i_dressed_gain"),
        m_born=dm.Filter("has_born").Mean("mumu_born_m"), m_bare=dm.Mean("mumu_bare_m"), m_dressed=dm.Mean("mumu_m_d"),
        n_mu_acc=d.Sum("n_mu_in_nano_acc"), n_nano_match_acc=d.Sum("n_nano_match_acc"), n_nano_match=d.Sum("n_nano_match"),
        n_nano_bad=d.Sum("nano_ratio_bad"),
        n_jets_mean=dm.Mean("n_jets"), n_cleaned_ev=d.Sum("i_cleaned"),
        n_lhe2q=d.Sum("i_lhe2q"), n_truth=d.Sum("i_truth"),
        mjj_truth=d.Mean("mjj_is_truth"), lead_truth=d.Mean("lead_is_truth"),
        h_nlhe_njet=d.Histo2D(("h_nlhe_njet", "", 6, -0.5, 5.5, 8, -0.5, 7.5), "lhe_n_partons", "n_jets"),
        sumw=runs_df.Sum("genEventSumw"), n_runs_events=runs_df.Sum("genEventCount"),
    )


def summarise_validation_gen(v, xsec_pb):
    n = v["n"].GetValue()
    h = v["h_nlhe_njet"].GetPtr()
    tab = {}
    for ix in range(1, h.GetNbinsX() + 1):
        row = [h.GetBinContent(ix, iy) for iy in range(1, h.GetNbinsY() + 1)]
        if sum(row) > 0:
            tab[int(h.GetXaxis().GetBinCenter(ix))] = row
    nacc = v["n_mu_acc"].GetValue() or 1
    return dict(n=n, n_runs_events=v["n_runs_events"].GetValue(), sumw=v["sumw"].GetValue(), xsec_pb=xsec_pb,
                frac_neg=v["n_neg"].GetValue() / n, frac_has_H=v["n_has_H"].GetValue() / n,
                frac_has_mumu=v["n_has_mumu"].GetValue() / n, frac_has_born=v["n_has_born"].GetValue() / n,
                fid_eff=v["sumw_fid"].GetValue() / v["sumw_events"].GetValue(),
                htxs=f"max {v['dpt_htxs_max'].GetValue():.3g} GeV; >0.5 GeV in {v['n_dpt_htxs_gt'].GetValue()} ev",
                frac_fsr=v["n_fsr"].GetValue() / n, frac_dressed_gain=v["n_dressed_gain"].GetValue() / n,
                m_means=f"{v['m_born'].GetValue():.2f} / {v['m_bare'].GetValue():.2f} / {v['m_dressed'].GetValue():.2f}",
                nano_match=v["n_nano_match_acc"].GetValue() / nacc,
                nano_agree=1 - v["n_nano_bad"].GetValue() / max(1, v["n_nano_match"].GetValue()),
                n_jets_mean=v["n_jets_mean"].GetValue(), frac_cleaned=v["n_cleaned_ev"].GetValue() / n,
                frac_lhe2q=v["n_lhe2q"].GetValue() / n, frac_truth=v["n_truth"].GetValue() / max(1, v["n_lhe2q"].GetValue()),
                mjj_is_truth=v["mjj_truth"].GetValue(), lead_is_truth=v["lead_truth"].GetValue(), nlhe_njet=tab)


def write_validation_md_gen(path, val, cfg, cuts):
    L = ["# GEN event-record validation", "",
         f"Config label: `{cfg['label']}`, phase space `{cfg['phase_space']}`. Cuts used: " + ", ".join(f"{k}={v}" for k, v in cuts.items()), "",
         "| quantity | " + " | ".join(val) + " |", "|---|" + "---|" * len(val)]
    rows = [("events (Events tree)", "n", "{:.0f}"), ("events (Runs genEventCount)", "n_runs_events", "{:.0f}"),
            ("sum genWeight (Runs)", "sumw", "{:.6g}"), ("negative-weight fraction", "frac_neg", "{:.4f}"),
            ("GEN Higgs (last copy) found", "frac_has_H", "{:.4f}"),
            ("|pT(H) - HTXS_Higgs_pt|", "htxs", "{}"),
            ("bare H->mu mu pair (status 1, chain to H)", "frac_has_mumu", "{:.4f}"),
            ("Born H->mu mu pair (mother = H)", "frac_has_born", "{:.4f}"),
            ("events with FSR (|m_bare - m_Born| > 0.1 GeV)", "frac_fsr", "{:.4f}"),
            ("events where dressing adds photons", "frac_dressed_gain", "{:.4f}"),
            ("mean m_mumu Born / bare / dressed [GeV]", "m_means", "{}"),
            ("dressed muons (pT>20, |eta|<2.4) matched to GenDressedLepton", "nano_match", "{:.4f}"),
            ("matched: own dressing pT within 1% of GenDressedLepton", "nano_agree", "{:.4f}"),
            ("fiducial efficiency (sum w)", "fid_eff", "{:.4f}"),
            ("mean N GenJets (cleaned)", "n_jets_mean", "{:.3f}"),
            ("events with >=1 GenJet removed by muon cleaning", "frac_cleaned", "{:.4f}"),
            ("events with exactly 2 LHE outgoing quarks", "frac_lhe2q", "{:.4f}"),
            ("  of which both quarks matched to distinct GenJets (dR<0.4)", "frac_truth", "{:.4f}"),
            ("max-m_jj pair == truth pair (both defined)", "mjj_is_truth", "{:.4f}"),
            ("leading pair == truth pair (both defined)", "lead_is_truth", "{:.4f}"),
            ("sigma x B [pb] (dataset YAML)", "xsec_pb", "{:.6g}")]
    for title, k, f in rows:
        L.append(f"| {title} | " + " | ".join(f.format(val[s][k]) for s in val) + " |")
    L += ["", "## LHE outgoing partons vs cleaned GenJets (fraction of events, unweighted)", ""]
    for s in val:
        tab = val[s]["nlhe_njet"]
        tot = sum(sum(r) for r in tab.values()) or 1
        ncol = max(len(r) for r in tab.values())
        L += [f"**{s}**", "", "| N LHE partons \\ N GenJets | " + " | ".join(str(i) for i in range(ncol)) + " |", "|---|" + "---|" * ncol]
        for nl, r in tab.items():
            L.append(f"| {nl} | " + " | ".join(f"{x / tot:.4f}" for x in r) + " |")
        L.append("")
    with open(path, "w") as f:
        f.write("\n".join(L))


def reco_cuts(cfg):
    """RECO selection values for cfg['year'] from configs/parameters and the switches YAML (overridable in cfg['reco'])."""
    y = str(cfg["year"])
    jet, mu = load_yaml("configs/parameters/jet.yaml"), load_yaml("configs/parameters/muon.yaml")
    ele, trig = load_yaml("configs/parameters/electron.yaml"), load_yaml("configs/parameters/trigger.yaml")
    misc, sf = load_yaml("configs/parameters/misc.yaml"), load_yaml("configs/parameters/SF_filelist.yaml")
    sw = load_yaml(cfg.get("switches_yaml", "configs/switches/switches_official.yaml"))["switches"]
    c = dict(mu_pt=float(mu["muon_pt_cut"][y]), mu_lead_pt=float(mu["muon_leading_pt"][y]), mu_eta=float(mu["muon_eta_cut"][y]),
             mu_iso=float(mu["muon_iso_cut"][y]), mu_id=str(mu["muon_id"][y]), trigmatch_dr=float(mu["muon_trigmatch_dr"][y]),
             jet_pt=float(jet["jet_pt_cut"][y]), jet_eta=float(jet["jet_eta_cut"][y]), jet_mu_cone=float(jet["min_dr_mu_jet"][y]),
             hehf_pt=float(sw["add_pt_cut_for_HE_HF_jets"][y] or 0.), btag_pt=float(jet["btag_jet_pt_cut"][y]),
             btag_eta=float(jet["btag_jet_eta_cut"][y]), btag_loose=float(jet["btag_loose_wp_ParticleNet"][y]),
             btag_medium=float(jet["btag_medium_wp_ParticleNet"][y]), ele_pt=float(ele["electron_pt_cut"][y]),
             ele_eta=float(ele["electron_eta_cut"][y]), ele_id=str(ele["electron_id_v12"][y]),
             hlt=list(trig["hlt"][y]), met_flags=list(misc["event_flags"][y]),
             veto_map=str(jet["jet_veto_maps"][y]), veto_map_tag=str(jet["jet_veto_maps_tag"][y]), pu_file=str(sf["pu_file_mc"][y]),
             m_lo=115.0, m_hi=135.0, dress_cone=0.1, vbf_j1_pt=35.0, vbf_mjj=400.0, vbf_deta=2.5)
    c.update(cfg.get("reco", {}))
    return c


def declare_reco(cuts, pu_weight):
    """Load correctionlib (jet veto map, pileup weights) into cling, then reco_helpers.h."""
    import correctionlib
    correctionlib.register_pyroot_binding()
    ROOT.gInterpreter.Declare(f'#include "{os.path.join(HERE, "reco_helpers.h")}"')
    ROOT.gInterpreter.Declare(f'auto reco_vetomap = correction::CorrectionSet::from_file("{cuts["veto_map"]}")->at("{cuts["veto_map_tag"]}");')
    if pu_weight:
        key = list(correctionlib.CorrectionSet.from_file(cuts["pu_file"]))[0]
        ROOT.gInterpreter.Declare(f'auto reco_pu = correction::CorrectionSet::from_file("{cuts["pu_file"]}")->at("{key}");')
        return key
    return None


def reco_columns(df, cfg, xsec_fb, sumw):
    """RECO-level objects (conventions in reco_helpers.h) plus the GEN truth (g_*) and LHE (lhe_*) needed for
    resolution, migration and truth-matching diagnostics. `presel` / `selected` are the two phase spaces."""
    c = reco_cuts(cfg)
    m = "Muon_pt, Muon_eta, Muon_phi, Muon_mass"
    fsr = "FsrPhoton_pt, FsrPhoton_eta, FsrPhoton_phi"
    jt = "Jet_pt, Jet_eta, Jet_phi, Jet_mass"
    jid = "Jet_jetId, Jet_neHEF, Jet_neEmEF, Jet_chEmEF, Jet_muEF"
    gp = "GenPart_pt, GenPart_eta, GenPart_phi, GenPart_mass"
    gj = "GenJet_pt, GenJet_eta, GenJet_phi, GenJet_mass"
    hlt = " || ".join(f"HLT_{p}" for p in c["hlt"])
    flags = " && ".join(f"Flag_{f}" for f in c["met_flags"]) + " && PV_npvsGood > 0"
    puw = "double(reco_pu->evaluate({double(Pileup_nTrueInt), std::string(\"nominal\")}))" if cfg.get("pu_weight", True) else "1."
    d = (
        df.Define("lhe_iH", "lhe::higgsIndex(LHEPart_pdgId, LHEPart_status)")
        .Define("lhe_H", "lhe_iH >= 0 ? lhe::higgsP4(LHEPart_pdgId, LHEPart_status, LHEPart_pt, LHEPart_eta, LHEPart_phi, LHEPart_mass, LHEPart_incomingpz, lhe_iH) : lhe::P4()")
        .Define("lhe_parton_idx", "lhe::outgoingPartons(LHEPart_pdgId, LHEPart_status, LHEPart_pt)")
        .Define("lhe_partons", "lhe::partonP4s(lhe_parton_idx, LHEPart_pt, LHEPart_eta, LHEPart_phi, LHEPart_mass)")
        .Define("lhe_n_partons", "int(lhe_parton_idx.size())")
        .Define("lhe_quarks", "gen::select(lhe_partons, lhe::quarkPair(lhe_parton_idx, LHEPart_pdgId))")
        # GEN truth (same definitions as gen_columns, prefixed g_)
        .Define("iH", "gen::higgsLast(GenPart_pdgId, GenPart_statusFlags)")
        .Define("has_H", "iH >= 0")
        .Define("H", f"gen::partP4(iH, {gp})")
        .Define("g_bare_idx", "gen::higgsMuons(GenPart_pdgId, GenPart_genPartIdxMother, GenPart_status, false)")
        .Define("g_has_mumu", "g_bare_idx.size() == 2")
        .Define("g_mum", f"gen::dress(gen::partP4(g_has_mumu ? g_bare_idx[0] : -1, {gp}), GenPart_pdgId, GenPart_status, GenPart_pt, GenPart_eta, GenPart_phi, {c['dress_cone']})")
        .Define("g_mup", f"gen::dress(gen::partP4(g_has_mumu ? g_bare_idx[1] : -1, {gp}), GenPart_pdgId, GenPart_status, GenPart_pt, GenPart_eta, GenPart_phi, {c['dress_cone']})")
        .Define("g_mu1", "g_mum.Pt() >= g_mup.Pt() ? g_mum : g_mup")
        .Define("g_mu2", "g_mum.Pt() >= g_mup.Pt() ? g_mup : g_mum")
        .Define("g_mumu", "g_mu1 + g_mu2")
        .Define("g_fid", f"g_has_mumu && g_mu1.Pt() > {c['mu_lead_pt']} && g_mu2.Pt() > {c['mu_pt']} && std::abs(g_mu1.Eta()) < {c['mu_eta']} && "
                         f"std::abs(g_mu2.Eta()) < {c['mu_eta']} && g_mumu.M() > {c['m_lo']} && g_mumu.M() < {c['m_hi']}")
        .Define("g_jet_idx", f"gen::cleanJets({gj}, g_mu1, g_mu2, {c['jet_pt']}, {c['jet_eta']}, {c['jet_mu_cone']})")
        .Define("g_jets", f"lhe::partonP4s(g_jet_idx, {gj})")
        .Define("g_n_jets", "int(g_jet_idx.size())")
        .Define("g_n_jets_pt30", "lhe::countAbove(g_jet_idx, GenJet_pt, 30.)")
        .Define("g_ht", "Sum(lhe::takeD(GenJet_pt, g_jet_idx))")
        .Define("g_jLead", "lhe::at(g_jets, 0)")
        .Define("g_jFwd", "lhe::at(g_jets, lhe::mostForward(g_jets))")
        # reco muons: FSR recovery, selection, exactly two of opposite charge
        .Define("fsr_idx", "reco::fsrPhotons(Muon_fsrPhotonIdx, Muon_pt, FsrPhoton_pt, FsrPhoton_eta, FsrPhoton_relIso03, FsrPhoton_dROverEt2)")
        .Define("mu_iso", f"reco::isoFsr(fsr_idx, {m}, Muon_pfRelIso04_all, {fsr})")
        .Define("mu_idx", f"reco::selectMuons(Muon_pt, Muon_eta, Muon_{c['mu_id']}, Muon_isGlobal, Muon_isTracker, mu_iso, {c['mu_pt']}, {c['mu_eta']}, {c['mu_iso']})")
        .Define("n_mu_sel", "int(mu_idx.size())")
        .Define("has_mumu", "n_mu_sel == 2 && Muon_charge[mu_idx[0]] * Muon_charge[mu_idx[1]] < 0")
        .Define("i_mum", "has_mumu ? (Muon_charge[mu_idx[0]] < 0 ? mu_idx[0] : mu_idx[1]) : -1")
        .Define("i_mup", "has_mumu ? (Muon_charge[mu_idx[0]] < 0 ? mu_idx[1] : mu_idx[0]) : -1")
        .Define("mum_raw", f"gen::partP4(i_mum, {m})")
        .Define("mup_raw", f"gen::partP4(i_mup, {m})")
        .Define("mum", f"reco::muonP4(i_mum, fsr_idx, {m}, {fsr})")
        .Define("mup", f"reco::muonP4(i_mup, fsr_idx, {m}, {fsr})")
        .Define("n_fsr", "int(i_mum >= 0 && fsr_idx[i_mum] >= 0) + int(i_mup >= 0 && fsr_idx[i_mup] >= 0)")
        .Define("mu1", "mum.Pt() >= mup.Pt() ? mum : mup")
        .Define("mu2", "mum.Pt() >= mup.Pt() ? mup : mum")
        .Define("mumu", "mu1 + mu2")
        .Define("mumu_nofsr", "mum_raw + mup_raw")
        .Define("cs", f"lhe::csAngles(mum, mup, {cfg['ebeam']})")
        .Define("lead_ok", f"has_mumu && std::max(mum_raw.Pt(), mup_raw.Pt()) > {c['mu_lead_pt']}")
        .Define("mwin", f"mumu.M() > {c['m_lo']} && mumu.M() < {c['m_hi']}")
        .Define("presel", "lead_ok && mwin")
        .Define("valid_H", "has_mumu")  # Study C requirement; the phase-space filter already implies it
        .Define("n_mu_from_H", "reco::fromHiggs(i_mum, Muon_genPartIdx, GenPart_pdgId, GenPart_genPartIdxMother) + reco::fromHiggs(i_mup, Muon_genPartIdx, GenPart_pdgId, GenPart_genPartIdxMother)")
        # event selection (stage-1 order: trigger, trigger match, electron veto, MET filters + PV, jet veto map; stage-2 b-veto)
        .Define("trig", hlt)
        .Define("trig_match", f"reco::trigMatched(mum_raw, TrigObj_id, TrigObj_filterBits, TrigObj_eta, TrigObj_phi, {c['trigmatch_dr']}, {c['mu_lead_pt']}) || "
                              f"reco::trigMatched(mup_raw, TrigObj_id, TrigObj_filterBits, TrigObj_eta, TrigObj_phi, {c['trigmatch_dr']}, {c['mu_lead_pt']})")
        .Define("n_ele", f"reco::nVetoElectrons(Electron_pt, Electron_eta, Electron_{c['ele_id']}, {c['ele_pt']}, {c['ele_eta']})")
        .Define("met_flags", flags)
        .Define("jet_veto", f"reco::jetVetoed(reco_vetomap, Jet_pt, Jet_eta, Jet_phi, {jid})")
        # jets
        .Define("jet_idx", f"reco::selectJets({jt}, {jid}, mum_raw, mup_raw, {c['jet_pt']}, {c['jet_eta']}, {c['jet_mu_cone']}, 2.5, {c['hehf_pt']})")
        .Define("jets", f"lhe::partonP4s(jet_idx, {jt})")
        .Define("n_jets", "int(jet_idx.size())")
        .Define("nbtag", f"reco::nBtag({jt}, {jid}, Jet_btagPNetB, mum_raw, mup_raw, {c['btag_pt']}, {c['btag_eta']}, {c['jet_mu_cone']}, {c['btag_loose']}, {c['btag_medium']})")
        .Define("bveto", "!(nbtag[0] >= 2 || (nbtag[1] >= 1 && n_jets >= 2))")
        .Define("selected", "presel && trig && trig_match && n_ele == 0 && met_flags && !jet_veto && bveto")
        .Define("n_jets_pt30", "lhe::countAbove(jet_idx, Jet_pt, 30.)")
        .Define("n_jets_cleaned", f"reco::nCleanedAway(Jet_pt, Jet_eta, {jid}, {c['jet_pt']}, {c['jet_eta']}, 2.5, {c['hehf_pt']}, n_jets)")
        .Define("n_fwd_jets", f"lhe::nForward(jets, {c['jet_pt']}, 2.5)")
        .Define("jet_flav", "gen::flavoursAt(jet_idx, Jet_partonFlavour)")
        .Define("jet_pt", "lhe::takeD(Jet_pt, jet_idx)")
        .Define("jet_eta", "lhe::takeD(Jet_eta, jet_idx)")
        .Define("jet_y", "lhe::rapidities(jets)")
        .Define("jet_dphiH", "lhe::absDphiTo(jets, mumu)")
        .Define("jet_qvg", "lhe::takeD(Jet_btagPNetQvG, jet_idx)")
        .Define("jet_gidx", "reco::genMatch(jet_idx, Jet_genJetIdx)")
        .Define("n_nogen_jets", "int(Sum(jet_gidx < 0))")
        .Define("ht", "Sum(jet_pt)")
        .Define("max_abseta", "lhe::maxAbsEta(jets)")
        .Define("min_pt", "lhe::minPt(jets)")
        .Define("jLead", "lhe::at(jets, 0)")
        .Define("jLead_pdg", "lhe::pdgAt(jet_idx, Jet_partonFlavour, 0)")
        .Define("jLead_qvg", "n_jets >= 1 ? ROOT::RVecD{double(Jet_btagPNetQvG[jet_idx[0]])} : ROOT::RVecD{}")
        .Define("jLead_nogen", "n_jets >= 1 ? ROOT::RVecD{double(jet_gidx[0] < 0)} : ROOT::RVecD{}")
        .Define("jFwd_pos", "lhe::mostForward(jets)")
        .Define("jFwd", "lhe::at(jets, jFwd_pos)")
        .Define("jFwd_pdg", "lhe::pdgAt(jet_idx, Jet_partonFlavour, jFwd_pos)")
        .Define("jFwd_qvg", "jFwd_pos >= 0 ? ROOT::RVecD{double(Jet_btagPNetQvG[jet_idx[jFwd_pos]])} : ROOT::RVecD{}")
        .Define("jFwd_nogen", "jFwd_pos >= 0 ? ROOT::RVecD{double(jet_gidx[jFwd_pos] < 0)} : ROOT::RVecD{}")
        .Define("pLead1", "lhe::at(jets, 0)")
        .Define("pLead2", "lhe::at(jets, 1)")
        .Define("lead_pos", "n_jets >= 2 ? ROOT::RVecI{0, 1} : ROOT::RVecI{}")
        .Define("mjj_pos", "lhe::maxMassPair(jets)")
        .Define("pMjj1", "lhe::at(jets, mjj_pos.size() == 2 ? mjj_pos[0] : -1)")
        .Define("pMjj2", "lhe::at(jets, mjj_pos.size() == 2 ? mjj_pos[1] : -1)")
        .Define("truth_pos", f"gen::truthPair(jets, lhe_quarks, {c['jet_mu_cone']})")
        .Define("has_truthpair", "truth_pos.size() == 2")
        .Define("pT1", "lhe::at(jets, has_truthpair ? truth_pos[0] : -1)")
        .Define("pT2", "lhe::at(jets, has_truthpair ? truth_pos[1] : -1)")
        .Define("vbf_like", f"n_jets >= 2 && pLead1.Pt() > {c['vbf_j1_pt']} && (pLead1 + pLead2).M() > {c['vbf_mjj']} && "
                            f"std::abs(pLead1.Eta() - pLead2.Eta()) > {c['vbf_deta']}")
        .Define("puw", puw)
        .Define("w", f"double(genWeight) * {xsec_fb!r} / {sumw!r} * puw")
        .Define("split", "lhe::splitBit(run, luminosityBlock, event)")
    )
    return d


RECO_CUTFLOW = [("two selected OS muons", "has_mumu"), ("leading muon pT", "lead_ok"), ("m_mumu window", "presel"),
                ("trigger", "trig"), ("trigger match", "trig_match"), ("electron veto", "n_ele == 0"),
                ("MET filters + good PV", "met_flags"), ("jet veto map", "!jet_veto"), ("b-veto", "bveto")]


def book_validation_reco(df, runs_df):
    """Pass 1 (level: reco): cutflow, muon truth matching and FSR, resolution, jet-GenJet matching by |eta| region."""
    d = (df.Define("neg", "int(genWeight < 0)")
         .Define("i_fsr", "int(n_fsr > 0)").Define("i_both_H", "int(n_mu_from_H == 2)")
         .Define("m_reco", "mumu.M()").Define("m_nofsr", "mumu_nofsr.M()").Define("m_gen", "g_mumu.M()")
         .Define("ptres", "g_has_mumu ? mumu.Pt() / g_mumu.Pt() - 1. : -9.")
         .Define("mres", "g_has_mumu ? mumu.M() / g_mumu.M() - 1. : -9.")
         .Define("nogen_c", "reco::unmatchedIn(jets, jet_gidx, 0., 2.5)")
         .Define("nogen_he", "reco::unmatchedIn(jets, jet_gidx, 2.5, 3.0)")
         .Define("nogen_hf", "reco::unmatchedIn(jets, jet_gidx, 3.0, 5.0)")
         .Define("i_any_nogen", "int(n_nogen_jets > 0)").Define("i_g_fid", "int(g_fid)").Define("i_vbf", "int(vbf_like)")
         .Define("lead_is_truth", "gen::samePair(lead_pos, truth_pos)").Define("mjj_is_truth", "gen::samePair(mjj_pos, truth_pos)")
         .Define("i_truth", "int(has_truthpair)").Define("i_lhe2q", "int(lhe_quarks.size() == 2)"))
    out = dict(n=d.Count(), n_neg=d.Sum("neg"), sumw_events=d.Sum("genWeight"), puw_mean=d.Mean("puw"),
               sumw=runs_df.Sum("genEventSumw"), n_runs_events=runs_df.Sum("genEventCount"))
    node = d
    for i, (_, cut) in enumerate(RECO_CUTFLOW):
        node = node.Filter(cut)
        out[f"cf{i}_n"], out[f"cf{i}_w"] = node.Count(), node.Sum("genWeight")
    p = d.Filter("presel")
    s = d.Filter("selected")
    out.update(
        frac_both_H=p.Mean("i_both_H"), frac_fsr=p.Mean("i_fsr"), m_reco=p.Mean("m_reco"), m_nofsr=p.Mean("m_nofsr"),
        m_gen=p.Filter("g_has_mumu").Mean("m_gen"), ptres_rms=p.Filter("ptres > -1").StdDev("ptres"),
        mres_rms=p.Filter("mres > -1").StdDev("mres"), frac_g_fid=p.Mean("i_g_fid"),
        n_jets_mean=p.Mean("n_jets"), g_n_jets_mean=p.Mean("g_n_jets"), nogen_c=p.Mean("nogen_c"), nogen_he=p.Mean("nogen_he"),
        nogen_hf=p.Mean("nogen_hf"), frac_any_nogen=p.Mean("i_any_nogen"), vbf_presel=p.Mean("i_vbf"), vbf_sel=s.Mean("i_vbf"),
        frac_lhe2q=p.Mean("i_lhe2q"), n_truth=p.Sum("i_truth"), n_lhe2q=p.Sum("i_lhe2q"),
        lead_truth=p.Mean("lead_is_truth"), mjj_truth=p.Mean("mjj_is_truth"),
        h_gen_reco_njet=p.Histo2D(("h_gen_reco_njet", "", 6, -0.5, 5.5, 6, -0.5, 5.5), "g_n_jets", "n_jets"),
    )
    return out


def summarise_validation_reco(v, xsec_pb):
    n = v["n"].GetValue()
    sw0 = v["sumw_events"].GetValue()
    h = v["h_gen_reco_njet"].GetPtr()
    tab = {}
    for ix in range(1, h.GetNbinsX() + 1):
        row = [h.GetBinContent(ix, iy) for iy in range(1, h.GetNbinsY() + 1)]
        if sum(row) > 0:
            tab[int(h.GetXaxis().GetBinCenter(ix))] = row
    cutflow = [[name, v[f"cf{i}_n"].GetValue(), v[f"cf{i}_w"].GetValue() / sw0] for i, (name, _) in enumerate(RECO_CUTFLOW)]
    val = dict(n=n, n_runs_events=v["n_runs_events"].GetValue(), sumw=v["sumw"].GetValue(), xsec_pb=xsec_pb,
               frac_neg=v["n_neg"].GetValue() / n, puw_mean=v["puw_mean"].GetValue(), cutflow=cutflow,
               presel_eff=cutflow[2][2], sel_eff=cutflow[-1][2],
               m_means=f"{v['m_gen'].GetValue():.2f} / {v['m_nofsr'].GetValue():.2f} / {v['m_reco'].GetValue():.2f}",
               nogen_eta=f"{v['nogen_c'].GetValue():.3f} / {v['nogen_he'].GetValue():.3f} / {v['nogen_hf'].GetValue():.3f}",
               frac_truth=v["n_truth"].GetValue() / max(1, v["n_lhe2q"].GetValue()), nreco_ngen=tab)
    for k in ("frac_both_H", "frac_fsr", "ptres_rms", "mres_rms", "frac_g_fid", "n_jets_mean", "g_n_jets_mean", "frac_any_nogen",
              "vbf_presel", "vbf_sel", "frac_lhe2q", "lead_truth", "mjj_truth"):
        val[k] = v[k].GetValue()
    return val


def write_validation_md_reco(path, val, cfg, cuts):
    L = ["# RECO event-record validation and cutflow", "",
         f"Config label: `{cfg['label']}`, phase space `{cfg['phase_space']}` (the cutflow and the presel rows are the same for both). "
         "Cuts used: " + ", ".join(f"{k}={v}" for k, v in cuts.items()), "",
         "## Cutflow (sequential; fraction of sum genWeight, raw events in brackets)", "",
         "| step | " + " | ".join(val) + " |", "|---|" + "---|" * len(val)]
    for i, (name, _) in enumerate(RECO_CUTFLOW):
        L.append(f"| {name} | " + " | ".join(f"{val[s]['cutflow'][i][2]:.4f} ({val[s]['cutflow'][i][1]:.0f})" for s in val) + " |")
    L += ["", "## Preselected events (two OS muons, leading pT, m window)", "",
          "| quantity | " + " | ".join(val) + " |", "|---|" + "---|" * len(val)]
    rows = [("events (Events tree)", "n", "{:.0f}"), ("sum genWeight (Runs)", "sumw", "{:.6g}"), ("negative-weight fraction", "frac_neg", "{:.4f}"),
            ("mean pileup weight (all events)", "puw_mean", "{:.4f}"),
            ("both reco muons matched to H->mumu GEN muons", "frac_both_H", "{:.4f}"),
            ("events with >= 1 FSR photon added", "frac_fsr", "{:.4f}"),
            ("mean m_mumu GEN dressed / reco no FSR / reco [GeV]", "m_means", "{}"),
            ("RMS of pT_mumu(reco)/pT_mumu(GEN) - 1", "ptres_rms", "{:.4f}"), ("RMS of m_mumu(reco)/m_mumu(GEN) - 1", "mres_rms", "{:.4f}"),
            ("also in GEN fiducial phase space", "frac_g_fid", "{:.4f}"),
            ("mean N jets reco / GEN", "n_jets_mean", "{:.3f}"), ("", "g_n_jets_mean", "{:.3f}"),
            ("jets without GenJet match: |eta| < 2.5 / 2.5-3 / > 3", "nogen_eta", "{}"),
            ("events with >= 1 jet without GenJet match", "frac_any_nogen", "{:.4f}"),
            ("VBF-like fraction (presel / selected, unweighted)", "vbf_presel", "{:.4f}"), ("", "vbf_sel", "{:.4f}"),
            ("events with exactly 2 LHE outgoing quarks", "frac_lhe2q", "{:.4f}"),
            ("  of which both matched to distinct reco jets (dR<0.4)", "frac_truth", "{:.4f}"),
            ("leading pair == truth pair (both defined)", "lead_truth", "{:.4f}"), ("max-m_jj pair == truth pair", "mjj_truth", "{:.4f}"),
            ("preselection efficiency (sum w)", "presel_eff", "{:.4f}"), ("full selection efficiency (sum w)", "sel_eff", "{:.4f}"),
            ("sigma x B [pb] (dataset YAML)", "xsec_pb", "{:.6g}")]
    for title, k, f in rows:
        L.append(f"| {title or '  (' + k + ')'} | " + " | ".join(f.format(val[s][k]) for s in val) + " |")
    L += ["", "## GEN cleaned GenJets vs reco jets (preselected events, fraction, unweighted)", ""]
    for s in val:
        tab = val[s]["nreco_ngen"]
        tot = sum(sum(r) for r in tab.values()) or 1
        ncol = max(len(r) for r in tab.values())
        L += [f"**{s}**", "", "| N GenJets \\ N reco jets | " + " | ".join(str(i) for i in range(ncol)) + " |", "|---|" + "---|" * ncol]
        for ng, r in tab.items():
            L.append(f"| {ng} | " + " | ".join(f"{x / tot:.4f}" for x in r) + " |")
        L.append("")
    with open(path, "w") as f:
        f.write("\n".join(L))


def book_validation(df, runs_df):
    """Pass 1: record content, used to choose the muon source and documented in record_validation.md."""
    d = df.Define("neg", "int(genWeight < 0)").Define("i_has_H", "int(has_H)").Define("i_has_lhe_mumu", "int(has_lhe_mumu)").Define("i_valid_H", "int(valid_H)")
    dh = d.Filter("has_H").Define("mHval", "double(LHEPart_mass[iH])")
    d = d.Define("p_resid", "lhe::momentumResidual(LHEPart_status, LHEPart_pt, LHEPart_eta, LHEPart_phi, LHEPart_mass, LHEPart_incomingpz)")
    d = d.Define("H_pt0", "int(has_H && !(LHEPart_pt[iH] > 1e-6))")
    d = d.Define("st1_abspdg", "abs(LHEPart_pdgId[LHEPart_status == 1])")
    d = d.Define("mmm_res", "has_lhe_mumu ? (lhe::makeP4(LHEPart_pt[lhe_mu_idx[0]], LHEPart_eta[lhe_mu_idx[0]], LHEPart_phi[lhe_mu_idx[0]], LHEPart_mass[lhe_mu_idx[0]])"
                            " + lhe::makeP4(LHEPart_pt[lhe_mu_idx[1]], LHEPart_eta[lhe_mu_idx[1]], LHEPart_phi[lhe_mu_idx[1]], LHEPart_mass[lhe_mu_idx[1]])).M() - (has_H ? LHEPart_mass[iH] : 125.) : -999.")
    return dict(
        n=d.Count(),
        sumw_events=d.Sum("genWeight"),
        n_neg=d.Sum("neg"),
        n_has_H=d.Sum("i_has_H"),
        n_has_lhe_mumu=d.Sum("i_has_lhe_mumu"),
        n_any_lhe_mu=d.Filter("n_lhe_mu > 0").Count(),
        n_valid_H=d.Sum("i_valid_H"),
        n_H_pt0=d.Sum("H_pt0"),
        n_resid_checked=d.Filter("p_resid >= 0").Count(),
        resid_max=d.Filter("p_resid >= 0").Max("p_resid"),
        n_resid_gt1=d.Filter("p_resid > 1").Count(),
        h_status=d.Histo1D(("h_status", "", 6, -2.5, 3.5), "LHEPart_status"),
        h_st1_pdg=d.Histo1D(("h_st1_pdg", "", 30, -0.5, 29.5), "st1_abspdg"),
        h_npart_init=d.Histo2D(("h_npart_init", "", 6, -0.5, 5.5, 4, -1.5, 2.5), "n_partons", "init_state"),
        h_nq_ng=d.Histo2D(("h_nq_ng", "", 5, -0.5, 4.5, 5, -0.5, 4.5), "n_quarks", "n_gluons"),
        h_mmm_res=d.Filter("has_lhe_mumu").Histo1D(("h_mmm_res", "", 100, -1, 1), "mmm_res"),
        mH_min=dh.Min("mHval"),
        mH_max=dh.Max("mHval"),
        sumw=runs_df.Sum("genEventSumw"),
        n_runs_events=runs_df.Sum("genEventCount"),
    )


# ------------------------------------------------------------------------------------ booking
class Booker:
    """Books 1D (train/test halves, fine binning) and 2D histograms per sample with node caching."""

    def __init__(self, cfg, hcfg):
        self.cfg, self.hcfg = cfg, hcfg
        self.fine = int(cfg.get("roc_fine_factor", 4))
        self.h1 = {}      # (study_key, region, var, sample, split) -> RResultPtr
        self.h2 = {}      # (study_key, name, sample) -> RResultPtr
        self.counts = {}  # (study_key, region, sample) -> (Count, Sum w)
        self.vars = {}    # study_key -> {var: spec (with substituted expr)}
        self.lr = {}      # study_key -> {lr_name: [specs]}
        self.meta = {}    # study_key -> dict(title, label, regions)
        self._nodes = {}
        self._defined = {}

    def _node(self, sample, df, region, require, split=None):
        key = (sample, region, require, split)
        if key not in self._nodes:
            if (sample, region, require, None) not in self._nodes:
                base = df.Filter(self.hcfg["regions"][region]["cut"], region) if region != "inclusive" else df
                if require != "true":
                    base = base.Filter(require, require)
                self._nodes[(sample, region, require, None)] = base
            base = self._nodes[(sample, region, require, None)]
            if split is not None:
                self._nodes[key] = base.Filter(f"split == {split}")
        return self._nodes[key]

    def _define(self, sample, df, col, expr):
        dkey = (sample, col)
        if dkey not in self._defined:
            self._defined[dkey] = True
            return df.Define(col, expr)
        return df

    def add_study(self, study_key, title, label, require, vars_, regions_by_var, lr_sets, lr_regions):
        self.vars[study_key] = vars_
        self.lr[study_key] = lr_sets
        self.meta[study_key] = dict(title=title, label=label, require=require,
                                    regions=sorted({r for rs in regions_by_var.values() for r in rs} | set(lr_regions),
                                                   key=list(self.hcfg["regions"]).index),
                                    regions_by_var=regions_by_var, lr_regions=lr_regions)

    def book(self, sample, df):
        for sk, vars_ in self.vars.items():
            meta = self.meta[sk]
            for v, spec in vars_.items():
                col = f"v_{sk}_{v}"
                df = self._define(sample, df, col, spec["expr"])
            for name, specs in self.lr[sk].items():
                col = f"lr_{sk}_{name}"
                expr = "lhe::flatIndex(ROOT::RVecD{%s}, ROOT::RVecI{%s}, ROOT::RVecD{%s}, ROOT::RVecD{%s})" % (
                    ", ".join(f"double({s['expr']})" for s in specs), ", ".join(str(int(s["bins"])) for s in specs),
                    ", ".join(repr(float(s["lo"])) for s in specs), ", ".join(repr(float(s["hi"])) for s in specs))
                df = self._define(sample, df, col, expr)
        for sk, vars_ in self.vars.items():
            meta = self.meta[sk]
            for region in meta["regions"]:
                node = self._node(sample, df, region, meta["require"])
                self.counts[(sk, region, sample)] = (node.Count(), node.Sum("w"))
                for split in (0, 1):
                    nd = self._node(sample, df, region, meta["require"], split)
                    for v, spec in vars_.items():
                        if region not in meta["regions_by_var"].get(v, []):
                            continue
                        model = ROOT.RDF.TH1DModel(f"h_{sample}_{sk}_{region}_{v}_s{split}", "",
                                                   int(spec["bins"]) * self.fine, float(spec["lo"]), float(spec["hi"]))
                        self.h1[(sk, region, v, sample, split)] = nd.Histo1D(model, f"v_{sk}_{v}", "w")
                    if region in meta["lr_regions"]:
                        for name, specs in self.lr[sk].items():
                            nb = int(np.prod([s["bins"] for s in specs]))
                            model = ROOT.RDF.TH1DModel(f"h_{sample}_{sk}_{region}_{name}_s{split}", "", nb, -0.5, nb - 0.5)
                            self.h1[(sk, region, name, sample, split)] = nd.Histo1D(model, f"lr_{sk}_{name}", "w")
        return df

    def book_2d(self, sample, df, sk, name, xspec, yspec, require):
        xc, yc = f"x2_{sk}_{name}", f"y2_{sk}_{name}"
        df = self._define(sample, df, xc, f"lhe::both(lhe::asVec({xspec['expr']}), lhe::asVec({yspec['expr']}), 0)")
        df = self._define(sample, df, yc, f"lhe::both(lhe::asVec({xspec['expr']}), lhe::asVec({yspec['expr']}), 1)")
        node = df.Filter(require) if require != "true" else df  # fresh node: cached ones predate these Defines
        model = ROOT.RDF.TH2DModel(f"h2_{sample}_{sk}_{name}", "", int(xspec["bins"]), float(xspec["lo"]), float(xspec["hi"]),
                                   int(yspec["bins"]), float(yspec["lo"]), float(yspec["hi"]))
        self.h2[(sk, name, sample)] = (node.Histo2D(model, xc, yc, "w"), xspec, yspec)
        return df


def study_plan(hcfg, has_muons):
    """Expand the YAML into concrete study keys: A, B_<sel>, C, C_<pair>, with substituted expressions."""
    plan = []
    if has_muons:
        A = hcfg["A"]
        scan = A["region_scan"]
        plan.append(dict(key="A", title=A["title"], label="", require="has_mumu && (" + A["require"] + ")", vars=A["vars"],
                         regions_by_var={v: ["inclusive"] + (scan["regions"] if v in scan["vars"] else []) for v in A["vars"]},
                         lr=A.get("lr_sets", {}), lr_regions=["inclusive"] + scan["regions"], h2=A.get("hists2d", {}), extra={}))
        B = hcfg["B"]
        for sel, scfg in B["selections"].items():
            m = {k: v for k, v in scfg.items() if k != "label"}  # j, jpdg (+ jqvg, jnogen at RECO)
            vars_ = {v: dict(s, expr=subst(s["expr"], m)) for v, s in B["vars"].items()}
            extra = {v: dict(s, expr=subst(s["expr"], m)) for v, s in B.get("extra_vars", {}).items()}
            lr = {n: [dict(s, expr=subst(s["expr"], m)) for s in specs] for n, specs in B.get("lr_sets", {}).items()}
            scan = B["region_scan"]
            plan.append(dict(key=f"B_{sel}", title=B["title"], label=scfg["label"], require="has_mumu && (" + B["require"] + ")",
                             vars=vars_, regions_by_var={v: ["inclusive"] + (scan["regions"] if v in scan["vars"] else []) for v in vars_},
                             lr=lr, lr_regions=["inclusive"] + scan["regions"], h2=B.get("hists2d", {}), extra=extra))
    C = hcfg["C"]
    plan.append(dict(key="C", title=C["title"], label="", require="valid_H", vars=C["vars"],
                     regions_by_var={v: ["inclusive"] for v in C["vars"]}, lr={}, lr_regions=[],
                     h2={k: v for k, v in C.get("hists2d", {}).items() if "." not in v["x"] + v["y"]}, extra=C.get("extra_vars", {})))
    for pair, pcfg in C["pairs"].items():
        m = {"a": pcfg["a"], "b": pcfg["b"]}
        vars_ = {v: dict(s, expr=subst(s["expr"], m)) for v, s in C["pair_vars"].items()}
        h2 = {k.replace(f"{pair}_", "", 1): {"x": v["x"].split(".", 1)[1], "y": v["y"].split(".", 1)[1]}
              for k, v in C.get("hists2d", {}).items() if v["x"].startswith(pair + ".") and v["y"].startswith(pair + ".")}
        plan.append(dict(key=f"C_{pair}", title=C["title"], label=pcfg["label"], require=f"valid_H && ({pcfg['require']})",
                         vars=vars_, regions_by_var={v: ["inclusive"] for v in vars_}, lr={}, lr_regions=[], h2=h2, extra={}))
    return plan


def resolve_2d(plan_by_key, st, ref):
    if ref.startswith("@"):
        other, v = ref[1:].split(".", 1)
        return plan_by_key[other]["vars"][v]
    return st["vars"].get(ref) or st["extra"][ref]


# ------------------------------------------------------------------------------------ outputs
def tfdir(tf, path):
    """Directory `path` in tf, created if needed (mkdir of a nested path returns the top directory, not `path`)."""
    if not tf.GetDirectory(path):
        tf.mkdir(path, "", True)
    return tf.GetDirectory(path)


def fmt(x, nd=3):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def write_validation_md(path, val, cfg, muon_modes):
    L = ["# LHE event-record validation", "",
         f"Config label: `{cfg['label']}`. Status codes: -1 incoming, 1 outgoing, 2 intermediate (decayed).", "",
         "| quantity | " + " | ".join(val) + " |", "|---|" + "---|" * len(val)]
    rows = [("events (Events tree)", "n", "{:.0f}"), ("events (Runs genEventCount)", "n_runs_events", "{:.0f}"),
            ("sum genWeight (Runs)", "sumw", "{:.6g}"), ("negative-weight fraction", "frac_neg", "{:.4f}"),
            ("LHE Higgs (pdgId 25) present", "frac_has_H", "{:.4f}"), ("any status-1 LHE muon", "frac_any_lhe_mu", "{:.4f}"),
            ("LHE H->mu mu pair (mass-matched)", "frac_has_lhe_mumu", "{:.4f}"), ("m_H range [GeV]", "mH_range", "{}"),
            ("H with pT = 0 (p_z from momentum conservation)", "frac_H_pt0", "{:.4f}"),
            ("|sum p_in - sum p_out| (events with all pT > 0)", "p_resid", "{}"),
            ("sigma x B [pb] (dataset YAML)", "xsec_pb", "{:.6g}"), ("muon source used", "muon_mode", "{}")]
    for title, k, f in rows:
        L.append(f"| {title} | " + " | ".join(f.format(val[s][k]) for s in val) + " |")
    L += ["", "## Outgoing-parton multiplicity (fraction of events) by initial state", ""]
    for s in val:
        L += [f"**{s}**", "", "| N partons | gg | qg | qq | all |", "|---|---|---|---|---|"]
        tab = val[s]["npart_init"]
        tot = sum(sum(r) for r in tab.values()) or 1
        for n, r in tab.items():
            L.append(f"| {n} | " + " | ".join(f"{x / tot:.4f}" for x in r) + f" | {sum(r) / tot:.4f} |")
        L.append("")
    L += ["## |pdgId| of status-1 particles (counts)", ""]
    for s in val:
        L.append(f"- **{s}**: " + ", ".join(f"{k}: {v:.0f}" for k, v in val[s]["st1_pdg"].items()))
    L += ["", "## Muon source", ""] + [f"- {m}" for m in muon_modes] + [""]
    with open(path, "w") as f:
        f.write("\n".join(L))


def write_compare_tables(tdir, comparison, plan_by_key, bk, order, cfg, hcfg, counts, muon_mode):
    """tables/compare_<study>.md: per variable and region, shape chi2/ndf (p) and KS of every sample vs the reference."""
    ref, others = order[0], order[1:]

    def cell(m):
        if not m:
            return "-"
        return f"{m['chi2_ndf']:.2f} ({m['p_value']:.2g}), KS {m['ks']:.3f}" + dag(m)

    for sk, res in comparison.items():
        st = plan_by_key[sk]
        L = [f"# {sk}: {st['title']}" + (f" ({st['label']})" if st["label"] else ""), "",
             f"Reference: **{ref}** ({cfg['samples'][ref]['legend']}). Muon source: {muon_mode}. Event counts (inclusive): " + ", ".join(
                 f"{s} {counts.get((sk, 'inclusive', s), (0, 0))[0]} ev / {counts.get((sk, 'inclusive', s), (0, 0))[1]:.4g} fb" for s in order), "",
             "Cell: chi2/ndf (p-value), KS of the unit-area shape vs the reference, in the plotted binning (flow folded). "
             "sigma from sum w^2 of both samples, normalisation uncertainty neglected. A small p-value means the shapes differ "
             "beyond MC statistics. Sorted by the largest chi2/ndf in the row. "
             f"Cells marked † have more than {NEG_FLAG:.0%} of their bin content in net-negative bins (KS uses clipped bins).", ""]
        for region in [r for r in bk.meta[sk]["regions"] if res.get(r)]:
            rr = res[region]
            L += [f"## {hcfg['regions'][region]['label']}", "",
                  "| variable | " + " | ".join(f"{s} vs {ref}" for s in others) + " |", "|---|" + "---|" * len(others)]
            key = lambda v: -max((m["chi2_ndf"] for m in rr[v].values() if m and not np.isnan(m["chi2_ndf"])), default=0.0)  # noqa: E731
            for v in sorted(rr, key=key):
                L.append(f"| {v} | " + " | ".join(cell(rr[v].get(s)) for s in others) + " |")
            L.append("")
        with open(os.path.join(tdir, f"compare_{sk}.md"), "w") as f:
            f.write("\n".join(L) + "\n")


def summarise_validation(v, xsec_pb):
    n = v["n"].GetValue()
    h = v["h_npart_init"].GetPtr()
    tab = {}
    for ix in range(1, h.GetNbinsX() + 1):
        row = [h.GetBinContent(ix, iy) for iy in (2, 3, 4)]  # init 0,1,2
        if sum(row) > 0:
            tab[int(h.GetXaxis().GetBinCenter(ix))] = row
    hp = v["h_st1_pdg"].GetPtr()
    st1 = {int(hp.GetXaxis().GetBinCenter(i)): hp.GetBinContent(i) for i in range(1, hp.GetNbinsX() + 1) if hp.GetBinContent(i) > 0}
    nh = v["n_has_H"].GetValue()
    return dict(n=n, n_runs_events=v["n_runs_events"].GetValue(), sumw=v["sumw"].GetValue(),
                frac_neg=v["n_neg"].GetValue() / n, frac_has_H=nh / n, frac_any_lhe_mu=v["n_any_lhe_mu"].GetValue() / n,
                frac_has_lhe_mumu=v["n_has_lhe_mumu"].GetValue() / n, frac_valid_H=v["n_valid_H"].GetValue() / n,
                frac_H_pt0=v["n_H_pt0"].GetValue() / n,
                p_resid=f"max {v['resid_max'].GetValue():.3g} GeV; >1 GeV in {v['n_resid_gt1'].GetValue()}/{v['n_resid_checked'].GetValue()}",
                mH_range=f"{v['mH_min'].GetValue():.3f}-{v['mH_max'].GetValue():.3f}" if nh else "n/a",
                xsec_pb=xsec_pb, npart_init=tab, st1_pdg=st1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--nthreads", type=int, default=None)
    ap.add_argument("--max-files", type=int, default=None)
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--replot", action="store_true", help="reuse histograms.root; redo metrics/plots/tables only")
    ap.add_argument("--phase-space", choices=["full", "fiducial", "presel", "selected"], default=None,
                    help="gen: full|fiducial, reco: presel|selected; fills {phase_space} in label/output_dir")
    args = ap.parse_args()

    os.chdir(REPO)
    cfg = load_yaml(args.config)
    if cfg.get("level") in ("gen", "reco"):
        cfg["phase_space"] = args.phase_space or cfg.get("phase_space", "full" if cfg["level"] == "gen" else "presel")
        if cfg["phase_space"] not in ({"full", "fiducial"} if cfg["level"] == "gen" else {"presel", "selected"}):
            raise SystemExit(f"phase space {cfg['phase_space']} is not valid for level {cfg['level']}")
        for k in ("label", "output_dir"):
            cfg[k] = cfg[k].format(phase_space=cfg["phase_space"])
    hcfg = load_yaml(cfg["histograms"])
    out = args.output_dir or cfg["output_dir"]
    os.makedirs(out, exist_ok=True)
    nthreads = args.nthreads if args.nthreads is not None else int(cfg.get("nthreads", 0))
    max_files = args.max_files if args.max_files is not None else cfg.get("max_files")
    compare = "reference" in cfg  # N-sample comparison vs a reference instead of signal/background discrimination
    if compare:
        ref = cfg["reference"]
        order = [ref] + [s for s in cfg["samples"] if s != ref]
        sig = bkg = None
    else:
        sig, bkg = cfg["signal"], cfg["background"]
        order = [bkg, sig]
    if cfg.get("x509_proxy"):
        os.environ.setdefault("X509_USER_PROXY", os.path.abspath(cfg["x509_proxy"]))
    if nthreads > 0:
        ROOT.EnableImplicitMT(nthreads)
    level = cfg.get("level", "lhe")
    ROOT.gInterpreter.Declare(f'#include "{os.path.join(HERE, "lhe_helpers.h")}"')
    if level == "gen":
        ROOT.gInterpreter.Declare(f'#include "{os.path.join(HERE, "gen_helpers.h")}"')
        lplot.LEVEL_TAG = "GEN"
        cuts = gen_cuts(cfg)
        print("GEN cuts: " + ", ".join(f"{k}={v}" for k, v in cuts.items()))
    elif level == "reco":
        ROOT.gInterpreter.Declare(f'#include "{os.path.join(HERE, "gen_helpers.h")}"')
        lplot.LEVEL_TAG = "RECO"
        cuts = reco_cuts(cfg)
        pu_key = declare_reco(cuts, cfg.get("pu_weight", True))
        print("RECO cuts: " + ", ".join(f"{k}={v}" for k, v in cuts.items()) + f"; pileup weight: {pu_key}")
    t0 = time.time()

    # -------------------------------------------------------------- pass 1: record validation
    dsyaml = load_yaml(cfg["xsec_yaml"])
    files, xsec_pb, raw, vals = {}, {}, {}, {}
    for s in order:
        scfg = cfg["samples"][s]
        files[s] = expand_files(scfg, cfg, max_files)
        xsec_pb[s] = find_xsec(dsyaml, scfg["xsec_key"])
        if xsec_pb[s] is None:
            raise SystemExit(f"cross_section_pb for {scfg['xsec_key']} not found in {cfg['xsec_yaml']}")
        print(f"[{s}] {len(files[s])} files, sigma x B = {xsec_pb[s]} pb")
    val_path = os.path.join(out, "validation.json")
    if args.replot and os.path.exists(val_path):
        with open(val_path) as f:
            saved = json.load(f)
        vals, muon_mode, muon_notes = saved["samples"], saved["muon_mode"], saved["muon_notes"]
    elif level == "gen":
        handles = []
        for s in order:
            df = gen_columns(ROOT.RDataFrame("Events", files[s]), cfg, 1.0, 1.0)
            raw[s] = book_validation_gen(df, ROOT.RDataFrame("Runs", files[s]))
            handles += [raw[s]["n"]]
        ROOT.RDF.RunGraphs(handles)
        for s in order:
            vals[s] = summarise_validation_gen(raw[s], xsec_pb[s])
            print(f"[{s}] validation: " + ", ".join(f"{k}={vals[s][k]}" for k in ("n", "frac_has_H", "frac_has_mumu", "frac_has_born", "nano_match", "nano_agree", "fid_eff")))
        muon_mode = "gen_dressed"
        muon_notes = [f"GEN muons: bare status-1 H->mumu muons (mother chain to the last-copy Higgs) dressed with status-1 GenPart photons "
                      f"within dR < {cuts['dress_cone']}; GenDressedLepton is only a cross-check (it stops at |eta| < 2.5).",
                      f"phase space: {cfg['phase_space']}"] + [
                      f"{s}: bare pair in {vals[s]['frac_has_mumu']:.2%} of events, Born pair in {vals[s]['frac_has_born']:.2%}" for s in order]
        print("\n".join(muon_notes))
        with open(val_path, "w") as f:
            json.dump(dict(samples=vals, muon_mode=muon_mode, muon_notes=muon_notes, cuts=cuts), f, indent=1, default=str)
        write_validation_md_gen(os.path.join(out, "record_validation.md"), vals, cfg, cuts)
    elif level == "reco":
        handles = []
        for s in order:
            df = reco_columns(ROOT.RDataFrame("Events", files[s]), cfg, 1.0, 1.0)
            raw[s] = book_validation_reco(df, ROOT.RDataFrame("Runs", files[s]))
            handles += [raw[s]["n"]]
        ROOT.RDF.RunGraphs(handles)
        for s in order:
            vals[s] = summarise_validation_reco(raw[s], xsec_pb[s])
            print(f"[{s}] validation: " + ", ".join(f"{k}={vals[s][k]}" for k in ("n", "presel_eff", "sel_eff", "frac_both_H", "frac_fsr", "ptres_rms", "nogen_eta")))
        muon_mode = "reco"
        muon_notes = [f"RECO muons: exactly two opposite-charge {cuts['mu_id']} muons (pT > {cuts['mu_pt']} GeV before FSR, |eta| < {cuts['mu_eta']}, "
                      f"FSR-corrected pfRelIso04 < {cuts['mu_iso']}), FSR photon added as in stage-1; no Rochester/KIT scale-smearing, no GeoFit.",
                      f"phase space: {cfg['phase_space']}" + (" (presel + trigger, trigger match, electron veto, MET filters, jet veto map, b-veto)"
                                                              if cfg["phase_space"] == "selected" else
                                                              f" (two OS muons, leading > {cuts['mu_lead_pt']} GeV, {cuts['m_lo']} < m < {cuts['m_hi']} GeV)")] + [
                      f"{s}: preselection {vals[s]['presel_eff']:.2%}, full selection {vals[s]['sel_eff']:.2%} of sum w" for s in order]
        print("\n".join(muon_notes))
        with open(val_path, "w") as f:
            json.dump(dict(samples=vals, muon_mode=muon_mode, muon_notes=muon_notes, cuts=cuts), f, indent=1, default=str)
        write_validation_md_reco(os.path.join(out, "record_validation.md"), vals, cfg, cuts)
    else:
        handles = []
        for s in order:
            df = base_columns(ROOT.RDataFrame("Events", files[s]), cfg, 1.0, 1.0, "none")
            raw[s] = book_validation(df, ROOT.RDataFrame("Runs", files[s]))
            handles += [raw[s]["n"]]
        ROOT.RDF.RunGraphs(handles)
        for s in order:
            vals[s] = summarise_validation(raw[s], xsec_pb[s])
            print(f"[{s}] validation: " + ", ".join(f"{k}={vals[s][k]}" for k in ("n", "frac_has_H", "frac_has_lhe_mumu", "frac_neg")))
        # muon source: one choice for both samples so the comparison is like-for-like
        req = cfg.get("decay_muons", "auto")
        have_lhe = all(vals[s]["frac_has_lhe_mumu"] >= 0.99 for s in order)
        muon_notes = [f"configured decay_muons = {req}"] + [
            f"{s}: LHE H->mumu pair in {vals[s]['frac_has_lhe_mumu']:.2%} of events, any LHE muon in {vals[s]['frac_any_lhe_mu']:.2%}" for s in order]
        if req == "lhe" or (req == "auto" and have_lhe):
            muon_mode = "lhe" if have_lhe else "none"
            if not have_lhe:
                muon_notes.append("LIMITATION: the LHE record has no H->mumu muons; Studies A and B are skipped (decay_muons = lhe).")
        else:
            muon_mode = "emulate"
            muon_notes.append("LIMITATION: the LHE record has no H->mumu muons (H is stable at LHE level; the decay is done by the "
                              "parton shower). Studies A/B use an isotropic H->mumu decay of the LHE Higgs four-vector "
                              f"(seed {cfg['emulate_seed']}); no GenPart or reco muons are used." if not have_lhe else
                              "decay_muons = emulate requested although LHE muons exist.")
        for s in order:
            vals[s]["muon_mode"] = muon_mode
        print("\n".join(muon_notes))
        with open(val_path, "w") as f:
            json.dump(dict(samples=vals, muon_mode=muon_mode, muon_notes=muon_notes), f, indent=1, default=str)
        write_validation_md(os.path.join(out, "record_validation.md"), vals, cfg, muon_notes)
    print(f"pass 1 done in {time.time() - t0:.0f}s")

    # -------------------------------------------------------------- pass 2: studies
    plan = study_plan(hcfg, muon_mode in ("lhe", "emulate", "gen_dressed", "reco"))
    plan_by_key = {p["key"]: p for p in plan}
    bk = Booker(cfg, hcfg)
    for st in plan:
        if compare:  # likelihood-ratio sets are discriminants; not booked when comparing samples
            st["lr"], st["lr_regions"] = {}, []
        bk.add_study(st["key"], st["title"], st["label"], st["require"], st["vars"], st["regions_by_var"], st["lr"], st["lr_regions"])

    hist_path = os.path.join(out, "histograms.root")
    h1, h2, counts = {}, {}, {}
    if args.replot:
        tf = ROOT.TFile.Open(hist_path)
        for st in plan:
            sk = st["key"]
            for region in bk.meta[sk]["regions"]:
                for s in order:
                    c = tf.Get(f"{sk}/{region}/counts_{s}")
                    if c:
                        counts[(sk, region, s)] = (int(c.GetBinContent(1)), c.GetBinContent(2))
                    for v in list(st["vars"]) + list(st["lr"]):
                        for k in (0, 1):
                            h = tf.Get(f"{sk}/{region}/{s}_{v}_s{k}")
                            if h:
                                h.SetDirectory(0)
                                h1[(sk, region, v, s, k)] = h
            for name in st["h2"]:
                for s in order:
                    h = tf.Get(f"{sk}/2d/{s}_{name}")
                    if h:
                        h.SetDirectory(0)
                        xs, ys = resolve_2d(plan_by_key, st, st["h2"][name]["x"]), resolve_2d(plan_by_key, st, st["h2"][name]["y"])
                        h2[(sk, name, s)] = (h, xs, ys)
        tf.Close()
    else:
        dfs = {}
        for s in order:
            xsec_fb = xsec_pb[s] * 1000.0
            if level == "gen":
                df = gen_columns(ROOT.RDataFrame("Events", files[s]), cfg, xsec_fb, vals[s]["sumw"])
                if cfg["phase_space"] == "fiducial":
                    df = df.Filter("fid", "fiducial")
            elif level == "reco":
                df = reco_columns(ROOT.RDataFrame("Events", files[s]), cfg, xsec_fb, vals[s]["sumw"]).Filter(cfg["phase_space"], cfg["phase_space"])
            else:
                df = base_columns(ROOT.RDataFrame("Events", files[s]), cfg, xsec_fb, vals[s]["sumw"], muon_mode)
            df = bk.book(s, df)
            for st in plan:
                for name, spec in st["h2"].items():
                    df = bk.book_2d(s, df, st["key"], name, resolve_2d(plan_by_key, st, spec["x"]),
                                    resolve_2d(plan_by_key, st, spec["y"]), st["require"])
            dfs[s] = df
        handles = [h for h in bk.h1.values()] + [h[0] for h in bk.h2.values()] + [c[0] for c in bk.counts.values()]
        print(f"booked {len(bk.h1)} 1D, {len(bk.h2)} 2D histograms; running event loop ({nthreads} threads)")
        t1 = time.time()
        ROOT.RDF.RunGraphs(handles)
        print(f"event loop done in {time.time() - t1:.0f}s")
        tf = ROOT.TFile(hist_path, "RECREATE")
        for (sk, region, v, s, k), h in bk.h1.items():
            d = tfdir(tf, f"{sk}/{region}")
            d.cd()
            hh = h.GetPtr()
            hh.Write(f"{s}_{v}_s{k}")
            h1[(sk, region, v, s, k)] = hh
        for (sk, region, s), (c, sw) in bk.counts.items():
            d = tfdir(tf, f"{sk}/{region}")
            d.cd()
            hc = ROOT.TH1D(f"counts_{s}", "entries;sum w [fb]", 2, 0, 2)
            hc.SetBinContent(1, c.GetValue())
            hc.SetBinContent(2, sw.GetValue())
            hc.Write()
            counts[(sk, region, s)] = (c.GetValue(), sw.GetValue())
        for (sk, name, s), (h, xs, ys) in bk.h2.items():
            d = tfdir(tf, f"{sk}/2d")
            d.cd()
            h.GetPtr().Write(f"{s}_{name}")
            h2[(sk, name, s)] = (h.GetPtr(), xs, ys)
        tf.Close()

    # -------------------------------------------------------------- metrics, plots, tables
    muon_line = {"emulate": "#mu from isotropic decay of LHE H", "lhe": "LHE H#rightarrow#mu#mu muons",
                 "gen_dressed": "dressed GEN #mu" + (", fiducial" if cfg.get("phase_space") == "fiducial" else ", full phase space"),
                 "reco": "RECO, " + ("full event selection" if cfg.get("phase_space") == "selected" else "dimuon preselection")}.get(muon_mode, "")
    results, comparison = {}, {}
    pdir = os.path.join(out, "plots")
    for st in plan:
        sk = st["key"]
        meta = bk.meta[sk]
        results[sk], comparison[sk] = {}, {}
        for region in meta["regions"]:
            rres, cres = {}, {}
            rlabel = hcfg["regions"][region]["label"]
            head = [st["title"] + (f": {st['label']}" if st["label"] else ""), rlabel]
            if (sk.startswith(("A", "B")) or level in ("gen", "reco")) and muon_line:
                head.append(muon_line)
            names = [v for v in st["vars"] if region in meta["regions_by_var"][v]]
            if region in meta["lr_regions"]:
                names += list(st["lr"])
            for v in names:
                hs = {s: [h1.get((sk, region, v, s, k)) for k in (0, 1)] for s in order}
                if any(h is None for pair in hs.values() for h in pair):
                    continue
                is_lr = v in st["lr"]
                spec = st["vars"].get(v, {})
                edges = None
                if not is_lr:
                    ax = hs[order[0]][0].GetXaxis()
                    edges = np.array([ax.GetBinLowEdge(i) for i in range(1, ax.GetNbins() + 2)])
                m = None if compare or spec.get("noroc") else disc.evaluate(hs[sig][0], hs[bkg][0], hs[sig][1], hs[bkg][1], edges)
                if m is not None:
                    rres[v] = m
                if is_lr:
                    continue
                full = {}
                for s in order:
                    h = hs[s][0].Clone(f"sum_{sk}_{region}_{v}_{s}")
                    h.SetDirectory(0)
                    h.Add(hs[s][1])
                    full[s] = lplot.fold_flow(h).Rebin(bk.fine)
                if min(h.Integral() for h in full.values()) == 0:
                    continue
                mline = f"AUC_{{LR}} = {m['auc_lr']:.3f}, #LTS^{{2}}#GT = {m['separation']:.3f}" if m else None
                if compare:
                    cres[v] = {s: disc.shape_compare(full[s], full[ref]) for s in order[1:]}
                sub = os.path.join(pdir, sk) if region == "inclusive" else os.path.join(pdir, sk, "regions", region)
                rr = cfg.get("ratio_range")
                lplot.overlay(full, cfg["samples"], spec, os.path.join(sub, f"{v}_norm"), "norm", head, mline, compare, rr)
                if region == "inclusive":
                    lplot.overlay(full, cfg["samples"], spec, os.path.join(sub, f"{v}_xsec"), "xsec", head, mline, compare, rr)
            results[sk][region] = rres
            comparison[sk][region] = cres
            # ROC overlay: best single variables + LR sets
            singles = sorted([(v, r) for v, r in rres.items() if v not in st["lr"]], key=lambda t: -t[1]["auc_lr"])[:N_TOP_ROC]
            curves = [(f"LR[{v}]", *r["roc"], r["auc_lr"]) for v, r in rres.items() if v in st["lr"]]
            curves += [(v, *r["roc"], r["auc_lr"]) for v, r in singles]
            if curves:
                lplot.roc_overlay(curves, os.path.join(pdir, "roc", f"roc_{sk}_{region}"), head, sig, bkg)
        for name, spec in st["h2"].items():
            hs = {s: h2[(sk, name, s)][0] for s in order if (sk, name, s) in h2}
            if len(hs) == len(order) and min(h.Integral() for h in hs.values()) > 0:
                _, xs, ys = h2[(sk, name, order[0])]
                head = [st["title"] + (f": {st['label']}" if st["label"] else "")]
                lplot.hist2d(hs, cfg["samples"], xs, ys, os.path.join(pdir, sk, "2d", name), head)

    # tables
    tdir = os.path.join(out, "tables")
    os.makedirs(tdir, exist_ok=True)
    clean = {sk: {r: {v: {k: x for k, x in m.items() if k != "roc"} for v, m in rr.items()} for r, rr in res.items()} for sk, res in results.items()}
    with open(os.path.join(out, "results.json"), "w") as f:
        json.dump(dict(config=cfg, muon_mode=muon_mode, muon_notes=muon_notes, validation=vals,
                       counts={f"{k[0]}|{k[1]}|{k[2]}": c for k, c in counts.items()}, metrics=clean,
                       comparison=comparison if compare else None), f, indent=1, default=str)
    if compare:
        write_compare_tables(tdir, comparison, plan_by_key, bk, order, cfg, hcfg, counts, muon_mode)
    for sk, res in ({} if compare else clean).items():
        st = plan_by_key[sk]
        inc = res.get("inclusive", {})
        L = [f"# {sk}: {st['title']}" + (f" ({st['label']})" if st["label"] else ""), "",
             f"Muon source: {muon_mode}. Event counts (inclusive): " + ", ".join(
                 f"{s} {counts.get((sk, 'inclusive', s), (0, 0))[0]} ev / {counts.get((sk, 'inclusive', s), (0, 0))[1]:.4g} fb" for s in order), "",
             "AUC_LR: likelihood-ratio-ordered ROC (order from train half, evaluated on test half) +- Hanley-McNeil; "
             "AUC_cut: best one-sided threshold; rej@x: ggH rejection at VBF efficiency x; J/z: best one-sided cut by "
             "Youden J and by eps_s/sqrt(eps_b).", "",
             "| rank | variable | AUC_LR (test) | AUC_LR (train) | AUC_cut | <S2> | KS | rej@30% | rej@50% | rej@80% | best cut (J) | eps_VBF / eps_ggH | best cut (z) | eps_VBF / eps_ggH |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        L.insert(5, f"Entries marked † have more than {NEG_FLAG:.0%} of their bin content in net-negative bins "
                    "(clipped to 0; NLO negative weights), so their metrics are not reliable.\n")
        for i, (v, m) in enumerate(sorted(inc.items(), key=lambda t: -t[1]["auc_lr"]), 1):
            c = m.get("cut")
            cutJ = f"{c['direction'].replace('c', fmt(c['cut_J'], 3))}" if c else "-"
            cutz = f"{c['direction'].replace('c', fmt(c['cut_z'], 3))}" if c else "-"
            L.append(f"| {i} | {'**' + v + '**' if v in st['lr'] else v}{dag(m)} | {fmt(m['auc_lr'])} +- {fmt(m['auc_lr_err'])} | {fmt(m['auc_lr_train'])} | "
                     f"{fmt(m.get('auc_cut'))} | {fmt(m['separation'])} | {fmt(m['ks'])} | {fmt(m['rej_at_eff30'])} | {fmt(m['rej_at_eff50'])} | "
                     f"{fmt(m['rej_at_eff80'])} | {cutJ} | {fmt(c['eff_s_J']) + ' / ' + fmt(c['eff_b_J']) if c else '-'} | {cutz} | "
                     f"{fmt(c['eff_s_z']) + ' / ' + fmt(c['eff_b_z']) if c else '-'} |")
        regions = [r for r in bk.meta[sk]["regions"] if r != "inclusive"]
        if regions:
            scan_vars = [v for v in st["vars"] if len(bk.meta[sk]["regions_by_var"][v]) > 1] + list(st["lr"])
            L += ["", "## Region scan: AUC_LR (test half); event counts ggH / VBF", "",
                  "| region | N ggH / N VBF | " + " | ".join(scan_vars) + " |", "|---|---|" + "---|" * len(scan_vars)]
            for r in ["inclusive"] + regions:
                rr = res.get(r, {})
                n = " / ".join(str(counts.get((sk, r, s), (0, 0))[0]) for s in order)
                L.append(f"| {hcfg['regions'][r]['label']} | {n} | " + " | ".join(fmt(rr[v]["auc_lr"]) + dag(rr[v]) if v in rr else "-" for v in scan_vars) + " |")
        with open(os.path.join(tdir, f"ranking_{sk}.md"), "w") as f:
            f.write("\n".join(L) + "\n")

    get_git_state(out)
    shutil.copy(args.config, os.path.join(out, "config_used.yaml"))
    if level in ("gen", "reco"):  # resolved values (phase space, cuts from configs/parameters)
        with open(os.path.join(out, "config_used.yaml"), "a") as f:
            f.write("\n# resolved at run time:\n" + yaml.safe_dump(dict(phase_space=cfg["phase_space"], resolved_cuts=cuts)))
    shutil.copy(cfg["histograms"], os.path.join(out, "histograms_used.yaml"))
    print(f"done in {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
