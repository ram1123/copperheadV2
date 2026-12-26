#!/usr/bin/env python3
"""
GEN-level "When the pairs differ" table: the Nov 19 leading-pT vs max-m_jj comparison (pairs_differ_table.py) with the
pairs built from GenJets instead of reco jets, read directly from NanoAOD.
GenJets and muons are those of the GEN topology study (lhe_topology.gen_columns(), gen_helpers.h, slide "GEN level"):
AK4 GenJets with the year's jet pT / |eta| cuts, removed within dR < 0.4 of the dressed H->mumu muons, pT-sorted.
Truth ("which GenJets are the VBF jets"), with --dr (default 0.4, the GEN study's jet_mu_cone):
  lhe_qg    GEN-LHE: each pair GenJet has an outgoing LHE quark or gluon within dR, two different partons [all events]
  vbfq      each LHE VBF quark's closest GenJet within dR (gen_helpers truthPair, quarks independent) [2-quark events]
  reco      GEN-RECO: each pair GenJet is the Jet_genJetIdx of a selected reco jet (the reverse of the reco
            table's truth 1). Reco jets: NanoAOD Jet_pt (no stage-1 JEC/JER re-correction), the --switches-yaml
            year cuts (jet pT/|eta|, JME jetid.json Tight + TightLeptonVeto, HE / HE+HF pT cut) and dR > 0.4 from
            the GEN dressed muons (stand-in for the reco muons)                                             [all events]
  reco_any  as reco, any NanoAOD reco jet (no cuts): separates "no reco jet" from "reco jet fails the cuts"   [all events]
The frame shows GEN-LHE (lhe_qg) and GEN-RECO (reco); all four are in the csv/md. A second set of tables uses the
LHE 2-quark events only (every fraction, including pass, over 2-quark events): genjet_pairs_differ_2q.csv.
frame_genjet_pairs_differ_slide_{inclusive,2q}.tex: one slide per population, GEN-RECO and GEN-LHE panels (Dec 10 deck);
frame_genjet_pairs_differ_inclusive_2q.tex: both populations on one slide, the two truths side by side (pass does not
depend on the truth; small font).
Events: >= 2 GenJets and both H->mumu muons found (no b-veto: no b-tagging at GEN; --phase-space fiducial adds the muon
pT/eta cuts and 115 < m_mumu < 135 GeV). Unweighted by default (as Nov 19); --weighted uses genWeight.
Writes genjet_pairs_differ.{csv,md}, genjet_pairs_differ_2q.csv and the frames above (plus frame_genjet_pairs_differ.tex) to
validation/vbf_genmatch/<label>/genjet_pairs_differ_<sample>_<phase_space>_dr<dR>[_weighted]/.

How to run (worktree root, default pixi env; reads NanoAOD over XRootD, needs voms_proxy.txt):
    ./run_in_pixi.sh default python scripts/vbf_genmatch/genjet_pairs_differ.py --label <label> \
        [--config scripts/lhe_topology/configs/gen_vbf_samples_2024.yaml] [--sample powheg|amcatnlo|herwig] \
        [--phase-space full|fiducial] [--dr 0.4] [--max-files N] [--nthreads N] [--weighted] \
        [--switches-yaml configs/switches/switches_vbf_genmatch.yaml]

Example (2024 POWHEG+Pythia8, all files, no selection):
    ./run_in_pixi.sh default python scripts/vbf_genmatch/genjet_pairs_differ.py --label Dec14_2024_signal \
        --sample powheg --nthreads 32
Quick test (2 files):
    ./run_in_pixi.sh default python scripts/vbf_genmatch/genjet_pairs_differ.py --label test_gen --max-files 2
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
LT = os.path.join(REPO, "scripts", "lhe_topology")
sys.path.insert(0, LT)
sys.path.insert(0, REPO)

import numpy as np  # noqa: E402
import ROOT  # noqa: E402

import lhe_topology as lt  # noqa: E402
from scripts.vbf_genmatch.pairs_differ_table import CUTS, INTRO_DEF, METHODS, differ_rows, pct, write_frame  # noqa: E402

CPP = r"""
namespace gpd {
// per LHE quark: position of its closest jet within cone (-1 if none); quarks matched independently
inline ROOT::RVecI quarkJets(const lhe::RVecP4& jets, const lhe::RVecP4& quarks, double cone) {
  ROOT::RVecI out;
  for (auto& q : quarks) {
    int best = -1;
    double dmin = cone;
    for (int a = 0; a < (int)jets.size(); ++a) {
      double d = ROOT::Math::VectorUtil::DeltaR(jets[a], q);
      if (d < dmin) { dmin = d; best = a; }
    }
    out.push_back(best);
  }
  return out;
}
// number of pair jets (positions i1, i2) that are a quark's jet
inline int nTrue(int i1, int i2, const ROOT::RVecI& qj) {
  auto in = [&](int i) { if (i < 0) return 0; for (int x : qj) if (x == i) return 1; return 0; };
  return in(i1) + in(i2);
}
// 2 if the two jets match two different partons within cone, else 1 if either matches one, else 0
inline int nPartonMatched(const lhe::P4& a, const lhe::P4& b, const lhe::RVecP4& ps, double cone) {
  std::vector<char> ma, mb;
  bool anya = false, anyb = false;
  for (auto& p : ps) {
    bool x = lhe::hasPt(a) && ROOT::Math::VectorUtil::DeltaR(a, p) < cone;
    bool y = lhe::hasPt(b) && ROOT::Math::VectorUtil::DeltaR(b, p) < cone;
    ma.push_back(x); mb.push_back(y); anya |= x; anyb |= y;
  }
  for (size_t i = 0; i < ma.size(); ++i)
    for (size_t j = 0; j < mb.size(); ++j)
      if (i != j && ma[i] && mb[j]) return 2;
  return (anya || anyb) ? 1 : 0;
}
// 1 per GenJet index g (>= 0) that some reco jet in rsel points to via Jet_genJetIdx; rsel empty = all reco jets
template <typename TG>
int nRecoMatched(int g1, int g2, const ROOT::RVecI& rsel, const ROOT::RVec<TG>& gidx, bool all) {
  auto has = [&](int g) {
    if (g < 0) return 0;
    if (all) { for (auto x : gidx) if (int(x) == g) return 1; return 0; }
    for (int r : rsel) if (int(gidx[r]) == g) return 1;
    return 0;
  };
  return has(g1) + has(g2);
}
}  // namespace gpd
"""
# stage-1 jet selection on NanoAOD jets (copperhead_processor jet_loop); needs gpd_jid_tight / gpd_jid_lv declared first
CPP_RECO = r"""
namespace gpd {
template <typename TF, typename TM>
ROOT::RVecI recoJets(const ROOT::RVec<TF>& pt, const ROOT::RVec<TF>& eta, const ROOT::RVec<TF>& phi, const ROOT::RVec<TF>& m,
                     const ROOT::RVec<TF>& chHEF, const ROOT::RVec<TF>& neHEF, const ROOT::RVec<TF>& chEmEF,
                     const ROOT::RVec<TF>& neEmEF, const ROOT::RVec<TF>& muEF, const ROOT::RVec<TM>& chM,
                     const ROOT::RVec<TM>& neM, const lhe::P4& mu1, const lhe::P4& mu2, double ptmin, double etamax,
                     double cone, double hePt, double hehfPt) {
  ROOT::RVecI idx;
  for (int i = 0; i < (int)pt.size(); ++i) {
    double a = std::abs(eta[i]);
    if (!(pt[i] > ptmin) || a >= etamax) continue;
    if (hePt > 0 && a > 2.5 && a <= 3.0 && !(pt[i] > hePt)) continue;   // do_jet_horn_ptcut (HE only)
    if (hehfPt > 0 && a > 2.5 && !(pt[i] > hehfPt)) continue;           // add_pt_cut_for_HE_HF_jets
    std::vector<correction::Variable::Type> v{double(eta[i]), double(chHEF[i]), double(neHEF[i]), double(chEmEF[i]),
                                              double(neEmEF[i]), double(muEF[i]), int(chM[i]), int(neM[i]),
                                              int(chM[i]) + int(neM[i])};
    if (gpd_jid_tight->evaluate(v) != 1 || gpd_jid_lv->evaluate(v) != 1) continue;  // tightPassLepVeto
    auto j = lhe::makeP4(pt[i], eta[i], phi[i], m[i]);
    if (lhe::hasPt(mu1) && ROOT::Math::VectorUtil::DeltaR(j, mu1) <= cone) continue;
    if (lhe::hasPt(mu2) && ROOT::Math::VectorUtil::DeltaR(j, mu2) <= cone) continue;
    idx.push_back(i);
  }
  return idx;
}
}  // namespace gpd
"""
JETID_INPUTS = ["eta", "chHEF", "neHEF", "chEmEF", "neEmEF", "muEF", "chMultiplicity", "neMultiplicity", "multiplicity"]
COLS = ["w", "mjj_lead", "deta_lead", "mjj_max", "deta_max", "same", "two_q", "nq_lead", "nq_max", "nqg_lead", "nqg_max",
        "lead_is_truth", "mjj_is_truth", "nr_lead", "nr_max", "nra_lead", "nra_max"]


def reco_jet_cuts(cfg, switches_yaml):
    """Stage-1 reco-jet cut values for cfg['year']: jet.yaml plus the production's switches."""
    y = str(cfg["year"])
    jet = lt.load_yaml("configs/parameters/jet.yaml")
    sw = lt.load_yaml(switches_yaml)["switches"]
    if sw["add_asymmetric_pt_cut_for_HE_HF_jets"][y] or sw["do_jet_HE_nConstCut"][y]:
        raise SystemExit(f"{switches_yaml} {y}: asymmetric HE/HF or HE nConst cut not implemented here")
    if jet["jet_id"][y] != "tightPassLepVeto":
        raise SystemExit(f"jet_id {jet['jet_id'][y]} for {y}: only tightPassLepVeto is implemented")
    return dict(jet_pt=float(jet["jet_pt_cut"][y]), jet_eta=float(jet["jet_eta_cut"][y]),
                cone=float(jet["min_dr_mu_jet"][y]), he_pt=float(sw["do_jet_horn_ptcut"][y] or 0.),
                hehf_pt=float(sw["add_pt_cut_for_HE_HF_jets"][y] or 0.), jetid_json=str(jet["jet_id_json_files"][y]))


def declare_jetid(path):
    """JME jetid.json (AK4PUPPI Tight, TightLeptonVeto) into cling, as stage-1 does for NanoAOD v15 (no Jet_jetId)."""
    import correctionlib
    cs = correctionlib.CorrectionSet.from_file(path)
    for k in ("AK4PUPPI_Tight", "AK4PUPPI_TightLeptonVeto"):
        if [i.name for i in cs[k].inputs] != JETID_INPUTS:
            raise SystemExit(f"{path} {k}: inputs changed, update CPP_RECO")
    correctionlib.register_pyroot_binding()
    ROOT.gInterpreter.Declare(f'auto gpd_jid_tight = correction::CorrectionSet::from_file("{path}")->at("AK4PUPPI_Tight");')
    ROOT.gInterpreter.Declare(f'auto gpd_jid_lv = correction::CorrectionSet::from_file("{path}")->at("AK4PUPPI_TightLeptonVeto");')
    ROOT.gInterpreter.Declare(CPP_RECO)


def combined_frame(tables, path, title, intro, foot, comments, truths):
    """Nov 19 table layout, one table per (heading, res), truths side by side; pass is shared (truth-independent)."""
    cut_lab = {"none": "none", "mjj400": "$m_{jj}>400$", "deta25": "$|\\Delta\\eta|>2.5$", "both": "both"}
    pair_lab = {"leadpt": "leading", "maxmjj": "max-$m_{jj}$"}
    lines = [*comments, "\\begin{frame}", f"  \\frametitle{{{title}}}", "\\scriptsize", *intro, "\\centering"]
    for heading, res in tables:
        hdr = " & ".join(f"\\multicolumn{{3}}{{c}}{{{lab}}}" for _, lab in truths)
        rule = "".join(f"\\cmidrule(lr){{{4 + 3 * i}-{6 + 3 * i}}}" for i in range(len(truths)))
        # resizebox* scales the total height, so two tables fit one slide
        rows = [f"{heading}\\\\[1pt]", "\\resizebox*{!}{2.45cm}{%", "\\begin{tabular}{@{}llr" + "rrr" * len(truths) + "@{}}",
                "\\toprule", f" & & & {hdr} \\\\", rule,
                "cut (own pair) & pair & pass & " + " & ".join(["correct & one jet & none"] * len(truths)) + " \\\\"]
        for c in CUTS:
            rows.append("\\midrule")
            for m in METHODS:
                passes = {res[(t, c, m)]["pass"] for t, _ in truths}
                if len(passes) != 1:
                    raise SystemExit(f"pass differs between truths for {c} {m}")
                cells = []
                for t, _ in truths:
                    r = res[(t, c, m)]
                    corr = pct(r["correct"])
                    corr = "\\textbf{" + corr + "}" if m == "leadpt" else corr
                    cells.append(f"{corr} & {pct(r['one'])} & {pct(r['none'])}")
                rows.append(f"{cut_lab[c] if m == 'leadpt' else ''} & {pair_lab[m]} & {pct(passes.pop())} & "
                            + " & ".join(cells) + " \\\\")
        lines += rows + ["\\bottomrule", "\\end{tabular}}\\\\[3pt]"]
    lines += ["\\par\\raggedright\\tiny", foot, "\\end{frame}"]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", required=True)
    ap.add_argument("--config", default="scripts/lhe_topology/configs/gen_vbf_samples_2024.yaml")
    ap.add_argument("--sample", default="powheg", help="sample key of the config (powheg, amcatnlo, herwig)")
    ap.add_argument("--phase-space", choices=["full", "fiducial"], default="full")
    ap.add_argument("--dr", type=float, default=0.4)
    ap.add_argument("--max-files", type=int, default=None)
    ap.add_argument("--nthreads", type=int, default=16)
    ap.add_argument("--weighted", action="store_true", help="genWeight instead of event counts (Nov 19: unweighted)")
    ap.add_argument("--switches-yaml", default="configs/switches/switches_vbf_genmatch.yaml",
                    help="stage-1 switches for the reco-jet HE / HE+HF pT cut (default: the Dec14 production's)")
    args = ap.parse_args()

    os.chdir(REPO)
    cfg = lt.load_yaml(args.config)
    if cfg.get("level") != "gen":
        raise SystemExit(f"{args.config}: level must be gen")
    if args.sample not in cfg["samples"]:
        raise SystemExit(f"{args.sample} not in {list(cfg['samples'])}")
    if cfg.get("x509_proxy"):
        os.environ.setdefault("X509_USER_PROXY", os.path.abspath(cfg["x509_proxy"]))
    if args.nthreads > 0:
        ROOT.EnableImplicitMT(args.nthreads)
    ROOT.gInterpreter.Declare(f'#include "{os.path.join(LT, "lhe_helpers.h")}"')
    ROOT.gInterpreter.Declare(f'#include "{os.path.join(LT, "gen_helpers.h")}"')
    ROOT.gInterpreter.Declare(CPP)
    cuts = lt.gen_cuts(cfg)
    rc = reco_jet_cuts(cfg, args.switches_yaml)
    declare_jetid(rc["jetid_json"])
    print(f"RECO jet cuts: {rc}")
    files = lt.expand_files(cfg["samples"][args.sample], cfg, args.max_files)
    print(f"GEN cuts: {cuts}; {args.sample}: {len(files)} files")

    df = lt.gen_columns(ROOT.RDataFrame("Events", files), cfg, 1.0, 1.0)
    n_all = df.Count()
    df = df.Filter("has_mumu", "both H->mumu muons found")
    if args.phase_space == "fiducial":
        df = df.Filter("fid", "fiducial")
    n_sel = df.Count()
    dr = repr(args.dr)
    d = (df.Filter("n_jets >= 2", ">= 2 GenJets")
         .Define("mjj_lead", "(pLead1 + pLead2).M()").Define("deta_lead", "std::abs(pLead1.Eta() - pLead2.Eta())")
         .Define("mjj_max", "(pMjj1 + pMjj2).M()").Define("deta_max", "std::abs(pMjj1.Eta() - pMjj2.Eta())")
         .Define("same", "mjj_pos[0] == 0 && mjj_pos[1] == 1")
         .Define("two_q", "lhe_quarks.size() == 2")
         .Define("qjets", f"gpd::quarkJets(jets, lhe_quarks, {dr})")
         .Define("nq_lead", "gpd::nTrue(0, 1, qjets)").Define("nq_max", "gpd::nTrue(mjj_pos[0], mjj_pos[1], qjets)")
         .Define("nqg_lead", f"gpd::nPartonMatched(pLead1, pLead2, lhe_partons, {dr})")
         .Define("nqg_max", f"gpd::nPartonMatched(pMjj1, pMjj2, lhe_partons, {dr})")
         # closure with the GEN study's own truth pair (gen_helpers truthPair, cone jet_mu_cone)
         .Define("lead_is_truth", "truth_pos.size() == 2 && truth_pos[0] == 0 && truth_pos[1] == 1")
         .Define("mjj_is_truth", "truth_pos.size() == 2 && truth_pos[0] == mjj_pos[0] && truth_pos[1] == mjj_pos[1]")
         # GEN-RECO: GenJet collection indices of the pair jets, matched back from reco jets via Jet_genJetIdx
         .Define("r_sel", "gpd::recoJets(Jet_pt, Jet_eta, Jet_phi, Jet_mass, Jet_chHEF, Jet_neHEF, Jet_chEmEF, Jet_neEmEF, "
                 f"Jet_muEF, Jet_chMultiplicity, Jet_neMultiplicity, mu1, mu2, {rc['jet_pt']}, {rc['jet_eta']}, "
                 f"{rc['cone']}, {rc['he_pt']}, {rc['hehf_pt']})")
         .Define("nr_lead", "gpd::nRecoMatched(jet_idx[0], jet_idx[1], r_sel, Jet_genJetIdx, false)")
         .Define("nr_max", "gpd::nRecoMatched(jet_idx[mjj_pos[0]], jet_idx[mjj_pos[1]], r_sel, Jet_genJetIdx, false)")
         .Define("nra_lead", "gpd::nRecoMatched(jet_idx[0], jet_idx[1], r_sel, Jet_genJetIdx, true)")
         .Define("nra_max", "gpd::nRecoMatched(jet_idx[mjj_pos[0]], jet_idx[mjj_pos[1]], r_sel, Jet_genJetIdx, true)"))
    a = d.AsNumpy(COLS)
    n_all, n_sel = int(n_all.GetValue()), int(n_sel.GetValue())

    w = a["w"].astype(float) if args.weighted else np.ones(len(a["w"]))
    base = np.ones(len(w), bool)
    differ = ~a["same"].astype(bool)
    two_q = a["two_q"].astype(bool)
    P = {"leadpt": {"mjj": a["mjj_lead"], "deta": a["deta_lead"]}, "maxmjj": {"mjj": a["mjj_max"], "deta": a["deta_max"]}}
    T = {"leadpt": {"lhe_qg": (a["nqg_lead"], base), "vbfq": (a["nq_lead"], two_q), "reco": (a["nr_lead"], base),
                    "reco_any": (a["nra_lead"], base)},
         "maxmjj": {"lhe_qg": (a["nqg_max"], base), "vbfq": (a["nq_max"], two_q), "reco": (a["nr_max"], base),
                    "reco_any": (a["nra_max"], base)}}
    res, out = differ_rows(w, differ, P, T, ("lhe_qg", "vbfq", "reco", "reco_any"))
    for m in ("lead", "max"):  # selected reco jets are a subset of all reco jets
        if (a[f"nr_{m}"] > a[f"nra_{m}"]).any():
            raise SystemExit(f"nr_{m} > nra_{m}: reco matching inconsistent")
    if args.dr == cuts["jet_mu_cone"]:  # vbfq "correct" must equal the GEN study's truthPair
        for m, k in (("leadpt", "lead_is_truth"), ("maxmjj", "mjj_is_truth")):
            mine, ref = int(((T[m]["vbfq"][0] == 2) & two_q).sum()), int(a[k].astype(bool).sum())
            print(f"closure {m}: vbfq both-matched {mine} vs truthPair {ref}")
            if mine != ref:
                raise SystemExit(f"closure failed for {m}")
    # same tables in LHE 2-quark events only: every fraction (pass too) over 2-quark events
    differ_2q = differ & two_q
    T2 = {m: {t: (n, base) for t, (n, _) in T[m].items()} for m in T}
    res_2q, out_2q = differ_rows(w, differ_2q, P, T2, ("lhe_qg", "vbfq", "reco", "reco_any"))
    for k in [k for k in res if k[0] == "vbfq"]:  # vbfq is 2-quark-only in both tables: correct/one/none must agree
        if any(not np.isclose(res[k][f], res_2q[k][f], equal_nan=True) for f in ("correct", "one", "none")):
            raise SystemExit(f"2-quark table inconsistent with the inclusive vbfq rows for {k}")
    n_base, n_differ = len(w), int(differ.sum())
    differ_frac = float(w[differ].sum() / w.sum())

    year = str(cfg["year"])
    dr_tag = f"{args.dr:g}".replace(".", "p")
    odir = (f"validation/vbf_genmatch/{args.label}/genjet_pairs_differ_{args.sample}_{args.phase_space}_dr{dr_tag}"
            + ("_weighted" if args.weighted else ""))
    os.makedirs(odir, exist_ok=True)
    out.to_csv(f"{odir}/genjet_pairs_differ.csv", index=False)
    out_2q.to_csv(f"{odir}/genjet_pairs_differ_2q.csv", index=False)
    summary = (f"{args.sample} {year} GEN ({len(files)} files): {n_all} events, {n_sel} with both H->mumu muons"
               f"{' (fiducial)' if args.phase_space == 'fiducial' else ''}, {n_base} with >= 2 GenJets, pairs differ "
               f"{n_differ} ({differ_frac:.1%}), of which LHE 2-quark {int((differ & two_q).sum())}")
    with open(f"{odir}/genjet_pairs_differ.md", "w") as f:
        f.write(f"# When the pairs differ, GenJets ({args.label}, {args.sample}, {args.phase_space}, dR < {args.dr}, "
                f"{'genWeight' if args.weighted else 'unweighted'})\n\nGEN cuts: {cuts}\n\nRECO jet cuts "
                f"({args.switches_yaml}): {rc}\n\n{summary}\n\n")
        f.write(out.round(4).to_markdown(index=False))
        f.write(f"\n\n## LHE 2-quark events only ({int(differ_2q.sum())} differing events)\n\n")
        f.write(out_2q.round(4).to_markdown(index=False))

    nfmt = f"{n_differ:,}".replace(",", "\\,")
    n2fmt = f"{int(differ_2q.sum()):,}".replace(",", "\\,")
    frac2 = float(w[differ_2q].sum() / w[differ].sum())
    legend = {"powheg": "Powheg+Py8", "amcatnlo": "aMC@NLO+Py8", "herwig": "Powheg+Hw7"}.get(args.sample, args.sample)
    phase = ("no selection" if args.phase_space == "full"
             else f"muon fiducial cuts, ${cuts['m_lo']:g}<m_{{\\mu\\mu}}<{cuts['m_hi']:g}$\\,GeV")
    dr = f"{args.dr:g}"
    wlab = "\\texttt{genWeight}" if args.weighted else "unweighted"
    foot = (f"{legend} {year}, {wlab}, {phase}. GenJets: AK4, "
              f"$p_T>{cuts['jet_pt']:g}$\\,GeV, $|\\eta|<{cuts['jet_eta']:g}$, $\\Delta R>{cuts['jet_mu_cone']:g}$ from the "
              "dressed $H\\to\\mu\\mu$ muons; no b-veto (no b-tagging at GEN). Cuts on each pair's own $m_{jj}$, "
              "$|\\Delta\\eta_{jj}|$. GEN--RECO via \\texttt{Jet\\_genJetIdx}; reco jets: NanoAOD $p_T$ (no stage-1 JEC/JER), "
              f"$p_T>{rc['jet_pt']:g}$\\,GeV, $|\\eta|<{rc['jet_eta']:g}$, tight lepton-veto ID"
              + (f", HE ($2.5<|\\eta|\\leq3$) $p_T>{rc['he_pt']:g}$\\,GeV" if rc["he_pt"] else "")
              + (f", $|\\eta|>2.5$ $p_T>{rc['hehf_pt']:g}$\\,GeV" if rc["hehf_pt"] else "")
              + f", $\\Delta R>{rc['cone']:g}$ from the GEN muons.")
    cmd = (f"%   scripts/vbf_genmatch/genjet_pairs_differ.py --label {args.label} --config {args.config} --sample "
           f"{args.sample} --phase-space {args.phase_space} --dr {dr}{' --weighted' if args.weighted else ''} "
           f"--switches-yaml {args.switches_yaml}")
    src = lambda csv: [f"% Source: {odir}/{csv} (worktree copperhead_vbfGenMatch),", cmd, f"% {summary}"]  # noqa: E731
    write_frame(
        res, f"{odir}/frame_genjet_pairs_differ.tex",
        title="GEN-Jet Pairs Differ: Leading-$p_T$ vs Max-$m_{jj}$ (" + year + ", VBF)",
        intro=[f"$N_\\text{{GenJet}}\\geq2$: the GenJet pairs differ in \\textbf{{{nfmt} events ({100 * differ_frac:.1f}\\%)}}.",
               INTRO_DEF],
        panels=[("lhe_qg", f"\\textbf{{GEN--LHE}}: each GenJet has an LHE $q$/$g$ within $\\Delta R<{dr}$"),
                ("reco", "\\textbf{GEN--RECO}: each GenJet has a selected reco jet")],
        foot=foot, comments=src("genjet_pairs_differ.csv"))
    combined_frame(
        [(f"\\textbf{{Inclusive}} ($N_\\text{{GenJet}}\\geq2$): {nfmt} differing events ({100 * differ_frac:.1f}\\%)", res),
         (f"\\textbf{{2-quark events only}} (exactly two outgoing LHE quarks): {n2fmt} differing events "
          f"({100 * frac2:.0f}\\%)", res_2q)],
        f"{odir}/frame_genjet_pairs_differ_inclusive_2q.tex", title="When the Pairs Differ based on GEN-jets",
        intro=["\\textbf{GEN--RECO}: each GEN jet of the pair has a selected reco jet (\\texttt{Jet\\_genJetIdx}); "
               f"\\textbf{{GEN--LHE}}: each has an LHE $q$ or $g$ within $\\Delta R<{dr}$ (two different partons). "
               "``correct'' $=$ both pair jets matched; pass: of the table's differing events.\\par\\smallskip"],
        foot=(f"{legend} {year}, {wlab}, {phase}. GEN jets: AK4, $p_T>{cuts['jet_pt']:g}$\\,GeV, "
              f"$|\\eta|<{cuts['jet_eta']:g}$, $\\Delta R>{cuts['jet_mu_cone']:g}$ from the dressed muons; no b-veto. "
              "Cuts on each pair's own $m_{jj}$, $|\\Delta\\eta_{jj}|$. Reco jets: NanoAOD $p_T$ (no stage-1 JEC/JER), "
              f"$p_T>{rc['jet_pt']:g}$\\,GeV, $|\\eta|<{rc['jet_eta']:g}$, tight lepton-veto ID"
              + (f", HE $p_T>{rc['he_pt']:g}$\\,GeV" if rc["he_pt"] else "")
              + (f", $|\\eta|>2.5$ $p_T>{rc['hehf_pt']:g}$\\,GeV" if rc["hehf_pt"] else "") + "."),
        comments=[f"% Source: {odir}/genjet_pairs_differ{{,_2q}}.csv (worktree copperhead_vbfGenMatch),",
                  f"%   scripts/vbf_genmatch/genjet_pairs_differ.py --label {args.label} --config {args.config} --sample "
                  f"{args.sample} --phase-space {args.phase_space} --dr {dr}{' --weighted' if args.weighted else ''} "
                  f"--switches-yaml {args.switches_yaml}",
                  f"% {summary}"],
        truths=(("reco", "GEN--RECO"), ("lhe_qg", "GEN--LHE $q$/$g$")))
    # deck slides: inclusive and 2-quark-only, each in the reco slide's two-panel layout (readable font)
    panels = [("reco", "\\textbf{1. GEN--RECO}: each GEN jet has a selected reco jet"),
              ("lhe_qg", f"\\textbf{{2. GEN--LHE}}: each GEN jet has an LHE $q$/$g$, $\\Delta R<{dr}$")]
    write_frame(
        res, f"{odir}/frame_genjet_pairs_differ_slide_inclusive.tex", title="When the Pairs Differ based on GEN-jets",
        intro=[f"Inclusive, $N_\\text{{GenJet}}\\geq2$: the GEN-jet pairs differ in \\textbf{{{nfmt} events "
               f"({100 * differ_frac:.1f}\\%)}}; {n2fmt} of them are 2-quark events (next slide).", INTRO_DEF],
        panels=panels, foot=foot, comments=src("genjet_pairs_differ.csv"))
    write_frame(
        res_2q, f"{odir}/frame_genjet_pairs_differ_slide_2q.tex",
        title="When the Pairs Differ based on GEN-jets: 2-quark events only",
        intro=[f"Events with exactly two outgoing LHE quarks: the GEN-jet pairs differ in \\textbf{{{n2fmt} events}} "
               f"({100 * frac2:.0f}\\% of the {nfmt}).",
               "``correct'' $=$ both pair jets matched; ``one jet'' $=$ only one. pass: of the 2-quark differing events; "
               "correct/one/none: of the passing events.\\\\[3pt]"],
        panels=panels, foot=foot, comments=src("genjet_pairs_differ_2q.csv"))
    print(summary)
    print(out.round(3).to_string(index=False))
    print(f"2-quark events only ({int(differ_2q.sum())} differing events):")
    print(out_2q.round(3).to_string(index=False))
    print(f"wrote {odir}/genjet_pairs_differ.csv, _2q.csv, .md, frame_genjet_pairs_differ.tex, "
          "frame_genjet_pairs_differ_slide_{inclusive,2q}.tex, frame_genjet_pairs_differ_inclusive_2q.tex (one-slide version)")


if __name__ == "__main__":
    main()
