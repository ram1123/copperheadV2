#!/usr/bin/env python3
"""
GEN-level "When the pairs differ" table: the Nov 19 leading-pT vs max-m_jj comparison (pairs_differ_table.py) with the
pairs built from GenJets instead of reco jets, read directly from NanoAOD.
GenJets and muons are those of the GEN topology study (lhe_topology.gen_columns(), gen_helpers.h, slide "GEN level"):
AK4 GenJets with the year's jet pT / |eta| cuts, removed within dR < 0.4 of the dressed H->mumu muons, pT-sorted.
Truth ("which GenJets are the VBF jets"), with --dr (default 0.4, the GEN study's jet_mu_cone):
  lhe_qg   each pair GenJet has an outgoing LHE quark or gluon within dR, two different partons      [all events]
  vbfq     each LHE VBF quark's closest GenJet within dR (gen_helpers truthPair, quarks independent) [2-quark events]
The Jet_genJetIdx truth of the reco table has no GEN counterpart (every GenJet "has a GenJet").
Events: >= 2 GenJets and both H->mumu muons found (no b-veto: no b-tagging at GEN; --phase-space fiducial adds the muon
pT/eta cuts and 115 < m_mumu < 135 GeV). Unweighted by default (as Nov 19); --weighted uses genWeight.
Writes genjet_pairs_differ.{csv,md} and frame_genjet_pairs_differ.tex to
validation/vbf_genmatch/<label>/genjet_pairs_differ_<sample>_<phase_space>_dr<dR>[_weighted]/.

How to run (worktree root, default pixi env; reads NanoAOD over XRootD, needs voms_proxy.txt):
    ./run_in_pixi.sh default python scripts/vbf_genmatch/genjet_pairs_differ.py --label <label> \
        [--config scripts/lhe_topology/configs/gen_vbf_samples_2024.yaml] [--sample powheg|amcatnlo|herwig] \
        [--phase-space full|fiducial] [--dr 0.4] [--max-files N] [--nthreads N] [--weighted]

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
from scripts.vbf_genmatch.pairs_differ_table import INTRO_DEF, differ_rows, write_frame  # noqa: E402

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
}  // namespace gpd
"""
COLS = ["w", "mjj_lead", "deta_lead", "mjj_max", "deta_max", "same", "two_q", "nq_lead", "nq_max", "nqg_lead", "nqg_max",
        "lead_is_truth", "mjj_is_truth"]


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
         .Define("mjj_is_truth", "truth_pos.size() == 2 && truth_pos[0] == mjj_pos[0] && truth_pos[1] == mjj_pos[1]"))
    a = d.AsNumpy(COLS)
    n_all, n_sel = int(n_all.GetValue()), int(n_sel.GetValue())

    w = a["w"].astype(float) if args.weighted else np.ones(len(a["w"]))
    base = np.ones(len(w), bool)
    differ = ~a["same"].astype(bool)
    two_q = a["two_q"].astype(bool)
    P = {"leadpt": {"mjj": a["mjj_lead"], "deta": a["deta_lead"]}, "maxmjj": {"mjj": a["mjj_max"], "deta": a["deta_max"]}}
    T = {"leadpt": {"lhe_qg": (a["nqg_lead"], base), "vbfq": (a["nq_lead"], two_q)},
         "maxmjj": {"lhe_qg": (a["nqg_max"], base), "vbfq": (a["nq_max"], two_q)}}
    res, out = differ_rows(w, differ, P, T, ("lhe_qg", "vbfq"))
    if args.dr == cuts["jet_mu_cone"]:  # vbfq "correct" must equal the GEN study's truthPair
        for m, k in (("leadpt", "lead_is_truth"), ("maxmjj", "mjj_is_truth")):
            mine, ref = int(((T[m]["vbfq"][0] == 2) & two_q).sum()), int(a[k].astype(bool).sum())
            print(f"closure {m}: vbfq both-matched {mine} vs truthPair {ref}")
            if mine != ref:
                raise SystemExit(f"closure failed for {m}")
    n_base, n_differ = len(w), int(differ.sum())
    differ_frac = float(w[differ].sum() / w.sum())

    year = str(cfg["year"])
    dr_tag = f"{args.dr:g}".replace(".", "p")
    odir = (f"validation/vbf_genmatch/{args.label}/genjet_pairs_differ_{args.sample}_{args.phase_space}_dr{dr_tag}"
            + ("_weighted" if args.weighted else ""))
    os.makedirs(odir, exist_ok=True)
    out.to_csv(f"{odir}/genjet_pairs_differ.csv", index=False)
    summary = (f"{args.sample} {year} GEN ({len(files)} files): {n_all} events, {n_sel} with both H->mumu muons"
               f"{' (fiducial)' if args.phase_space == 'fiducial' else ''}, {n_base} with >= 2 GenJets, pairs differ "
               f"{n_differ} ({differ_frac:.1%}), of which LHE 2-quark {int((differ & two_q).sum())}")
    with open(f"{odir}/genjet_pairs_differ.md", "w") as f:
        f.write(f"# When the pairs differ, GenJets ({args.label}, {args.sample}, {args.phase_space}, dR < {args.dr}, "
                f"{'genWeight' if args.weighted else 'unweighted'})\n\nGEN cuts: {cuts}\n\n{summary}\n\n")
        f.write(out.round(4).to_markdown(index=False))

    nfmt = f"{n_differ:,}".replace(",", "\\,")
    legend = {"powheg": "Powheg+Py8", "amcatnlo": "aMC@NLO+Py8", "herwig": "Powheg+Hw7"}.get(args.sample, args.sample)
    phase = ("no selection" if args.phase_space == "full"
             else f"muon fiducial cuts, ${cuts['m_lo']:g}<m_{{\\mu\\mu}}<{cuts['m_hi']:g}$\\,GeV")
    dr = f"{args.dr:g}"
    wlab = "\\texttt{genWeight}" if args.weighted else "unweighted"
    write_frame(
        res, f"{odir}/frame_genjet_pairs_differ.tex",
        title="GEN-Jet Pairs Differ: Leading-$p_T$ vs Max-$m_{jj}$ (" + year + ", VBF)",
        intro=[f"$N_\\text{{GenJet}}\\geq2$: the GenJet pairs differ in \\textbf{{{nfmt} events ({100 * differ_frac:.1f}\\%)}}.",
               INTRO_DEF],
        panels=[("lhe_qg", f"LHE $q$/$g$: each GenJet has one within $\\Delta R<{dr}$"),
                ("vbfq", f"VBF quarks: closest GenJet within $\\Delta R<{dr}$ ($qq$ events)")],
        foot=(f"{legend} {year}, {wlab}, {phase}. GenJets: AK4, "
              f"$p_T>{cuts['jet_pt']:g}$\\,GeV, $|\\eta|<{cuts['jet_eta']:g}$, $\\Delta R>{cuts['jet_mu_cone']:g}$ from the "
              "dressed $H\\to\\mu\\mu$ muons; no b-veto (no b-tagging at GEN). Cuts on each pair's own $m_{jj}$, "
              "$|\\Delta\\eta_{jj}|$. \\texttt{Jet\\_genJetIdx} (truth 1) has no GEN counterpart."),
        comments=[f"% Source: {odir}/genjet_pairs_differ.csv (worktree copperhead_vbfGenMatch),",
                  f"%   scripts/vbf_genmatch/genjet_pairs_differ.py --label {args.label} --config {args.config} --sample "
                  f"{args.sample} --phase-space {args.phase_space} --dr {dr}{' --weighted' if args.weighted else ''}",
                  f"% {summary}"])
    print(summary)
    print(out.round(3).to_string(index=False))
    print(f"wrote {odir}/genjet_pairs_differ.csv, .md, frame_genjet_pairs_differ.tex")


if __name__ == "__main__":
    main()
