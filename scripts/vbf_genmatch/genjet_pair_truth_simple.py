#!/usr/bin/env python3
"""
GEN-jet version of the "GEN matching: algorithm" table (pair_truth_simple.py): the leading-pT and max-m_jj pairs are
built from GenJets (lhe_topology.gen_columns(): AK4, year jet pT/|eta| cuts, dR > 0.4 from the dressed H->mumu muons)
read from NanoAOD, and the fraction of events with BOTH pair GenJets matched is given for
  1. GEN-RECO  each GenJet is the Jet_genJetIdx of a selected reco jet (reco jet cuts as genjet_pairs_differ.py)
  2. GEN-LHE   each GenJet has an outgoing LHE quark or gluon within --dr, two different partons
  VBF quarks   each GenJet has one of the two LHE quarks within --dr, two different quarks (2-quark events)
in all events (table 1) and in LHE 2-quark events only (table 2), for >= 2 GenJets and the per-pair VBF cut
(m_jj > 400, |dEta| > 2.5, higher-pT pair jet > 35 GeV; genmatch_study.vbf_cut). Phase space: GEN fiducial (dressed
muon pT/eta cuts, 115 < m_mumu < 135 GeV, as slide 8's h-peak) or --phase-space full; genWeight unless --unweighted.
Writes genjet_pair_truth_simple.{csv,md}, frame_genjet_match.tex and frame_genjet_match_2q.tex to
validation/vbf_genmatch/<label>/genjet_pair_simple_<phase_space>_dr<dR>[_unweighted]/.

How to run (worktree root, default pixi env; reads NanoAOD over XRootD, needs voms_proxy.txt; ~5 min for 3 samples):
    ./run_in_pixi.sh default python scripts/vbf_genmatch/genjet_pair_truth_simple.py --label <label> \
        [--config scripts/lhe_topology/configs/gen_vbf_samples_2024.yaml] [--samples powheg herwig amcatnlo] \
        [--phase-space fiducial|full] [--dr 0.4] [--max-files N] [--nthreads N] [--unweighted] \
        [--switches-yaml configs/switches/switches_vbf_genmatch.yaml]

Example (2024, three VBF samples, all files):
    ./run_in_pixi.sh default python scripts/vbf_genmatch/genjet_pair_truth_simple.py --label Dec14_2024_signal --nthreads 32
Quick test (2 files per sample):
    ./run_in_pixi.sh default python scripts/vbf_genmatch/genjet_pair_truth_simple.py --label test_gen --max-files 2
"""
import argparse
import os
import sys
from decimal import ROUND_HALF_UP, Decimal

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
LT = os.path.join(REPO, "scripts", "lhe_topology")
sys.path.insert(0, LT)
sys.path.insert(0, REPO)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import ROOT  # noqa: E402

import lhe_topology as lt  # noqa: E402
from scripts.vbf_genmatch.genjet_pairs_differ import CPP, declare_jetid, reco_jet_cuts  # noqa: E402
from scripts.vbf_genmatch.genmatch_study import vbf_cut  # noqa: E402

METHODS = {"leadpt": ("pLead1", "pLead2", "jet_idx[0]", "jet_idx[1]"),
           "maxmjj": ("pMjj1", "pMjj2", "jet_idx[mjj_pos[0]]", "jet_idx[mjj_pos[1]]")}
TRUTHS = ("reco", "lhe_qg", "vbfq")
NAMES = {"powheg": "Powheg+Py8", "herwig": "Powheg+Hw7", "amcatnlo": "aMC@NLO$^\\dagger$"}


def events(cfg, sample, args, rc):
    """per-event arrays for one sample: weight, 2-quark flag, and per pair m_jj, dEta, j1 pT and n matched per truth."""
    files = lt.expand_files(cfg["samples"][sample], cfg, args.max_files)
    df = lt.gen_columns(ROOT.RDataFrame("Events", files), cfg, 1.0, 1.0).Filter("has_mumu", "both H->mumu muons")
    if args.phase_space == "fiducial":
        df = df.Filter("fid", "fiducial")
    dr = repr(args.dr)
    d = (df.Filter("n_jets >= 2", ">= 2 GenJets").Define("two_q", "lhe_quarks.size() == 2")
         .Define("r_sel", "gpd::recoJets(Jet_pt, Jet_eta, Jet_phi, Jet_mass, Jet_chHEF, Jet_neHEF, Jet_chEmEF, Jet_neEmEF, "
                 f"Jet_muEF, Jet_chMultiplicity, Jet_neMultiplicity, mu1, mu2, {rc['jet_pt']}, {rc['jet_eta']}, "
                 f"{rc['cone']}, {rc['he_pt']}, {rc['hehf_pt']})"))
    cols = ["w", "two_q"]
    for m, (a, b, ga, gb) in METHODS.items():
        d = (d.Define(f"mjj_{m}", f"({a} + {b}).M()").Define(f"deta_{m}", f"std::abs({a}.Eta() - {b}.Eta())")
             .Define(f"j1pt_{m}", f"std::max({a}.Pt(), {b}.Pt())")
             .Define(f"reco_{m}", f"gpd::nRecoMatched({ga}, {gb}, r_sel, Jet_genJetIdx, false)")
             .Define(f"lhe_qg_{m}", f"gpd::nPartonMatched({a}, {b}, lhe_partons, {dr})")
             .Define(f"vbfq_{m}", f"gpd::nPartonMatched({a}, {b}, lhe_quarks, {dr})"))
        cols += [f"{x}_{m}" for x in ("mjj", "deta", "j1pt", *TRUTHS)]
    n_files = len(files)
    return d.AsNumpy(cols), n_files


def study(sample, a, unweighted):
    w = np.ones(len(a["w"])) if unweighted else a["w"].astype(float)
    two_q = a["two_q"].astype(bool)
    rows = []
    for m in METHODS:
        vbf = vbf_cut(a[f"mjj_{m}"], a[f"deta_{m}"], a[f"j1pt_{m}"])
        for sel_name, sel in (("nj2", np.ones(len(w), bool)), ("vbf", vbf)):
            for pop_name, pop in (("all", np.ones(len(w), bool)), ("2q", two_q)):
                den = sel & pop
                r = {"sample": sample, "method": m, "selection": sel_name, "events": pop_name,
                     "n_events": int(den.sum()), "sumw": float(w[den].sum()), "frac_2q": float(w[sel & two_q].sum() / w[sel].sum())}
                for t in TRUTHS:
                    n = a[f"{t}_{m}"]
                    r[f"{t}_both"] = float(w[den & (n == 2)].sum() / w[den].sum())
                rows.append(r)
    return rows


def write_frame(out, args, rc, cuts, year, path, events_):
    """Beamer frame in the slide-8 layout; events_ = 'all' (table 1) or '2q' (table 2)."""
    d = {(r.sample, r.method, r.selection, r.events): r for r in out.itertuples()}
    samples = [s for s in ("powheg", "herwig", "amcatnlo") if (s, "leadpt", "nj2", events_) in d]
    f2 = lambda x: str(Decimal(repr(x)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))  # noqa: E731
    dr = f"{args.dr:g}"
    rows = [("\\textbf{1.} GEN--RECO", "reco_both"), (f"\\textbf{{2.}} GEN--LHE $q$ or $g$, $\\Delta R<{dr}$", "lhe_qg_both"),
            (f"VBF quarks, $\\Delta R<{dr}$" + ("$^\\ddagger$" if events_ == "all" else ""), "vbfq_both")]
    body = []
    for i, (lab, col) in enumerate(rows):
        body.append("\\addlinespace[3pt]" if i == 1 else "\\midrule" if i == 2 else "")
        for m, mlab in (("leadpt", "leading $p_T$"), ("maxmjj", "max $m_{jj}$")):
            pop = "2q" if col == "vbfq_both" else events_
            cells = " & ".join(f"{f2(getattr(d[(s, m, 'nj2', pop)], col))} / {f2(getattr(d[(s, m, 'vbf', pop)], col))}"
                               for s in samples)
            body.append(f"{lab if m == 'leadpt' else ''} & {mlab} & {cells} \\\\")
    f2q = ", ".join(f"{NAMES[s].split('$')[0]} {100 * d[(s, 'leadpt', 'nj2', 'all')].frac_2q:.0f}\\%" for s in samples)
    phase = (f"GEN fiducial: dressed muons $p_T>{cuts['mu_lead_pt']:g}/{cuts['mu_pt']:g}$\\,GeV, $|\\eta|<{cuts['mu_eta']:g}$, "
             f"${cuts['m_lo']:g}<m_{{\\mu\\mu}}<{cuts['m_hi']:g}$\\,GeV" if args.phase_space == "fiducial" else "no GEN selection")
    he = f", HE $p_T>{rc['he_pt']:g}$\\,GeV" if rc["he_pt"] else ""
    hehf = f", $|\\eta|>2.5$ $p_T>{rc['hehf_pt']:g}$\\,GeV" if rc["hehf_pt"] else ""
    if events_ == "all":
        title, intro = "GEN matching: GEN jets", [
            "  \\begin{enumerate}",
            "    \\item \\textbf{GEN--RECO}: check whether each \\textbf{GEN jet} of the pair has a selected RECO jet pointing to "
            "it (\\texttt{Jet\\_genJetIdx}). Pairs from GEN jets: the two leading-$p_T$ jets, and the two jets with the highest "
            "$m_{jj}$.",
            f"    \\item \\textbf{{GEN--LHE}}: match each GEN jet of the pair to an outgoing \\textbf{{LHE quark or gluon}} "
            f"within $\\Delta R<{dr}$ (two different partons).",
            "  \\end{enumerate}"]
        foot_2q = f"  $^\\ddagger$The two outgoing quarks, in 2-quark events only ({f2q})."
    else:
        title, intro = "GEN matching: GEN jets, 2-quark events only", [
            f"  Same as the previous slide, in events with exactly \\textbf{{two outgoing LHE quarks}} ({f2q} of the $\\geq2$ GEN-jet events): "
            "all three truths on the same events. VBF quarks: each GEN jet of the pair has one of the two quarks within "
            f"$\\Delta R<{dr}$ (two different quarks).\\par"]
        foot_2q = ""
    wlab = "unweighted" if args.unweighted else "\\texttt{genWeight}"
    lines = [
        f"% Source: {os.path.dirname(path)}/genjet_pair_truth_simple.csv (worktree copperhead_vbfGenMatch),",
        f"%   scripts/vbf_genmatch/genjet_pair_truth_simple.py --label {args.label} --config {args.config} --samples "
        f"{' '.join(args.samples)} --phase-space {args.phase_space} --dr {dr}{' --unweighted' if args.unweighted else ''} "
        f"--switches-yaml {args.switches_yaml}",
        "\\begin{frame}",
        f"  \\frametitle{{{title}}}",
        "  \\scriptsize",
        *intro,
        "  \\vspace{4pt}",
        "  \\centering",
        "  Fraction of events with \\emph{both} pair GEN jets matched ($\\geq2$ GEN jets / VBF-like)\\\\[2pt]",
        "  \\begin{tabular}{@{}ll" + "c" * len(samples) + "@{}}",
        "  \\toprule",
        "  Truth & Pair & " + " & ".join(NAMES[s] for s in samples) + " \\\\",
        "  \\midrule",
        *[f"  {b}" for b in body if b],
        "  \\bottomrule",
        "  \\end{tabular}",
        "  \\par\\smallskip\\raggedright\\tiny",
        f"  {year} signal (NanoAOD), {phase}, {wlab}; no b-veto (no b-tagging at GEN). GEN jets: AK4, "
        f"$p_T>{cuts['jet_pt']:g}$\\,GeV, $|\\eta|<{cuts['jet_eta']:g}$, $\\Delta R>{cuts['jet_mu_cone']:g}$ from the muons. "
        "VBF-like per pair: $m_{jj}>400$\\,GeV, $|\\Delta\\eta_{jj}|>2.5$, $p_T^{j1}>35$\\,GeV. "
        f"RECO jets: NanoAOD $p_T>{rc['jet_pt']:g}$\\,GeV, $|\\eta|<{rc['jet_eta']:g}$, tight lepton-veto ID{he}{hehf}.",
        "  $^\\dagger$aMC@NLO LHE partons come before the first emission: cross-check only.",
        *([foot_2q] if foot_2q else []),
        "\\end{frame}",
    ]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", required=True)
    ap.add_argument("--config", default="scripts/lhe_topology/configs/gen_vbf_samples_2024.yaml")
    ap.add_argument("--samples", nargs="+", default=["powheg", "herwig", "amcatnlo"])
    ap.add_argument("--phase-space", choices=["fiducial", "full"], default="fiducial")
    ap.add_argument("--dr", type=float, default=0.4)
    ap.add_argument("--max-files", type=int, default=None)
    ap.add_argument("--nthreads", type=int, default=16)
    ap.add_argument("--unweighted", action="store_true", help="event counts instead of genWeight")
    ap.add_argument("--switches-yaml", default="configs/switches/switches_vbf_genmatch.yaml",
                    help="stage-1 switches for the reco-jet HE / HE+HF pT cut (default: the Dec14 production's)")
    args = ap.parse_args()

    os.chdir(REPO)
    cfg = lt.load_yaml(args.config)
    if cfg.get("level") != "gen":
        raise SystemExit(f"{args.config}: level must be gen")
    missing = [s for s in args.samples if s not in cfg["samples"] or s not in NAMES]
    if missing:
        raise SystemExit(f"unknown samples {missing}; config has {list(cfg['samples'])}")
    if cfg.get("x509_proxy"):
        os.environ.setdefault("X509_USER_PROXY", os.path.abspath(cfg["x509_proxy"]))
    if args.nthreads > 0:
        ROOT.EnableImplicitMT(args.nthreads)
    ROOT.gInterpreter.Declare(f'#include "{os.path.join(LT, "lhe_helpers.h")}"')
    ROOT.gInterpreter.Declare(f'#include "{os.path.join(LT, "gen_helpers.h")}"')
    ROOT.gInterpreter.Declare(CPP)
    cuts, rc = lt.gen_cuts(cfg), reco_jet_cuts(cfg, args.switches_yaml)
    declare_jetid(rc["jetid_json"])
    print(f"GEN cuts: {cuts}\nRECO jet cuts: {rc}")

    rows, nfiles = [], {}
    for s in args.samples:
        a, nfiles[s] = events(cfg, s, args, rc)
        print(f"{s}: {nfiles[s]} files, {len(a['w'])} events with >= 2 GenJets")
        rows += study(s, a, args.unweighted)
    out = pd.DataFrame(rows)

    year = str(cfg["year"])
    dr_tag = f"{args.dr:g}".replace(".", "p")
    odir = (f"validation/vbf_genmatch/{args.label}/genjet_pair_simple_{args.phase_space}_dr{dr_tag}"
            + ("_unweighted" if args.unweighted else ""))
    os.makedirs(odir, exist_ok=True)
    out.to_csv(f"{odir}/genjet_pair_truth_simple.csv", index=False)
    with open(f"{odir}/genjet_pair_truth_simple.md", "w") as f:
        f.write(f"# GEN-jet pair truth ({args.label}, {args.phase_space}, dR < {args.dr}, "
                f"{'unweighted' if args.unweighted else 'genWeight'})\n\nfiles: {nfiles}\n\nGEN cuts: {cuts}\n\n"
                f"RECO jet cuts ({args.switches_yaml}): {rc}\n\n")
        f.write(out.round(4).to_markdown(index=False))
    for ev, name in (("all", "frame_genjet_match.tex"), ("2q", "frame_genjet_match_2q.tex")):
        write_frame(out, args, rc, cuts, year, f"{odir}/{name}", ev)
    print(out.round(3).to_string(index=False))
    print(f"wrote {odir}/genjet_pair_truth_simple.csv, .md, frame_genjet_match.tex, frame_genjet_match_2q.tex")


if __name__ == "__main__":
    main()
