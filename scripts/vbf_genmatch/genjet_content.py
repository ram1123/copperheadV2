#!/usr/bin/env python3
"""
GenJet counterpart of the LHE parton-content plots (lhe_topology.py Study C, slide "LHE level, no selection"):
N GenJets, N GenJets with pT > 30 GeV, GenJet flavour, N quark- and N gluon-flavoured GenJets, N forward GenJets
(|eta| > 2.5; the LHE initial state has no GenJet counterpart), for the VBF samples of a lhe_topology GEN config.

Objects come from lhe_topology.gen_columns(), so they are exactly those of the GEN-level study (gen_helpers.h):
NanoAOD GenJets (AK4) with pT > jet_pt_cut and |eta| < jet_eta_cut of `year` (configs/parameters/jet.yaml), removed
within dR < 0.4 of the dressed H->mumu muons; flavour = GenJet_partonFlavour (1-5 quark, 21 gluon, 0 none).
Weight genWeight; every plot is unit area, ratio to the config's reference sample (lhe_plotting.overlay).
--gen-histograms checks the variables shared with an existing lhe_topology GEN run (same events and phase space).
Writes histograms.root (raw), plots/C/<var>_norm.{pdf,png}, fractions.md / fractions.json and git_diff.patch;
--replot redraws plots and tables from histograms.root.

How to run (worktree root, default pixi env; reads NanoAOD over XRootD, needs the VOMS proxy voms_proxy.txt):
    ./run_in_pixi.sh default python scripts/vbf_genmatch/genjet_content.py \
        [--config scripts/lhe_topology/configs/gen_vbf_samples_2024.yaml] [--phase-space full|fiducial] \
        [--max-files N] [--nthreads N] [--gen-histograms <gen lhe_topology output>/histograms.root] [--output-dir DIR] [--replot]

Example (2024 VBF samples, all files, no selection; closure vs the full GEN study):
    ./run_in_pixi.sh default python scripts/vbf_genmatch/genjet_content.py --nthreads 32 \
        --gen-histograms validation/lhe_topology/gen_vbf_samples_2024_full/histograms.root \
        --output-dir validation/lhe_topology/vbf_samples_2024_genjets
Quick test (2 files per sample):
    ./run_in_pixi.sh default python scripts/vbf_genmatch/genjet_content.py --max-files 2 \
        --output-dir /tmp/genjet_content_test
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
LT = os.path.join(REPO, "scripts", "lhe_topology")
sys.path.insert(0, LT)
sys.path.insert(0, REPO)

import ROOT  # noqa: E402

import lhe_plotting as lplot  # noqa: E402
import lhe_topology as lt  # noqa: E402
from modules.git_utils import get_git_state  # noqa: E402

FLAV_LABELS = ["none", "d", "u", "s", "c", "b", "g"]
# slide order mirrors the LHE slide: (initial state ->) forward jets, flavour, quarks / multiplicity, pT > 30, gluons
VARS = {
    "n_fwd_jets": dict(expr="n_fwd_jets", bins=5, lo=-0.5, hi=4.5, xlabel="N GenJets with |#eta| > 2.5"),
    "jet_flavour": dict(expr="jet_flav", bins=7, lo=-0.5, hi=6.5, xlabel="GenJet parton flavour (all jets)", bin_labels=FLAV_LABELS),
    "n_qjets": dict(expr="n_qjets", bins=6, lo=-0.5, hi=5.5, xlabel="N quark-flavoured GenJets"),
    "n_jets": dict(expr="n_jets", bins=8, lo=-0.5, hi=7.5, xlabel="N GenJets"),
    "n_jets_pt30": dict(expr="n_jets_pt30", bins=8, lo=-0.5, hi=7.5, xlabel="N GenJets (p_{T} > 30 GeV)"),
    "n_gjets": dict(expr="n_gjets", bins=6, lo=-0.5, hi=5.5, xlabel="N gluon-flavoured GenJets"),
}
SHARED = ["n_fwd_jets", "jet_flavour", "n_jets", "n_jets_pt30"]  # also booked by the lhe_topology GEN study (Study C)


def fractions(h):
    tot = h.Integral()
    return [h.GetBinContent(i) / tot if tot else 0.0 for i in range(1, h.GetNbinsX() + 1)]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--config", default="scripts/lhe_topology/configs/gen_vbf_samples_2024.yaml")
    ap.add_argument("--phase-space", choices=["full", "fiducial"], default="full")
    ap.add_argument("--max-files", type=int, default=None)
    ap.add_argument("--nthreads", type=int, default=16)
    ap.add_argument("--gen-histograms", default=None, help="lhe_topology GEN histograms.root for the closure check")
    ap.add_argument("--output-dir", default="validation/lhe_topology/vbf_samples_2024_genjets")
    ap.add_argument("--replot", action="store_true", help="reuse <output-dir>/histograms.root; redo plots and tables only")
    args = ap.parse_args()

    os.chdir(REPO)  # configs/parameters and relative paths, as lhe_topology.py
    cfg = lt.load_yaml(args.config)
    if cfg.get("level") != "gen":
        raise SystemExit(f"{args.config}: level must be gen")
    cfg["phase_space"] = args.phase_space
    out = args.output_dir.rstrip("/")
    os.makedirs(out, exist_ok=True)
    if cfg.get("x509_proxy"):
        os.environ.setdefault("X509_USER_PROXY", os.path.abspath(cfg["x509_proxy"]))
    if args.nthreads > 0:
        ROOT.EnableImplicitMT(args.nthreads)
    ROOT.gInterpreter.Declare(f'#include "{os.path.join(LT, "lhe_helpers.h")}"')
    ROOT.gInterpreter.Declare(f'#include "{os.path.join(LT, "gen_helpers.h")}"')
    lplot.LEVEL_TAG = "GEN"
    cuts = lt.gen_cuts(cfg)
    print("GEN cuts: " + ", ".join(f"{k}={v}" for k, v in cuts.items()))

    ref = cfg["reference"]
    order = [ref] + [s for s in cfg["samples"] if s != ref]
    hpath = os.path.join(out, "histograms.root")
    raw, info = {v: {} for v in VARS}, {}
    if args.replot:
        info = json.load(open(os.path.join(out, "fractions.json")))["samples"]
        tf = ROOT.TFile.Open(hpath)
        for v in VARS:
            for s in order:
                raw[v][s] = tf.Get(f"{s}_{v}")
                raw[v][s].SetDirectory(0)
        tf.Close()
    else:
        booked, counts = {}, {}
        for s in order:
            files = lt.expand_files(cfg["samples"][s], cfg, args.max_files)
            info[s] = dict(files=len(files))
            # xsec_fb = sumw = 1: w = genWeight, the per-sample constant drops out of unit-area shapes
            df = lt.gen_columns(ROOT.RDataFrame("Events", files), cfg, 1.0, 1.0)
            if args.phase_space == "fiducial":
                df = df.Filter("fid", "fiducial")
            df = (df.Define("n_qjets", "int(Sum(jet_flav >= 1 && jet_flav <= 5))")
                    .Define("n_gjets", "int(Sum(jet_flav == 6))"))
            counts[s] = (df.Count(), df.Sum("w"))
            booked[s] = {v: df.Histo1D((f"{s}_{v}", "", sp["bins"], sp["lo"], sp["hi"]), sp["expr"], "w") for v, sp in VARS.items()}
            print(f"[{s}] {len(files)} files")
        ROOT.RDF.RunGraphs([h for s in order for h in booked[s].values()] + [c for s in order for c in counts[s]])
        tf = ROOT.TFile(hpath, "RECREATE")
        for s in order:
            info[s].update(events=int(counts[s][0].GetValue()), sumw=float(counts[s][1].GetValue()))
            for v in VARS:
                raw[v][s] = booked[s][v].GetPtr()
                raw[v][s].Write()
        tf.Close()

    hists = {v: {s: lplot.fold_flow(raw[v][s]) for s in order} for v in VARS}
    region = "no selection" if args.phase_space == "full" else "#mu fiducial, 115-135 GeV"
    head = [f"GenJets p_{{T}} > {cuts['jet_pt']:g} GeV, |#eta| < {cuts['jet_eta']:g}", f"#mu-cleaned, {cfg['year']}, {region}"]
    for v, sp in VARS.items():
        lplot.overlay(hists[v], cfg["samples"], sp, os.path.join(out, "plots", "C", f"{v}_norm"), "norm", head,
                      None, True, cfg.get("ratio_range"))

    res = {"config": os.path.abspath(args.config), "phase_space": args.phase_space, "cuts": cuts, "weights": "genWeight",
           "samples": info,
           "genjets": {v: {s: fractions(hists[v][s]) for s in order} for v in VARS}}
    if args.gen_histograms:
        tf = ROOT.TFile.Open(args.gen_histograms)
        clos = {}
        for v in SHARED:
            for s in order:
                h = tf.Get(f"C/inclusive/{s}_{v}_s0").Clone()
                h.Add(tf.Get(f"C/inclusive/{s}_{v}_s1"))
                h = lplot.fold_flow(h)
                h = h.Rebin(h.GetNbinsX() // VARS[v]["bins"])
                clos[f"{v}/{s}"] = max(abs(a - b) for a, b in zip(fractions(h), res["genjets"][v][s]))
        tf.Close()
        res["closure_vs"] = os.path.abspath(args.gen_histograms)
        res["closure_max_abs_diff"] = clos
        print("closure vs GEN study, max |fraction difference|: " + ", ".join(f"{k} {x:.2e}" for k, x in clos.items()))
    json.dump(res, open(os.path.join(out, "fractions.json"), "w"), indent=1)

    with open(os.path.join(out, "fractions.md"), "w") as f:
        f.write(f"# GenJet content ({args.phase_space} phase space, genWeight)\n\nConfig: `{res['config']}`. GEN cuts: "
                + ", ".join(f"{k}={v}" for k, v in cuts.items()) + "\n\n| sample | files | events | sum genWeight |\n|---|---|---|---|\n")
        for s in order:
            i = res["samples"][s]
            f.write(f"| {s} | {i['files']} | {i['events']} | {i['sumw']:.6g} |\n")
        if args.gen_histograms:
            f.write(f"\nClosure vs `{res['closure_vs']}` (same variables): max |fraction difference| = "
                    f"{max(res['closure_max_abs_diff'].values()):.2e}\n")
        f.write("\nUnit-area fractions per bin (signed weights: aMC@NLO bins can be negative).\n")
        for v, sp in VARS.items():
            labels = sp.get("bin_labels") or [str(i) for i in range(sp["bins"])]
            f.write(f"\n## {v}\n\n| sample | " + " | ".join(labels) + " |\n|---|" + "---|" * len(labels) + "\n")
            for s in order:
                f.write(f"| {s} | " + " | ".join(f"{x:.4f}" for x in res["genjets"][v][s]) + " |\n")
    get_git_state(out)
    print(f"done -> {out}")


if __name__ == "__main__":
    main()
