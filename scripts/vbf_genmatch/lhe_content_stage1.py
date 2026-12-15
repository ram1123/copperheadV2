#!/usr/bin/env python3
"""
LHE parton content of the VBF samples AFTER the stage-1 selection, in the same style as the LHE-level
(no selection) Study-C plots of scripts/lhe_topology/lhe_topology.py, so the two can be shown side by side.

Reads the save_vbf_genmatch columns of a stage-1 output (lhe_nOut*, lhe_nInGluons, lhe_out{1,2,3}_{pt,pdgId};
definitions in docs/vbf_genmatch.md) and fills initial state, outgoing-parton flavour (all partons), N quarks,
N gluons, N partons and N partons with pT > 30 GeV. Binning, axis labels and the overlay/ratio plot
(lhe_plotting.overlay, each sample / reference) are taken from the lhe_topology configs.
Differences from the LHE-level definitions (lhe_helpers.h):
  - initial state from lhe_nInGluons only (2 = gg, 1 = qg, 0 = qq): incoming non-QCD partons are not counted
    (none in the VBF samples: LHE "other" initial state = 0);
  - outgoing partons need pT > 0 at stage-1 (no pT = 0 partons in VBF: N partons is 2 or 3 at LHE level);
  - only 3 outgoing partons are stored, so events with > 3 would be truncated (counted and printed).
Weights: wgt_nominal (signed: aMC@NLO has negative weights) unless --unweighted; every plot is unit area.
Writes plots/C/<var>_norm.{pdf,png}, <fractions-name>.md / .json (default fractions; with the LHE-level fractions
next to them if --lhe-histograms is given) and git_diff.patch.

How to run (worktree root, default pixi env; input = stage-1 output made with switches_vbf_genmatch.yaml):
    ./run_in_pixi.sh default python scripts/vbf_genmatch/lhe_content_stage1.py --input <stage1_output>/<year> \
        [--config scripts/lhe_topology/configs/vbf_samples_2024.yaml] [--region all|h-peak] \
        [--lhe-histograms <lhe_topology output>/histograms.root] [--fractions-name NAME] [--unweighted] [--output-dir DIR]

Example (2024 VBF signal production of Dec 14; LHE-level comparison from the 2-file lhe_topology test):
    ./run_in_pixi.sh default python scripts/vbf_genmatch/lhe_content_stage1.py \
        --input /work/projects/hmm/shar1172/hmm_ntuples/copperheadV1clean/Run3_nanoAODv15_FilterEvents_Dec14_VBFGenMatch_Signal/stage1_output/2024 \
        --lhe-histograms validation/lhe_topology/vbf_samples_2024_test/histograms.root \
        --output-dir validation/lhe_topology/vbf_samples_2024_stage1 --fractions-name fractions_vs_lhe_test
Same, with the LHE fractions of the full samples (the events that enter stage-1); the plots are identical:
    ./run_in_pixi.sh default python scripts/vbf_genmatch/lhe_content_stage1.py \
        --input /work/projects/hmm/shar1172/hmm_ntuples/copperheadV1clean/Run3_nanoAODv15_FilterEvents_Dec14_VBFGenMatch_Signal/stage1_output/2024 \
        --lhe-histograms validation/lhe_topology/vbf_samples_2024/histograms.root \
        --output-dir validation/lhe_topology/vbf_samples_2024_stage1 --fractions-name fractions_vs_lhe_full
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "scripts", "lhe_topology"))
sys.path.insert(0, REPO)

import ROOT  # noqa: E402

import lhe_plotting as lplot  # noqa: E402
from modules.git_utils import get_git_state  # noqa: E402

VARS = ["initial_state", "parton_flavour", "n_quarks", "n_partons", "n_partons_pt30", "n_gluons"]
REGIONS = {"all": (-np.inf, np.inf), "h-peak": (115.0, 135.0)}
REGION_LABEL = {"all": "all m_{#mu#mu}", "h-peak": "115 < m_{#mu#mu} < 135 GeV"}
COLS = ["wgt_nominal", "dimuon_mass", "lhe_nOutQuarks", "lhe_nOutGluons", "lhe_nOutPartons", "lhe_nInGluons"] + \
       [f"lhe_out{i}_{f}" for i in (1, 2, 3) for f in ("pt", "pdgId")]


def sample_files(inp, s):
    for pat in (f"{inp}/compacted/{s}/*/*.parquet", f"{inp}/f1_0/{s}/*/*.parquet", f"{inp}/{s}/*/*.parquet"):
        f = sorted(glob.glob(pat))
        if f:
            return f
    return []


def flavour_cat(pdg):
    """1=d 2=u 3=s 4=c 5=b 6=g 0=other, as lhe::flavourCat; NaN (no parton) -> -1 (not filled)."""
    a = np.abs(pdg)
    out = np.where((a >= 1) & (a <= 5), a, np.where(a == 21, 6, 0))
    return np.where(np.isnan(pdg), -1, out).astype(int)


def fill(df, w):
    """{var: (values, weights)}; parton_flavour fills one entry per stored outgoing parton."""
    pts = [df[f"lhe_out{i}_pt"].to_numpy(float) for i in (1, 2, 3)]
    vals = {
        "initial_state": 2 - df.lhe_nInGluons.to_numpy(int),  # 0 gg, 1 qg, 2 qq
        "n_quarks": df.lhe_nOutQuarks.to_numpy(int),
        "n_gluons": df.lhe_nOutGluons.to_numpy(int),
        "n_partons": df.lhe_nOutPartons.to_numpy(int),
        "n_partons_pt30": sum(np.nan_to_num(p, nan=0.0) > 30.0 for p in pts).astype(int),
    }
    out = {v: (x, w) for v, x in vals.items()}
    fl = np.concatenate([flavour_cat(df[f"lhe_out{i}_pdgId"].to_numpy(float)) for i in (1, 2, 3)])
    ww = np.concatenate([w, w, w])
    keep = fl >= 0
    out["parton_flavour"] = (fl[keep], ww[keep])
    return out


def to_th1(name, x, w, spec):
    h = ROOT.TH1D(name, "", spec["bins"], spec["lo"], spec["hi"])
    h.SetDirectory(0)
    h.Sumw2()
    edges = np.linspace(spec["lo"], spec["hi"], spec["bins"] + 1)
    s, _ = np.histogram(x, bins=edges, weights=w)
    s2, _ = np.histogram(x, bins=edges, weights=w * w)
    for i in range(spec["bins"]):
        h.SetBinContent(i + 1, s[i])
        h.SetBinError(i + 1, np.sqrt(s2[i]))
    # out-of-range entries go to the edge bins, as fold_flow does for the LHE plots
    lo, hi = x < spec["lo"], x >= spec["hi"]
    for b, m in ((1, lo), (spec["bins"], hi)):
        if m.any():
            h.SetBinContent(b, h.GetBinContent(b) + w[m].sum())
            h.SetBinError(b, np.hypot(h.GetBinError(b), np.sqrt((w[m] ** 2).sum())))
    return h


def fractions(h):
    tot = h.Integral()
    return [h.GetBinContent(i) / tot if tot else 0.0 for i in range(1, h.GetNbinsX() + 1)]


def lhe_fractions(path, order, spec_by_var):
    """Unit-area fractions of the LHE-level Study-C histograms (train + test halves, flow folded)."""
    f = ROOT.TFile.Open(path)
    res = {}
    for v in VARS:
        res[v] = {}
        for s in order:
            h = f.Get(f"C/inclusive/{s}_{v}_s0").Clone()
            h.Add(f.Get(f"C/inclusive/{s}_{v}_s1"))
            h = lplot.fold_flow(h)
            nb = spec_by_var[v]["bins"]
            if h.GetNbinsX() != nb:
                h = h.Rebin(h.GetNbinsX() // nb)
            res[v][s] = fractions(h)
    f.Close()
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--input", required=True, help="stage-1 output dir of one year (contains compacted/)")
    ap.add_argument("--config", default="scripts/lhe_topology/configs/vbf_samples_2024.yaml",
                    help="lhe_topology sample-comparison config: reference, legends, colours; xsec_key = stage-1 dataset")
    ap.add_argument("--histograms", default="scripts/lhe_topology/configs/histograms.yaml")
    ap.add_argument("--region", choices=REGIONS, default="all")
    ap.add_argument("--unweighted", action="store_true", help="unit weights instead of wgt_nominal")
    ap.add_argument("--lhe-histograms", default=None, help="lhe_topology histograms.root for the LHE-level fraction table")
    ap.add_argument("--output-dir", default="validation/lhe_topology/vbf_samples_2024_stage1")
    ap.add_argument("--fractions-name", default="fractions", help="basename of the fraction table (.md/.json)")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    hcfg = yaml.safe_load(open(args.histograms))
    specs = {v: hcfg["C"]["vars"][v] for v in VARS}
    ref = cfg["reference"]
    order = [ref] + [s for s in cfg["samples"] if s != ref]
    out = args.output_dir.rstrip("/")
    os.makedirs(out, exist_ok=True)
    lplot.LEVEL_TAG = "Stage-1"
    lo, hi = REGIONS[args.region]

    hists = {v: {} for v in VARS}
    info = {}
    for s in order:
        ds = cfg["samples"][s]["xsec_key"]
        files = sample_files(args.input, ds)
        if not files:
            raise SystemExit(f"{s}: no stage-1 parquet for dataset {ds} under {args.input}")
        cols = set(pq.read_schema(files[0]).names)
        if "lhe_nOutPartons" not in cols:
            raise SystemExit(f"{ds}: no lhe_* columns (stage-1 not run with save_vbf_genmatch)")
        df = pd.concat([pq.read_table(f, columns=COLS).to_pandas() for f in files], ignore_index=True)
        m = (df.dimuon_mass > lo) & (df.dimuon_mass < hi)
        df = df[m]
        w = np.ones(len(df)) if args.unweighted else df.wgt_nominal.to_numpy(float)
        n_gt3 = int((df.lhe_nOutPartons > 3).sum())
        info[s] = dict(dataset=ds, files=len(files), events=int(len(df)), sumw=float(w.sum()),
                       neg_weight_frac=float((w < 0).mean()), events_gt3_partons=n_gt3,
                       mmumu_min=float(df.dimuon_mass.min()), mmumu_max=float(df.dimuon_mass.max()))
        print(f"[{s}] {ds}: {len(files)} files, {len(df)} events, sum w = {w.sum():.4g}, "
              f"m_mumu {info[s]['mmumu_min']:.1f}-{info[s]['mmumu_max']:.1f}, events with > 3 partons: {n_gt3}")
        for v, (x, ww) in fill(df, w).items():
            hists[v][s] = to_th1(f"{s}_{v}", x, ww, specs[v])
        del df

    head = ["LHE partons, stage-1 selected", f"2024, {REGION_LABEL[args.region]}"]
    for v in VARS:
        lplot.overlay(hists[v], cfg["samples"], specs[v], os.path.join(out, "plots", "C", f"{v}_norm"), "norm", head,
                      None, True, cfg.get("ratio_range"))

    res = {"input": os.path.abspath(args.input), "region": args.region,
           "weights": "unit" if args.unweighted else "wgt_nominal", "samples": info,
           "stage1": {v: {s: fractions(hists[v][s]) for s in order} for v in VARS}}
    if args.lhe_histograms:
        res["lhe_histograms"] = os.path.abspath(args.lhe_histograms)
        res["lhe"] = lhe_fractions(args.lhe_histograms, order, specs)
    json.dump(res, open(os.path.join(out, f"{args.fractions_name}.json"), "w"), indent=1)

    with open(os.path.join(out, f"{args.fractions_name}.md"), "w") as f:
        f.write(f"# LHE parton content after the stage-1 selection ({args.region}, {res['weights']})\n\n")
        f.write(f"Input: `{res['input']}`\n\n| sample | dataset | events | sum w | neg. weight frac. | events > 3 partons |\n|---|---|---|---|---|---|\n")
        for s in order:
            i = info[s]
            f.write(f"| {s} | {i['dataset']} | {i['events']} | {i['sumw']:.4g} | {i['neg_weight_frac']:.4f} | {i['events_gt3_partons']} |\n")
        f.write("\nUnit-area fractions per bin. LHE = no selection (lhe_topology Study C, inclusive"
                + (f", `{res['lhe_histograms']}`" if args.lhe_histograms else "") + "); stage-1 = after the stage-1 selection.\n")
        for v in VARS:
            labels = specs[v].get("bin_labels") or [str(int(round(specs[v]["lo"] + 0.5 + i))) for i in range(specs[v]["bins"])]
            f.write(f"\n## {v}\n\n| sample | level | " + " | ".join(labels) + " |\n|---|---|" + "---|" * len(labels) + "\n")
            for s in order:
                for lev in (("lhe", "stage1") if args.lhe_histograms else ("stage1",)):
                    f.write(f"| {s} | {lev} | " + " | ".join(f"{x:.4f}" for x in res[lev][v][s]) + " |\n")
    get_git_state(out)
    print(f"done -> {out}")


if __name__ == "__main__":
    main()
