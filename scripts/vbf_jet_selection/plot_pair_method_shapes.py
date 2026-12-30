#!/usr/bin/env python3
"""
Unit-normalised shape comparison of the VBF tag-jet pair selection methods (m_jj, |dEta_jj|, tag-jet pT and |eta|)
for VBF signal, ggH and the summed background, on stage-1 output written with save_alt_vbf_pairs
(vbf_<method>_{mjj,deta,jet1_*,jet2_*}_nominal). Selections per method (same definitions as compare_pair_methods.py):
  bveto_nj2 : b-veto & njets >= 2            (all pairs; methods differ only when njets >= 3)
  bveto_nj3 : b-veto & njets >= 3            (where the methods can pick different pairs)
  vbfcat    : cut-based VBF category built on that method's pair (m_jj > 400, dEta > 2.5, jet1 pT > 35, b-veto)
Region: h-peak (115 <= m_mumu < 135), MC only. Background = DY (M-105To160 gjj<=300 + VBF filter gjj>300) + TT + ST + EWK
+ VV. Outputs <out>/<sample>_<selection>_<var>.{pdf,png} with a ratio-to-leadpt panel, and shape_summary.csv (mean m_jj,
mean |dEta|, weighted yield and the fraction of the method's pair with m_jj > 400 GeV per method / sample / selection).

How to run (repo root, default pixi env; reads parquet only):
    ./run_in_pixi.sh default python scripts/vbf_jet_selection/plot_pair_method_shapes.py \
        --input <stage1_output>/<year>/compacted --out <plot dir> [--methods leadpt maxmjj ...] [--workers 16]

Example (Nov16 2024 pair-study ntuples, plots for the Nov 19 working-meeting deck):
    ./run_in_pixi.sh default python scripts/vbf_jet_selection/plot_pair_method_shapes.py \
        --input /eos/purdue/store/user/rasharma/hmm/reducedNtuples/copperheadV1clean/Run3_nanoAODv15_FilterEvents_Nov16_VBFPairStudy_Syst_LumiSplit/stage1_output/2024/compacted \
        --out validation/vbf_jet_selection/Nov16_2024_shapes --workers 16
"""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compare_pair_methods import sample_files  # noqa: E402

METHODS = ["leadpt", "maxmjj", "leadpt_maxmjj", "maxdeta", "maxmjj_bothpt30", "maxqvg", "maxqvg_deta25"]
LABEL = {"leadpt": "leading $p_T$ (baseline)", "maxmjj": "max $m_{jj}$", "leadpt_maxmjj": "lead. jet + max-$m_{jj}$ partner",
         "maxdeta": r"max $|\Delta\eta_{jj}|$", "maxmjj_bothpt30": r"max $m_{jj}$, both $p_T>30$",
         "maxqvg": "max QvG sum", "maxqvg_deta25": r"max QvG sum, $|\Delta\eta|>2.5$",
         "maxmjj_deta25": r"max $m_{jj}$, $|\Delta\eta|>2.5$", "maxmjj_opphemi": "max $m_{jj}$, opp. hemispheres",
         "maxmjj_bothpt35": r"max $m_{jj}$, both $p_T>35$"}
GROUPS = {
    "VBF": ["vbf_powheg"],
    "ggH": ["ggh_powhegPS"],
    "Background": ["dyTo2Mu_M-105To160_aMCatNLO", "dy_VBF_filter_aMCatNLO", "ttjets_dl", "ttjets_sl", "st_tw_top", "st_tw_antitop",
                   "st_t_top", "st_t_antitop", "ewk_mmjj_mll_105_160", "ww_2l2nu", "wz_3lnu", "wz_2l2q", "wz_1l1nu2q",
                   "zz_2l2nu", "zz_2l2q", "zz_4l"],
}
VARS = {  # name: (column suffix or callable key, bins, x label, log-y)
    "mjj": (np.linspace(0, 3000, 31), r"$m_{jj}$ [GeV]", True),
    "deta": (np.linspace(0, 9, 37), r"$|\Delta\eta_{jj}|$", False),
    "j1_pt": (np.linspace(25, 425, 41), r"tag jet 1 $p_T$ [GeV]", True),
    "j2_pt": (np.linspace(25, 225, 41), r"tag jet 2 $p_T$ [GeV]", True),
    "j1_abseta": (np.linspace(0, 4.7, 48), r"tag jet 1 $|\eta|$", False),
    "j2_abseta": (np.linspace(0, 4.7, 48), r"tag jet 2 $|\eta|$", False),
}
SELS = {"bveto_nj2": r"b-veto, $N_j\geq2$", "bveto_nj3": r"b-veto, $N_j\geq3$", "vbfcat": "VBF category (per method)"}
DY_GJJ_STITCH = 300.0


def read_file(args):
    f, sample, methods = args
    names = set(pq.read_schema(f).names)
    cols = ["dimuon_mass", "njets_nominal", "nBtagLoose_nominal", "nBtagMedium_nominal", "wgt_nominal"]
    if sample.startswith("dy"):
        cols.append("gjj_mass")
    for m in methods:
        cols += [f"vbf_{m}_{v}_nominal" for v in ("mjj", "deta", "jet1_pt", "jet1_eta", "jet2_pt", "jet2_eta")]
    missing = [c for c in cols if c not in names and c != "gjj_mass"]
    if missing:
        raise RuntimeError(f"{f}: missing {missing[:4]} (stage-1 not run with save_alt_vbf_pairs?)")
    d = pq.read_table(f, columns=[c for c in cols if c in names]).to_pandas()
    m = d.dimuon_mass.to_numpy()
    nj = d.njets_nominal.fillna(0).to_numpy()
    keep = (m >= 115) & (m < 135) & (nj >= 2)
    if sample.startswith("dy"):
        gjj = d.gjj_mass.fillna(-1).to_numpy() if "gjj_mass" in d else np.full(len(d), -1.0)
        keep &= (gjj <= DY_GJJ_STITCH) if sample == "dyTo2Mu_M-105To160_aMCatNLO" else (gjj > DY_GJJ_STITCH)
    return d[keep]


def method_frame(d, m):
    c = lambda v: d[f"vbf_{m}_{v}_nominal"].to_numpy(dtype=float)  # noqa: E731
    o = {"mjj": c("mjj"), "deta": np.abs(c("deta")), "j1_pt": c("jet1_pt"), "j2_pt": c("jet2_pt"),
         "j1_abseta": np.abs(c("jet1_eta")), "j2_abseta": np.abs(c("jet2_eta"))}
    nj = d.njets_nominal.fillna(0).to_numpy()
    bveto = ~((d.nBtagLoose_nominal >= 2) | ((d.nBtagMedium_nominal >= 1) & (nj >= 2))).to_numpy()
    has = np.isfinite(o["mjj"])
    deta_r = np.rint(o["deta"] * 1e4) / 1e4  # = modules/selection.py rounding before the 2.5 cut
    sel = {"bveto_nj2": bveto & has, "bveto_nj3": bveto & has & (nj >= 3),
           "vbfcat": bveto & has & (o["mjj"] > 400) & (deta_r > 2.5) & (o["j1_pt"] > 35)}
    return o, sel


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--input", required=True, help="<stage1_output>/<year>/compacted (or f1_0)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--methods", nargs="*", default=METHODS)
    ap.add_argument("--year-label", default="2024 (13.6 TeV)")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import mplhep as hep
    hep.style.use("CMS")

    data = {}
    with ProcessPoolExecutor(args.workers) as pool:
        for g, samples in GROUPS.items():
            files = {s: sample_files(args.input, s) for s in samples}  # also finds the old DY folder names
            for s in (s for s in samples if not files[s]):
                print(f"WARNING {g}: no files for {s}")
            jobs = [(f, s, args.methods) for s in samples for f in files[s]]
            if not jobs:
                continue
            data[g] = pd.concat(list(pool.map(read_file, jobs, chunksize=8)), ignore_index=True)
            print(f"{g}: {len(data[g])} events (h-peak, njets>=2)", flush=True)

    if not data:
        raise SystemExit(f"no parquet files in {args.input}")
    colors = ["black", "#e42536", "#5790fc", "#f89c20", "#964a8b", "#9c9ca1", "#7a21dd", "#2ca02c", "#a96b59", "#b9ac70"]
    rows = []
    for g, d in data.items():
        w = d.wgt_nominal.fillna(0).to_numpy()
        frames = {m: method_frame(d, m) for m in args.methods}
        for s, slabel in SELS.items():
            for m, (o, sel) in frames.items():
                k = sel[s]
                ws = w[k].sum()
                rows.append({"sample": g, "selection": s, "method": m, "yield": ws,
                             "mean_mjj": np.average(o["mjj"][k], weights=w[k]) if ws else np.nan,
                             "mean_deta": np.average(o["deta"][k], weights=w[k]) if ws else np.nan,
                             "frac_mjj400": w[k & (o["mjj"] > 400)].sum() / ws if ws else np.nan})
            for v, (bins, xlabel, logy) in VARS.items():
                fig, (ax, rx) = plt.subplots(2, 1, figsize=(10, 9), gridspec_kw={"height_ratios": [3, 1]}, sharex=True)
                ref = None
                for i, (m, (o, sel)) in enumerate(frames.items()):
                    k = sel[s]
                    x = np.clip(o[v][k], bins[0], bins[-1] - 1e-6)
                    h, _ = np.histogram(x, bins=bins, weights=w[k])
                    tot = h.sum()
                    h = h / tot if tot > 0 else h
                    if ref is None:
                        ref = h
                    hep.histplot(h, bins, ax=ax, color=colors[i % len(colors)], lw=2.2 if i == 0 else 1.6,
                                 ls="-" if i < 5 else "--", label=LABEL.get(m, m))
                    with np.errstate(divide="ignore", invalid="ignore"):
                        r = np.where(ref > 0, h / ref, np.nan)
                    hep.histplot(r, bins, ax=rx, color=colors[i % len(colors)], lw=1.6, ls="-" if i < 5 else "--")
                ax.set_ylabel("Fraction of events (unit area)")
                rx.text(0.99, 0.92, "last bin: overflow", transform=rx.transAxes, ha="right", va="top", fontsize=12)
                if logy:
                    ax.set_yscale("log")
                    ax.set_ylim(top=ax.get_ylim()[1] * 60)
                else:
                    ax.set_ylim(0, ax.get_ylim()[1] * 1.9)
                ax.legend(fontsize=13, ncol=2, loc="upper right", title=f"{g}, h-peak, {slabel}", title_fontsize=13)
                rx.axhline(1, color="gray", lw=1)
                rx.set_ylim(0, 2)
                rx.set_ylabel("/ leading $p_T$", fontsize=16)
                rx.set_xlabel(xlabel)
                hep.cms.label("Preliminary", data=False, rlabel=args.year_label, ax=ax, fontsize=18, loc=0)
                fig.tight_layout()
                stem = f"{args.out}/{g}_{s}_{v}"
                fig.savefig(stem + ".pdf")
                fig.savefig(stem + ".png", dpi=110)
                plt.close(fig)
    pd.DataFrame(rows).to_csv(f"{args.out}/shape_summary.csv", index=False)
    print(f"wrote {args.out}/shape_summary.csv and {len(data) * len(SELS) * len(VARS)} plots")


if __name__ == "__main__":
    main()
