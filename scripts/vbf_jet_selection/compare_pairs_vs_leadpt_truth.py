#!/usr/bin/env python3
"""
Compare every saved VBF tag-pair method (save_alt_vbf_pairs columns) against the leading-pT pair on VBF signal, with
GEN truth: genq truth, GenJet chain of gen_matching_efficiency.py (exactly 2 GenPart hard-process quarks, quark -> GenJet of a selected
reco jet, dR < 0.4). A pair is "correct" when both of its jets are the two VBF-quark jets.
Base selection: b-veto (reject nBtagLoose >= 2 or nBtagMedium >= 1) & njets >= 2. Unweighted, no mass window.
For each method:
  - all base events: correct-pair fraction, and pass / correct / purity after mjj > 400, |dEta| > 2.5, both
    (cuts on each method's own pair; a method with no qualifying pair fails the cuts)
  - events where the method's pair differs from leadpt: counts, truth split (lead vs alt, win/loss), cut pass + purity,
    and leadpt-vs-method shape plots (tag-jet pT/eta/|eta|, mjj, |dEta|, |dPhi|, pT_jj, pT balance, jet indices)
Outputs in --out: summary_all.csv, summary_differ.csv, summary.md, <method>/nonmatch_<var>.{png,pdf}.

How to run (repo root, default pixi env):
    ./run_in_pixi.sh default python scripts/vbf_jet_selection/compare_pairs_vs_leadpt_truth.py \
        [--input "<parquet glob>"] [--out <dir>] [--methods maxmjj maxdeta ...] [--no-plots]

Example (Nov16 2024 pair-study signal ntuples, all methods):
    ./run_in_pixi.sh default python scripts/vbf_jet_selection/compare_pairs_vs_leadpt_truth.py \
        --out validation/vbf_jet_selection/Nov17_2024_pairs_vs_leadpt_truth
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

DEFAULT_INPUT = (
    "/eos/purdue/store/user/rasharma/hmm/reducedNtuples/copperheadV1clean/"
    "Run3_nanoAODv15_FilterEvents_Nov16_VBFPairStudy_Signal_LumiSplit/"
    "stage1_output/2024/f1_0/vbf_powheg/0/*.parquet"
)
ALL_METHODS = ["maxmjj", "leadpt_maxmjj", "maxdeta", "maxmjj_opphemi", "maxmjj_bothpt30", "maxmjj_bothpt35",
               "maxmjj_deta25", "maxqvg", "maxqvg_deta25"]
LABEL = {"leadpt": "leading p_{T} pair", "maxmjj": "max m_{jj}", "leadpt_maxmjj": "lead jet + max-m_{jj} partner",
         "maxdeta": "max |#Delta#eta|", "maxmjj_opphemi": "max m_{jj}, opp. hemispheres",
         "maxmjj_bothpt30": "max m_{jj}, both p_{T}>30", "maxmjj_bothpt35": "max m_{jj}, both p_{T}>35",
         "maxmjj_deta25": "max m_{jj}, |#Delta#eta|>2.5", "maxqvg": "max QvG sum",
         "maxqvg_deta25": "max QvG sum, |#Delta#eta|>2.5"}
PAIR_COLS = ("jet1_pt", "jet1_eta", "jet1_phi", "jet2_pt", "jet2_eta", "jet2_phi", "mjj", "deta", "jet1_idx", "jet2_idx")
CUTS = {
    "mjj400": lambda p: p["mjj"] > 400,
    "deta25": lambda p: p["deta"] > 2.5,
    "mjj400_deta25": lambda p: (p["mjj"] > 400) & (p["deta"] > 2.5),
}
# var: (nbins, lo, hi, x-title, logy)
PLOT_VARS = {
    "j1_pt": (40, 25, 425, "leading tag-jet p_{T} [GeV]", True),
    "j2_pt": (40, 25, 225, "subleading tag-jet p_{T} [GeV]", True),
    "j1_eta": (47, -4.7, 4.7, "leading tag-jet #eta", False),
    "j2_eta": (47, -4.7, 4.7, "subleading tag-jet #eta", False),
    "j1_abseta": (47, 0, 4.7, "leading tag-jet |#eta|", False),
    "j2_abseta": (47, 0, 4.7, "subleading tag-jet |#eta|", False),
    "mjj": (40, 0, 3000, "m_{jj} [GeV]", True),
    "deta": (36, 0, 9, "|#Delta#eta_{jj}|", False),
    "dphi": (32, 0, 3.2, "|#Delta#phi_{jj}|", False),
    "ptjj": (40, 0, 400, "p_{T}^{jj} [GeV]", True),
    "pt_balance": (20, 0, 1, "p_{T}^{j2} / p_{T}^{j1}", False),
    "j1_idx": (8, -0.5, 7.5, "leading tag-jet index (p_{T} order)", True),
    "j2_idx": (8, -0.5, 7.5, "subleading tag-jet index (p_{T} order)", True),
}


def frac(n, d):
    return n / d if d else np.nan


def load(paths, methods):
    cols = ["njets_nominal", "nBtagLoose_nominal", "nBtagMedium_nominal", "vbf_ngenq_quarks"]
    cols += [f"vbf_genq{i}_{f}" for i in range(1, 5) for f in ("pdgId", "jetidx_gen")]
    for m in ["leadpt", *methods]:
        cols += [f"vbf_{m}_{c}_nominal" for c in PAIR_COLS]
    t = ds.dataset(paths, format="parquet").to_table(columns=cols)
    return {c: t.column(c).to_numpy(zero_copy_only=False).astype(float) for c in cols}


def pair(d, m, mask):
    """Pair kinematics for method m on events in mask; NaN where the method has no pair."""
    g = {c: d[f"vbf_{m}_{c}_nominal"][mask] for c in PAIR_COLS}
    dphi = np.abs((g["jet1_phi"] - g["jet2_phi"] + np.pi) % (2 * np.pi) - np.pi)
    ptjj = np.hypot(g["jet1_pt"] * np.cos(g["jet1_phi"]) + g["jet2_pt"] * np.cos(g["jet2_phi"]),
                    g["jet1_pt"] * np.sin(g["jet1_phi"]) + g["jet2_pt"] * np.sin(g["jet2_phi"]))
    with np.errstate(invalid="ignore", divide="ignore"):
        bal = g["jet2_pt"] / g["jet1_pt"]
    i1 = np.nan_to_num(g["jet1_idx"], nan=-1).astype(int)
    i2 = np.nan_to_num(g["jet2_idx"], nan=-1).astype(int)
    return {"mjj": g["mjj"], "deta": np.abs(g["deta"]), "i1": i1, "i2": i2, "has": (i1 >= 0) & (i2 >= 0) & (i1 != i2),
            "j1_pt": g["jet1_pt"], "j2_pt": g["jet2_pt"], "j1_eta": g["jet1_eta"], "j2_eta": g["jet2_eta"],
            "j1_abseta": np.abs(g["jet1_eta"]), "j2_abseta": np.abs(g["jet2_eta"]), "dphi": dphi, "ptjj": ptjj,
            "pt_balance": bal, "j1_idx": g["jet1_idx"], "j2_idx": g["jet2_idx"]}


def n_true(p, qjet):
    t1 = (p["i1"] >= 0) & (p["i1"][:, None] == qjet).any(axis=1)
    t2 = (p["i2"] >= 0) & (p["i2"][:, None] == qjet).any(axis=1)
    return t1.astype(int) + t2.astype(int)


def plot_method(m, P, nc, out):
    import ROOT
    ROOT.gROOT.SetBatch(True)
    ROOT.gStyle.SetOptStat(0)
    ROOT.TH1.AddDirectory(False)
    os.makedirs(out, exist_ok=True)
    style = {"leadpt": ROOT.kBlue + 1, m: ROOT.kRed + 1}
    n_nc = int(nc.sum())
    for var, (nb, lo, hi, xt, logy) in PLOT_VARS.items():
        hs = {}
        for tag in ("leadpt", m):
            x = P[tag][var][nc]
            x = np.clip(x[np.isfinite(x)], lo, hi - 1e-6 * (hi - lo))  # fold under/overflow into edge bins
            h = ROOT.TH1D(f"h_{m}_{var}_{tag}", f";{xt};Events", nb, lo, hi)
            if len(x):
                h.FillN(len(x), x.astype("f8"), np.ones(len(x)))
            h.SetLineColor(style[tag])
            h.SetLineWidth(2)
            hs[tag] = h
        c = ROOT.TCanvas(f"c_{m}_{var}", "", 800, 800)
        top, bot = ROOT.TPad("top", "", 0, 0.3, 1, 1), ROOT.TPad("bot", "", 0, 0, 1, 0.3)
        top.SetBottomMargin(0.02)
        bot.SetTopMargin(0.03)
        bot.SetBottomMargin(0.32)
        for pad in (top, bot):
            pad.SetLeftMargin(0.13)
            pad.Draw()
        top.cd()
        top.SetLogy(logy)
        ymax = max(h.GetMaximum() for h in hs.values())
        hs["leadpt"].SetMaximum(ymax * (30 if logy else 1.4))
        hs["leadpt"].SetMinimum(0.5 if logy else 0)
        hs["leadpt"].GetXaxis().SetLabelSize(0)
        hs["leadpt"].Draw("HIST")
        hs[m].Draw("HIST SAME")
        leg = ROOT.TLegend(0.50, 0.75, 0.88, 0.88)
        leg.SetBorderSize(0)
        leg.SetFillStyle(0)
        leg.SetTextSize(0.04)
        for tag in ("leadpt", m):
            leg.AddEntry(hs[tag], LABEL[tag], "l")
        leg.Draw()
        lat = ROOT.TLatex()
        lat.SetNDC()
        lat.SetTextSize(0.035)
        lat.DrawLatex(0.13, 0.92, f"VBF signal 2024, b-veto, N_{{jet}} #geq 2, pairs differ ({n_nc} evts)")
        bot.cd()
        r = hs[m].Clone(f"r_{m}_{var}")
        r.Divide(hs["leadpt"])
        r.SetTitle(f";{xt};method / lead p_{{T}}")
        r.SetMinimum(0)
        r.SetMaximum(min(max(2.0, 1.2 * r.GetMaximum()), 10.0))
        for ax, s in ((r.GetXaxis(), 0.12), (r.GetYaxis(), 0.10)):
            ax.SetLabelSize(s)
            ax.SetTitleSize(s)
        r.GetYaxis().SetTitleOffset(0.45)
        r.GetYaxis().SetNdivisions(505)
        r.Draw("HIST")
        line = ROOT.TLine(lo, 1, hi, 1)
        line.SetLineStyle(2)
        line.Draw()
        for ext in ("png", "pdf"):
            c.SaveAs(os.path.join(out, f"nonmatch_{var}.{ext}"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default=DEFAULT_INPUT, help="parquet glob")
    ap.add_argument("--out", default="validation/vbf_jet_selection/Nov17_2024_pairs_vs_leadpt_truth")
    ap.add_argument("--methods", nargs="+", default=ALL_METHODS)
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    paths = sorted(glob.glob(args.input))
    if not paths:
        raise SystemExit(f"No parquet files match {args.input}")
    d = load(paths, args.methods)
    nj = np.nan_to_num(d["njets_nominal"])
    base = ~((d["nBtagLoose_nominal"] >= 2) | (d["nBtagMedium_nominal"] >= 1)) & (nj >= 2)
    n_base = int(base.sum())

    pdg = np.stack([np.nan_to_num(d[f"vbf_genq{i}_pdgId"][base]) for i in range(1, 5)], axis=1)
    qall = np.stack([np.nan_to_num(d[f"vbf_genq{i}_jetidx_gen"][base], nan=-1) for i in range(1, 5)], axis=1).astype(int)
    is_q = np.isin(np.abs(pdg), [1, 2, 3, 4, 5])
    two_q = (np.nan_to_num(d["vbf_ngenq_quarks"][base]) == 2) & (is_q.sum(axis=1) == 2)
    qjet = np.take_along_axis(qall, np.argsort(~is_q, axis=1, kind="stable")[:, :2], axis=1)
    matchable = two_q & (qjet >= 0).all(axis=1) & (qjet[:, 0] != qjet[:, 1])
    n2q = int(two_q.sum())
    print(f"{len(paths)} files; base (b-veto & njets>=2): {n_base}; exactly 2 VBF quarks: {n2q}; "
          f"both quarks matched to distinct selected jets (ceiling): {frac(int(matchable.sum()), n2q):.2%}")

    P = {m: pair(d, m, base) for m in ["leadpt", *args.methods]}
    T = {m: n_true(P[m], qjet) for m in P}
    passes = {m: {c: np.nan_to_num(f(P[m]), nan=0).astype(bool) & P[m]["has"] for c, f in CUTS.items()} for m in P}

    rows_all, rows_diff = [], []
    for m in ["leadpt", *args.methods]:
        r = {"method": m, "n_base": n_base, "no_pair": int((~P[m]["has"]).sum()),
             "correct_frac": frac(int((two_q & (T[m] == 2)).sum()), n2q)}
        for c in CUTS:
            p2 = passes[m][c] & two_q
            r[f"{c}_pass"] = frac(int(passes[m][c].sum()), n_base)
            r[f"{c}_ncorrect"] = int((p2 & (T[m] == 2)).sum())
            r[f"{c}_nwrong"] = int((p2 & (T[m] < 2)).sum())
            r[f"{c}_purity"] = frac(r[f"{c}_ncorrect"], int(p2.sum()))
        rows_all.append(r)
        if m == "leadpt":
            continue

        L = P["leadpt"]
        same = P[m]["has"] & (((L["i1"] == P[m]["i1"]) & (L["i2"] == P[m]["i2"]))
                              | ((L["i1"] == P[m]["i2"]) & (L["i2"] == P[m]["i1"])))
        diff = ~same
        dp = diff & P[m]["has"]  # differs and the method has a pair
        d2 = dp & two_q
        nd2 = int(d2.sum())
        r = {"method": m, "n_differ": int(diff.sum()), "differ_frac": frac(int(diff.sum()), n_base),
             "differ_no_pair": int((diff & ~P[m]["has"]).sum()), "differ_with_pair": int(dp.sum()), "differ_2q": nd2}
        for k, lab in ((2, "both"), (1, "one"), (0, "none")):
            r[f"lead_{lab}"] = frac(int((d2 & (T["leadpt"] == k)).sum()), nd2)
            r[f"alt_{lab}"] = frac(int((d2 & (T[m] == k)).sum()), nd2)
        r["lead_wins"] = frac(int((d2 & (T["leadpt"] == 2) & (T[m] < 2)).sum()), nd2)
        r["alt_wins"] = frac(int((d2 & (T[m] == 2) & (T["leadpt"] < 2)).sum()), nd2)
        for c in CUTS:
            for tag, key in (("leadpt", "lead"), (m, "alt")):
                pm = passes[tag][c] & dp
                p2 = pm & two_q
                r[f"{c}_{key}_pass"] = frac(int(pm.sum()), int(dp.sum()))
                r[f"{c}_{key}_purity"] = frac(int((p2 & (T[tag] == 2)).sum()), int(p2.sum()))
                r[f"{c}_{key}_one"] = frac(int((p2 & (T[tag] == 1)).sum()), int(p2.sum()))
                r[f"{c}_{key}_none"] = frac(int((p2 & (T[tag] == 0)).sum()), int(p2.sum()))
            only_alt = passes[m][c] & ~passes["leadpt"][c] & d2
            r[f"{c}_onlyalt_purity"] = frac(int((only_alt & (T[m] == 2)).sum()), int(only_alt.sum()))
        rows_diff.append(r)
        if not args.no_plots:
            plot_method(m, P, dp, os.path.join(args.out, m))

    A, D = pd.DataFrame(rows_all), pd.DataFrame(rows_diff)
    A.to_csv(os.path.join(args.out, "summary_all.csv"), index=False)
    D.to_csv(os.path.join(args.out, "summary_differ.csv"), index=False)

    pc = lambda x: f"{100 * x:.1f}%"  # noqa: E731
    lines = [f"# VBF pair methods vs leading-pT pair (truth = 2 GenPart VBF quarks via GenJet, dR<0.4)\n",
             f"Input: `{args.input}`  ", f"Base: b-veto & njets>=2 = {n_base} events, {n2q} with exactly 2 VBF quarks; "
             f"matching ceiling {pc(frac(int(matchable.sum()), n2q))}. Unweighted, no mass window.\n",
             "## All base events (cut on each method's own pair; no pair = fail)\n",
             "| method | correct pair | no pair | mjj>400 pass | purity | deta>2.5 pass | purity | both pass | "
             "purity | correct pairs (both) | wrong pairs (both) |", "|" + "---|" * 11]
    for _, r in A.iterrows():
        lines.append(f"| {r.method} | {pc(r.correct_frac)} | {r.no_pair} | {pc(r.mjj400_pass)} | {pc(r.mjj400_purity)} | "
                     f"{pc(r.deta25_pass)} | {pc(r.deta25_purity)} | {pc(r.mjj400_deta25_pass)} | "
                     f"{pc(r.mjj400_deta25_purity)} | {r.mjj400_deta25_ncorrect} | {r.mjj400_deta25_nwrong} |")
    lines += ["\n## Events where the method's pair differs from leadpt\n",
              "| method | differ | of which no pair | correct lead / alt | lead wins / alt wins | "
              "mjj>400 pass lead / alt | purity lead / alt | both cuts pass lead / alt | purity lead / alt | "
              "purity, only alt passes both |", "|" + "---|" * 10]
    for _, r in D.iterrows():
        lines.append(f"| {r.method} | {r.n_differ} ({pc(r.differ_frac)}) | {r.differ_no_pair} | "
                     f"{pc(r.lead_both)} / {pc(r.alt_both)} | {pc(r.lead_wins)} / {pc(r.alt_wins)} | "
                     f"{pc(r.mjj400_lead_pass)} / {pc(r.mjj400_alt_pass)} | {pc(r.mjj400_lead_purity)} / "
                     f"{pc(r.mjj400_alt_purity)} | {pc(r.mjj400_deta25_lead_pass)} / {pc(r.mjj400_deta25_alt_pass)} | "
                     f"{pc(r.mjj400_deta25_lead_purity)} / {pc(r.mjj400_deta25_alt_purity)} | "
                     f"{pc(r.mjj400_deta25_onlyalt_purity)} |")
    md = "\n".join(lines) + "\n"
    with open(os.path.join(args.out, "summary.md"), "w") as f:
        f.write(md)
    print(md)
    print(f"Wrote {args.out}/summary_{{all,differ}}.csv, summary.md" + ("" if args.no_plots else ", <method>/nonmatch_*"))


if __name__ == "__main__":
    main()
