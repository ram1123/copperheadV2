#!/usr/bin/env python3
"""
"When the pairs differ" table (Nov 19 report, scripts/vbf_jet_selection/compare_pairs_vs_leadpt_truth.py) for the
leading-pT vs max-m_jj VBF pairs, with several truth definitions, on stage-1 output written with save_vbf_genmatch:
  genjet   each pair jet has a GenJet (Jet_genJetIdx >= 0)                                     [all events]
  lhe_qg   each pair jet has an outgoing LHE quark or gluon within dR < --dr, two different partons [all events]
  vbfq     the two LHE VBF quarks, stage-1 closest-jet one-to-one dR < 0.4 (reco chain)          [2-quark events]
  genq     Nov 19 truth: 2 GenPart hard-process quarks -> GenJet of a selected jet, dR < 0.4   [2-quark events]
Same recipe as Nov 19: b-veto (nBtagLoose < 2 and nBtagMedium == 0) and njets >= 2; events where the two pairs differ;
cuts on each pair's own m_jj > 400, |dEta| > 2.5, both (no jet1 pT cut); pass = fraction of the differing events;
correct / one / none = fraction of the passing events in the truth's population. Unweighted, all m_mumu by default.
Writes pairs_differ.csv, pairs_differ.md and frame_pairs_differ.tex to
validation/vbf_genmatch/<label>/pairs_differ_<sample>_<region>_dr<dR>[_weighted]/.

How to run (repo root, default pixi env):
    ./run_in_pixi.sh default python scripts/vbf_genmatch/pairs_differ_table.py --input <stage1_output>/<year> \
        --label <label> [--sample vbf_powheg] [--region all|h-peak|z-peak] [--dr 0.4] [--weighted]

Example (Dec14 2024 signal production, Nov 19 conventions):
    ./run_in_pixi.sh default python scripts/vbf_genmatch/pairs_differ_table.py \
        --input /work/projects/hmm/shar1172/hmm_ntuples/copperheadV1clean/Run3_nanoAODv15_FilterEvents_Dec14_VBFGenMatch_Signal/stage1_output/2024 \
        --label Dec14_2024_signal
"""
import argparse
import os

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from scripts.vbf_genmatch.genmatch_study import REGIONS, sample_files
from scripts.vbf_genmatch.pair_truth_simple import N_LHE, n_matched

METHODS = ("leadpt", "maxmjj")
CUTS = {"none": lambda p: np.ones(len(p["mjj"]), bool), "mjj400": lambda p: p["mjj"] > 400,
        "deta25": lambda p: p["deta"] > 2.5, "both": lambda p: (p["mjj"] > 400) & (p["deta"] > 2.5)}
TRUTHS = ("genjet", "lhe_qg", "vbfq", "genq")


def columns():
    cols = ["dimuon_mass", "wgt_nominal", "njets_nominal", "nBtagLoose_nominal", "nBtagMedium_nominal",
            "vbfq_category", "vbfq1_jetidx_reco_dr_nominal", "vbfq2_jetidx_reco_dr_nominal", "vbf_ngenq_quarks"]
    cols += [f"vbf_{m}_{f}_nominal" for m in METHODS for f in ("jet1_idx", "jet2_idx", "mjj", "deta", "jet1_eta",
                                                              "jet1_phi", "jet2_eta", "jet2_phi",
                                                              "jet1_hasMatchedGenJet", "jet2_hasMatchedGenJet")]
    cols += [f"lhe_out{i}_{f}" for i in range(1, N_LHE + 1) for f in ("eta", "phi")]
    cols += [f"vbf_genq{i}_{f}" for i in range(1, 5) for f in ("pdgId", "jetidx_gen")]
    return cols


def num(df, c, fill=np.nan):
    return df[c].astype(float).fillna(fill).to_numpy()


def n_idx(i1, i2, qjet):
    """number of pair jets (indices i1, i2) that are truth jets (qjet: (N, 2) indices, -1 = none)."""
    t = lambda i: (i >= 0) & (i[:, None] == qjet).any(axis=1)  # noqa: E731
    return t(i1).astype(int) + t(i2).astype(int)


def truths(df, p, dr_max):
    """{truth: (n_true per event, population mask)} for one pair p."""
    lhe_eta = np.stack([num(df, f"lhe_out{i}_eta") for i in range(1, N_LHE + 1)], axis=1)
    lhe_phi = np.stack([num(df, f"lhe_out{i}_phi") for i in range(1, N_LHE + 1)], axis=1)
    n_any, both = n_matched(p["eta"], p["phi"], lhe_eta, lhe_phi, dr_max)
    cat = num(df, "vbfq_category", -1).astype(int)
    vq = np.stack([num(df, f"vbfq{q}_jetidx_reco_dr_nominal", -1) for q in (1, 2)], axis=1).astype(int)
    # Nov 19 truth (compare_pairs_vs_leadpt_truth.py): first two GenPart quarks, exactly 2 quarks in the event
    pdg = np.stack([num(df, f"vbf_genq{i}_pdgId", 0) for i in range(1, 5)], axis=1)
    gq = np.stack([num(df, f"vbf_genq{i}_jetidx_gen", -1) for i in range(1, 5)], axis=1).astype(int)
    is_q = np.isin(np.abs(pdg), [1, 2, 3, 4, 5])
    two_gq = (num(df, "vbf_ngenq_quarks", 0) == 2) & (is_q.sum(axis=1) == 2)
    gqjet = np.take_along_axis(gq, np.argsort(~is_q, axis=1, kind="stable")[:, :2], axis=1)
    every = np.ones(len(df), bool)
    return {"genjet": (p["g1"].astype(int) + p["g2"].astype(int), every),
            "lhe_qg": (np.where(both, 2, np.minimum(n_any, 1)), every),
            "vbfq": (n_idx(p["i1"], p["i2"], vq), np.isin(cat, (1, 2))),
            "genq": (n_idx(p["i1"], p["i2"], gqjet), two_gq)}


def pair(df, m):
    c = lambda f: f"vbf_{m}_{f}_nominal"  # noqa: E731
    i1, i2 = num(df, c("jet1_idx"), -1).astype(int), num(df, c("jet2_idx"), -1).astype(int)
    return {"i1": i1, "i2": i2, "has": (i1 >= 0) & (i2 >= 0) & (i1 != i2),
            "mjj": num(df, c("mjj"), 0), "deta": np.abs(num(df, c("deta"), 0)),
            "eta": np.stack([num(df, c("jet1_eta")), num(df, c("jet2_eta"))], axis=1),
            "phi": np.stack([num(df, c("jet1_phi")), num(df, c("jet2_phi"))], axis=1),
            "g1": df[c("jet1_hasMatchedGenJet")].fillna(False).astype(bool).to_numpy(),
            "g2": df[c("jet2_hasMatchedGenJet")].fillna(False).astype(bool).to_numpy()}


def wsum(w, m):
    return float(w[m].sum())


def frac(w, num_, den):
    d = wsum(w, den)
    return wsum(w, den & num_) / d if d else np.nan


def differ_rows(w, differ, P, T, truths):
    """rows/res for every truth x cut x pair: pass (of the differing events), correct / one / none (of the passing
    events in the truth's population). P[m]: dict with mjj, deta; T[m][truth]: (n true jets, population mask)."""
    res, rows = {}, []
    for t in truths:
        for c, cut in CUTS.items():
            for m in METHODS:
                n, pop = T[m][t]
                passing = differ & cut(P[m])
                den = passing & pop
                r = {"truth": t, "cut": c, "pair": m, "pass": frac(w, passing, differ),
                     "correct": frac(w, n == 2, den), "one": frac(w, n == 1, den), "none": frac(w, n == 0, den),
                     "n_pass": int(passing.sum()), "n_pop": int(den.sum())}
                res[(t, c, m)] = r
                rows.append(r)
    return res, pd.DataFrame(rows)


def pct(x):
    return "100\\%" if x == 1 else f"{100 * x:.1f}\\%"


def write_frame(res, path, title, intro, panels, foot, comments=()):
    """beamer frame, Nov 19 layout: one pass/correct/one/none table per (truth, heading) panel, side by side."""
    cut_lab = {"none": "none", "mjj400": "$m_{jj}>400$", "deta25": "$|\\Delta\\eta|>2.5$", "both": "both"}
    pair_lab = {"leadpt": "leading", "maxmjj": "max-$m_{jj}$"}

    def table(truth):
        rows = ["\\begin{tabular}{@{}llrrrr@{}}", "\\toprule",
                "cut (own pair) & pair & pass & correct & one jet & none \\\\"]
        for c in CUTS:
            rows.append("\\midrule")
            for m in METHODS:
                r = res[(truth, c, m)]
                corr = pct(r["correct"])
                corr = f"\\textbf{{{corr}}}" if m == "leadpt" else corr
                rows.append(f"{cut_lab[c] if m == 'leadpt' else ''} & {pair_lab[m]} & {pct(r['pass'])} & {corr} & "
                            f"{pct(r['one'])} & {pct(r['none'])} \\\\")
        return rows + ["\\bottomrule", "\\end{tabular}"]

    cols = []
    for truth, heading in panels:
        cols += [f"\\begin{{column}}{{{0.98 / len(panels):.2f}\\textwidth}}\\centering", f"{heading}\\\\[2pt]",
                 "\\setlength{\\tabcolsep}{3pt}", "\\resizebox{\\linewidth}{!}{%", *table(truth), "}", "\\end{column}"]
    lines = [*comments, "\\begin{frame}{" + title + "}", "\\scriptsize", *intro,
             "\\begin{columns}[T,onlytextwidth]", *cols, "\\end{columns}",
             "\\par\\smallskip\\raggedright\\tiny", foot, "\\end{frame}"]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


INTRO_DEF = ("``correct'' $=$ both pair jets matched; ``one jet'' $=$ only one. pass: of all differing events; "
             "correct/one/none: of the passing events.\\\\[3pt]")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", required=True, help="stage1_output/<year> directory")
    p.add_argument("--label", required=True)
    p.add_argument("--sample", default="vbf_powheg")
    p.add_argument("--region", default="all", choices=list(REGIONS), help="m_mumu window (default all, as Nov 19)")
    p.add_argument("--dr", type=float, default=0.4, help="dR threshold for the LHE q/g match (default 0.4)")
    p.add_argument("--weighted", action="store_true", help="wgt_nominal instead of event counts (Nov 19: unweighted)")
    args = p.parse_args()

    files = sample_files(args.input, args.sample)
    if not files:
        raise SystemExit(f"no files for {args.sample} under {args.input}")
    lo, hi = REGIONS[args.region]
    parts = []
    for f in files:
        d = pq.read_table(f, columns=columns()).to_pandas()
        parts.append(d[(d.dimuon_mass >= lo) & (d.dimuon_mass < hi)])
    df = pd.concat(parts, ignore_index=True)
    w = df.wgt_nominal.to_numpy(float) if args.weighted else np.ones(len(df))

    nj = num(df, "njets_nominal", 0)
    base = ~((num(df, "nBtagLoose_nominal", 0) >= 2) | (num(df, "nBtagMedium_nominal", 0) >= 1)) & (nj >= 2)
    P = {m: pair(df, m) for m in METHODS}
    L, A = P["leadpt"], P["maxmjj"]
    same = A["has"] & (((L["i1"] == A["i1"]) & (L["i2"] == A["i2"])) | ((L["i1"] == A["i2"]) & (L["i2"] == A["i1"])))
    differ = base & ~same & A["has"] & L["has"]
    T = {m: truths(df, P[m], args.dr) for m in METHODS}

    res, out = differ_rows(w, differ, P, T, TRUTHS)
    year = os.path.basename(args.input.rstrip("/"))
    head = {"year": year, "n_base": int(base.sum()), "n_differ": int(differ.sum()),
            "differ_frac": wsum(w, differ) / wsum(w, base),
            "n_differ_2q_lhe": int((differ & np.isin(num(df, "vbfq_category", -1), (1, 2))).sum()),
            "sample_tex": {"vbf_powheg": "Powheg+Py8", "vbf_powheg_herwig": "Powheg+Hw7",
                           "vbf_aMCatNLO": "aMC@NLO"}.get(args.sample, args.sample.replace("_", "\\_")),
            "window": f"${lo:g}<m_{{\\mu\\mu}}<{hi:g}$\\,GeV" if np.isfinite(lo) else "no $m_{\\mu\\mu}$ window"}

    dr_tag = f"{args.dr:g}".replace(".", "p")
    odir = (f"validation/vbf_genmatch/{args.label}/pairs_differ_{args.sample}_{args.region}_dr{dr_tag}"
            + ("_weighted" if args.weighted else ""))
    os.makedirs(odir, exist_ok=True)
    out.to_csv(f"{odir}/pairs_differ.csv", index=False)
    summary = (f"{args.sample} {year}: base (b-veto, njets>=2) {head['n_base']}, pairs differ {head['n_differ']} "
               f"({head['differ_frac']:.1%}), of which LHE 2-quark {head['n_differ_2q_lhe']}")
    with open(f"{odir}/pairs_differ.md", "w") as f:
        f.write(f"# When the pairs differ ({args.label}, {args.sample}, {args.region}, LHE dR < {args.dr}, "
                f"{'wgt_nominal' if args.weighted else 'unweighted'})\n\n{summary}\n\n")
        f.write(out.round(4).to_markdown(index=False))
    dr = f"{args.dr:g}"
    wlab = "\\texttt{wgt\\_nominal}" if args.weighted else "unweighted"
    nfmt = f"{head['n_differ']:,}".replace(",", "\\,")
    write_frame(
        res, f"{odir}/frame_pairs_differ.tex",
        title="When the Pairs Differ: Leading-$p_T$ vs Max-$m_{jj}$ (" + year + ", VBF signal)",
        intro=[f"b-veto, $N_j\\geq2$: the pairs differ in \\textbf{{{nfmt} events ({100 * head['differ_frac']:.1f}\\%)}}.",
               INTRO_DEF],
        panels=[("genjet", "\\textbf{1.} Each jet has a GEN jet (\\texttt{Jet\\_genJetIdx})"),
                ("lhe_qg", f"\\textbf{{2.}} Each jet has an LHE $q$ or $g$ within $\\Delta R<{dr}$")],
        foot=(f"{head['sample_tex']} {year}, {wlab}, {head['window']}, "
              "selected reco jets; cuts on each pair's own $m_{jj}$, $|\\Delta\\eta_{jj}|$ (no $p_T^{j1}$ cut). "
              "Both definitions use all events (no $qq$ requirement); two different partons in 2."),
        comments=[f"% Source: {odir}/pairs_differ.csv (worktree copperhead_vbfGenMatch),",
                  f"%   scripts/vbf_genmatch/pairs_differ_table.py --input {args.input} --label {args.label} --sample "
                  f"{args.sample} --region {args.region} --dr {dr}{' --weighted' if args.weighted else ''}",
                  f"% Nov 19 truth (GenPart quarks via GenJet) on the same events: leading / max-mjj correct "
                  f"{pct(res[('genq', 'none', 'leadpt')]['correct'])} / {pct(res[('genq', 'none', 'maxmjj')]['correct'])}"])
    print(summary)
    print(out.round(3).to_string(index=False))
    print(f"wrote {odir}/pairs_differ.csv, pairs_differ.md, frame_pairs_differ.tex")


if __name__ == "__main__":
    main()
