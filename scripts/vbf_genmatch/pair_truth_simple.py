#!/usr/bin/env python3
"""
Two simple truth definitions for the VBF tag-jet pair, for the leading-pT and max-m_jj pairs (reco jets, nominal),
on stage-1 output written with save_vbf_genmatch (docs/vbf_genmatch.md):
  genJetIdx   both pair jets have a GenJet (Jet_genJetIdx >= 0): any GenJet, no parton information
  lhe_qg      both pair jets have an outgoing LHE quark or gluon within dR < --dr (default 0.4, as the Nov 19 report),
              two different partons
Reference columns: vbfq = the two VBF quarks only (2-quark events, vbfq_category 1-2), at --dr and at 0.4; the 0.4
column closes against pair_truth.csv of genmatch_study.py (stage-1 one-to-one dr matching).
Selections: b-veto + njets >= 2, and the method's own cut-based VBF category; weights wgt_nominal (signed) unless
--unweighted. Writes pair_truth_simple.{csv,md} and the beamer frame frame_gen_matching_algorithm.tex to
validation/vbf_genmatch/<label>/<region>_pair_simple_dr<dR, e.g. 0p4>/.

How to run (repo root, default pixi env):
    ./run_in_pixi.sh default python scripts/vbf_genmatch/pair_truth_simple.py --input <stage1_output>/<year> \
        --label <label> [--region h-peak|z-peak|all] [--dr 0.4] [--samples ...] [--unweighted]

Example (Dec14 2024 signal production):
    ./run_in_pixi.sh default python scripts/vbf_genmatch/pair_truth_simple.py \
        --input /work/projects/hmm/shar1172/hmm_ntuples/copperheadV1clean/Run3_nanoAODv15_FilterEvents_Dec14_VBFGenMatch_Signal/stage1_output/2024 \
        --label Dec14_2024_signal --region h-peak
"""
import argparse
import os
from decimal import ROUND_HALF_UP, Decimal

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from scripts.vbf_genmatch.genmatch_study import REGIONS, bveto, sample_files, vbf_cut

N_LHE = 3  # lhe_out1..3 stored by stage-1 (N_OUT in src/vbf_genmatch.py)
PAIRS = {  # method: (jet eta/phi prefix per pair jet, GenJet flag columns, (mjj, deta, jet1 pT) for the VBF cut)
    "leadpt": (("jet1_{}_nominal", "jet2_{}_nominal"),
               ("jet1_hasMatchedGenJet_nominal", "jet2_hasMatchedGenJet_nominal"),
               ("jj_mass_nominal", "jj_dEta_nominal", "jet1_pt_nominal")),
    "maxmjj": (("vbf_maxmjj_jet1_{}_nominal", "vbf_maxmjj_jet2_{}_nominal"),
               ("vbf_maxmjj_jet1_hasMatchedGenJet_nominal", "vbf_maxmjj_jet2_hasMatchedGenJet_nominal"),
               ("vbf_maxmjj_mjj_nominal", "vbf_maxmjj_deta_nominal", "vbf_maxmjj_jet1_pt_nominal")),
}
EVT = ["dimuon_mass", "wgt_nominal", "njets_nominal", "nBtagLoose_nominal", "nBtagMedium_nominal", "vbfq_category"]


def columns():
    cols = list(EVT)
    for jets, gen, cut in PAIRS.values():
        cols += [j.format(f) for j in jets for f in ("eta", "phi")] + list(gen) + list(cut)
    cols += [f"lhe_out{i}_{f}" for i in range(1, N_LHE + 1) for f in ("eta", "phi")]
    cols += [f"vbfq{i}_{f}" for i in (1, 2) for f in ("eta", "phi")]
    return list(dict.fromkeys(cols))


def read(inp, s, lo, hi):
    files = sample_files(inp, s)
    if not files:
        return None
    parts = []
    for f in files:
        d = pq.read_table(f, columns=columns()).to_pandas()
        parts.append(d[(d.dimuon_mass >= lo) & (d.dimuon_mass < hi)])
    return pd.concat(parts, ignore_index=True)


def arr(df, cols):
    return np.stack([df[c].to_numpy(float) for c in cols], axis=1)  # None -> NaN


def n_matched(jeta, jphi, peta, pphi, dr_max):
    """(n_jets_matched, both_one_to_one) for 2 jets vs K partons; NaN (no jet / no parton) never matches."""
    dphi = (jphi[:, :, None] - pphi[:, None, :] + np.pi) % (2 * np.pi) - np.pi
    with np.errstate(invalid="ignore"):
        m = np.hypot(jeta[:, :, None] - peta[:, None, :], dphi) < dr_max  # (N, 2, K)
    k = m.shape[2]
    both = np.zeros(len(m), bool)
    for p in range(k):
        for q in range(k):
            if p != q:
                both |= m[:, 0, p] & m[:, 1, q]
    return m[:, 0].any(1).astype(int) + m[:, 1].any(1).astype(int), both


def wfrac(w, num, den):
    s = w[den].sum()
    return float(w[den & num].sum() / s) if s != 0 else np.nan


def study(s, df, dr_max, unweighted):
    w = np.ones(len(df)) if unweighted else df.wgt_nominal.to_numpy(float)
    nj2 = (df.njets_nominal.fillna(0).to_numpy() >= 2) & bveto(df)
    cat = df.vbfq_category.fillna(-1).to_numpy().astype(int)
    two_q = np.isin(cat, (1, 2))
    lhe_eta = arr(df, [f"lhe_out{i}_eta" for i in range(1, N_LHE + 1)])
    lhe_phi = arr(df, [f"lhe_out{i}_phi" for i in range(1, N_LHE + 1)])
    q_eta, q_phi = arr(df, ["vbfq1_eta", "vbfq2_eta"]), arr(df, ["vbfq1_phi", "vbfq2_phi"])
    rows = []
    for meth, (jets, gen, cut) in PAIRS.items():
        jeta, jphi = arr(df, [j.format("eta") for j in jets]), arr(df, [j.format("phi") for j in jets])
        gboth = df[gen[0]].fillna(False).astype(bool).to_numpy() & df[gen[1]].fillna(False).astype(bool).to_numpy()
        n_qg, both_qg = n_matched(jeta, jphi, lhe_eta, lhe_phi, dr_max)
        _, both_q = n_matched(jeta, jphi, q_eta, q_phi, dr_max)
        _, both_q04 = n_matched(jeta, jphi, q_eta, q_phi, 0.4)
        is_vbf = vbf_cut(*(df[c].to_numpy(float) for c in cut))
        for sel_name, sel in (("bveto_nj2", nj2), ("vbfcat", nj2 & is_vbf)):
            rows.append({
                "sample": s, "method": meth, "selection": sel_name, "sumw": float(w[sel].sum()), "n_events": int(sel.sum()),
                "genJetIdx_both": wfrac(w, gboth, sel),
                "lhe_qg_both": wfrac(w, both_qg, sel), "lhe_qg_one": wfrac(w, ~both_qg & (n_qg >= 1), sel),
                "lhe_qg_none": wfrac(w, n_qg == 0, sel),
                "vbfq_both_2q": wfrac(w, both_q, sel & two_q), "vbfq_both_2q_dr04": wfrac(w, both_q04, sel & two_q),
                "frac_2q": wfrac(w, two_q, sel)})
    return rows


def write_frame(out, args, path):
    """Beamer frame for the report: both-matched fractions, b-veto njets>=2 / VBF category, three VBF samples."""
    d = {(r.sample, r.method, r.selection): r for r in out.itertuples()}
    samples = [s for s in ("vbf_powheg", "vbf_powheg_herwig", "vbf_aMCatNLO") if (s, "leadpt", "bveto_nj2") in d]
    names = {"vbf_powheg": "Powheg+Py8", "vbf_powheg_herwig": "Powheg+Hw7", "vbf_aMCatNLO": "aMC@NLO$^\\dagger$"}
    f2 = lambda x: str(Decimal(repr(x)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))  # noqa: E731
    dr = f"{args.dr:g}"
    year = os.path.basename(args.input.rstrip("/"))
    lo, hi = REGIONS[args.region]
    window = f"${lo:g}<m_{{\\mu\\mu}}<{hi:g}$\\,GeV" if np.isfinite(lo) else "all $m_{\\mu\\mu}$"
    body = []
    for i, (lab, col) in enumerate((("\\textbf{1.} \\texttt{Jet\\_genJetIdx}", "genJetIdx_both"),
                                    (f"\\textbf{{2.}} LHE $q$ or $g$, $\\Delta R<{dr}$", "lhe_qg_both"),
                                    (f"VBF quarks only, $\\Delta R<{dr}$$^\\ddagger$", "vbfq_both_2q"))):
        body.append("\\addlinespace[3pt]" if i == 1 else "\\midrule" if i == 2 else "")
        for m, mlab in (("leadpt", "leading $p_T$"), ("maxmjj", "max $m_{jj}$")):
            cells = " & ".join(f"{f2(getattr(d[(s, m, 'bveto_nj2')], col))} / {f2(getattr(d[(s, m, 'vbfcat')], col))}"
                               for s in samples)
            body.append(f"{lab if m == 'leadpt' else ''} & {mlab} & {cells} \\\\")
    lines = [
        f"% Source: {os.path.dirname(path)}/pair_truth_simple.csv (worktree copperhead_vbfGenMatch),",
        f"%   scripts/vbf_genmatch/pair_truth_simple.py --input {args.input} --label {args.label} --region {args.region} --dr {dr}",
        "\\begin{frame}",
        "  \\frametitle{GEN matching: algorithm}",
        "  \\scriptsize",
        "  \\begin{enumerate}",
        "    \\item Use \\textbf{Jet\\_genJetIdx} to check whether each RECO jet of the pair has a GEN jet. Quantify the two "
        "VBF-pair choices: the two leading-$p_T$ jets, and the two jets with the highest di-jet invariant mass.",
        f"    \\item Match each RECO jet of the pair to an outgoing \\textbf{{LHE quark or gluon}} within $\\Delta R<{dr}$ "
        "(two different partons). Quantify the same two pair choices.",
        "  \\end{enumerate}",
        "  \\vspace{4pt}",
        "  \\centering",
        "  Fraction of events with \\emph{both} pair jets matched (b-veto, $\\geq2$ jets / VBF category)\\\\[2pt]",
        "  \\begin{tabular}{@{}ll" + "c" * len(samples) + "@{}}",
        "  \\toprule",
        "  Truth & Pair & " + " & ".join(names[s] for s in samples) + " \\\\",
        "  \\midrule",
        *[f"  {b}" for b in body if b],
        "  \\bottomrule",
        "  \\end{tabular}",
        "  \\par\\smallskip\\raggedright\\tiny",
        f"  {year} signal, {window}, \\texttt{{wgt\\_nominal}}, selected reco jets. VBF category per pair: "
        "$m_{jj}>400$\\,GeV, $|\\Delta\\eta_{jj}|>2.5$, $p_T^{j1}>35$\\,GeV.",
        "  $^\\dagger$aMC@NLO LHE partons come before the first emission: cross-check only.",
        "  $^\\ddagger$The two outgoing quarks, in 2-quark events only (82--85\\% of Powheg).",
        "\\end{frame}",
    ]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", required=True, help="stage1_output/<year> directory")
    p.add_argument("--label", required=True)
    p.add_argument("--region", default="h-peak", choices=list(REGIONS))
    p.add_argument("--dr", type=float, default=0.4, help="dR threshold for the LHE match (default 0.4, as Nov 19)")
    p.add_argument("--samples", nargs="+", default=["vbf_powheg", "vbf_powheg_herwig", "vbf_aMCatNLO"])
    p.add_argument("--unweighted", action="store_true")
    args = p.parse_args()
    lo, hi = REGIONS[args.region]
    rows = []
    for s in args.samples:
        df = read(args.input, s, lo, hi)
        if df is None:
            print(f"[skip] {s}: no files")
            continue
        rows += study(s, df, args.dr, args.unweighted)
        print(f"[ok] {s}: {len(df)} events in {args.region}")
    out = pd.DataFrame(rows)
    dr_tag = f"{args.dr:g}".replace(".", "p")
    odir = (f"validation/vbf_genmatch/{args.label}/{args.region}_pair_simple_dr{dr_tag}"
            + ("_unweighted" if args.unweighted else ""))
    os.makedirs(odir, exist_ok=True)
    out.to_csv(f"{odir}/pair_truth_simple.csv", index=False)
    with open(f"{odir}/pair_truth_simple.md", "w") as f:
        f.write(f"# Pair truth, simple definitions ({args.label}, {args.region}, LHE dR < {args.dr}, "
                f"{'unweighted' if args.unweighted else 'wgt_nominal'})\n\n")
        f.write(out.round(4).to_markdown(index=False))
    print(out.round(3).to_string(index=False))
    if not args.unweighted:
        write_frame(out, args, f"{odir}/frame_gen_matching_algorithm.tex")
    print(f"wrote {odir}/pair_truth_simple.csv")


if __name__ == "__main__":
    main()
