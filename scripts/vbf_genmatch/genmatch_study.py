#!/usr/bin/env python3
"""
VBF gen-matching study on stage-1 output written with the save_vbf_genmatch switch (docs/vbf_genmatch.md).
Truth = the two LHE VBF quarks (vbfq1/vbfq2); by default only events with exactly 2 outgoing quarks
(vbfq_category 1, 2); --include-ambiguous adds the 3-quark events (pair from the stage-1 three_quark_rule).
Per sample, for the matching criteria dr / dpt / and / or and the chains reco (selected jet), gen (its GenJet)
and genacc (GenJets in the base jet pT/eta acceptance, muon-cleaned, no HE/HF pT cut), writes CSV tables:
  category_fractions   LHE vbfq_category fractions
  parton_matching      VBF quarks matched to a jet (q1, q2, both = ceiling for any pair choice)
  pair_truth           leading pair (and every vbf_<method> pair if save_alt_vbf_pairs was on): both / one / no
                       tag jet matched to a VBF quark, next to the Jet_genJetIdx-only definition ("genJetIdx")
  jet_truth_vs_genjet  jet1/jet2: has a GenJet (Jet_genJetIdx >= 0) vs matched to a VBF quark
  criteria_agreement   same jet as the dr match, per criterion
and plots: min dR and pT ratio distributions, matching efficiency vs dR / dpT threshold, pair-truth bars.
Weights: wgt_nominal (signed) unless --unweighted.

How to run (repo root, default pixi env; input = stage-1 output of switches_vbf_genmatch.yaml):
    ./run_in_pixi.sh default python scripts/vbf_genmatch/genmatch_study.py --input <stage1_output>/<year> \
        --label <label> [--samples ...] [--region h-peak|z-peak|all] [--include-ambiguous] [--unweighted]

Example (one-file 2024 functional test output):
    ./run_in_pixi.sh default python scripts/vbf_genmatch/genmatch_study.py \
        --input /work/projects/hmm/shar1172/vbf_genmatch/test_stage1/A3/stage1_output/2024 --label test_A3 --region all
"""
import argparse
import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mplhep as hep  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from modules.selection import _round_for_cut  # noqa: E402  (same dEta rounding as the stage-2 VBF cut)

CRITERIA = ("dr", "dpt", "and", "or")
CHAINS = ("reco", "gen")
# vbf_powheg_dipole = Powheg+Pythia8 name for 2022/2023 (NanoAODv12) and Run 2; missing samples are skipped
DEFAULT_SAMPLES = ["vbf_powheg", "vbf_powheg_dipole", "vbf_powheg_herwig", "vbf_aMCatNLO"]
EVT_COLS = ["dimuon_mass", "wgt_nominal", "njets_nominal", "nBtagLoose_nominal", "nBtagMedium_nominal",
            "jj_mass_nominal", "jj_dEta_nominal", "jet1_pt_nominal",
            "jet1_hasMatchedGenJet_nominal", "jet2_hasMatchedGenJet_nominal"]
PAIR_F = ["jet1_idx", "jet2_idx", "mjj", "deta", "jet1_pt", "jet1_hasMatchedGenJet", "jet2_hasMatchedGenJet"]
REGIONS = {"h-peak": (115, 135), "z-peak": (70, 110), "all": (-np.inf, np.inf)}


def sample_files(inp, s):
    for pat in (f"{inp}/compacted/{s}/*/*.parquet", f"{inp}/f1_0/{s}/*/*.parquet", f"{inp}/{s}/*/*.parquet"):
        f = sorted(glob.glob(pat))
        if f:
            return f
    return []


def read_sample(inp, s):
    files = sample_files(inp, s)
    if not files:
        return None, []
    names = set(pq.read_schema(files[0]).names)
    if "vbfq_category" not in names:
        raise RuntimeError(f"{s}: no vbfq_* columns (stage-1 not run with save_vbf_genmatch)")
    methods = sorted(c[len("vbf_"):-len("_jet1_idx_nominal")] for c in names
                     if c.startswith("vbf_") and c.endswith("_jet1_idx_nominal"))
    cols = [c for c in EVT_COLS if c in names]
    cols += [c for c in names if c.startswith(("vbfq", "jet1_vbfq", "jet2_vbfq", "jj_nvbfq", "lhe_n"))]
    cols += [f"vbf_{m}_{f}_nominal" for m in methods for f in PAIR_F if f"vbf_{m}_{f}_nominal" in names]
    df = pd.concat([pq.read_table(f, columns=cols).to_pandas() for f in files], ignore_index=True)
    return df, methods


def wfrac(w, num, den):
    s = w[den].sum()
    return float(w[den & num].sum() / s) if s != 0 else np.nan


def ival(df, c):
    return df[c].fillna(-1).to_numpy().astype(int)


def bveto(df):
    nj = df.njets_nominal.fillna(0).to_numpy()
    return ~((df.nBtagLoose_nominal.fillna(0).to_numpy() >= 2)
             | ((df.nBtagMedium_nominal.fillna(0).to_numpy() >= 1) & (nj >= 2)))


def vbf_cut(mjj, deta, j1pt):
    """stage-2 cut-based VBF tag (modules/selection._cutbased_vbf_tag), on arrays with NaN for no pair."""
    with np.errstate(invalid="ignore"):
        return (np.nan_to_num(mjj) > 400) & (_round_for_cut(np.nan_to_num(deta)) > 2.5) & (np.nan_to_num(j1pt) > 35)


def pairs(df, methods):
    """{method: (i1, i2, has GenJet both, vbf category flag)}; 'leadpt' = stage-1 jet1/jet2 (positions 0, 1)."""
    nj = df.njets_nominal.fillna(0).to_numpy()
    g1 = df.jet1_hasMatchedGenJet_nominal.fillna(False).astype(bool).to_numpy()
    g2 = df.jet2_hasMatchedGenJet_nominal.fillna(False).astype(bool).to_numpy()
    lead_vbf = vbf_cut(df.jj_mass_nominal.to_numpy(float), df.jj_dEta_nominal.to_numpy(float),
                       df.jet1_pt_nominal.to_numpy(float))
    out = {"leadpt": (np.where(nj >= 2, 0, -1), np.where(nj >= 2, 1, -1), g1 & g2, lead_vbf)}
    for m in methods:
        if m == "leadpt":
            continue
        c = lambda f: df[f"vbf_{m}_{f}_nominal"]  # noqa: E731
        gm = (c("jet1_hasMatchedGenJet").fillna(False).astype(bool) & c("jet2_hasMatchedGenJet").fillna(False).astype(bool))
        out[m] = (ival(df, f"vbf_{m}_jet1_idx_nominal"), ival(df, f"vbf_{m}_jet2_idx_nominal"), gm.to_numpy(),
                  vbf_cut(c("mjj").to_numpy(float), c("deta").to_numpy(float), c("jet1_pt").to_numpy(float)))
    return out


def study_sample(s, df, methods, region, include_ambiguous, unweighted):
    lo, hi = REGIONS[region]
    m = df.dimuon_mass.to_numpy()
    reg = (m >= lo) & (m < hi)
    w = np.ones(len(df)) if unweighted else df.wgt_nominal.to_numpy(float)
    cat = ival(df, "vbfq_category")
    truth = reg & (np.isin(cat, (1, 2, 3)) if include_ambiguous else np.isin(cat, (1, 2)))
    nj2 = truth & (df.njets_nominal.fillna(0).to_numpy() >= 2) & bveto(df)
    pr = pairs(df, methods)
    sels = {"bveto_nj2": nj2, "vbfcat": nj2 & pr["leadpt"][3]}
    rows = {k: [] for k in ("category_fractions", "parton_matching", "pair_truth", "jet_truth_vs_genjet",
                            "criteria_agreement")}

    for k in range(4):
        rows["category_fractions"].append({"sample": s, "vbfq_category": k, "frac": wfrac(w, cat == k, reg),
                                           "frac_unweighted": wfrac(np.ones(len(df)), cat == k, reg)})

    for chain in CHAINS + ("genacc",):
        for crit in CRITERIA:
            name = f"genjetidx_{crit}" if chain == "genacc" else f"jetidx_{chain}_{crit}_nominal"
            q1, q2 = ival(df, f"vbfq1_{name}") >= 0, ival(df, f"vbfq2_{name}") >= 0
            for sel_name, sel in (("all", truth), ("bveto_nj2", nj2)):
                rows["parton_matching"].append({
                    "sample": s, "chain": chain, "criterion": crit, "selection": sel_name,
                    "q1": wfrac(w, q1, sel), "q2": wfrac(w, q2, sel), "both": wfrac(w, q1 & q2, sel),
                    "none": wfrac(w, ~q1 & ~q2, sel)})

    for chain in CHAINS:
        for crit in CRITERIA:
            m1, m2 = ival(df, f"vbfq1_jetidx_{chain}_{crit}_nominal"), ival(df, f"vbfq2_jetidx_{chain}_{crit}_nominal")
            ceiling = (m1 >= 0) & (m2 >= 0)
            for meth, (i1, i2, gboth, is_vbf) in pr.items():
                n = (((i1 >= 0) & ((i1 == m1) | (i1 == m2))).astype(int)
                     + ((i2 >= 0) & ((i2 == m1) | (i2 == m2))).astype(int))
                for sel_name, sel in sels.items():
                    sel = sel if meth == "leadpt" or sel_name == "bveto_nj2" else nj2 & is_vbf
                    rows["pair_truth"].append({
                        "sample": s, "chain": chain, "criterion": crit, "method": meth, "selection": sel_name,
                        "both": wfrac(w, n == 2, sel), "one": wfrac(w, n == 1, sel), "none": wfrac(w, n == 0, sel),
                        "ceiling": wfrac(w, ceiling, sel), "genJetIdx_both": wfrac(w, gboth, sel),
                        "sumw": float(w[sel].sum())})
            for j in (1, 2):
                vbfm = ival(df, f"jet{j}_vbfq_{chain}_{crit}_nominal") > 0
                hasg = df[f"jet{j}_hasMatchedGenJet_nominal"].fillna(False).astype(bool).to_numpy()
                rows["jet_truth_vs_genjet"].append({
                    "sample": s, "jet": f"jet{j}", "chain": chain, "criterion": crit,
                    "hasGenJet": wfrac(w, hasg, nj2), "VBFmatched": wfrac(w, vbfm, nj2),
                    "GenJet_and_VBF": wfrac(w, hasg & vbfm, nj2), "GenJet_not_VBF": wfrac(w, hasg & ~vbfm, nj2),
                    "noGenJet_VBF": wfrac(w, ~hasg & vbfm, nj2), "noGenJet_not_VBF": wfrac(w, ~hasg & ~vbfm, nj2)})
            for q in (1, 2):
                ref = ival(df, f"vbfq{q}_jetidx_{chain}_dr_nominal")
                mine = ival(df, f"vbfq{q}_jetidx_{chain}_{crit}_nominal")
                both = truth & (ref >= 0) & (mine >= 0)
                rows["criteria_agreement"].append({
                    "sample": s, "chain": chain, "criterion": crit, "parton": f"vbfq{q}",
                    "same_jet_as_dr": wfrac(w, ref == mine, both),
                    "matched_but_not_dr": wfrac(w, (mine >= 0) & (ref < 0), truth),
                    "dr_but_not_matched": wfrac(w, (mine < 0) & (ref >= 0), truth)})
    return rows, truth, w


def diag(df, chain, var, truth):
    """vbfq1 and vbfq2 values of a diagnostic column, for truth events."""
    sfx = "" if chain == "genacc" else "_nominal"
    return [df[f"vbfq{q}_{chain}_{var}{sfx}"].to_numpy(float)[truth] for q in (1, 2)]


def plot_all(data, outdir, dr_max, dpt_max, region):
    plt.style.use(hep.style.CMS)

    def save(fig, name):
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(f"{outdir}/{name}.{ext}")
        plt.close(fig)

    def label(ax):
        hep.cms.label("Preliminary", data=False, com=13.6, ax=ax, fontsize=16)

    for chain in CHAINS + ("genacc",):
        # min dR and pT ratio at min dR, both VBF quarks
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(20, 8))
        for s, (df, truth, w) in data.items():
            d = np.concatenate(diag(df, chain, "mindr", truth))
            r = np.concatenate(diag(df, chain, "ptratio", truth))
            ww = np.concatenate([w[truth]] * 2)
            a1.hist(d, bins=np.linspace(0, 1.5, 61), weights=ww, density=True, histtype="step", lw=2, label=s)
            ok = d < dr_max
            a2.hist(r[ok], bins=np.linspace(0, 3, 61), weights=ww[ok], density=True, histtype="step", lw=2, label=s)
        a1.axvline(dr_max, ls="--", c="gray")
        a1.set(xlabel=f"min $\\Delta R$(VBF quark, {chain} jet)", ylabel="a.u.", yscale="log")
        for x in (1 - dpt_max, 1 + dpt_max):
            a2.axvline(x, ls="--", c="gray")
        a2.set(xlabel=f"$p_T$({chain} jet) / $p_T$(quark), nearest jet with $\\Delta R<{dr_max}$", ylabel="a.u.")
        a1.legend(fontsize=14)
        label(a1)
        save(fig, f"mindr_ptratio_{chain}_{region}")

        # efficiency (both quarks matched) vs threshold from the nearest-dR jet only: ignores the one-to-one clash (~1e-4),
        # and the right panel misses AND matches where a farther jet passes both cuts (stored columns count those)
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(20, 8))
        xs_dr, xs_dpt = np.linspace(0.05, 1.0, 20), np.linspace(0.05, 1.0, 20)
        for s, (df, truth, w) in data.items():
            (d1, d2), (r1, r2) = diag(df, chain, "mindr", truth), diag(df, chain, "ptratio", truth)
            ww = w[truth]
            sw = ww.sum()
            a1.plot(xs_dr, [ww[(d1 < x) & (d2 < x)].sum() / sw for x in xs_dr], marker="o", label=s)
            a2.plot(xs_dpt, [ww[(d1 < dr_max) & (d2 < dr_max) & (abs(r1 - 1) < x) & (abs(r2 - 1) < x)].sum() / sw
                             for x in xs_dpt], marker="o", label=s)
        a1.axvline(dr_max, ls="--", c="gray")
        a2.axvline(dpt_max, ls="--", c="gray")
        a1.set(xlabel="$\\Delta R$ threshold", ylabel=f"both VBF quarks matched ({chain})", ylim=(0, 1))
        a2.set(xlabel=f"$|\\Delta p_T|/p_T$ threshold ($\\Delta R<{dr_max}$ too)", ylabel=f"both VBF quarks matched ({chain})",
               ylim=(0, 1))
        a1.legend(fontsize=14)
        label(a1)
        save(fig, f"eff_vs_threshold_{chain}_{region}")


def plot_pair_truth(pt, outdir, region):
    plt.style.use(hep.style.CMS)
    for chain in CHAINS:
        for sel in ("bveto_nj2", "vbfcat"):
            d = pt[(pt.chain == chain) & (pt.selection == sel) & (pt.method == "leadpt")]
            samples = list(dict.fromkeys(d["sample"]))
            groups = list(CRITERIA) + ["genJetIdx"]
            x = np.arange(len(groups))
            width = 0.8 / max(len(samples), 1)
            fig, ax = plt.subplots(figsize=(14, 8))
            for k, s in enumerate(samples):
                ds = d[d["sample"] == s].set_index("criterion")
                vals = [ds.loc[c, "both"] for c in CRITERIA] + [ds["genJetIdx_both"].iloc[0]]
                ax.bar(x + (k - (len(samples) - 1) / 2) * width, vals, width, label=s)
            ax.set_xticks(x, [f"VBF q: {g}" for g in CRITERIA] + ["GenJet only\n(genJetIdx)"], fontsize=16)
            ax.set(ylabel="leading pair: both jets matched", ylim=(0, 1.15), title=f"{chain} chain, {sel}")
            ax.legend(fontsize=14, ncol=2)
            hep.cms.label("Preliminary", data=False, com=13.6, ax=ax, fontsize=16)
            fig.tight_layout()
            for ext in ("png", "pdf"):
                fig.savefig(f"{outdir}/pair_truth_leadpt_{chain}_{sel}_{region}.{ext}")
            plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="stage-1 output directory of one year (…/stage1_output/<year>)")
    ap.add_argument("--label", required=True, help="output sub-directory name")
    ap.add_argument("--samples", nargs="+", default=DEFAULT_SAMPLES)
    ap.add_argument("--region", choices=REGIONS, default="h-peak")
    ap.add_argument("--include-ambiguous", action="store_true", help="also use 3-quark events (vbfq_category 3)")
    ap.add_argument("--unweighted", action="store_true", help="unit weights instead of wgt_nominal")
    ap.add_argument("--dr-max", type=float, default=None,
                    help="threshold lines in the plots; default: configs/parameters/jet.yaml vbf_genmatch of the input year")
    ap.add_argument("--dpt-rel-max", type=float, default=None, help="as --dr-max")
    ap.add_argument("--out", default=None, help="default validation/vbf_genmatch/<label>/<region>[_amb]")
    args = ap.parse_args()
    if args.dr_max is None or args.dpt_rel_max is None:
        # stage-1 does not store its thresholds: take this checkout's, keyed by the year directory name
        year = os.path.basename(os.path.normpath(args.input))
        gm = OmegaConf.load("configs/parameters/jet.yaml")["vbf_genmatch"][year]
        args.dr_max = gm.dr_max if args.dr_max is None else args.dr_max
        args.dpt_rel_max = gm.dpt_rel_max if args.dpt_rel_max is None else args.dpt_rel_max
        print(f"[thresholds] {year}: dr_max {args.dr_max}, dpt_rel_max {args.dpt_rel_max} (configs/parameters/jet.yaml)")
    outdir = args.out or f"validation/vbf_genmatch/{args.label}/{args.region}{'_amb' if args.include_ambiguous else ''}"
    os.makedirs(outdir, exist_ok=True)

    tables, data = {}, {}
    for s in args.samples:
        df, methods = read_sample(args.input, s)
        if df is None:
            print(f"[skip] {s}: no parquet under {args.input}")
            continue
        rows, truth, w = study_sample(s, df, methods, args.region, args.include_ambiguous, args.unweighted)
        print(f"[{s}] {len(df)} events, {truth.sum()} truth events in {args.region}; pair methods: {methods or ['leadpt']}")
        if not truth.any():
            print(f"[skip] {s}: no events with 2 outgoing LHE quarks (not a VBF sample?)")
            continue
        for k, v in rows.items():
            tables.setdefault(k, []).extend(v)
        data[s] = (df, truth, w)

    tables = {k: pd.DataFrame(v) for k, v in tables.items()}
    for k, t in tables.items():
        t.to_csv(f"{outdir}/{k}.csv", index=False)
    with pd.option_context("display.width", 220, "display.max_rows", 400, "display.precision", 3):
        print("\nvbfq_category fractions:\n", tables["category_fractions"].pivot(index="vbfq_category", columns="sample",
                                                                                values="frac").round(3))
        pm = tables["parton_matching"]
        print("\nboth VBF quarks matched (ceiling), b-veto njets>=2:\n",
              pm[pm.selection == "bveto_nj2"].pivot_table(index=["chain", "criterion"], columns="sample", values="both").round(3))
        pt = tables["pair_truth"]
        lead = pt[(pt.method == "leadpt")]
        print("\nleading pair, both jets matched to the VBF quarks (genJetIdx_both = both jets just have a GenJet):\n",
              lead.pivot_table(index=["selection", "chain", "criterion"], columns="sample",
                               values=["both", "genJetIdx_both"]).round(3))
        if pt.method.nunique() > 1:
            print("\npair methods, reco chain, both matched:\n",
                  pt[pt.chain == "reco"].pivot_table(index=["sample", "selection", "method"], columns=["criterion"],
                                                     values="both").round(3))
    plot_all(data, outdir, args.dr_max, args.dpt_rel_max, args.region)
    plot_pair_truth(tables["pair_truth"], outdir, args.region)
    print(f"\n[out] {outdir}")


if __name__ == "__main__":
    main()
