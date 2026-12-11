#!/usr/bin/env python
"""Event-matched comparison of two stage-1 productions of one year (original vs reproduction).

Purpose: for each sample, match events on (run, luminosityBlock, event) between an OLD and a NEW
  stage-1 output and report: row counts, sum of wgt_nominal, rows in 110 < m_mumu < 150, events only in
  OLD / only in NEW, and for matched events the per-variable agreement (fraction identical, median and
  16-84% half-width of the relative difference; for integers the fraction equal). Keys that repeat within
  one side (nominal + ext MC datasets, rare) are dropped from matching and counted. Reads only the
  needed columns with pyarrow, so DY (~22M rows) fits in a few GB. Relative difference = new/old - 1 (signed);
  "identical" = |new-old| <= 1e-5 |old| (no absolute tolerance). sumw_matched_ratio isolates per-event weight
  changes from selection changes (sumw_ratio).
  Each side uses compacted/<sample>/ if it holds parquet files, else f1_0/<sample>/.
  --restrict-keys DIR: compare only events whose keys are in DIR/<sample>.parquet (closure runs on a file
  subset; written by closure_input_keys.py from the NanoAOD inputs), applied to both sides.
  Validates configs/switches/switches_repro_*.yaml; see docs/reproduce_old_stage1.md.

How to run (repo root; pyarrow, pandas, tabulate):
  ./run_in_pixi.sh default python scripts/stage1_repro/compare_repro_vs_original.py \
      --old <old label>/stage1_output/<year> --new <new label>/stage1_output/<year> --outdir <dir> \
      [--tag name] [--samples a,b] [--restrict-keys <dir>]

Example (Oct23 closure, 2022preEE):
  ./run_in_pixi.sh default python scripts/stage1_repro/compare_repro_vs_original.py \
      --old /eos/purdue/store/user/rasharma/hmm/reducedNtuples/copperheadV1clean/Run3_nanoAODv12_FilterEvents_Oct23_tightPassLepVeto_OfficialRecomendation_IPAdditionalLepVeto_Systematics/stage1_output/2022preEE \
      --new /work/projects/hmm/$USER/hmm_ntuples/copperheadV1clean/Run3_nanoAODv12_FilterEvents_Dec10_ReproClosure_Oct23_2022preEE/stage1_output/2022preEE \
      --outdir validation/stage1_repro_2022preEE/closure --tag Oct23 \
      --restrict-keys validation/stage1_repro_2022preEE/closure/input_keys_Oct23
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

KEYS = ["run", "luminosityBlock", "event"]
FLOAT_VARS = [
    "mu1_pt", "mu2_pt", "mu1_eta", "mu2_eta", "mu1_phi", "mu2_phi", "dimuon_mass", "dimuon_pt",
    "jet1_pt_nominal", "jet2_pt_nominal", "jet1_eta_nominal", "jet2_eta_nominal", "jj_mass_nominal", "wgt_nominal",
]
INT_VARS = ["njets_nominal", "nBtagLoose_nominal", "nBtagMedium_nominal"]
MASS_WINDOW = (110.0, 150.0)


def sample_files(base, sample):
    for sub in ("compacted", "f1_0"):
        fs = sorted(glob.glob(os.path.join(base, sub, sample, "*", "*.parquet")))
        if fs:
            return sub, fs
    return None, []


def read_cols(files, wanted):
    avail = set(pq.read_schema(files[0]).names)
    cols = [c for c in wanted if c in avail]
    tabs = [pq.read_table(f, columns=cols) for f in files]
    tab = pa.concat_tables(tabs, promote_options="default")
    df = tab.to_pandas()
    for k in KEYS:
        df[k] = df[k].astype("int64")
    return df


def rel_stats(o, n):
    o = o.to_numpy(dtype="float64")
    n = n.to_numpy(dtype="float64")
    ok = np.isfinite(o) & np.isfinite(n)
    o, n = o[ok], n[ok]
    if len(o) == 0:
        return dict(n_valid=0, frac_identical=np.nan, rel_median=np.nan, rel_hw68=np.nan)
    # rtol only: per-event MC weights are ~1e-5, so any atol would call them identical.
    same = np.isclose(n, o, rtol=1e-5, atol=0.0)
    # signed ratio - 1, so negative-weight events (aMC@NLO) give the same shift as positive ones
    nz = o != 0
    rel = n[nz] / o[nz] - 1.0
    if len(rel) == 0:
        return dict(n_valid=int(len(o)), frac_identical=float(same.mean()), rel_median=np.nan, rel_hw68=np.nan)
    q16, q50, q84 = np.percentile(rel, [16, 50, 84])
    return dict(n_valid=int(len(o)), frac_identical=float(same.mean()), rel_median=float(q50), rel_hw68=float(0.5 * (q84 - q16)))


def compare_sample(old_base, new_base, sample, restrict_dir=""):
    so, fo = sample_files(old_base, sample)
    sn, fn = sample_files(new_base, sample)
    if not fo or not fn:
        return dict(sample=sample, status=f"missing old={so} new={sn}"), []
    wanted = KEYS + FLOAT_VARS + INT_VARS
    o = read_cols(fo, wanted)
    n = read_cols(fn, wanted)
    if restrict_dir:
        keys = pd.read_parquet(os.path.join(restrict_dir, f"{sample}.parquet"), columns=KEYS).astype("int64").drop_duplicates()
        o = o.merge(keys, on=KEYS)
        n = n.merge(keys, on=KEYS)
    common_vars = [c for c in FLOAT_VARS + INT_VARS if c in o.columns and c in n.columns]

    def summary(df):
        w = df["wgt_nominal"].sum() if "wgt_nominal" in df else np.nan
        m = df["dimuon_mass"] if "dimuon_mass" in df else pd.Series(dtype=float)
        return len(df), float(w), int(((m > MASS_WINDOW[0]) & (m < MASS_WINDOW[1])).sum())

    n_old, w_old, win_old = summary(o)
    n_new, w_new, win_new = summary(n)
    dup_o = o.duplicated(KEYS, keep=False)
    dup_n = n.duplicated(KEYS, keep=False)
    ou, nu = o[~dup_o], n[~dup_n]
    m = ou.merge(nu, on=KEYS, how="outer", suffixes=("_old", "_new"), indicator=True)
    both = m[m["_merge"] == "both"]
    only_old = m[m["_merge"] == "left_only"]
    only_new = m[m["_merge"] == "right_only"]

    def lowpt_frac(df, side):
        c = f"mu2_pt_{side}"
        return float((df[c] < 30).mean()) if c in df and len(df) else np.nan

    row = dict(
        sample=sample, status="ok", old_src=so, new_src=sn,
        n_old=n_old, n_new=n_new, n_ratio=n_new / n_old if n_old else np.nan,
        sumw_old=w_old, sumw_new=w_new, sumw_ratio=w_new / w_old if w_old else np.nan,
        win_old=win_old, win_new=win_new, win_ratio=win_new / win_old if win_old else np.nan,
        dup_old=int(dup_o.sum()), dup_new=int(dup_n.sum()),
        matched=len(both), only_old=len(only_old), only_new=len(only_new),
        sumw_matched_ratio=(both["wgt_nominal_new"].sum() / both["wgt_nominal_old"].sum())
        if "wgt_nominal_old" in both and both["wgt_nominal_old"].sum() else np.nan,
        frac_only_old=len(only_old) / len(ou) if len(ou) else np.nan,
        frac_only_new=len(only_new) / len(nu) if len(nu) else np.nan,
        only_old_mu2pt_lt30=lowpt_frac(only_old, "old"), only_new_mu2pt_lt30=lowpt_frac(only_new, "new"),
    )
    var_rows = []
    for v in common_vars:
        if v in INT_VARS:
            a, b = both[f"{v}_old"], both[f"{v}_new"]
            ok = a.notna() & b.notna()
            var_rows.append(dict(sample=sample, var=v, n_valid=int(ok.sum()),
                                 frac_identical=float((a[ok] == b[ok]).mean()) if ok.any() else np.nan,
                                 rel_median=np.nan, rel_hw68=np.nan))
        else:
            var_rows.append(dict(sample=sample, var=v, **rel_stats(both[f"{v}_old"], both[f"{v}_new"])))
    return row, var_rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--old", required=True, help="old stage1_output/<year> dir")
    ap.add_argument("--new", required=True, help="new stage1_output/<year> dir")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--tag", default="compare")
    ap.add_argument("--samples", default="", help="comma list; default: samples present on both sides")
    ap.add_argument("--restrict-keys", default="", help="dir with <sample>.parquet input keys (closure on a file subset)")
    args = ap.parse_args()

    def listed(base):
        out = set()
        for sub in ("compacted", "f1_0"):
            d = os.path.join(base, sub)
            if os.path.isdir(d):
                out |= {s for s in os.listdir(d) if os.path.isdir(os.path.join(d, s))}
        return out

    samples = args.samples.split(",") if args.samples else sorted(listed(args.old) & listed(args.new))
    os.makedirs(args.outdir, exist_ok=True)
    rows, vrows = [], []
    for s in samples:
        print(f"[{s}]", flush=True)
        r, v = compare_sample(args.old, args.new, s, args.restrict_keys)
        rows.append(r)
        vrows += v
        if r["status"] == "ok":
            print(f"  n {r['n_old']} -> {r['n_new']} ({r['n_ratio']:.4f}); matched {r['matched']}, only_old {r['only_old']}, "
                  f"only_new {r['only_new']}; sumw ratio {r['sumw_ratio']:.4f}", flush=True)
        else:
            print(f"  {r['status']}", flush=True)
    sdf, vdf = pd.DataFrame(rows), pd.DataFrame(vrows)
    sdf.to_csv(os.path.join(args.outdir, f"{args.tag}_samples.csv"), index=False)
    vdf.to_csv(os.path.join(args.outdir, f"{args.tag}_vars.csv"), index=False)
    with open(os.path.join(args.outdir, f"{args.tag}_summary.md"), "w") as f:
        f.write(f"# {args.tag}: old vs new stage-1, event-matched on {KEYS}\n\nold: `{args.old}`\n\nnew: `{args.new}`\n\n")
        cols = ["sample", "old_src", "new_src", "n_old", "n_new", "n_ratio", "win_ratio", "sumw_ratio", "sumw_matched_ratio", "matched",
                "frac_only_old", "frac_only_new", "only_old_mu2pt_lt30", "dup_old", "dup_new"]
        f.write(sdf[[c for c in cols if c in sdf]].to_markdown(index=False, floatfmt=".4f") + "\n\n")
        if len(vdf):
            piv = vdf.pivot(index="var", columns="sample", values="frac_identical")
            f.write("## Matched events: fraction identical (rtol 1e-5)\n\n" + piv.to_markdown(floatfmt=".3f") + "\n\n")
            piv = vdf.pivot(index="var", columns="sample", values="rel_median")
            f.write("## Matched events: median of new/old - 1\n\n" + piv.to_markdown(floatfmt=".2e") + "\n\n")
            piv = vdf.pivot(index="var", columns="sample", values="rel_hw68")
            f.write("## Matched events: 16-84% half-width of the relative difference\n\n" + piv.to_markdown(floatfmt=".2e") + "\n")
    print(f"wrote {args.outdir}/{args.tag}_{{samples.csv,vars.csv,summary.md}}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
