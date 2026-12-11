#!/usr/bin/env python
"""Split the matched-event wgt_nominal change (repro / original) into its separate_wgt_* factors.

Purpose: for each sample, match events on (run, luminosityBlock, event) between the OLD and NEW stage-1 outputs
  and, per weight factor (separate_wgt_pu, _muID, _muIso, _muTrig, _btag, ...), report the old-weighted mean of
  new/old (= the factor's effect on matched sum of weights), the fraction of identical values and the 16-84 %
  half-width. A factor present on one side only counts as 1 on the other (e.g. separate_wgt_btag when
  do_btag_wgt is off in the repro). "residual" = wgt_nominal ratio after dividing out every listed factor.
  Inner join on the keys, so a closure on a file subset needs no key restriction here.
  Uses sample_files/read_cols from compare_repro_vs_original.py. Writes <outdir>/<tag>_weight_factors.csv.

How to run (repo root):
  ./run_in_pixi.sh default python scripts/stage1_repro/weight_factor_breakdown.py \
      --old <old label>/stage1_output/<year> --new <new label>/stage1_output/<year> --outdir <dir> --tag <name> \
      --samples a,b

Example (Oct23 closure, 2022preEE):
  ./run_in_pixi.sh default python scripts/stage1_repro/weight_factor_breakdown.py \
      --old /eos/purdue/store/user/rasharma/hmm/reducedNtuples/copperheadV1clean/Run3_nanoAODv12_FilterEvents_Oct23_tightPassLepVeto_OfficialRecomendation_IPAdditionalLepVeto_Systematics/stage1_output/2022preEE \
      --new /work/projects/hmm/$USER/hmm_ntuples/copperheadV1clean/Run3_nanoAODv12_FilterEvents_Dec10_ReproClosure_Oct23_2022preEE/stage1_output/2022preEE \
      --outdir validation/stage1_repro_2022preEE/closure --tag Oct23 \
      --samples dyTo2L_M-50_incl,vbf_powheg_dipole,ttjets_dl,wz_3lnu,zz_4l
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compare_repro_vs_original import KEYS, read_cols, sample_files  # noqa: E402

SKIP_SUFFIX = ("_stat", "_syst", "_corr", "_uncorr")


def factor_names(files):
    names = pq.read_schema(files[0]).names
    return [n for n in names if n.startswith("separate_wgt_") and not n.endswith(SKIP_SUFFIX)]


def load(files, cols):
    df = read_cols(files, KEYS + ["wgt_nominal"] + cols)
    dup = df.duplicated(KEYS, keep=False)
    return df[~dup]


def breakdown(old_files, new_files):
    fo, fn = factor_names(old_files), factor_names(new_files)
    factors = sorted(set(fo) | set(fn))
    o = load(old_files, fo)
    n = load(new_files, fn)
    # explicit suffixes: merge() only suffixes columns present on both sides (separate_wgt_btag is old-only)
    o = o.rename(columns={c: c + "_o" for c in o.columns if c not in KEYS})
    n = n.rename(columns={c: c + "_n" for c in n.columns if c not in KEYS})
    m = o.merge(n, on=KEYS)
    w_o = m["wgt_nominal_o"].to_numpy("float64")
    w_n = m["wgt_nominal_n"].to_numpy("float64")
    sw = w_o.sum()
    rows = [dict(factor="wgt_nominal", in_old=True, in_new=True, wmean_ratio=w_n.sum() / sw,
                 frac_identical=float(np.isclose(w_n, w_o, rtol=1e-5, atol=0).mean()))]
    prod = np.ones(len(m))
    for f in factors:
        a = m[f + "_o"].to_numpy("float64") if f in fo else np.ones(len(m))
        b = m[f + "_n"].to_numpy("float64") if f in fn else np.ones(len(m))
        ok = (a != 0) & np.isfinite(a) & np.isfinite(b)
        r = np.ones(len(m))
        r[ok] = b[ok] / a[ok]
        prod *= r
        q16, q84 = np.percentile(r[ok], [16, 84]) if ok.any() else (np.nan, np.nan)
        rows.append(dict(factor=f.replace("separate_wgt_", ""), in_old=f in fo, in_new=f in fn,
                         wmean_ratio=float((w_o * r).sum() / sw),
                         frac_identical=float(np.isclose(b, a, rtol=1e-5, atol=0).mean()),
                         hw68=float(0.5 * (q84 - q16))))
    ok = prod != 0
    rows.append(dict(factor="residual", in_old=True, in_new=True,
                     wmean_ratio=float((w_n[ok] / prod[ok]).sum() / w_o[ok].sum())))
    return pd.DataFrame(rows), len(m)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--old", required=True)
    ap.add_argument("--new", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--samples", required=True, help="comma list")
    a = ap.parse_args()
    out = []
    for s in a.samples.split(","):
        _, of = sample_files(a.old, s)
        _, nf = sample_files(a.new, s)
        if not of or not nf:
            print(f"[{s}] missing on one side, skipped")
            continue
        df, nm = breakdown(of, nf)
        df.insert(0, "sample", s)
        print(f"[{s}] matched {nm}")
        print(df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
        out.append(df)
    os.makedirs(a.outdir, exist_ok=True)
    path = os.path.join(a.outdir, f"{a.tag}_weight_factors.csv")
    pd.concat(out).to_csv(path, index=False)
    print("wrote", path)


if __name__ == "__main__":
    main()
