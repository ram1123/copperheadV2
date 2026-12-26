#!/usr/bin/env python3
"""
Why the Dec14 "When the pairs differ" numbers differ from the Nov 19 report: recompute the Nov 19 table (truth = the two
GenPart VBF quarks via GenJet, 2-quark events; b-veto, njets >= 2, no m_mumu window, unweighted) on
  1. the Nov 19 input (Nov16 signal production, LumiSplit: 90 of the 190 vbf_powheg 2024 files),
  2. the Dec14 production (all 190 files),
  3. the Dec14 production restricted to the Nov16 events (join on run, lumi, event, PV_npvs, PuppiMET_sumEt),
and diff the inputs of the selection event by event on the common events (b-tag counts, njets, jet pT, m_jj).
Prints only; nothing is written.

How to run (worktree root, default pixi env; reads the Nov16 production from the EOS archive, ~3 min):
    ./run_in_pixi.sh default python scripts/vbf_genmatch/compare_nov19_pairs_differ.py [--nov16 DIR] [--dec14 DIR]

Example:
    ./run_in_pixi.sh default python scripts/vbf_genmatch/compare_nov19_pairs_differ.py
"""
import argparse
import glob
import os
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, REPO)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from scripts.vbf_genmatch.pairs_differ_table import METHODS, differ_rows, n_idx, num, pair  # noqa: E402

NT = "/work/projects/hmm/shar1172/hmm_ntuples/copperheadV1clean"
EOS = "/eos/purdue/store/user/rasharma/hmm/reducedNtuples/copperheadV1clean"
NOV16 = f"{EOS}/Run3_nanoAODv15_FilterEvents_Nov16_VBFPairStudy_Signal_LumiSplit/stage1_output/2024/f1_0/vbf_powheg/0"
DEC14 = f"{NT}/Run3_nanoAODv15_FilterEvents_Dec14_VBFGenMatch_Signal/stage1_output/2024/compacted/vbf_powheg"
# NanoAOD (run, lumi, event) is not unique in some Summer24 samples; the extra keys make it so
KEYS = ["run", "luminosityBlock", "event", "PV_npvs", "PuppiMET_sumEt"]
SEL = ["njets_nominal", "nBtagLoose_nominal", "nBtagMedium_nominal", "jet1_pt_nominal", "jet2_pt_nominal"]
COLS = KEYS + SEL + ["vbf_ngenq_quarks"]
COLS += [f"vbf_{m}_{f}_nominal" for m in METHODS for f in ("jet1_idx", "jet2_idx", "mjj", "deta", "jet1_eta", "jet1_phi",
                                                          "jet2_eta", "jet2_phi", "jet1_hasMatchedGenJet",
                                                          "jet2_hasMatchedGenJet")]
COLS += [f"vbf_genq{i}_{f}" for i in range(1, 5) for f in ("pdgId", "jetidx_gen")]


def load(files):
    return pd.concat([pq.read_table(f, columns=COLS).to_pandas() for f in files], ignore_index=True)


def nov19_table(df):
    """Nov 19 recipe (compare_pairs_vs_leadpt_truth.py), same code path as pairs_differ_table.py truth 'genq'."""
    base = (~((num(df, "nBtagLoose_nominal", 0) >= 2) | (num(df, "nBtagMedium_nominal", 0) >= 1))
            & (num(df, "njets_nominal", 0) >= 2))
    P = {m: pair(df, m) for m in METHODS}
    L, A = P["leadpt"], P["maxmjj"]
    same = A["has"] & (((L["i1"] == A["i1"]) & (L["i2"] == A["i2"])) | ((L["i1"] == A["i2"]) & (L["i2"] == A["i1"])))
    differ = base & ~same & A["has"] & L["has"]
    pdg = np.stack([num(df, f"vbf_genq{i}_pdgId", 0) for i in range(1, 5)], axis=1)
    gq = np.stack([num(df, f"vbf_genq{i}_jetidx_gen", -1) for i in range(1, 5)], axis=1).astype(int)
    is_q = np.isin(np.abs(pdg), [1, 2, 3, 4, 5])
    two = (num(df, "vbf_ngenq_quarks", 0) == 2) & (is_q.sum(axis=1) == 2)
    gqjet = np.take_along_axis(gq, np.argsort(~is_q, axis=1, kind="stable")[:, :2], axis=1)
    T = {m: {"genq": (n_idx(P[m]["i1"], P[m]["i2"], gqjet), two)} for m in METHODS}
    _, out = differ_rows(np.ones(len(df)), differ, P, T, ("genq",))
    return out, int(base.sum()), int(differ.sum()), int((differ & two).sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nov16", default=NOV16, help="Nov 19 input: one parquet per NanoAOD file")
    ap.add_argument("--dec14", default=DEC14, help="Dec14 compacted vbf_powheg directory")
    args = ap.parse_args()

    nov = load(sorted(glob.glob(f"{args.nov16}/*.parquet")))
    dec = load(sorted(glob.glob(f"{args.dec14}/*/*.parquet")))
    for name, d in (("Nov16", nov), ("Dec14", dec)):
        if d.duplicated(KEYS).any():
            raise SystemExit(f"{name}: duplicate event keys, join is ambiguous")
    dec_in = dec.merge(nov[KEYS], on=KEYS)
    print(f"events: Nov16 {len(nov)}, Dec14 {len(dec)}, Dec14 with a Nov16 key {len(dec_in)} "
          f"(Nov16 events not in Dec14: {len(nov) - len(dec_in)})")
    for name, d in (("Nov16 = Nov 19 input (90 files)", nov), ("Dec14, same events as Nov16", dec_in),
                    ("Dec14, all 190 files", dec)):
        out, nb, nd, n2 = nov19_table(d)
        print(f"\n== {name}: b-veto & njets>=2 {nb}, pairs differ {nd} ({nd / nb:.1%}), qq {n2}")
        print(out[["cut", "pair", "pass", "correct", "one", "none", "n_pass", "n_pop"]].round(4).to_string(index=False))

    m = nov.merge(dec, on=KEYS, suffixes=("_n", "_d"))
    print(f"\ncommon events {len(m)}: per-column changes Nov16 -> Dec14")
    for c in [c for c in COLS if c not in KEYS]:
        a, b = m[f"{c}_n"], m[f"{c}_d"]
        if a.dtype.kind in "fcO" or b.dtype.kind in "fcO":
            a, b = a.astype(float), b.astype(float)
            diff = ~np.isclose(a, b, rtol=1e-4, atol=1e-6, equal_nan=True)  # 1e-4: float32 m_jj cancellation
        else:
            diff = ~((a == b) | (a.isna() & b.isna()))
        if diff.any():
            lo, hi = int((b[diff] < a[diff]).sum()), int((b[diff] > a[diff]).sum())
            print(f"  {c}: {int(diff.sum())} events ({diff.mean():.3%}); Dec14 lower {lo}, higher {hi}")
    bveto = {s: ~((m[f"nBtagLoose_nominal{s}"].fillna(0) >= 2) | (m[f"nBtagMedium_nominal{s}"].fillna(0) >= 1))
             for s in ("_n", "_d")}
    print(f"b-veto: fail -> pass {int((~bveto['_n'] & bveto['_d']).sum())}, "
          f"pass -> fail {int((bveto['_n'] & ~bveto['_d']).sum())}")


if __name__ == "__main__":
    main()
