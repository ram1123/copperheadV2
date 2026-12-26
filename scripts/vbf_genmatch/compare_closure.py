#!/usr/bin/env python3
"""
Compare two stage-1 closure outputs of the VBF gen-matching study (docs/vbf_genmatch.md, "Validation"), e.g. before
and after a change to src/vbf_genmatch.py: same events, per-column count of changed values, and for
vbfq<n>_genjetidx_dr the gained / lost / reassigned genacc matches, split by the quark |eta| (2.1-3.4 = HE band proxy),
plus the unweighted fraction of 2-quark events with both quarks genacc-matched. Read-only; prints to stdout.
Rows are matched by position; run, luminosityBlock, event, PV_npvs and PuppiMET_sumEt must agree row by row.

How to run (repo root, default pixi env):
    ./run_in_pixi.sh default python scripts/vbf_genmatch/compare_closure.py --ref <stage1_output/YEAR> --new <stage1_output/YEAR>

Example:
    T=/work/projects/hmm/shar1172/vbf_genmatch/test_stage1
    ./run_in_pixi.sh default python scripts/vbf_genmatch/compare_closure.py \
        --ref $T/A4/stage1_output/2024 --new $T/A5/stage1_output/2024
"""

import argparse
import glob

import awkward as ak
import numpy as np


def load(base, sample):
    files = sorted(glob.glob(f"{base}/f1_0/{sample}/**/*.parquet", recursive=True))
    if not files:
        raise SystemExit(f"no parquet files for {sample} under {base}/f1_0")
    return ak.concatenate([ak.from_parquet(f) for f in files])


def n_changed(x, y):
    same = ak.fill_none(x == y, False) | (ak.is_none(x) & ak.is_none(y))
    if "float" in str(x.type):  # NaN == NaN
        same = same | (np.isnan(ak.fill_none(x, 0.0)) & np.isnan(ak.fill_none(y, 0.0)))
    return int(ak.sum(~same))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ref", required=True, help="reference stage1_output/<year> directory")
    p.add_argument("--new", required=True, help="new stage1_output/<year> directory")
    p.add_argument("--samples", nargs="+", default=["vbf_powheg", "vbf_powheg_herwig", "vbf_aMCatNLO", "ggh_powhegPS"])
    args = p.parse_args()
    for s in args.samples:
        a, b = load(args.ref, s), load(args.new, s)
        # event ids repeat in some Summer24 samples: align rows on the id plus two event-level quantities
        keys = [k for k in ("run", "luminosityBlock", "event", "PV_npvs", "PuppiMET_sumEt") if k in a.fields]
        if a.fields != b.fields or len(a) != len(b) or "event" not in keys or not all(ak.all(a[k] == b[k]) for k in keys):
            print(f"{s}: different columns or events, not comparable")
            continue
        changed = [(c, n) for c in a.fields if (n := n_changed(a[c], b[c]))]
        print(f"\n{s}: {len(a)} events, {len(a.fields)} columns, {len(changed)} changed: "
              + ", ".join(f"{c}({n})" for c, n in changed))
        other = [c for c, _ in changed if "genacc" not in c and "genjetidx" not in c]
        if other:
            print(f"  non-genacc columns changed: {other}")
        if "vbfq_category" not in a.fields:
            continue
        two_q = (a.vbfq_category == 1) | (a.vbfq_category == 2)
        for q in (1, 2):
            old, new = a[f"vbfq{q}_genjetidx_dr"], b[f"vbfq{q}_genjetidx_dr"]
            gained, lost = (old == -1) & (new >= 0), (old >= 0) & (new == -1)
            moved = (old >= 0) & (new >= 0) & (old != new)
            eta = np.abs(ak.fill_none(a[f"vbfq{q}_eta"], 0.0))
            he = (eta > 2.1) & (eta < 3.4)
            print(f"  vbfq{q} dr: gained {int(ak.sum(gained))} (2-quark {int(ak.sum(gained & two_q))}), "
                  f"lost {int(ak.sum(lost))}, reassigned {int(ak.sum(moved))}; "
                  f"gained at 2.1<|eta_q|<3.4 {int(ak.sum(gained & he))}, elsewhere {int(ak.sum(gained & ~he))}")
        n2 = int(ak.sum(two_q))
        if n2:
            both = [ak.sum(two_q & (x.vbfq1_genjetidx_dr >= 0) & (x.vbfq2_genjetidx_dr >= 0)) / n2 for x in (a, b)]
            print(f"  2-quark events {n2}: both quarks genacc-matched (dr, unweighted) {both[0]:.3f} -> {both[1]:.3f}")


if __name__ == "__main__":
    main()
