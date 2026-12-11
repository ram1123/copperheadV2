#!/usr/bin/env python
"""Read (run, luminosityBlock, event) of every input NanoAOD event of a prestage subset, one parquet per sample.

Purpose: a closure run of stage-1 on a few files can only be compared with the full original production if the
  original's events are restricted to the events those files contain. This reads the three key branches from each
  input file (over XRootD, the paths in the prestage JSON) and writes <outdir>/<sample>.parquet, which
  compare_repro_vs_original.py --restrict-keys <outdir> uses. Needs a valid proxy (X509_USER_PROXY).

How to run (repo root; uproot + XRootD; run_in_pixi.sh exports the proxy):
  ./run_in_pixi.sh default python scripts/stage1_repro/closure_input_keys.py \
      --json <prestage subset json> --outdir <dir> [--samples a,b]

Example (Oct23 closure subset from make_prestage_subsets.py):
  ./run_in_pixi.sh default python scripts/stage1_repro/closure_input_keys.py \
      --json prestage_output/processor_samples_2022preEE_NanoAODv12_Closure.json \
      --outdir validation/stage1_repro_2022preEE/closure/input_keys_Oct23
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import uproot

KEYS = ["run", "luminosityBlock", "event"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--json", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--samples", default="")
    a = ap.parse_args()
    d = json.load(open(a.json))
    samples = a.samples.split(",") if a.samples else list(d)
    os.makedirs(a.outdir, exist_ok=True)
    for s in samples:
        parts = []
        for path in d[s]["files"]:
            with uproot.open(path, timeout=300) as f:
                arr = f["Events"].arrays(KEYS, library="np")
            parts.append(pd.DataFrame({k: arr[k].astype(np.int64) for k in KEYS}))
        df = pd.concat(parts, ignore_index=True)
        df.to_parquet(os.path.join(a.outdir, f"{s}.parquet"), index=False)
        print(f"{s}: {len(d[s]['files'])} files, {len(df)} events, {df.duplicated(KEYS).sum()} duplicate keys", flush=True)


if __name__ == "__main__":
    main()
