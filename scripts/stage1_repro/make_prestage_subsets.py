#!/usr/bin/env python3
"""Write a subset of a stage-1 prestage JSON (same files/steps, fewer samples, optionally fewer files).

Purpose: run stage-1 on a few samples / files only, e.g. the closure test of the reproduction profiles
  configs/switches/switches_repro_*.yaml (docs/reproduce_old_stage1.md). run_stage1.py reads
  prestage_output/processor_samples_<year>_NanoAODv<v>_<tag>.json via --prestage-tag <tag>, so the subset is
  written next to the source JSON as <source>_<tag>.json. The output holds only the selected sample keys:
  run_stage1.py reads every top-level key as a sample.
  --max-events N keeps, per sample, only the first files (prestage order) until N entries are reached;
  per-event MC weights stay the same (sumGenWgts comes from the sample metadata).

How to run (repo root; stdlib only):
  python scripts/stage1_repro/make_prestage_subsets.py --src <prestage json> --tag <Tag> \
      --samples s1 s2 ... [--max-events N] [--force]

Example (closure subset, 2022preEE):
  /work/pixi/global/.pixi/envs/default/bin/python scripts/stage1_repro/make_prestage_subsets.py \
      --src prestage_output/processor_samples_2022preEE_NanoAODv12.json --tag Closure \
      --samples data_C dyTo2L_M-50_incl vbf_powheg_dipole ttjets_dl wz_3lnu zz_4l --max-events 300000
"""
import argparse
import json
import os
import sys

p = argparse.ArgumentParser()
p.add_argument("--src", required=True)
p.add_argument("--tag", required=True)
p.add_argument("--samples", nargs="+", required=True)
p.add_argument("--force", action="store_true", help="overwrite an existing subset file")
p.add_argument("--max-events", type=int, default=0, help="per sample: first files until this many entries (0 = all)")
a = p.parse_args()

src = json.load(open(a.src))
missing = [s for s in a.samples if s not in src]
if missing:
    sys.exit(f"samples not in {a.src}: {missing}")
out = {s: src[s] for s in a.samples}  # sample keys only: run_stage1.py reads every top-level key as a sample
if a.max_events > 0:
    for s in a.samples:
        files, n = {}, 0
        for path, info in src[s]["files"].items():
            if n >= a.max_events:
                break
            files[path] = info
            n += int(info["num_entries"])
        out[s] = dict(src[s], files=files)
        print(f"  {s}: {len(files)}/{len(src[s]['files'])} files, {n} entries")
dst = a.src.replace(".json", f"_{a.tag}.json")
if os.path.exists(dst) and not a.force:
    sys.exit(f"{dst} exists (use --force)")
with open(dst, "w") as f:
    json.dump(out, f, indent=1)
print(f"wrote {dst}: {len(a.samples)} samples from {os.path.abspath(a.src)} (max_events={a.max_events})")
