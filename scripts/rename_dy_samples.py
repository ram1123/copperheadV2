#!/usr/bin/env python3
"""
Purpose: rename the DY samples so that every name carries its MC generator (_aMCatNLO, _powheg, _MiNNLO, _MLM) in the
  configs, prestage JSONs, sync references and code. Existing ntuple folders are NOT touched.
  Left alone on purpose: switches_repro_*, trials.yml, _archive/_provenance, hard-coded paths of old ntuples,
  scripts/sync_group_comparison_hists.py (reads the Dec14 label, which has the old folder names).
How to run (never while a stage-1/2/3 job runs from the same checkout: jobs re-read these files; --apply refuses then):
  python scripts/rename_dy_samples.py [--root DIR] [--apply]      (default: dry run; safe to repeat)
Example:
  /work/pixi/global/.pixi/envs/default/bin/python scripts/rename_dy_samples.py --apply
"""
import argparse
import glob
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
from modules.stage1_checks import DY_RENAMES as RENAMES  # noqa: E402

# whole names only, so dy_VBF_filter_NewZWgt or an already renamed sample does not match
NAME_RE = re.compile(r"(?<![\w-])(" + "|".join(map(re.escape, sorted(RENAMES, key=len, reverse=True))) + r")(?![\w-])")

FILES = [
    "configs/datasets/*.yaml", "configs/samples/*.yaml", "configs/dnn_run*_vbf.yaml", "configs/skip_stage1_run.py",
    "configs/switches/switches_*.yaml", "prestage_output/processor_samples_*.json",
    "test/reference/2022preEE_*.json", ".github/workflows/sync-stage1.yml", "scripts/update_sync_references.sh",
    "modules/get_sample_info.py", "plotter/plot_2d.py", "plotter/plot_vbfdnn_input_features_compare.py",
    "plotter/quick_plot_dy.py", "plotter/stitchingValidation.py", "scripts/jetPUId_yieldTable.py",
    "scripts/merge_prestage_samples.py", "scripts/record_stage1_preload_columns.py", "scripts/split_dy_by_gjj_mass.py",
    "scripts/stage2_vbf_hist_validation.py", "docs/Run3_selection_and_samples.md", "docs/Run3_2024_2025_2026_MC_split.md",
]
# (file, old, new): these also accept the old folder names
CODE = [
    ("run_stage2_vbf.py", 'stage1_path / "dy_VBF_filter" / "*"', 'stage1_path / "dy_VBF_filter*" / "*"'),
    ("run_stage2.py", '/dy*incl/*/*.parquet', '/dy*incl*/*/*.parquet'),
    ("src/lib/ebeMassResCalibration/getCalibrationFactor.py", 'dy_candidates = ["dyTo2L_M-50_incl", ',
     'dy_candidates = ["dyTo2L_M-50_incl_aMCatNLO", "dyTo2L_M-50_incl", '),
]
REF = ("test/reference/2022preEE_cutflow_dyTo2L_M-50_incl_0.json",
       "test/reference/2022preEE_cutflow_dyTo2L_M-50_incl_aMCatNLO_0.json")


def new_text(rel, text):
    text, n = NAME_RE.subn(lambda m: RENAMES[m.group(1)], text)
    base = os.path.basename(rel)
    if base == "dataset_nanoAODv12_run3.yaml":  # only the 2022 blocks, whose dataset is madgraphMLM
        text, k = re.subn(r"dy_M-50_aMCatNLO(:\s*\n\s*skip_sample:[^\n]*\n\s*datasets:\s*\n\s*- /DYJetsToLL_M-50\S*madgraphMLM)",
                          r"dy_M-50_MLM\1", text)
        n += k
    elif re.fullmatch(r"processor_samples_2022(pre|post)EE_NanoAODv12\.json", base):
        text, k = re.subn(r'"dy_M-50_aMCatNLO"', '"dy_M-50_MLM"', text)  # key and metadata.dataset
        n += k
    elif base == "dataset_nanoAODv9_run2.yaml":
        text, k = re.subn(r"\bdy_M-50(:\s*/DYJetsToMuMu\S*MiNNLO)", r"dy_M-50_MiNNLO\1", text)
        n += k
    elif base == "skip_stage1_run.py" and '"dy_M-50_MLM"' not in text:  # keep the renamed sample skipped
        text, k = re.subn(r'^( *)"dy_M-50_aMCatNLO",', r'\1"dy_M-50_aMCatNLO",\n\1"dy_M-50_MLM",', text, flags=re.M)
        n += k
    return text, n


def running_jobs(root):
    jobs, own, pid = [], set(), os.getpid()
    while pid > 1:  # this process and the shells that started it
        own.add(str(pid))
        with open(f"/proc/{pid}/stat") as f:
            pid = int(f.read().rsplit(")", 1)[1].split()[1])
    for d in glob.glob("/proc/[0-9]*"):
        if os.path.basename(d) in own:
            continue
        try:
            cmd = open(d + "/cmdline").read().replace("\0", " ")
            if os.path.realpath(d + "/cwd") == root and re.search(r"snakemake -s|bin/snakemake|run_stage\d|run_analysis_pipeline|run_prestage|stage2_sh", cmd):
                jobs.append(f"{os.path.basename(d)}: {' '.join(cmd.split())[:110]}")
        except OSError:
            continue
    return jobs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
    ap.add_argument("--apply", action="store_true", help="write the changes")
    args = ap.parse_args()
    root = os.path.realpath(args.root)
    jobs = running_jobs(root)
    if jobs:
        print("Pipeline jobs running from this checkout:\n  " + "\n  ".join(jobs))
        if args.apply:
            sys.exit("REFUSED: wait for them to finish.")

    out, problems = {}, []
    for pattern in FILES:
        paths = [p for p in sorted(glob.glob(f"{root}/{pattern}")) if "switches_repro_" not in p]
        if not paths:
            problems.append(f"no file for {pattern}")
        for path in paths:
            with open(path, newline="") as f:
                old = f.read()
            new, n = new_text(path, old)
            if n:
                out[path] = (new, n)
    for rel, a, b in CODE:
        path = f"{root}/{rel}"
        with open(path, newline="") as f:
            old = f.read()
        if b in old:
            continue
        if old.count(a) != 1:
            problems.append(f"{rel}: expected one {a!r}, found {old.count(a)}")
            continue
        out[path] = (old.replace(a, b), 1)
    if problems:
        sys.exit("STOP, nothing written:\n  " + "\n  ".join(problems))

    for path, (new, n) in out.items():
        print(f"{n:5d}  {os.path.relpath(path, root)}")
        if args.apply:
            with open(path, "w", newline="") as f:
                f.write(new)
    src, dst = (f"{root}/{p}" for p in REF)
    if os.path.exists(src) and not os.path.exists(dst):
        print(f" move  {REF[0]} -> {os.path.basename(dst)}")
        if args.apply:
            os.rename(src, dst)
    print(f"{len(out)} files {'changed' if args.apply else 'would change (dry run)'}")


if __name__ == "__main__":
    main()
