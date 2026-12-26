"""
Add or replace samples in a live prestage JSON with the entries of another prestage JSON (e.g. a staging
prestage of new samples), so prestage_output/ keeps one file per year (docs/Run3_2024_2025_2026_MC_split.md).
The other samples are kept as they are and the file keeps its own JSON layout. The previous file is first
copied to <target dir>/_archive/<target name>_<archive suffix>.json; an existing archive is never overwritten.
Refuses to add an MC sample without psSumwRatio to a file whose MC samples all carry it (LumiSplit files).

How to run (repo root):
    ./run_in_pixi.sh default python scripts/merge_prestage_samples.py --source <new.json> --target <live.json> \
        --samples <name> [<name> ...] --archive-suffix <tag> [--dry-run]

Example:
    S=prestage_output/_staging_Dec15_DY105ext1_TTto4Q
    ./run_in_pixi.sh default python scripts/merge_prestage_samples.py \
        --source $S/processor_samples_2024_NanoAODv15_LumiSplitNewPS.json \
        --target prestage_output/processor_samples_2024_NanoAODv15_LumiSplit.json \
        --samples dyTo2Mu_M-105To160_aMCatNLO ttjets_fh --archive-suffix preDY105ext1TT4Q_Dec15 --dry-run
"""
import argparse
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from modules.prestage_json import PROVENANCE_KEY, merged_provenance, samples_only

LAYOUTS = ({"indent": 4}, {"indent": 2, "sort_keys": True}, {"indent": 2}, {"indent": 4, "sort_keys": True})


def detect_layout(raw, data):
    for kw in LAYOUTS:
        text = json.dumps(data, **kw)
        if raw in (text, text + "\n"):
            return kw, raw.endswith("\n")
    raise SystemExit("target layout not recognised; refusing to rewrite it with a different layout")


def describe(entry):
    m = entry["metadata"]
    return f"{len(entry['files'])} files, nGenEvts={m.get('nGenEvts')}, das_datasets={len(m.get('das_datasets') or [])}"


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--source", required=True)
    p.add_argument("--target", required=True)
    p.add_argument("--samples", nargs="+", required=True)
    p.add_argument("--archive-suffix", required=True)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    source = json.load(open(args.source))
    raw = open(args.target).read()
    target = json.loads(raw)
    layout, trailing_nl = detect_layout(raw, target)

    target_mc = [v for v in samples_only(target).values() if v["metadata"].get("is_mc")]
    needs_ps = bool(target_mc) and all("psSumwRatio" in v["metadata"] for v in target_mc)
    for name in args.samples:
        if name not in source:
            raise SystemExit(f"{name} not in {args.source}")
        entry = source[name]
        if not entry.get("files"):
            raise SystemExit(f"{name}: no files in {args.source}")
        if needs_ps and entry["metadata"].get("is_mc") and "psSumwRatio" not in entry["metadata"]:
            raise SystemExit(f"{name}: no psSumwRatio, but every MC sample of {args.target} has one")
        old = f"replaces [{describe(target[name])}]" if name in target else "new sample"
        print(f"{name}: [{describe(entry)}] {old}")
        target[name] = entry

    # source runs of the merged samples go to the top-level block, not into each sample
    if PROVENANCE_KEY in target:
        kept = [s for s in samples_only(target) if s not in args.samples]
        runs = merged_provenance([{PROVENANCE_KEY: target[PROVENANCE_KEY]}], kept)
        for key, run in merged_provenance([source], args.samples).items():
            entry = runs.setdefault(key, {**run, "samples": []})
            entry["samples"] = sorted(set(entry["samples"]) | set(run["samples"]))
        target[PROVENANCE_KEY] = dict(sorted(runs.items()))
        for name in args.samples:
            target[name]["metadata"].pop("provenance", None)

    archive = os.path.join(os.path.dirname(args.target) or ".", "_archive",
                           os.path.basename(args.target).replace(".json", f"_{args.archive_suffix}.json"))
    if os.path.exists(archive):
        raise SystemExit(f"archive {archive} exists; pick another --archive-suffix")
    if args.dry_run:
        print(f"dry run: would archive {args.target} -> {archive} and rewrite it ({len(samples_only(target))} samples, layout {layout})")
        return 0
    os.makedirs(os.path.dirname(archive), exist_ok=True)
    shutil.copy2(args.target, archive)
    text = json.dumps(target, **layout) + ("\n" if trailing_nl else "")
    tmp = args.target + ".tmp"
    with open(tmp, "w") as fh:
        fh.write(text)
    os.replace(tmp, args.target)
    print(f"archived {args.target} -> {archive}; wrote {len(samples_only(target))} samples")
    return 0


if __name__ == "__main__":
    sys.exit(main())
