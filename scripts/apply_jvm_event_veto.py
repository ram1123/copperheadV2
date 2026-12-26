#!/usr/bin/env python3
"""
Purpose: get the event-mode jet-veto-map (JVM) selection from a jet-mode stage-1 production, without rerunning stage-1.
  Copies <base>/<label>/stage1_output/<year>/compacted to <base>/<label>_JVMEventVeto/..., without the events that have
  a jet in a vetoed region (jvm_has_vetoed_jet; for older ntuples PuppiMET_sumEt == 0, which jet mode sets in them).
  Then run every later step as usual with -l <label>_JVMEventVeto. The output is almost as large as the input.
How to run (repo root; after compaction, not while another job uses the same Dask Gateway cluster):
  ./run_in_pixi.sh default python scripts/apply_jvm_event_veto.py -l <label> -y <year> [<year> ...] [--dry-run]
  --dry-run only prints the event counts per sample. Without --use_gateway it runs on a local Dask cluster.
Example:
  ./run_in_pixi.sh default python scripts/apply_jvm_event_veto.py -y 2024 2025 2026 --use_gateway \
      -l Run3_nanoAODv15_FilterJets_Dec23_UsingBaseline_Syst
"""
import argparse
import getpass
import json
import shutil
import sys
from pathlib import Path

import awkward as ak
import pyarrow.compute as pc
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from modules.dask_utils import close_dask_client, get_dask_client  # noqa: E402
from modules.git_utils import get_git_commit  # noqa: E402

FLAG, FALLBACK = "jvm_has_vetoed_jet", "PuppiMET_sumEt"
MIN_EVENTS = 1000  # a flag-less sample this large must have vetoed events, else its stage-1 was not in jet mode


def count_events(path):
    """(events, events to keep, has the flag column) of one file."""
    has_flag = FLAG in pq.read_schema(path).names
    col = pq.read_table(path, columns=[FLAG if has_flag else FALLBACK]).column(0)
    keep = pc.equal(col, False) if has_flag else pc.not_equal(col, 0)
    return len(col), pc.sum(keep).as_py() or 0, has_flag


def write_kept(path, out_path):
    events = ak.from_parquet(path)
    keep = events[FLAG] == False if FLAG in events.fields else events[FALLBACK] != 0  # noqa: E712 (awkward)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    ak.to_parquet(events[ak.fill_none(keep, False)], out_path)
    return pq.read_metadata(out_path).num_rows


def process_year(client, in_year, out_year, dry_run):
    src, out = in_year / "compacted", out_year / "compacted"
    files = sorted(src.glob("*/*/*.parquet"))
    if not files:
        raise FileNotFoundError(f"No {src}/<sample>/*/*.parquet: run the compaction first")
    if out.exists() and not dry_run:
        raise FileExistsError(f"{out} exists; move it aside to redo it")

    counts = client.gather(client.map(count_events, [str(f) for f in files], pure=False))
    summary = {}
    for f, (n, kept, has_flag) in zip(files, counts):
        s = summary.setdefault(f.relative_to(src).parts[0], {"events": 0, "kept": 0, "flag": True})
        s["events"] += n
        s["kept"] += kept
        s["flag"] &= has_flag
    bad = []
    for sample, s in summary.items():
        note = "" if s["flag"] else f"  (no {FLAG}: used {FALLBACK} == 0)"
        if not s["flag"] and s["kept"] == s["events"]:
            note += "  WARNING: no vetoed event"
            if s["events"] >= MIN_EVENTS:
                bad.append(sample)
        print(f"{sample:40s} {s['events']:>12,} -> {s['kept']:>12,}{note}")
    if bad:
        raise ValueError(f"{src}: stage-1 of {bad} was not run with do_jet_veto_maps_filterJets")
    if dry_run:
        return

    # written to compacted.partial and renamed at the end, so later steps never read an incomplete copy
    partial = out_year / "compacted.partial"
    if partial.exists():
        shutil.rmtree(partial)
    jobs = [(f, kept) for f, (_, kept, _) in zip(files, counts) if kept]
    written = client.gather(client.map(
        write_kept, [str(f) for f, _ in jobs], [str(partial / f.relative_to(src)) for f, _ in jobs], pure=False))
    if written != [kept for _, kept in jobs]:
        raise RuntimeError(f"Event counts of {partial} do not match the input")
    for pattern in ("switches_used_*.yaml", "git_info_*.txt"):  # how the stage-1 was made
        for f in in_year.glob(pattern):
            shutil.copy2(f, out_year)
    info = {"source": str(src), "git_commit": get_git_commit(), "samples": summary}
    (out_year / "jvm_event_veto.json").write_text(json.dumps(info, indent=2))
    partial.rename(out)
    print(f"Wrote {out}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-l", "--label", required=True, help="label of the jet-mode stage-1 production")
    p.add_argument("-y", "--years", nargs="+", required=True)
    p.add_argument("--base", type=Path, help="directory of the labels",
                   default=Path(f"/work/projects/hmm/{getpass.getuser()}/hmm_ntuples/copperheadV1clean"))
    p.add_argument("--use_gateway", action="store_true")
    p.add_argument("--cluster_index", type=int, default=0)
    p.add_argument("--n-workers", type=int, default=8, help="local cluster only")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    client = get_dask_client(args.use_gateway, n_workers=args.n_workers, cluster_index=args.cluster_index)
    for year in args.years:
        print(f"--- {year}")
        process_year(client, args.base / args.label / "stage1_output" / year,
                     args.base / f"{args.label}_JVMEventVeto" / "stage1_output" / year, args.dry_run)
    close_dask_client()


if __name__ == "__main__":
    main()
