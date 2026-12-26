"""
Record which NanoAOD branches stage-1 reads, and write them to configs/stage1_preload_columns.yaml.

run_stage1.py preloads these branches in one bulk read per chunk instead of ~200 lazy per-branch
XRootD round trips. This script runs the real CopperheadRunnerAdapter on the first chunk of the first
file of each sample (virtual NanoEvents, coffea access log on) and writes the union of the branches
read. A branch missing from the list only falls back to a lazy read, so an incomplete list costs
speed, never correctness. Re-run after changing which branches stage-1 reads, or for a new switches
profile (--merge keeps the existing columns). The parquet it writes goes to --scratch.

How to run (repo root; needs a valid VOMS proxy for remote files):
  ./run_in_pixi.sh ci python scripts/record_stage1_preload_columns.py --year <year> --nanoaodv <v> \
      --prestage-json <processor_samples_*.json> --samples <s1,s2,...> \
      --switches <switches.yaml>[,<switches2.yaml>] --scratch <dir> [--entries N] [--merge]

Example:
  ./run_in_pixi.sh ci python scripts/record_stage1_preload_columns.py --year 2024 --nanoaodv 15 \
      --prestage-json prestage_output/processor_samples_2024_NanoAODv15_LumiSplit.json \
      --samples data_E,dyTo2Mu_M-105To160_aMCatNLO,vbf_aMCatNLO,ggh_powhegPS,ttjets_dl \
      --switches configs/switches/switches_official_systematics.yaml,configs/switches/switches_official_lepton_ip_veto_systematics.yaml \
      --scratch /tmp/preload_record --merge
"""
import argparse
import datetime
import json
import os
import sys

import uproot
from coffea.nanoevents import NanoAODSchema, NanoEventsFactory
from omegaconf import DictConfig, ListConfig, OmegaConf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cli.common_argparser import resolve_dataset_yaml_file  # noqa: E402
from modules.get_sample_info import get_golden_json  # noqa: E402
from modules.utils import absolutize_config  # noqa: E402
from src.lib.get_parameters import getParametersForYr  # noqa: E402
from src.stage1.runner_adapter import CopperheadRunnerAdapter  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_OUT = os.path.join(REPO, "configs", "stage1_preload_columns.yaml")
RESERVED = {"dataset", "filename", "treename", "entrystart", "entrystop"}


def build_config(year, switches, dataset_yaml):
    # same steps as run_stage1.py
    cfg = getParametersForYr("./configs/parameters/", "2018" if "2018" in year else year, switches_path=switches)
    if isinstance(cfg, (DictConfig, ListConfig)):
        cfg = OmegaConf.to_container(cfg, resolve=True)
    cfg["lumimask"] = get_golden_json(dataset_yaml, year)
    return absolutize_config(cfg, REPO)


def record_one(cfg, dataset_yaml, sample, sample_name, nanoaodv, entries, scratch):
    fname, finfo = next(iter(sample["files"].items()))
    metadata = {k: v for k, v in sample["metadata"].items() if k not in RESERVED}
    metadata.update({"NanoAODv": nanoaodv, "dataset": sample_name, "filename": fname, "treename": "Events"})
    stop = min(entries, finfo["num_entries"])
    metadata.update({"entrystart": 0, "entrystop": stop})
    log = []
    with uproot.open({fname: None}, timeout=120) as f:
        events = NanoEventsFactory.from_root(
            file=f, treepath="Events", schemaclass=NanoAODSchema, metadata=metadata,
            access_log=log, mode="virtual", entry_start=0, entry_stop=stop,
        ).events()
        adapter = CopperheadRunnerAdapter(
            config=cfg, dataset_yaml_file=dataset_yaml,
            save_path=os.path.join(scratch, sample_name), test_mode=False, isCutflow=False,
        )
        adapter.process(events)
    return {x.branch for x in log}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--year", required=True)
    ap.add_argument("--nanoaodv", type=int, required=True)
    ap.add_argument("--prestage-json", required=True)
    ap.add_argument("--samples", required=True, help="comma-separated sample names in the prestage JSON")
    ap.add_argument("--switches", required=True, help="comma-separated switches YAMLs; the union is recorded")
    ap.add_argument("--dataset-yaml", default=None, help="default: the one run_stage1.py resolves for year/version")
    ap.add_argument("--entries", type=int, default=100_000)
    ap.add_argument("--scratch", required=True, help="where the (discarded) stage-1 parquet is written")
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--merge", action="store_true", help="keep the columns already in --out")
    a = ap.parse_args()

    default_yaml = f"configs/datasets/dataset_nanoAODv{a.nanoaodv}_run3.yaml"
    dataset_yaml = os.path.abspath(resolve_dataset_yaml_file(a.dataset_yaml or default_yaml, a.year, a.nanoaodv))
    samples = json.load(open(a.prestage_json))
    # fail before the first (slow) record, not after; nothing is written until the end
    missing = [s for s in a.samples.split(",") if s not in samples]
    if missing:
        sys.exit(f"not in {a.prestage_json}: {', '.join(missing)}\navailable: {', '.join(sorted(samples))}")
    columns = set()
    if a.merge and os.path.exists(a.out):
        columns |= set(OmegaConf.to_container(OmegaConf.load(a.out))["columns"])
    for switches in a.switches.split(","):
        cfg = build_config(a.year, switches, dataset_yaml)
        for s in a.samples.split(","):
            got = record_one(cfg, dataset_yaml, samples[s], s, a.nanoaodv, a.entries, os.path.join(a.scratch, os.path.basename(switches)))
            print(f"{os.path.basename(switches)} {s}: {len(got)} branches ({len(got - columns)} new)")
            columns |= got

    header = (
        "# NanoAOD branches stage-1 preloads in one bulk read per chunk (run_stage1.dataset_loop).\n"
        "# Branches not listed are still read lazily, and listed branches absent from a file are skipped.\n"
        "# Disable with STAGE1_PRELOAD=0. Generated by scripts/record_stage1_preload_columns.py:\n"
        f"#   {datetime.date.today()}  year={a.year} v{a.nanoaodv}  samples={a.samples}\n"
        f"#   switches={a.switches}{'  (merged with previous list)' if a.merge else ''}\n"
    )
    with open(a.out, "w") as fh:
        fh.write(header)
        fh.write("columns:\n")
        fh.writelines(f"  - {c}\n" for c in sorted(columns))
    print(f"wrote {len(columns)} columns to {a.out}")


if __name__ == "__main__":
    main()
