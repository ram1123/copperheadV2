#!/usr/bin/env python3
"""
Example:
python scripts/get_yields.py \
    --input /work/projects/hmm/yun79/hmm_ntuples/copperheadV1clean/Run2_NanoV12_Apr24_2026_JetHornPuId_JerStrat3_UpdatedBtagWp_wQgl/stage1_output \
    -y 2017

time python scripts/get_yields.py \
    --input /depot/cms/users/hu1027/Hmumu_Categorization_Transformer_output/May20_2026Test_pairbias4_nominal_samples_transformer_scored/  \
    -y 2017 \
    --categorizer transformer-score \
    --output-csv yield_20May_transformer_0p92522.csv \
    --summary-output-csv yield_20May_transformer_0p92522_summary.csv
    

time python scripts/get_yields.py \
    --input /depot/cms/users/hu1027/Hmumu_Categorization_Transformer_output/May20_2026Test_pairbias4_nominal_samples_transformer_scored/  \
    -y 2017 \
    --categorizer cutbased \
    --output-csv yield_20May_cutbased_0p92522.csv \
    --summary-output-csv yield_20May_cutbased_0p92522_summary.csv

    /work/projects/hmm/shar1172/hmm_ntuples/copperheadV1clean/Run3_nanoAODv15_FilterEvents_Aug30_tightPassLepVeto_OfficialRecomendation

time python scripts/get_yields.py \
    --input /work/projects/hmm/shar1172/hmm_ntuples/copperheadV1clean/Run3_nanoAODv12_FilterEvents_Aug30_tightPassLepVeto_OfficialRecomendation_Systematics/stage1_output \
    --years all \
    --categorizer cutbased \
    --output-csv yield_Run3_nanoAODv12_FilterEvents_Aug30_tightPassLepVeto_OfficialRecomendation_Systematics.csv \
    --summary-output-csv yield_Run3_nanoAODv12_FilterEvents_Aug30_tightPassLepVeto_OfficialRecomendation_Systematics_summary.csv

time python scripts/get_yields.py \
    --input /eos/purdue/store/user/rasharma/hmm/reducedNtuples/copperheadV1clean/Run3_nanoAODv15_FilterJets_Dec14_UsingBaseline_NoSyst/stage1_output \
    --years 2024 \
    --categorizer cutbased \
    --output-csv Run3_nanoAODv15_FilterJets_Dec14_UsingBaseline_NoSyst/Run3_nanoAODv15_FilterJets_Dec14_UsingBaseline_NoSyst.csv \
    --summary-output-csv Run3_nanoAODv15_FilterJets_Dec14_UsingBaseline_NoSyst/Run3_nanoAODv15_FilterJets_Dec14_UsingBaseline_NoSyst_summary.csv


Selection grid: --regions, --categories, --jj-eta-regions and --njets-selections
each take a list (or `every` for all valid values of that option); yields are
computed for every compatible combination. Each sample is read once.

Samples come from configs/samples/samples_DY105.yaml (Run-3 DY: mll 105-160 only). For
Run-3 z-peak/full yields pass --sample-config configs/samples/samples.yaml. A sample
without parquet files stops the script unless --allow-missing-samples is given.

Stage-1 sync regression (CI, .github/workflows/sync-stage1.yml): explicit sample
directories, wgt_nominal as stored, JSON output, then compare:

python scripts/get_yields.py -y 2017 --keep-zpt-weight --no-summary \
    --samples data_B=test/output/label_output/stage1_output/2017/f1_0/data_B/0 \
              vbf_powheg_dipole=test/output/label_output/stage1_output/2017/f1_0/vbf_powheg_dipole/0 \
    --regions z-peak h-sidebands h-peak --categories every \
    --jj-eta-regions every --njets-selections every \
    --output-csv 2017_category_yields.csv --json-output 2017_category_yields.json

python scripts/get_yields.py --compare test/reference/2017_category_yields.json 2017_category_yields.json \
    --output-csv diff_category_yields_2017.csv
    # the diff CSV is removed when everything agrees, so "absent or empty" means OK

"""

import glob
import itertools
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import awkward as ak
import pandas as pd
import pyarrow.parquet as pq

# Your modules
from modules import selection
from modules.classify_year import is_run3
from modules.utils import get_compacted_path, logger
from modules.sample_config import get_bkg_sig_dicts
from modules.stage1_checks import check_jvm_event_veto, check_stage1_dir
from cli.common_argparser import build_common_parser

# ----------------------------------------------------------------------
# Fields to read
# ----------------------------------------------------------------------
V1_FIELDS_2COMPUTE: List[str] = [
    # "gjj_mass",  # handled dynamically
    "wgt_nominal",
    "separate_wgt_zpt",
    "nBtagLoose_nominal",
    "nBtagMedium_nominal",
    # "mu1_pt",
    # "mu2_pt",
    # "mu1_eta",
    # "mu2_eta",
    # "mu1_phi",
    # "mu2_phi",
    "dimuon_pt",
    "dimuon_eta",
    # "dimuon_phi",
    "dimuon_mass",
    "jet1_phi_nominal",
    "jet1_pt_nominal",
    "jet2_pt_nominal",
    "jet2_phi_nominal",
    "jet1_eta_nominal",
    "jet2_eta_nominal",
    "jj_mass_nominal",
    "jj_dEta_nominal",
    "event",
    "njets_nominal",
    # "nfatJets_drmuon",
    # "MET_pt",
]

TRANSFORMER_SCORE_FIELDS: List[str] = [
    "transf_vbf_score",
    "transf_vbf_logit",
    "transf_ggh_score",
    "transf_ggh_logit",
    "transf_bkg_score",
    "transf_bkg_logit",
]


def order_processes(processes: List[str]) -> List[str]:
    """
    Keep process order in the CSV as:
    data -> ggH -> VBF -> backgrounds
    """
    data_processes = []
    ggh_processes = []
    vbf_processes = []
    background_processes = []

    for process in sorted(processes):
        process_lower = process.lower()
        if "data" in process_lower:
            data_processes.append(process)
        elif process_lower.startswith("ggh"):
            ggh_processes.append(process)
        elif process_lower.startswith("vbf"):
            vbf_processes.append(process)
        else:
            background_processes.append(process)

    return data_processes + ggh_processes + vbf_processes + background_processes


def safe_divide(num: float, den: float) -> float:
    if den == 0:
        return float("inf") if num > 0 else 0.0
    return num / den


def safe_s_over_sqrt_sb(signal_yield: float, background_yield: float) -> float:
    denom = signal_yield + background_yield
    if denom <= 0:
        return 0.0
    return signal_yield / (denom ** 0.5)


def get_selected_njets(events) -> ak.Array:
    for field in ("njets_nominal", "njets"):
        if field in events.fields:
            return ak.fill_none(events[field], -999)
    raise KeyError("Neither 'njets_nominal' nor 'njets' found in selected events.")


def event_weights(events, keep_zpt_weight: bool = False):
    """MC event weights: wgt_nominal, with the Z-pT weight divided out unless keep_zpt_weight."""
    wgts = ak.fill_none(events["wgt_nominal"], 0.0)
    if not keep_zpt_weight and "separate_wgt_zpt" in events.fields:
        wgts = wgts / ak.fill_none(events["separate_wgt_zpt"], 1.0)
    return wgts


def weighted_yield_for_mask(events, mask, process: str, keep_zpt_weight: bool = False) -> float:
    if "data" in process.lower():
        return float(ak.sum(ak.values_astype(mask, "int64")))
    return float(ak.sum(event_weights(events, keep_zpt_weight)[mask]))


def sum_for_type(group: pd.DataFrame, sample_type: str, column: str) -> float:
    return group.loc[group["sample_type"] == sample_type, column].sum()


def resolve_input_layout(input_path: Path, years: List[str]) -> Tuple[str, Dict[str, Path]]:
    """
    Support both of these layouts:

    1. Legacy stage1 layout:
       <input>/<year>/f1_0/<sample>/<chunk>/*.parquet

    2. Direct sample-root layout:
       <input>/<sample>/**/*.parquet
    """
    year_dirs = {
        year: get_compacted_path(input_path / year / "f1_0")
        for year in years
        if (input_path / year).is_dir()
    }
    if year_dirs:
        missing_years = [year for year in years if year not in year_dirs]
        if missing_years:
            raise FileNotFoundError(
                "Input path looks like a year-organized stage1 directory, but these "
                f"years are missing: {missing_years}"
            )
        return "stage1", year_dirs

    if input_path.is_dir():
        parquet_files = glob.glob(str(input_path / "*" / "**" / "*.parquet"), recursive=True)
        if parquet_files:
            return "sample_root", {year: input_path for year in years}

    raise FileNotFoundError(
        "Unable to resolve input layout. Expected either "
        f"'<input>/<year>/f1_0/.../*.parquet' or '<input>/<sample>/**/*.parquet'. "
        f"Got: {input_path}"
    )


# ----------------------------------------------------------------------
# Core yield functions
# ----------------------------------------------------------------------
# Value of a grid option meaning "every valid value" (see --regions etc.)
EVERY = "every"

GRID_OPTIONS = {
    "regions": selection.VALID_MASS_REGIONS,
    "categories": selection.CATEGORIES,
    "jj_eta_regions": selection.VALID_JJ_ETA_REGIONS,
    "njets_selections": selection.VALID_NJETS_SELECTIONS,
}

# Columns that identify one yield row, and the columns compared by --compare
ROW_KEY = ["year", "sample", "categorizer", "region", "category", "jj_eta_region", "njets_selection"]
COUNT_COLUMNS = ["raw_events", "raw_events_0j", "raw_events_1j", "raw_events_2plusj"]
YIELD_COLUMNS = ["yield", "yield_0j", "yield_1j", "yield_2plusj"]
DEFAULT_COMPARE_REL_TOLERANCE = 1e-6

# Only for this script: the shared parser default also drives stage-2/3 and the plotters
DEFAULT_SAMPLE_CONFIG = "configs/samples/samples_DY105.yaml"


def expand_grid_option(name: str, values: List[str]) -> List[str]:
    valid = GRID_OPTIONS[name]
    if EVERY in values:
        return list(valid)
    bad = [v for v in values if v not in valid]
    if bad:
        raise ValueError(f"--{name.replace('_', '-')}: invalid {bad}; valid: {list(valid)} or '{EVERY}'")
    return list(values)


def selection_skip_reason(category: str, jj_eta_region: str, njets_selection: str, categorizer: str):
    """
    Why a (category, jj_eta_region, njets_selection) cell is not computed, or None.
    These are the combinations modules.selection rejects, or that can only be empty.
    """
    if njets_selection == "0" and jj_eta_region != "all":
        return "0-jet selection has no jets to region-split"
    if njets_selection == "1" and jj_eta_region in selection.PAIR_JJ_ETA_REGIONS:
        return "two-jet region with a 1-jet selection"
    if njets_selection == "2" and jj_eta_region in selection.SINGLE_JET_ETA_REGIONS:
        return "single-jet region with a >=2-jet selection"
    if categorizer == "cutbased" and category == "vbf" and njets_selection in ("0", "1"):
        return "cut-based VBF tag needs two jets"
    return None


def selection_grid(regions, categories, jj_eta_regions, njets_selections, categorizer):
    cells = []
    for region, category, jj_region, njets in itertools.product(
        regions, categories, jj_eta_regions, njets_selections
    ):
        if selection_skip_reason(category, jj_region, njets, categorizer) is None:
            cells.append((region, category, jj_region, njets))
    return cells


def find_process_parquet_files(load_path: str, process: str) -> List[str]:
    """Parquet files of `process` (a sample-dir glob) under a stage-1 year directory."""
    return sorted(glob.glob(os.path.join(load_path, process, "**", "*.parquet"), recursive=True))


def find_sample_dir_parquet_files(sample_dir: str) -> List[str]:
    """Parquet files anywhere under one sample directory (for --samples SAMPLE=DIR)."""
    return sorted(glob.glob(os.path.join(sample_dir, "**", "*.parquet"), recursive=True))


def processes_for_year(args, year: str) -> List[str]:
    """Sample-dir globs to process for `year` from --sample-config (plus data)."""
    if args.data_only:
        return [args.data_glob]
    _, _, combined_sample_dict = get_bkg_sig_dicts(yaml_path=args.sample_config, year=year)
    processes = {args.data_glob}
    for group_name, group_samples in combined_sample_dict.items():
        if group_name == "DYVBF" and not args.do_vbf_filter_study:
            continue
        processes.update(group_samples)
    return order_processes(list(processes))


def load_process_events(process: str, parquet_files: List[str], categorizer: str, jvm_event_veto: bool = False):
    """Read the columns the selection and the yields need; None if there are no files."""
    if not parquet_files:
        return None

    # without the tag column the selection falls back to the kinematic VBF cut
    fields = list(V1_FIELDS_2COMPUTE) + [selection.VBF_TAG_FIELD]
    if "data" not in process:
        fields.append("gjj_mass")  # DY VBF-filter overlap removal (do_vbf_filter_study)
    if categorizer == "transformer-score":
        fields.extend(f for f in TRANSFORMER_SCORE_FIELDS if f not in fields)

    if jvm_event_veto:
        fields.extend(selection.JVM_FIELDS)

    # Read only the columns the files have: e.g. gjj_mass and separate_wgt_zpt are
    # not in every sample. A column the selection really needs still fails there.
    available = set(pq.read_schema(parquet_files[0]).names)
    absent = [f for f in fields if f not in available]
    if absent:
        logger.debug("%s: columns not in stage-1 output, not read: %s", process, absent)
    fields = [f for f in fields if f in available]

    return ak.from_parquet(parquet_files, columns=fields)


def empty_yield_row(process, year, category, region, jj_eta_region, njets_selection, categorizer):
    return {
        "sample": process,
        "category": category,
        "region": region,
        "jj_eta_region": jj_eta_region,
        "njets_selection": njets_selection,
        "year": year,
        "categorizer": categorizer,
        **{c: 0 for c in COUNT_COLUMNS},
        **{c: 0.0 for c in YIELD_COLUMNS},
    }


def get_yield(
    events,
    process: str,
    year: str,
    category: str,
    region: str,
    categorizer: str,
    do_vbf_filter_study: bool,
    do_VH_veto: bool,
    jj_eta_region: str = "all",
    njets_selection: str = "inclusive",
    keep_zpt_weight: bool = False,
    jvm_event_veto: bool = False,
) -> Dict[str, Any]:
    """
    Yield of one (region, category, jj_eta_region, njets_selection) cell for one
    process, from its already-loaded events. Returns a dict row for a DataFrame.
    """
    row = empty_yield_row(process, year, category, region, jj_eta_region, njets_selection, categorizer)
    if events is None:
        return row

    cut_kwargs = dict(
        category=category,
        region_name=region,
        process=process,
        variation="nominal",
        do_vbf_filter_study=do_vbf_filter_study,
        do_VH_veto=do_VH_veto,
        jj_eta_region=jj_eta_region,
        njets_selection=njets_selection,
        year=year,
        jvm_event_veto=jvm_event_veto,
    )
    if categorizer == "transformer-score":
        events = selection.applyRegionCatCutsByScore(events, **cut_kwargs)
    else:
        events = selection.applyRegionCatCuts(events, **cut_kwargs)

    n_raw = int(ak.num(events, axis=0))
    njets_selected = get_selected_njets(events)
    njet_masks = {
        "0j": njets_selected == 0,
        "1j": njets_selected == 1,
        "2plusj": njets_selected >= 2,
    }

    if "data" in process.lower():
        yield_ = float(n_raw)  # data: yield is raw count
    else:
        yield_ = float(ak.sum(event_weights(events, keep_zpt_weight)))

    row["raw_events"] = n_raw
    row["yield"] = yield_
    for tag, mask in njet_masks.items():
        row[f"raw_events_{tag}"] = int(ak.sum(ak.values_astype(mask, "int64")))
        row[f"yield_{tag}"] = weighted_yield_for_mask(events, mask, process, keep_zpt_weight)
    return row


def compare_yield_json(reference: str, new: str, out_path: Path, tolerance: float) -> int:
    """
    Compare two --json-output files row by row (rows keyed by ROW_KEY).
    Event counts must match exactly, yields within the relative tolerance.
    Writes the mismatching rows to out_path, or removes out_path if there are none.
    Returns the number of mismatching rows.
    """
    def load(path):
        with open(path) as f:
            return {tuple(str(r[k]) for k in ROW_KEY): r for r in json.load(f)}

    ref_rows, new_rows = load(reference), load(new)
    mismatches = []
    for key in sorted(set(ref_rows) | set(new_rows)):
        r, n = ref_rows.get(key), new_rows.get(key)
        if r is None or n is None:
            status = "missing_in_reference" if r is None else "missing_in_new"
        elif any(r[c] != n[c] for c in COUNT_COLUMNS) or any(
            not math.isclose(r[c], n[c], rel_tol=tolerance, abs_tol=1e-9) for c in YIELD_COLUMNS
        ):
            status = "different"
        else:
            continue
        rec = dict(zip(ROW_KEY, key))
        rec["status"] = status
        for c in COUNT_COLUMNS + YIELD_COLUMNS:
            v_ref = None if r is None else r[c]
            v_new = None if n is None else n[c]
            rec[f"{c}_ref"] = v_ref
            rec[f"{c}_new"] = v_new
            rec[f"delta_{c}"] = None if (v_ref is None or v_new is None) else v_new - v_ref
        mismatches.append(rec)

    if not mismatches:
        print("[INFO] Yields agree with the reference.")
        if out_path.exists():
            out_path.unlink()
        return 0

    df = pd.DataFrame(mismatches)
    df.to_csv(out_path, index=False)
    short_cols = ROW_KEY[1:] + ["status", "raw_events_ref", "raw_events_new", "yield_ref", "yield_new"]
    with pd.option_context("display.width", 250, "display.max_rows", 100):
        print(df[short_cols].to_string(index=False))
    print(f"[INFO] Wrote {len(df)} mismatching yield rows to {out_path}")
    return len(df)


# ----------------------------------------------------------------------
# Main driver
# ----------------------------------------------------------------------
def main() -> None:
    parser = build_common_parser()
    parser.set_defaults(sample_config=DEFAULT_SAMPLE_CONFIG)
    parser.add_argument(
        "--categorizer",
        default="cutbased",
        choices=["cutbased", "transformer-score"],
        help=(
            "Categorization strategy for ggH/VBF yields. "
            "'cutbased' uses the existing jj-mass/jj-dEta selection, while "
            "'transformer-score' tags events using transf_vbf_score and "
            "transf_ggh_score."
        ),
    )
    parser.add_argument(
        "--data-only",
        action="store_true",
        help=(
            "Only compute yields for the data process (skip all MC). "
            "Faster, and immune to any MC sample that fails to load."
        ),
    )
    parser.add_argument(
        "--data-glob",
        default="data*",
        help=(
            "Sample-dir glob for the data process (matched under <load_path>/). "
            "Default 'data*' takes every era; e.g. 'data_[C-G]' to drop data_B."
        ),
    )
    parser.add_argument(
        "--output-csv",
        default="",
        help="Optional output CSV path override for the per-sample yields table.",
    )
    parser.add_argument(
        "--summary-output-csv",
        default="",
        help="Optional output CSV path override for the summary table.",
    )
    parser.add_argument(
        "--regions",
        nargs="+",
        default=["h-sidebands"],
        help=f"Dimuon-mass regions; '{EVERY}' for all of {list(selection.VALID_MASS_REGIONS)}.",
    )
    parser.add_argument(
        "--categories",
        nargs="+",
        default=["vbf"],
        help=f"Production categories; '{EVERY}' for all of {list(selection.CATEGORIES)}.",
    )
    parser.add_argument(
        "--jj-eta-regions",
        nargs="+",
        default=["all"],
        help=(
            "Jet-eta regions (modules.selection jj_eta_region; 'all' = no cut); "
            f"'{EVERY}' for all valid regions. Incompatible njets combinations are skipped."
        ),
    )
    parser.add_argument(
        "--njets-selections",
        nargs="+",
        default=["inclusive"],
        help=f"Jet multiplicities; '{EVERY}' for all of {list(selection.VALID_NJETS_SELECTIONS)}.",
    )
    parser.add_argument(
        "--samples",
        nargs="+",
        default=None,
        metavar="SAMPLE=DIR",
        help=(
            "Explicit samples instead of --input + --sample_config: each SAMPLE=DIR "
            "takes every parquet file under DIR. Needs a single -y year."
        ),
    )
    parser.add_argument(
        "--allow-missing-samples",
        action="store_true",
        help="Count samples without parquet files as zero (listed at the end) instead of stopping.",
    )
    parser.add_argument(
        "--keep-zpt-weight",
        action="store_true",
        help="Use wgt_nominal as stored. By default the Z-pT weight is divided out.",
    )
    parser.add_argument(
        "--no-summary",
        action="store_true",
        help="Skip the data/signal/background summary table (it needs --sample_config groups).",
    )
    parser.add_argument(
        "--jvm-event-veto",
        action="store_true",
        help="Drop events with a jet in a jet-veto-map region (Run 3, jet-mode stage-1; modules/selection.py).",
    )
    parser.add_argument(
        "--json-output",
        default="",
        help="Also write the per-sample yields rows as JSON (the input of --compare).",
    )
    parser.add_argument(
        "--compare",
        nargs=2,
        metavar=("REFERENCE_JSON", "NEW_JSON"),
        default=None,
        help=(
            "Only compare two --json-output files: event counts exactly, yields within "
            "--compare-tolerance. Mismatches go to --output-csv (default diff_yields.csv), "
            "which is removed when everything agrees."
        ),
    )
    parser.add_argument(
        "--compare-tolerance",
        type=float,
        default=DEFAULT_COMPARE_REL_TOLERANCE,
        help=f"Relative tolerance on yields for --compare (default {DEFAULT_COMPARE_REL_TOLERANCE:g}).",
    )
    args = parser.parse_args()

    if args.compare:
        compare_yield_json(
            args.compare[0],
            args.compare[1],
            Path(args.output_csv or "diff_yields.csv"),
            abs(args.compare_tolerance),
        )
        return

    # Environment setup
    cwd = str(Path.cwd())
    print(f"PWD: {cwd}")

    os.environ["PYTHONPATH"] = os.environ.get("PYTHONPATH", "") + f":{cwd}"
    os.environ["X509_USER_PROXY"] = f"{cwd}/voms_proxy.txt"
    os.environ["XRD_REQUESTTIMEOUT"] = "2400"

    print(f"PYTHONPATH: {os.environ['PYTHONPATH']}")

    # Physics / config toggles
    do_VH_veto = False
    do_vbf_filter_study = args.do_vbf_filter_study

    regions = expand_grid_option("regions", args.regions)
    categories = expand_grid_option("categories", args.categories)
    jj_eta_regions = expand_grid_option("jj_eta_regions", args.jj_eta_regions)
    njets_selections = expand_grid_option("njets_selections", args.njets_selections)
    grid = selection_grid(regions, categories, jj_eta_regions, njets_selections, args.categorizer)
    if not grid:
        raise ValueError("No compatible (region, category, jj_eta_region, njets_selection) combination.")
    print(f"Selection cells per sample: {len(grid)}")

    # Define all possible years we want to support
    ALL_YEARS = [
        # "2018",
        # "2017",
        # "2016preVFP",
        # "2016postVFP",
        "2022preEE",
        "2022postEE",
        "2023",
        "2023BPix",
        "2024",
        "2025",
        "2026"
    ]

    years_arg_explicit = any(
        token == "--years" or token.startswith("--years=") for token in sys.argv[1:]
    )

    sample_dirs: Dict[str, str] = {}
    if args.samples:
        if years_arg_explicit:
            raise ValueError("--samples takes one year (-y), not --years.")
        years = [args.year]
        for spec in args.samples:
            if "=" not in spec:
                raise ValueError(f"--samples expects SAMPLE=DIR, got '{spec}'")
            name, sample_dir = spec.split("=", 1)
            sample_dirs[name] = sample_dir
        if args.jvm_event_veto:
            check_jvm_event_veto(sample_dirs)
        load_paths_by_year = {}
        dataset_tag = "samples"
    else:
        if args.input_path == "":
            raise ValueError(
                "Missing input path. Please provide --input /path/to/stage1_output (or --samples)"
            )
        stage1_dir = Path(args.input_path)
        print(f"Using input base path: {stage1_dir}")
        if years_arg_explicit:
            years = ALL_YEARS if args.years == ["all"] else args.years
        else:
            years = [args.year]
        input_layout, load_paths_by_year = resolve_input_layout(stage1_dir, years)
        print(f"Resolved input layout: {input_layout}")
        for year in years:
            print(f"Resolved load path for {year}: {load_paths_by_year[year]}")
            check_stage1_dir(load_paths_by_year[year], args.jvm_event_veto)
        # For legacy stage1_output inputs, keep the historical tag naming.
        dataset_tag = (
            stage1_dir.parent.name if input_layout == "stage1" else stage1_dir.name
        )

    # Check every sample before reading any: a missing one would count as zero yield
    missing_samples: List[str] = []
    if not sample_dirs:
        for year in years:
            missing_samples += [
                f"{year}/{proc}"
                for proc in processes_for_year(args, year)
                if not find_process_parquet_files(str(load_paths_by_year[year]), proc)
            ]
        if missing_samples and not args.allow_missing_samples:
            raise FileNotFoundError(
                f"No parquet files for {len(missing_samples)} sample(s) of {args.sample_config}: "
                f"{missing_samples}. Use --allow-missing-samples to count them as zero."
            )

    # The Run-3 DY sample of the default list is generated in 105 < mll < 160 only
    no_z_peak_dy = (
        not args.data_only
        and not sample_dirs
        and Path(args.sample_config).name == Path(DEFAULT_SAMPLE_CONFIG).name
        and any(is_run3(year) for year in years)
        and any(region in ("z-peak", "full") for region in regions)
    )
    if no_z_peak_dy:
        logger.warning(
            "Run-3 DY in %s starts at mll = 105 GeV: z-peak/full yields miss the Z peak. "
            "Use --sample-config configs/samples/samples.yaml for them.",
            args.sample_config,
        )

    suffix = "_VHVeto" if do_VH_veto else ""
    if do_vbf_filter_study:
        suffix += "_vbf_filter_study"
    if args.jvm_event_veto:
        suffix += f"_{selection.JVM_LABEL_TAG}"
    categorizer_tag = args.categorizer.replace("-", "_")

    tagYear = "_".join(years)
    default_outfile = f"yield_{dataset_tag}_{categorizer_tag}{suffix}_{tagYear}_VBFgT0p966_V2.csv"
    # default_outfile = f"yield_{dataset_tag}_{categorizer_tag}{suffix}_{tagYear}.csv"
    outfile = Path(args.output_csv) if args.output_csv else Path("validation/figs/yields") / default_outfile
    outfile.parent.mkdir(parents=True, exist_ok=True)

    print(f"Will write yields to: {outfile}")

    if args.use_gateway:
        logger.warning("--use_gateway has no effect: this script reads the parquet itself, without Dask.")

    rows: List[Dict[str, Any]] = []

    for year in years:
        print("-" * 60)
        print(f"\n\nYear: {year}")

        if sample_dirs:
            processes = list(sample_dirs)
        else:
            processes = processes_for_year(args, year)
        print(f"Processes to compute yields for (total {len(processes)}):")
        print(processes)

        print("-" * 110)
        print(
            f"{'Process':30} {'Region':12} {'Category':9} {'jj_eta_region':26} {'njets':9}"
            f" {'Raw events':>10} {'Yield':>12}"
        )
        print("-" * 110)

        for proc in processes:
            if sample_dirs:
                parquet_files = find_sample_dir_parquet_files(sample_dirs[proc])
                if not parquet_files:
                    # an explicitly requested sample must not silently count as zero
                    raise FileNotFoundError(f"No parquet files for '{proc}' under '{sample_dirs[proc]}'")
            else:
                parquet_files = find_process_parquet_files(str(load_paths_by_year[year]), proc)
                if not parquet_files:
                    logger.warning(
                        "No parquet files found for '%s' under '%s'", proc, load_paths_by_year[year]
                    )

            # read each process once, then run every selection cell on it
            events = load_process_events(proc, parquet_files, args.categorizer, args.jvm_event_veto)
            for region, category, jj_region, njets in grid:
                row = get_yield(
                    events,
                    process=proc,
                    year=year,
                    category=category,
                    region=region,
                    categorizer=args.categorizer,
                    do_vbf_filter_study=do_vbf_filter_study,
                    do_VH_veto=do_VH_veto,
                    jj_eta_region=jj_region,
                    njets_selection=njets,
                    keep_zpt_weight=args.keep_zpt_weight,
                    jvm_event_veto=args.jvm_event_veto,
                )
                rows.append(row)
                print(
                    f"{proc:30} {region:12} {category:9} {jj_region:26} {njets:9}"
                    f" {row['raw_events']:10} {row['yield']:12.3f}"
                )

    df = pd.DataFrame(rows)

    # Write CSV
    df.to_csv(outfile, index=False)
    print(f"\nWrote {len(df)} rows to {outfile}")

    if args.json_output:
        json_rows = sorted(rows, key=lambda r: tuple(str(r[k]) for k in ROW_KEY))
        with open(args.json_output, "w") as f:
            json.dump(json_rows, f, indent=1, sort_keys=True)
            f.write("\n")
        print(f"Wrote {len(json_rows)} rows to {args.json_output}")

    if missing_samples:
        logger.warning("Samples without parquet files, counted as zero: %s", missing_samples)

    if args.no_summary:
        return

    # Print sum of data / signal / background per (year, category, region, jet selection)
    df2 = df.copy()
    df2["is_data"] = df2["sample"].str.contains("data", case=False, regex=False)
    signal_samples_by_year: Dict[str, set[str]] = {}
    ggh_samples_by_year: Dict[str, set[str]] = {}
    vbf_samples_by_year: Dict[str, set[str]] = {}
    background_samples_by_year: Dict[str, set[str]] = {}
    # Per-year map of background group name (e.g. "TOP", "VV", "EWK", "DY") ->
    # its sample names, so the summary can break the single background_yield
    # total down by physics process instead of only reporting the sum.
    bkg_group_samples_by_year: Dict[str, Dict[str, set[str]]] = {}
    all_bkg_groups: set[str] = set()
    for year in years:
        bkg_sample_dict, sig_sample_dict, _ = get_bkg_sig_dicts(
            yaml_path=args.sample_config,
            year=year,
        )
        signal_samples_by_year[year] = set(
            sample for samples in sig_sample_dict.values() for sample in samples
        )
        ggh_samples_by_year[year] = set(sig_sample_dict.get("GGH", []))
        vbf_samples_by_year[year] = set(sig_sample_dict.get("VBF", []))
        background_samples_by_year[year] = set(
            sample for samples in bkg_sample_dict.values() for sample in samples
        )
        bkg_group_samples_by_year[year] = {
            group: set(samples) for group, samples in bkg_sample_dict.items()
        }
        all_bkg_groups.update(bkg_sample_dict.keys())

    def classify_sample(row: pd.Series) -> str:
        sample = row["sample"]
        year = row["year"]
        if "data" in sample.lower():
            return "data"
        if sample in signal_samples_by_year.get(year, set()):
            return "signal"
        if sample in background_samples_by_year.get(year, set()):
            return "background"
        return "other"

    df2["sample_type"] = df2.apply(classify_sample, axis=1)
    summary = (
        df2.groupby(
            ["year", "category", "region", "jj_eta_region", "njets_selection", "categorizer"],
            as_index=False,
        )
        .apply(
            lambda g: pd.Series({
                "data_yield": g.loc[g["sample_type"] == "data", "yield"].sum(),
                "ggh_yield": g.loc[
                    g["sample"].isin(ggh_samples_by_year.get(g.name[0], set())), "yield"
                ].sum(),
                "vbf_yield": g.loc[
                    g["sample"].isin(vbf_samples_by_year.get(g.name[0], set())), "yield"
                ].sum(),
                "signal_yield": g.loc[g["sample_type"] == "signal", "yield"].sum(),
                "background_yield": g.loc[g["sample_type"] == "background", "yield"].sum(),
                **{
                    f"bkg_yield_{group}": g.loc[
                        g["sample"].isin(
                            bkg_group_samples_by_year.get(g.name[0], {}).get(group, set())
                        ),
                        "yield",
                    ].sum()
                    for group in sorted(all_bkg_groups)
                },
                "mc_yield": g.loc[
                    g["sample_type"].isin(["signal", "background"]), "yield"
                ].sum(),
                "data_minus_bkg": (
                    g.loc[g["sample_type"] == "data", "yield"].sum()
                    - g.loc[g["sample_type"] == "background", "yield"].sum()
                ),
                "data_minus_mc": (
                    g.loc[g["sample_type"] == "data", "yield"].sum()
                    - g.loc[g["sample_type"].isin(["signal", "background"]), "yield"].sum()
                ),
                "s_over_sqrt_s_plus_b": safe_s_over_sqrt_sb(
                    g.loc[g["sample_type"] == "signal", "yield"].sum(),
                    g.loc[g["sample_type"] == "background", "yield"].sum(),
                ),
                "s_over_b": safe_divide(
                    g.loc[g["sample_type"] == "signal", "yield"].sum(),
                    g.loc[g["sample_type"] == "background", "yield"].sum(),
                ),
                "signal_purity": safe_divide(
                    g.loc[g["sample_type"] == "signal", "yield"].sum(),
                    g.loc[g["sample_type"] == "signal", "yield"].sum()
                    + g.loc[g["sample_type"] == "background", "yield"].sum(),
                ),
                "data_yield_0j": sum_for_type(g, "data", "yield_0j"),
                "data_yield_1j": sum_for_type(g, "data", "yield_1j"),
                "data_yield_2plusj": sum_for_type(g, "data", "yield_2plusj"),
                "signal_yield_0j": sum_for_type(g, "signal", "yield_0j"),
                "signal_yield_1j": sum_for_type(g, "signal", "yield_1j"),
                "signal_yield_2plusj": sum_for_type(g, "signal", "yield_2plusj"),
                "background_yield_0j": sum_for_type(g, "background", "yield_0j"),
                "background_yield_1j": sum_for_type(g, "background", "yield_1j"),
                "background_yield_2plusj": sum_for_type(g, "background", "yield_2plusj"),
                "data_frac_0j": safe_divide(
                    sum_for_type(g, "data", "yield_0j"),
                    g.loc[g["sample_type"] == "data", "yield"].sum(),
                ),
                "data_frac_1j": safe_divide(
                    sum_for_type(g, "data", "yield_1j"),
                    g.loc[g["sample_type"] == "data", "yield"].sum(),
                ),
                "data_frac_2plusj": safe_divide(
                    sum_for_type(g, "data", "yield_2plusj"),
                    g.loc[g["sample_type"] == "data", "yield"].sum(),
                ),
                "signal_frac_0j": safe_divide(
                    sum_for_type(g, "signal", "yield_0j"),
                    g.loc[g["sample_type"] == "signal", "yield"].sum(),
                ),
                "signal_frac_1j": safe_divide(
                    sum_for_type(g, "signal", "yield_1j"),
                    g.loc[g["sample_type"] == "signal", "yield"].sum(),
                ),
                "signal_frac_2plusj": safe_divide(
                    sum_for_type(g, "signal", "yield_2plusj"),
                    g.loc[g["sample_type"] == "signal", "yield"].sum(),
                ),
                "background_frac_0j": safe_divide(
                    sum_for_type(g, "background", "yield_0j"),
                    g.loc[g["sample_type"] == "background", "yield"].sum(),
                ),
                "background_frac_1j": safe_divide(
                    sum_for_type(g, "background", "yield_1j"),
                    g.loc[g["sample_type"] == "background", "yield"].sum(),
                ),
                "background_frac_2plusj": safe_divide(
                    sum_for_type(g, "background", "yield_2plusj"),
                    g.loc[g["sample_type"] == "background", "yield"].sum(),
                ),
                "ggh_fraction_of_signal": safe_divide(
                    g.loc[
                        g["sample"].isin(ggh_samples_by_year.get(g.name[0], set())), "yield"
                    ].sum(),
                    g.loc[g["sample_type"] == "signal", "yield"].sum(),
                ),
                "vbf_fraction_of_signal": safe_divide(
                    g.loc[
                        g["sample"].isin(vbf_samples_by_year.get(g.name[0], set())), "yield"
                    ].sum(),
                    g.loc[g["sample_type"] == "signal", "yield"].sum(),
                ),
                "data_over_mc": safe_divide(
                    g.loc[g["sample_type"] == "data", "yield"].sum(),
                    g.loc[g["sample_type"].isin(["signal", "background"]), "yield"].sum(),
                ),
                "data_over_bkg": safe_divide(
                    g.loc[g["sample_type"] == "data", "yield"].sum(),
                    g.loc[g["sample_type"] == "background", "yield"].sum(),
                ),
            })
        )
        .reset_index(drop=True)
    )
    print("\n=== Data / Signal / Background yield summary ===")
    print(summary.to_string(index=False))

    # add  summary to the output CSV as well
    default_summary_outfile = (
        f"yield_summary_{dataset_tag}_{categorizer_tag}{suffix}_{tagYear}_VBFgT0p966_V2.csv"
        # f"yield_summary_{dataset_tag}_{categorizer_tag}{suffix}_{tagYear}.csv"
    )
    summary_outfile = (
        args.summary_output_csv if args.summary_output_csv else default_summary_outfile
    )
    summary.to_csv(summary_outfile, index=False)
    print(f"\nWrote summary to {summary_outfile}")



if __name__ == "__main__":
    main()
