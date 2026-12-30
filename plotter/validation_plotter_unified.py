"""
Data/MC control plots from stage-1 output, per year x category x dimuon-mass region x njets.
Data are blinded in 120 <= m_mumu < 130 GeV in every region (MC drops the same window wherever data are shown);
h-peak and h-peak-115-135 show no data at all.

How to run (from the repo root, inside the pixi env):
    ./run_in_pixi.sh default python plotter/validation_plotter_unified.py -y <year> --load <stage1 f1_0 dir> \
        --use-compacted compacted --save_path <validation/...> -cat <category> --region <region> --njets <njets>

Example:
    ./run_in_pixi.sh default python plotter/validation_plotter_unified.py -y 2022postEE \
        --load /work/projects/hmm/$USER/hmm_ntuples/copperheadV1clean/Run3_nanoAODv12_myLabel/stage1_output/2022postEE/f1_0 \
        --use-compacted compacted --save_path validation/figs/Run3_nanoAODv12/Run3_nanoAODv12_myLabel/VBFfilter_False \
        -cat nocat --region z-peak --njets inclusive
"""
import argparse
import copy
import glob
import itertools
import json
import logging
import os
import time
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import awkward as ak
import hist
import numpy as np
import pyarrow.parquet as pq
import tqdm
from coffea import processor
from coffea.nanoevents import BaseSchema

import matplotlib
matplotlib.use("Agg")  # must be set before pyplot import; also required so
# worker processes spawned by _render_combo_plots_parallel() below don't each
# try (and fail) to pick an interactive backend.
import matplotlib.pyplot as plt
import mplhep as hep

from cli.common_argparser import build_common_parser
from modules.dask_utils import close_dask_client, get_dask_client
from modules.get_sample_info import find_total_lumi
from modules.job_status import JobStatus
from modules import selection
from modules.utils import logger
from src.lib.histogram.plotting import plotDataMC_compare
from modules.classify_year import is_run2, is_run3
from modules.coffea_parquet_utils import patch_parquet_nullable_ints
from modules.sample_config import get_bkg_sig_dicts, get_data_processes, get_sample_dict
from modules.stage1_checks import check_stage1_dir
from configs.variables.variable_lists import get_all_vars, unique_preserve_order, VAR_SETS
from scripts.compact_parquet_data import ensure_compacted

# Load CMS plotting style 
plt.style.use(hep.style.CMS)

DATASET_SEPARATOR = "::"
# data blinding window [lo, hi) GeV on dimuon_mass, applied in every region (group Run-3 comparison)
DATA_BLIND_WINDOW = (120.0, 130.0)
# regions plotted with no data at all
BLINDED_DATA_REGIONS = ("h-peak", "h-peak-115-135")

# Full static category lists for the Hist axes -- these never change; which of
# their values actually get filled/plotted is controlled separately (by the
# `regions` list passed to the processor, and by which single `category` a
# caller asks for).
FULL_REGIONS = ["z-peak", "signal", "h-peak", "h-sidebands", "h-peak-115-135", "h-sidebands-110-115-135-150"]
FULL_CHANNELS = ["nocat", "vbf", "ggh", "bJetVeto"]
VARIATIONS = ["nominal"]

ZPT_POSTFIX_BY_OPTION = {
    "default": "default_zpt_weights",
    "no_zpt": "no_zpt_weights",
    "dnn_zpt": "dnn_zpt_weights",
}

# This order is for the stack plotting in the control plots
# bkg_MC_order = ["OTHER", "VV", "EWK",  "TOP", "DY", "DYVBF","DY_MINNLO", "DY_AMCATNLO", "DY_combined", "DYJ01", "DYJ2"]
bkg_MC_order = ["VV", "EWK",  "TOP", "DY", "DYVBF"]


# DY/DYVBF/EWK/TOP/VV/ggH/VBF/DATA process lists all live in
# configs/samples/samples.yaml (read via get_bkg_sig_dicts/get_data_processes in
# build_group_dict_for_year below).
# Group names used throughout this script -> list of samples.yaml groups merged into it
# (identity mapping unless listed here). TOP = TT+ST and VV = VV+VVV, as in stage-3.
YAML_GROUP_ALIASES = {"TOP": ["TT", "ST"], "VV": ["VV", "VVV"], "ggH": ["GGH"]}

# Drawn as unstacked lines; VH+ttH comes from samples.yaml's plot_only section.
SIGNAL_GROUP_NAMES = ("ggH", "VBF", "VH+ttH")

# Fixed group-name list, independent of year -- used both for the Hist
# category axis (which must be static) and to drive build_group_dict_for_year.
ALL_GROUP_NAMES = ["DATA", "DY", "DYVBF", "EWK", "TOP", "VV", "ggH", "VBF", "VH+ttH"]


def build_group_dict_for_year(year: str, sample_config_path: str) -> dict:
    """
    Resolve the process-group -> [process names] mapping for one year, reading
    everything from samples.yaml: DATA via get_data_processes, DY/DYVBF/EWK/
    TOP/VV/ggH/VBF via get_bkg_sig_dicts (the same helper scripts/get_yields.py
    uses), and VH+ttH from the plotter-only plot_only section.
    """
    resolved = {"DATA": get_data_processes(sample_config_path, year)}
    _, _, combined = get_bkg_sig_dicts(sample_config_path, year)
    combined = {**combined, **get_sample_dict(sample_config_path, "plot_only", year)}
    for name in ALL_GROUP_NAMES:
        if name == "DATA":
            continue
        yaml_names = [n for n in YAML_GROUP_ALIASES.get(name, [name]) if n in combined]
        if yaml_names:
            resolved[name] = [p for n in yaml_names for p in combined[n]]
    return resolved


def find_group_name(process_name, group_dict_param):
    # Avoid redefining group_dict from outer scope
    for group_name, processes in group_dict_param.items():
        if process_name in processes:
            return group_name
    return "other"


# hf* jet vars are only meaningful for HF (|eta| >= 3) jets; NanoAOD fills a
# -1 sentinel for non-HF jets (see CLAUDE.md's HF-sentinel guard rule).
_HF_SENTINEL_VAR_SUBSTRINGS = (
    "hfEmEF", "hfHEF", "hfcentralEtaStripSize", "hfadjacentEtaStripsSize",
    "hfsigmaEtaEta", "hfsigmaPhiPhi",
)


def fillHist(sample_hist, var, to_fill_setting, values, weights):
    values_filter = values != -999.0
    if any(sub in var for sub in _HF_SENTINEL_VAR_SUBSTRINGS):
        values_filter &= values != -1.0
    values = values[values_filter]
    weights = weights[values_filter]
    to_fill_setting[var] = values
    # Weight() storage accumulates sum(weight) and sum(weight^2) per bin from
    # one .fill() call -- see build_hist_templates().
    sample_hist.fill(**to_fill_setting, weight=weights)
    return sample_hist


def getPlotVar(var_param: str):
    """
    Helper function that removes the variations in variable name if they exist
    """
    if "_nominal" in var_param:
        plot_var = var_param.replace("_nominal", "")
    else:
        plot_var = var_param
    return plot_var


def _value_var_for(var: str) -> str:
    """Strip the plot-only '_range2'/'_zpeak' suffixes to get the underlying parquet field name."""
    if "_range2" in var:
        return var.replace("_range2", "")
    if "_zpeak" in var:
        return var.replace("_zpeak", "")
    return var


def _warn_missing_vars_once(fileset, variables2plot):
    """
    One-time, driver-side check of each dataset's parquet schema against the
    variables the plotter will try to histogram. ValidationHistProcessor.process()
    runs as a separate Dask task per chunk (often on separate worker processes),
    so an in-`process()` warning fires once per chunk/worker with no way to
    dedupe across the whole run; this instead peeks at one file's schema per
    dataset up front and logs each missing variable exactly once.
    """
    value_vars = sorted({_value_var_for(v) for v in variables2plot})
    for dataset_key, entry in fileset.items():
        files = entry.get("files")
        if not files:
            continue
        try:
            schema_fields = set(pq.ParquetFile(files[0]).schema_arrow.names)
        except Exception as e:
            logger.debug(f"Could not read parquet schema for {dataset_key} ({files[0]}): {e}")
            continue
        missing = [v for v in value_vars if v not in schema_fields]
        if missing:
            logger.warning(
                f"Dataset '{dataset_key}': {len(missing)} plotted variable(s) not found in "
                f"parquet schema, will be skipped: {missing}"
            )


class ValidationHistProcessor(processor.ProcessorABC):
    """
    Fill per-(category, njets, zpt_option, variable) validation histograms for one
    process (dataset), eagerly per chunk. category, njets, and zpt_option are all
    swept together in one pass over the data: category needs its own Hist template
    per binning group (ggh vs. nocat/vbf use different bin counts for some
    variables), while njets and zpt_option are plain StrCat axes since they don't
    affect binning.
    """

    def __init__(
        self,
        hist_templates_by_category,
        categories,
        njets_options,
        zpt_options,
        regions,
        do_vbf_filter_study,
        jj_eta_region,
        group_dict_by_year,
        jvm_event_veto=False,
    ):
        # hist_templates_by_category[category] is already pre-filtered to
        # variables configured in that category's plot_settings (built by
        # build_hist_templates()), so it's the source of truth for which
        # variables get filled per category.
        self.hist_templates_by_category = hist_templates_by_category
        self.categories = categories
        self.njets_options = njets_options
        self.zpt_options = zpt_options
        self.regions = regions
        self.do_vbf_filter_study = do_vbf_filter_study
        self.jj_eta_region = jj_eta_region
        self.jvm_event_veto = jvm_event_veto
        self.group_dict_by_year = group_dict_by_year

    def process(self, events):
        # coffea's parquet reader garbles nullable int columns; must patch on the worker before columns load
        patch_parquet_nullable_ints()
        dataset_key = events.metadata["sample"]
        year = events.metadata["year"]
        is_data = "data" in dataset_key.lower()

        # Precompute the available zpt-weight-variant fields once per chunk.
        # A zpt_option missing from this map (e.g. "no_zpt" when the sample
        # lacks "separate_wgt_zpt") falls back to "wgt_nominal" below,
        # matching the silent per-sample fallback of the original per-combo
        # script.
        zpt_field_map = {"default": "wgt_nominal"}
        if not is_data:
            if "separate_wgt_zpt" in events.fields:
                events["__wgt_no_zpt"] = events["wgt_nominal"] / events["separate_wgt_zpt"]
                zpt_field_map["no_zpt"] = "__wgt_no_zpt"
                if "zpt_wgt_gen" in events.fields:
                    events["__wgt_dnn_zpt"] = events["__wgt_no_zpt"] * events["zpt_wgt_gen"]
                    zpt_field_map["dnn_zpt"] = "__wgt_dnn_zpt"

        group_name = find_group_name(dataset_key, self.group_dict_by_year[year])

        hist_by_category_var = {
            category: {var: copy.deepcopy(t) for var, t in templates.items()}
            for category, templates in self.hist_templates_by_category.items()
        }

        for category in self.categories:
            templates = self.hist_templates_by_category[category]
            for njets in self.njets_options:
                if category == "vbf" and njets != "2":
                    continue

                for region_name in self.regions:
                    region_events = selection.applyRegionCatCuts(
                        events,
                        category,
                        region_name,
                        dataset_key,
                        "nominal",
                        self.do_vbf_filter_study,
                        jj_eta_region=self.jj_eta_region,
                        njets_selection=njets,
                        year=year,
                        jvm_event_veto=self.jvm_event_veto,
                    )
                    # blind data in 120-130 everywhere; where data are shown, MC drops the same window so
                    # Data/MC compare one mass range (blinded regions keep the full MC)
                    if is_data or region_name not in BLINDED_DATA_REGIONS:
                        mass = region_events["dimuon_mass"]
                        region_events = region_events[
                            ~((mass >= DATA_BLIND_WINDOW[0]) & (mass < DATA_BLIND_WINDOW[1]))
                        ]

                    # weights depend only on (region, zpt_option), not on var,
                    # so resolve them once per region and reuse across vars.
                    weights_by_zpt = {}
                    if is_data:
                        base_weights = ak.to_numpy(ak.fill_none(region_events["wgt_nominal"], value=0.0))
                        base_weights = base_weights * (1.0 / ak.to_numpy(region_events.fraction))
                        for zpt_option in self.zpt_options:
                            weights_by_zpt[zpt_option] = base_weights
                    else:
                        for zpt_option in self.zpt_options:
                            wgt_field = zpt_field_map.get(zpt_option, "wgt_nominal")
                            weights_by_zpt[zpt_option] = ak.to_numpy(
                                ak.fill_none(region_events[wgt_field], value=0.0)
                            )

                    for var in templates:
                        value_var = _value_var_for(var)

                        if value_var not in region_events.fields:
                            # Missing-variable warnings are issued once, up front,
                            # by _warn_missing_vars_once() -- this runs as a
                            # separate Dask task per chunk, often on different
                            # worker processes, so a warning here can't be
                            # deduped across the run.
                            continue

                        values = ak.to_numpy(ak.fill_none(region_events[value_var], value=-999.0))
                        if values.dtype.kind in "iu" and value_var.startswith(("jet1_", "jet2_")):
                            # null ints come back as the dtype max (modules/coffea_parquet_utils.py): drop missing jets
                            pt_var = f"{value_var.split('_')[0]}_pt_{value_var.rsplit('_', 1)[1]}"
                            if pt_var in region_events.fields:
                                pt = ak.to_numpy(ak.fill_none(region_events[pt_var], value=np.nan))
                                values = np.where(np.isnan(pt), -999.0, values)
                        if any(sub in value_var for sub in _HF_SENTINEL_VAR_SUBSTRINGS):
                            # non-HF jets are not always -1 (NanoAODv15 fills 0): keep only |eta| >= 3 jets
                            eta_var = f"{value_var.split('_hf')[0]}_eta_{value_var.rsplit('_', 1)[1]}"
                            if eta_var in region_events.fields:
                                eta = ak.to_numpy(ak.fill_none(region_events[eta_var], value=0.0))
                                values = np.where(np.abs(eta) >= 3.0, values, -999.0)

                        for zpt_option in self.zpt_options:
                            to_fill_setting = {
                                "region": region_name,
                                "channel": category,
                                "variation": "nominal",
                                "sample_group": group_name,
                                "njets": njets,
                                "zpt_option": zpt_option,
                            }
                            hist_by_category_var[category][var] = fillHist(
                                hist_by_category_var[category][var],
                                var,
                                to_fill_setting,
                                values,
                                weights_by_zpt[zpt_option],
                            )

        return {
            f"{year}{DATASET_SEPARATOR}{dataset_key}": {
                "chunks": processor.value_accumulator(int, 1),
                "hist_by_category_var": hist_by_category_var,
            }
        }

    def postprocess(self, accumulator):
        return accumulator


def load_plot_settings(category: str) -> dict:
    """Resolve and load the plot_settings JSON for a given category."""
    if category == "ggh":
        plot_setting_fname = "./src/lib/histogram/plot_settings_gghCat_BDT_input.json"
    else:  # in no cat case, just use vbfCat plot settings
        plot_setting_fname = "./src/lib/histogram/plot_settings_vbfCat_MVA_input.json"
    logger.debug(f"plot_setting_fname: {plot_setting_fname}")
    with open(plot_setting_fname, "r") as file:
        return json.load(file)


def build_hist_templates(variables2plot, plot_settings, sample_groups, njets_options, zpt_options):
    """Build the empty per-variable hist.Hist templates for one category's binning group.

    Uses Weight() storage (sum-of-weights + sum-of-weights^2 per bin, filled in
    a single .fill() call) instead of a manual "value"/"sumw2" StrCat axis
    requiring two .fill() calls per (var, zpt_option) -- see fillHist() and
    generate_combo_plots()'s .values()/.variances() read side.
    """
    sample_hist = (
        hist.Hist.new.StrCat(FULL_REGIONS, name="region")
        .StrCat(FULL_CHANNELS, name="channel")
        .StrCat(sample_groups, name="sample_group")
        .StrCat(VARIATIONS, name="variation")
        .StrCat(njets_options, name="njets")
        .StrCat(zpt_options, name="zpt_option")
    )

    hist_templates = {}
    for var in tqdm.tqdm(variables2plot):
        plot_var = getPlotVar(var)
        if plot_var not in plot_settings.keys():
            logger.warning(f"variable {var} not configured in plot settings!")
            continue
        if var == "dnn_vbf_score_atanh":
            # custom non-uniform bin edges from validation plot
            binning = np.array(plot_settings[plot_var]["binning_nonuniform"])
        elif var == "dnn_vbf_score":
            binning = np.linspace(*plot_settings[plot_var]["binning_linspace"])
            logger.warning(f"Using non-uniform binning for {var} variable!")
            logger.warning(f"binning: {binning}")
        else:
            binning = np.linspace(*plot_settings[plot_var]["binning_linspace"])
        logger.debug(f"var: {var}")
        hist_templates[var] = sample_hist.Var(binning, name=var).Weight()
    return hist_templates


def events_per_bin_label(binning, xlabel, ylabel):
    """Y-axis title from the real bin width (histograms are counts per bin, not per GeV).

    The plot_settings JSONs hard-code "Events / 1 GeV" for nearly every variable, which is
    wrong for any other bin width or a dimensionless x; non-"Events" titles are kept.
    """
    if ylabel is not None and not str(ylabel).startswith("Events"):
        return ylabel
    widths = np.diff(np.asarray(binning, dtype=float))
    if widths.size == 0 or not np.allclose(widths, widths[0], rtol=1e-6):
        return "Events / bin"
    unit = "GeV" if xlabel and "GeV" in str(xlabel) else ""
    return f"Events / {widths[0]:.3g} {unit}".strip()


def resolve_year_context(
    year,
    background_samples,
    sig_samples,
    data_samples,
    do_vbf_filter_study,
    sample_config_path="configs/samples/samples.yaml",
    lumi_override="",
):
    """
    Resolve everything that depends on `year` but not on category/njets/zpt_option:
    the year-specific group_dict, lumi, center-of-mass energy, and the list of
    available (data + bkg + sig) process names.
    """
    group_dict_year = build_group_dict_for_year(year, sample_config_path)

    if is_run3(year):
        CM_energy = 13.6  # TeV
    elif is_run2(year):
        CM_energy = 13.0  # TeV
    else:
        raise ValueError(f"Unsupported year: {year}")

    if lumi_override == "":
        # Data.total_lumi_pb of the dataset YAML, converted from pb to fb
        lumi = round(find_total_lumi(year) / 1000.0, 1)
    else:
        lumi = lumi_override
    logger.warning(f"lumi: {lumi}")

    if not do_vbf_filter_study and "DYVBF" in group_dict_year:
        logger.info("Removing DYVBF from the group_dict because --vbf_filter_study was not passed.")
        del group_dict_year["DYVBF"]

    available_processes = []
    for data_letter in data_samples:
        available_processes.append(f"data_{data_letter.upper()}")

    for bkg_sample in background_samples:
        bkg_sample_upper = bkg_sample.upper()
        if bkg_sample_upper == "DYVBF" and not do_vbf_filter_study:
            logger.info("Skipping DYVBF because --vbf_filter_study was not passed.")
            continue
        if bkg_sample_upper in group_dict_year:
            available_processes.extend(group_dict_year[bkg_sample_upper])
            if (
                do_vbf_filter_study
                and bkg_sample_upper == "DY"
                and "DYVBF" in group_dict_year
            ):
                logger.info("Adding DYVBF samples because --vbf_filter_study was passed.")
                available_processes.extend(group_dict_year["DYVBF"])
        else:
            logger.warning(f"unknown background {bkg_sample} was given!")

    for sig_sample in sig_samples:
        if sig_sample in group_dict_year:
            available_processes.extend(group_dict_year[sig_sample])
        else:
            logger.warning(f"unknown signal {sig_sample} was given!")

    return {
        "lumi": lumi,
        "CM_energy": CM_energy,
        "group_dict": group_dict_year,
        "available_processes": available_processes,
    }


def build_fileset_for_year(year, load_path, available_processes, use_compacted, force_compact=False, jvm_event_veto=False):
    """
    Build the coffea fileset entries (one per process) for one year, bootstrapping
    the compacted parquet path via ensure_compacted() when requested. Returns a
    dict keyed by plain process name; the caller prefixes keys with the year for
    cross-year fileset merging.

    force_compact=True always calls ensure_compacted(force=True), even when
    compacted_path_DNN already exists, to redo a stale/suspect compaction.
    """
    load_path = str(load_path)
    check_stage1_dir(load_path)  # before compaction, which would only skip the missing samples
    if use_compacted != "":
        # path name should contain the string "f1_0" which is the default load path, otherwise throw error
        if "f1_0" not in load_path:
            raise ValueError(
                "The load path should contain the string 'f1_0' to use the compacted path! "
                "Exiting the program."
            )
        compacted_base_path = load_path.replace("f1_0", use_compacted)
        for process in available_processes:
            compacted_path_DNN = os.path.join(compacted_base_path, process, "0")
            if force_compact or not os.path.exists(compacted_path_DNN):
                ensure_compacted(year, process, load_path, compacted_path_DNN, force=force_compact)
        load_path = compacted_base_path

    logger.info(f"Using parquet files from {load_path}")
    check_stage1_dir(load_path, jvm_event_veto)
    fileset = {}
    # glob.glob per process is pure I/O (stat-ing a shared/network filesystem),
    # so a thread pool overlaps those waits instead of doing them one at a time.
    with ThreadPoolExecutor(max_workers=max(1, min(32, len(available_processes)))) as pool:
        glob_results = list(tqdm.tqdm(
            pool.map(lambda p: (p,) + _glob_process_files(load_path, p), available_processes),
            total=len(available_processes),
        ))
    n_skipped = 0
    for process, full_load_path, files in glob_results:
        logger.debug(f"{process}: {len(files)} file(s) at {full_load_path}")
        if len(files) == 0:
            logger.warning("full_load_path: %s Not available. Skipping", full_load_path)
            n_skipped += 1
            continue
        fileset[process] = {
            "files": files,
            "treename": "Events",
            "metadata": {"year": year, "sample": process},
        }
    n_files = sum(len(entry["files"]) for entry in fileset.values())
    skip_note = f", {n_skipped} process(es) skipped (no files found)" if n_skipped else ""
    logger.info(f"Fileset for {year}: {len(fileset)} process(es), {n_files} file(s) total{skip_note}")
    return fileset


def _glob_process_files(load_path, process):
    full_load_path = (load_path + f"/{process}/*/*.parquet").replace("//", "/")
    return full_load_path, glob.glob(full_load_path)


def run_validation_runner(fileset, processor_instance, client, chunksize=400_000, treereduction=4):
    """Run one coffea Runner pass over the given fileset, dask-parallelized via `client`.

    chunksize was raised from coffea's original 50_000 after a local-cluster sweep
    (50k/100k/200k/400k/800k) showed monotonic wall-clock improvement up to 400k
    (630s -> 88s, ~86% faster) then a flat plateau at 800k (also 88s, no further
    gain) with no worker memory warnings at any step -- 400k gets the full
    speedup with more headroom below the plateau than 800k. Output histograms
    were verified byte-identical (all .txt dumps) across every chunksize tested,
    so this only changes how work is split across chunks, not any result.
    Revisit downward if a future run with more/heavier variables shows memory
    pressure -- larger chunksize means more data (and more per-chunk Python
    object overhead) in flight per task.

    treereduction is lowered from coffea's default of 20: each reduce task gathers
    up to `treereduction` still-unreduced per-chunk histogram payloads onto one
    worker and accumulates them all at once (coffea.processor.executor._reduce),
    so a smaller fan-in bounds peak per-worker memory during the final reduction
    rounds at the cost of more (lighter) reduction rounds overall. 4 (was 2,
    tightened during an earlier worker-memory stall) still keeps that bound far
    below the default while roughly halving the number of reduction rounds/
    scheduler overhead versus 2 -- revisit downward again if a future run shows
    the same near-memory-ceiling "paused" worker pattern.
    """
    if not fileset:
        logger.warning("No samples left to process; fileset is empty.")
        return {}
    runner = processor.Runner(
        executor=processor.DaskExecutor(client=client, treereduction=treereduction),
        schema=BaseSchema,
        format="parquet",
        chunksize=chunksize,
    )
    return runner(fileset, processor_instance=processor_instance)


def generate_combo_plots(
    year,
    category,
    njets,
    zpt_option,
    region_name,
    var,
    sample_hist,
    sample_groups,
    plot_settings,
    save_path,
    lumi,
    status,
    CM_energy,
    do_logscale,
    do_vbf_filter_study,
    jj_eta_region,
):
    """
    Project the accumulated histogram for one (year, category, njets, zpt_option,
    region, var) combo into Data/bkg-MC/sig-MC arrays and save the PDF+txt pair.
    Returns the save directory on success, or None if there was nothing to plot.

    sample_hist is the already-resolved hist.Hist for this (year, var) -- i.e.
    the caller's sample_hist_lookup[year][var], already scoped to the current
    (category, njets). Taking just the one Hist needed (rather than the whole
    lookup dict) keeps this function's argument list cheap to pickle, since
    _render_combo_plots_parallel() dispatches calls to it across worker
    processes.
    """
    data_dict = {}
    bkg_MC_dict = {}
    sig_MC_dict = {}

    if sample_hist is None:
        logger.debug(f"no histograms found for {year} {category} {njets} {var}, skipping!")
        return None

    for group_name in sample_groups:
        to_project_setting = {
            "region": region_name,
            "channel": category,
            "variation": "nominal",
            "sample_group": group_name,
            "njets": njets,
            "zpt_option": zpt_option,
        }

        # Weight() storage exposes sum(weight) and sum(weight^2) per bin directly
        # via .values()/.variances() -- see build_hist_templates()/fillHist().
        projected = sample_hist[to_project_setting].project(var)
        hist_val = projected.values()
        hist_w2 = projected.variances()
        # blinded regions show no data; their (possibly empty) data histogram must not skip the plot
        blind_data = "DATA" in group_name and region_name in BLINDED_DATA_REGIONS
        if np.sum(hist_val) == 0 and not blind_data:  # skip processes that doesn't have anything
            logger.debug(f"hist_val is empty for {group_name} in {var}, skipping!")
            continue
        hist_dict = {
            "hist_arr": hist_val,
            "hist_w2_arr": hist_w2,
        }

        if "DATA" in group_name:  # data
            if not blind_data:
                data_dict = hist_dict
            else:  # keep data blinded
                data_dict = {key: np.zeros_like(value) for key, value in hist_dict.items()}
        elif group_name in SIGNAL_GROUP_NAMES:  # signal
            sig_MC_dict[group_name] = hist_dict
        else:  # bkg MC
            bkg_MC_dict[group_name] = hist_dict

    # order bkg_MC_dict in a specific way for plotting, smallest yielding process first:
    bkg_MC_dict = {process: bkg_MC_dict[process] for process in bkg_MC_order if process in bkg_MC_dict}
    if len(data_dict) == 0:
        logger.warning(f"empty histograms for {var} skipping!")
        return None

    # if samples DY_MINNLO (D1) or DY_AMCATNLO(D2) are in the bkg_MC_dict, then merge them using formula
    # content_combined = (Content_D1/(Sigma_D1)^2 + Content_D2/(Sigma_D2)^2) / (1/(Sigma_D1)^2 + 1/(Sigma_D2)^2)
    if "DY_MINNLO" in bkg_MC_dict and "DY_AMCATNLO" in bkg_MC_dict:
        logger.info("Merging DY MINNLO and AMCATNLO samples!")
        hist_D1 = bkg_MC_dict["DY_MINNLO"]["hist_arr"]
        hist_D2 = bkg_MC_dict["DY_AMCATNLO"]["hist_arr"]
        hist_D1_w2 = bkg_MC_dict["DY_MINNLO"]["hist_w2_arr"]  # This is variance per bin
        hist_D2_w2 = bkg_MC_dict["DY_AMCATNLO"]["hist_w2_arr"]

        # Avoid division by zero: set variance to inf (weight 0) where either is zero
        valid = (hist_D1_w2 > 0) & (hist_D2_w2 > 0)

        combined_content = np.zeros_like(hist_D1)
        combined_w2 = np.zeros_like(hist_D1)

        # Weighted average and variance where both have entries
        combined_content[valid] = (
            hist_D1[valid] / hist_D1_w2[valid] + hist_D2[valid] / hist_D2_w2[valid]
        ) / (1.0 / hist_D1_w2[valid] + 1.0 / hist_D2_w2[valid])
        combined_w2[valid] = 1.0 / (1.0 / hist_D1_w2[valid] + 1.0 / hist_D2_w2[valid])

        # Use single sample where only one has entries
        only1 = (hist_D1_w2 > 0) & (hist_D2_w2 == 0)
        only2 = (hist_D2_w2 > 0) & (hist_D1_w2 == 0)
        combined_content[only1] = hist_D1[only1]
        combined_w2[only1] = hist_D1_w2[only1]
        combined_content[only2] = hist_D2[only2]
        combined_w2[only2] = hist_D2_w2[only2]

        bkg_MC_dict["DY_combined"] = {
            "hist_arr": combined_content,
            "hist_w2_arr": combined_w2,
        }
        bkg_MC_dict["DY"] = bkg_MC_dict.pop("DY_combined")

        # remove old samples
        del bkg_MC_dict["DY_MINNLO"]
        del bkg_MC_dict["DY_AMCATNLO"]

    # ---------------------------------------------------
    # All data are prepped, now plot Data/MC histogram
    # -------------------------------------------------------
    zpt_postfix = ZPT_POSTFIX_BY_OPTION[zpt_option]
    if do_vbf_filter_study:
        zpt_postfix += "_vbf_filter_study"
    if jj_eta_region != "all":
        zpt_postfix += f"_{jj_eta_region}"

    if year == "*":
        full_save_path = f"{save_path}/AllYear/mplhep/Reg_{region_name}/Cat_{category}/njet_{njets}/{zpt_postfix}"
    else:
        full_save_path = f"{save_path}/{year}/mplhep/Reg_{region_name}/Cat_{category}/njet_{njets}/{zpt_postfix}"

    os.makedirs(full_save_path, exist_ok=True)
    full_save_fname = f"{full_save_path}/{var}.pdf"

    plot_var = getPlotVar(var)
    if plot_var not in plot_settings.keys():
        logger.warning(f"variable {var} not configured in plot settings!")
        return None
    binning = np.linspace(*plot_settings[plot_var]["binning_linspace"])
    if region_name == "z-peak" and plot_var == "dimuon_mass":  # When z-peak region is selected, use different binning for mass
        binning = np.linspace(*plot_settings[var]["binning_zpeak_linspace"])
    elif var == "dnn_vbf_score_atanh":
        binning = np.array(plot_settings[var]["binning_nonuniform"])
    y_title = events_per_bin_label(
        binning, plot_settings[plot_var].get("xlabel"), plot_settings[plot_var].get("ylabel")
    )

    plotDataMC_compare(
        binning,
        data_dict,
        bkg_MC_dict,
        full_save_fname.replace(".pdf", "_log.pdf"),
        sig_MC_dict=sig_MC_dict,
        title="",
        x_title=plot_settings[plot_var].get("xlabel"),
        y_title=y_title,
        lumi=lumi,
        status=status,
        log_scale=do_logscale,
        CenterOfMass=CM_energy,
        plot_ratio_range="default",  # options: "default" or "auto" or list with format [0.8, 1.2]
    )
    plotDataMC_compare(
        binning,
        data_dict,
        bkg_MC_dict,
        full_save_fname,
        sig_MC_dict=sig_MC_dict,
        title="",
        x_title=plot_settings[plot_var].get("xlabel"),
        y_title=y_title,
        lumi=lumi,
        status=status,
        log_scale=False,
        CenterOfMass=CM_energy,
        plot_ratio_range="default",  # options: "default" or "auto" or list with format [0.8, 1.2]
    )
    return full_save_path


def _render_combo_plots_parallel(combo_args_list, max_workers=None):
    """
    Run generate_combo_plots() once per entry in combo_args_list (each entry is
    that function's positional-argument tuple), across worker processes instead
    of one at a time in the calling process.

    This is the actual serial hot path in a plotting run: histogram projection
    is cheap, but matplotlib rendering (plotDataMC_compare, called twice per
    combo for log/linear scale) is not, and generate_combo_plots() was
    previously called in a plain Python loop -- one PDF+txt pair at a time,
    regardless of how many CPU cores were available. Diagnosed via a standalone
    monitored run: ~90 s wall for one (category, njets) sub-pass was ~40 s
    client startup + ~43 s of purely serial rendering on a session with 128
    cores sitting idle.

    Falls back to sequential execution when there's nothing to gain from a
    process pool (0-1 combos, or max_workers resolves to 1).
    """
    if not combo_args_list:
        return []
    if max_workers is None:
        max_workers = min(len(combo_args_list), os.cpu_count() or 1)
    if max_workers <= 1:
        return [generate_combo_plots(*combo_args) for combo_args in combo_args_list]

    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(generate_combo_plots, *combo_args) for combo_args in combo_args_list]
        return [future.result() for future in futures]


def _derive_zpt_options(remove_zpt_weights_options, add_dnn_zpt_weights_options):
    """Map (remove_zpt_weights, use_dnn_zpt_weights) boolean-list config into the
    "default"/"no_zpt"/"dnn_zpt" enum ValidationHistProcessor expects."""
    zpt_options = []
    if False in remove_zpt_weights_options and False in add_dnn_zpt_weights_options:
        zpt_options.append("default")
    if True in remove_zpt_weights_options:
        zpt_options.append("no_zpt")
    if True in add_dnn_zpt_weights_options:
        zpt_options.append("dnn_zpt")
    if not zpt_options:
        raise ValueError("No valid zpt_option combination derived from the given config.")
    return zpt_options


def _run_validation_scope(
    jj_eta_region,
    do_vbf_filter_study,
    region_list,
    client,
    years,
    categories,
    njets_options,
    remove_zpt_weights_options,
    add_dnn_zpt_weights_options,
    min_set_of_vars,
    load_path_template,
    save_root,
    background_samples,
    sig_samples,
    data_samples,
    status,
    linear_scale,
    use_compacted,
    dry_run,
    sample_config="configs/samples/samples.yaml",
    force_rerun=False,
    plot_workers=None,
    force_compact=False,
    combine_years=False,
    also_per_year=False,
    jvm_event_veto=False,
):
    """
    Run one consolidated Dask pass (year x category x njets x zpt_option, all
    computed together) for a single fixed (jj_eta_region, vbf_filter_study,
    region_list) scope. `client` is None during a dry run.

    combine_years=True sums every year's histograms together (per var/zpt_option/
    region) into one plot per combo instead of one plot per year, saved under
    year="*" (AllYear). Requires a uniform CM_energy across `years`.

    force_compact=True redoes compaction from scratch (see
    build_fileset_for_year/ensure_compacted) even if a compacted_path already
    exists on disk -- for recovering from a stale/suspect compaction.

    force_rerun bypasses the `_status` done markers (mirrors run_stage1.py's
    --rerun): useful when the underlying samples/config changed since a
    (category, njets) sub-pass was last marked done, since done-marker checks
    are purely file-existence-based and won't detect that on their own.

    plot_workers is forwarded to _render_combo_plots_parallel() -- None (the
    default) auto-sizes the pool to min(number of PDF combos, cpu_count()).
    """
    # if vbf_filter_study: remove z-peak from region (same rule as before)
    fill_regions = [r for r in region_list if not (do_vbf_filter_study and r == "z-peak")]
    if len(fill_regions) == 0:
        logger.warning(
            f"No regions left to fill for jj_eta_region={jj_eta_region} "
            f"vbf_filter_study={do_vbf_filter_study} after z-peak removal; skipping this scope."
        )
        return

    zpt_options = _derive_zpt_options(remove_zpt_weights_options, add_dnn_zpt_weights_options)

    save_path = save_root / f"VBFfilter_{do_vbf_filter_study}"
    save_path.mkdir(parents=True, exist_ok=True)

    logger.info("\n" + "=" * 80)
    logger.info(
        f"Combo matrix: years={years} categories={categories} njets={njets_options} "
        f"zpt_options={zpt_options} regions={fill_regions} jj_eta_region={jj_eta_region} "
        f"vbf_filter_study={do_vbf_filter_study}"
    )

    variables2plot = get_all_vars(min_set_of_vars)
    if "jj_mass_nominal" in variables2plot:
        variables2plot += ["jj_mass_nominal_range2"]
    variables2plot += [f"{v}_range2" for v in ("mu1_pt", "mu2_pt", "dimuon_pt") if v in variables2plot]  # [0,100] zoom
    if "dimuon_mass" in variables2plot:
        variables2plot += ["dimuon_mass_zpeak"]
    logger.debug(f"variables2plot: {variables2plot}")
    logger.info(f"{len(variables2plot)} variable(s) to plot")

    # sample_groups: fixed group-name list, independent of year (only the DYVBF
    # removal rule -- itself independent of year -- can change it). The actual
    # per-year process membership of each group is resolved dynamically from
    # samples.yaml below (resolve_year_context -> build_group_dict_for_year).
    sample_groups = list(ALL_GROUP_NAMES) + ["other"]
    if not do_vbf_filter_study and "DYVBF" in sample_groups:
        sample_groups.remove("DYVBF")
    logger.info(f"sample_groups: {sample_groups}")

    plot_settings_by_category = {cat: load_plot_settings(cat) for cat in categories}

    if dry_run:
        logger.info(
            f"[dry-run] would build fileset for years={years} and run one Dask pass over "
            f"{len(categories)} categories x {len(njets_options)} njets x {len(zpt_options)} "
            "zpt_options; no data read."
        )
        return

    group_dict_by_year = {}
    lumi_by_year = {}
    CM_energy_by_year = {}
    fileset = {}
    fileset_by_year = {}
    for year in years:
        load_path = Path(str(load_path_template).format(year=year))
        year_ctx = resolve_year_context(
            year, background_samples, sig_samples, data_samples, do_vbf_filter_study,
            sample_config_path=sample_config, lumi_override="",
        )
        group_dict_by_year[year] = year_ctx["group_dict"]
        lumi_by_year[year] = year_ctx["lumi"]
        CM_energy_by_year[year] = year_ctx["CM_energy"]
        logger.debug(f"{year} available_processes: {year_ctx['available_processes']}")
        logger.info(f"{year}: {len(year_ctx['available_processes'])} available process(es) resolved")

        year_fileset = build_fileset_for_year(
            year, load_path, year_ctx["available_processes"], use_compacted,
            force_compact=force_compact, jvm_event_veto=jvm_event_veto,
        )
        fileset_by_year[year] = {}
        for process, entry in year_fileset.items():
            dataset_key = f"{year}{DATASET_SEPARATOR}{process}"
            fileset[dataset_key] = entry
            fileset_by_year[year][dataset_key] = entry
    logger.info(f"finished building fileset! ({len(fileset)} datasets across {len(years)} year(s))")
    _warn_missing_vars_once(fileset, variables2plot)

    # Resumability: each (category, njets) sub-pass below is its own coffea Runner
    # call (potentially the most expensive single step -- a full pass over the
    # fileset). Plot immediately after each sub-pass completes -- rather than
    # deferring all plotting to one big loop after every sub-pass has run -- and
    # only mark it done once its PDFs/txt files actually exist on disk. That way
    # the deliverable itself is the checkpoint (no separate intermediate payload
    # to persist or clean up under `_status/`), and a crash partway through only
    # loses/redoes the one sub-pass that never finished, not everything before
    # it. Mirrors stage1_output's resumability convention
    # (modules/job_status.py::JobStatus: <key>.running/.done/.fail marker files +
    # an append-only JSONL ledger, status dir under `_status/`) at the label
    # level (save_root, shared across every vbf_filter_study/jj_eta_region scope).
    status_dir = save_root / "_status"
    jobstat = JobStatus(status_dir=str(status_dir))
    scope_key = f"vbf_filter_study={do_vbf_filter_study}__jj_eta_region={jj_eta_region}"

    logger.info("{style}Filling histograms and generating plots.{style}".format(
        style="\n" + "=" * 50 + "\n",))
    # Run one Runner pass per (category, njets) pair -- each pass still consolidates
    # every year and zpt_option together, but category and njets are the two axes
    # that multiply the size of every histogram returned per chunk (category needs
    # its own Hist templates since binning differs; njets is an axis on top of that).
    # Folding all of them into a single pass made the per-chunk/per-merge payload
    # ~(len(categories) x len(njets_options)) times larger than a single combo's
    # baseline, which was overflowing worker memory during the tree-reduction
    # coffea's Runner does to accumulate results across chunks. Splitting by
    # (category, njets) bounds that back down (at the cost of re-reading the
    # fileset once per (category, njets) pair instead of once total) while still
    # keeping the year- and zpt_option-consolidation wins, which don't inflate
    # per-chunk memory the way category/njets do.
    total_plots = 0
    for category in categories:
        plot_settings = plot_settings_by_category[category]
        for njets in njets_options:
            if category == "vbf" and njets != "2":
                continue

            job_key = f"{scope_key}__category={category}__njets={njets}__combine_years={combine_years}"

            if not force_rerun and not jobstat.should_run(job_key, 0):
                logger.info(f"[resume] skip {job_key} (done marker present); plots already on disk")
                continue

            logger.info(
                f"Filling histograms for category={category} njets={njets} "
                f"(years={years}, zpt_options={zpt_options})..."
            )
            jobstat.mark_running(job_key, 0)
            sub_pass_plots = 0
            try:
                scoped_templates = build_hist_templates(
                    variables2plot, plot_settings, sample_groups, [njets], zpt_options
                )
                processor_instance = ValidationHistProcessor(
                    hist_templates_by_category={category: scoped_templates},
                    categories=[category],
                    njets_options=[njets],
                    zpt_options=zpt_options,
                    regions=fill_regions,
                    do_vbf_filter_study=do_vbf_filter_study,
                    jj_eta_region=jj_eta_region,
                    group_dict_by_year=group_dict_by_year,
                    jvm_event_veto=jvm_event_veto,
                )
                # Reduce eagerly across processes into one running total per
                # (year, var), scoped to this sub-pass only -- discarded once its
                # plots are generated below, not kept around for the whole scope.
                sub_pass_hist_lookup = {year: {var: None for var in scoped_templates} for year in years}
                if combine_years:
                    # One Runner call per year instead of one call spanning every
                    # year's fileset at once. If we call all year once then we see the memory issue.
                    for year in years:
                        year_results = run_validation_runner(fileset_by_year[year], processor_instance, client)
                        for dataset_key, output in year_results.items():
                            result_year, _process = dataset_key.split(DATASET_SEPARATOR, maxsplit=1)
                            for var, h in output["hist_by_category_var"][category].items():
                                slot = sub_pass_hist_lookup[result_year]
                                if slot[var] is None:
                                    slot[var] = h
                                else:
                                    slot[var] += h
                else:
                    results = run_validation_runner(fileset, processor_instance, client)
                    for dataset_key, output in results.items():
                        result_year, _process = dataset_key.split(DATASET_SEPARATOR, maxsplit=1)
                        for var, h in output["hist_by_category_var"][category].items():
                            slot = sub_pass_hist_lookup[result_year]
                            if slot[var] is None:
                                slot[var] = h
                            else:
                                slot[var] += h

                logger.info(f"Generating plots for category={category} njets={njets}...")
                per_year_args = [
                        (
                            year,
                            category,
                            njets,
                            zpt_option,
                            region_name,
                            var,
                            sub_pass_hist_lookup[year].get(var),
                            sample_groups,
                            plot_settings,
                            str(save_path),
                            lumi_by_year[year],
                            status,
                            CM_energy_by_year[year],
                            not linear_scale,
                            do_vbf_filter_study,
                            jj_eta_region,
                        )
                        for year in years
                        for zpt_option in zpt_options
                        for region_name in fill_regions
                        for var in scoped_templates
                ]
                if combine_years:
                    # One plot per (var, zpt_option, region) summed across every
                    # year in `years` (year="*" -- see generate_combo_plots'
                    # AllYear save-path branch) instead of one plot per year.
                    combined_hist_lookup = {}
                    for var in scoped_templates:
                        combined = None
                        for year in years:
                            h = sub_pass_hist_lookup[year].get(var)
                            if h is None:
                                continue
                            combined = h if combined is None else combined + h
                        combined_hist_lookup[var] = combined
                    combined_lumi = sum(lumi_by_year[year] for year in years)
                    combined_CM_energies = {CM_energy_by_year[year] for year in years}
                    if len(combined_CM_energies) > 1:
                        raise ValueError(
                            f"combine_years=True requires a uniform CM_energy across years, "
                            f"got {combined_CM_energies} for years={years}"
                        )
                    combined_CM_energy = next(iter(combined_CM_energies))
                    combo_args_list = [
                        (
                            "*",
                            category,
                            njets,
                            zpt_option,
                            region_name,
                            var,
                            combined_hist_lookup.get(var),
                            sample_groups,
                            plot_settings,
                            str(save_path),
                            combined_lumi,
                            status,
                            combined_CM_energy,
                            not linear_scale,
                            do_vbf_filter_study,
                            jj_eta_region,
                        )
                        for zpt_option in zpt_options
                        for region_name in fill_regions
                        for var in scoped_templates
                    ]
                    if also_per_year:
                        # the per-year hists are already filled: plot them too instead of a second read
                        combo_args_list += per_year_args
                else:
                    combo_args_list = per_year_args
                sub_pass_plots += len(combo_args_list)
                _render_combo_plots_parallel(combo_args_list, max_workers=plot_workers)
            except Exception as exc:
                jobstat.mark_failed(job_key, 0, exc)
                raise

            jobstat.mark_done(job_key, 0, meta={"n_plots": sub_pass_plots})
            total_plots += sub_pass_plots
            logger.info(f"Generated {sub_pass_plots} plots for {job_key}.")

    logger.info(f"Generated plots for {total_plots} (year, category, njets, zpt_option, region, var) combos in this scope.")


def run_bulk_validation(
    years,
    categories,
    njets_options,
    jj_eta_regions,
    vbf_filter_study_options,
    remove_zpt_weights_options,
    add_dnn_zpt_weights_options,
    region_options,
    min_set_of_vars,
    load_path_template,
    save_root,
    background_samples,
    sig_samples,
    data_samples,
    status="Preliminary",
    linear_scale=False,
    use_gateway=True,
    cluster_index=0,
    use_compacted="compacted",
    sample_config="configs/samples/samples.yaml",
    dry_run=False,
    force_rerun=False,
    plot_workers=None,
    force_compact=False,
    combine_years=False,
    also_per_year=False,
    jvm_event_veto=False,
):
    """
    Run the full validation-plot sweep: every (jj_eta_region, vbf_filter_study,
    region_list) scope, sharing one Dask client across all of them. Within each
    scope, year x category x njets x zpt_option are all computed together in as
    few coffea Runner passes as possible (see _run_validation_scope and
    ValidationHistProcessor above).

    This is the single entry point run_plotter.py calls -- all the orchestration
    complexity (Dask client lifecycle, fileset construction, the Runner passes,
    plot generation) lives here so run_plotter.py can stay a thin config wrapper.

    Each (category, njets) sub-pass within a scope is checkpointed under
    `save_root/_status/` (mirrors stage1_output's resumability convention) so a
    crash partway through doesn't lose already-completed Dask compute on rerun.
    Pass force_rerun=True (e.g. from --force) to bypass those done markers, such
    as after adding new samples to an already-"done" combo.

    plot_workers controls the process-pool size used to render PDFs/txt tables
    in parallel (see _render_combo_plots_parallel) -- None (default) auto-sizes
    per sub-pass; pass an explicit int to cap it, e.g. if concurrent
    run_plotter.py-driven jobs are already contending for the session's cores.
    """
    selection.check_jvm_label(jvm_event_veto, save_root)
    scopes = list(itertools.product(jj_eta_regions, vbf_filter_study_options, region_options))
    logger.info(f"Running {len(scopes)} (jj_eta_region, vbf_filter_study, region_list) scope(s).")

    client = None
    if not dry_run:
        # PLOTTER_WORKER_MEM raises the local-worker cap; the 9-group output reducer can exceed 10 GiB
        client = get_dask_client(use_gateway, cluster_index=cluster_index,
                                 memory_limit=os.environ.get("PLOTTER_WORKER_MEM", "10 GiB"))
        logger.info(f"client: {client}")

    for jj_eta_region, do_vbf_filter_study, region_list in scopes:
        _run_validation_scope(
            jj_eta_region,
            do_vbf_filter_study,
            region_list,
            client,
            years,
            categories,
            njets_options,
            remove_zpt_weights_options,
            add_dnn_zpt_weights_options,
            min_set_of_vars,
            load_path_template,
            save_root,
            background_samples,
            sig_samples,
            data_samples,
            status,
            linear_scale,
            use_compacted,
            dry_run,
            sample_config=sample_config,
            force_rerun=force_rerun,
            plot_workers=plot_workers,
            force_compact=force_compact,
            combine_years=combine_years,
            also_per_year=also_per_year,
            jvm_event_veto=jvm_event_veto,
        )

    if not dry_run:
        close_dask_client()


if __name__ == "__main__":
    parser = build_common_parser()
    # Plotter-only default (shared parser default stays VBF ggH for stage-2).
    parser.set_defaults(sig_samples=list(SIGNAL_GROUP_NAMES))
    parser.add_argument(
        "-bkgorder",
        "--background_order",
        dest="background_samples",
        # default=["OTHER", "EWK", "VV", "TOP", "DY", "DYVBF", "DYJ01", "DYJ2"],
        default=["EWK", "VV", "TOP", "DY"],
        nargs="*",
        type=str,
        action="store",
        help="list of bkg samples represented by shorthands: DY, TT, ST, DB (diboson), EWK",
    )
    parser.add_argument(
    "-var",
    "--variables",
    dest="variables",
    default=None,
    nargs="*",
    type=str,
    choices=list(VAR_SETS.keys()),
    action="store",
    help=(
        "extra VAR_SETS group(s) to plot IN ADDITION to the default set "
        f"(choices: {list(VAR_SETS.keys())}); e.g. --variables jet_id for the "
        "PU-DNN input variables. Omit for the default set only."
    ),
    )
    parser.add_argument(
    "-min",
    "--minimum_set",
    dest="minimum_set",
    default=False,
    action=argparse.BooleanOptionalAction,
    help="If true, plots minimum set of variables for validation",
    )
    parser.add_argument(
    "-load",
    "--load_path",
    dest="load_path",
    default="/depot/cms/users/yun79/results/stage1/test_full/f0_1",
    action="store",
    help="load path",
    )
    parser.add_argument(
    "-lumi",
    "--lumi",
    dest="lumi",
    default="",
    action="store",
    help="string value of integrated luminosity to label",
    )
    parser.add_argument(
    "--status",
    dest="status",
    default="Preliminary",
    action="store",
    help="Status of results ie Private, Preliminary, In Progress",
    )
    parser.add_argument(
    "--no_ratio",
    dest="no_ratio",
    default=False,
    action=argparse.BooleanOptionalAction,
    help="doesn't plot Data/MC ratio",
    )
    parser.add_argument(
    "--linear_scale",
    dest="linear_scale",
    default=False,
    action=argparse.BooleanOptionalAction,
    help="If true, provide plots in linear scale",
    )
    parser.add_argument(
    "-reg",
    "--region",
    dest="regions",
    default=[ "h-sidebands", "z-peak", "signal", "h-peak" ],
    # default=["signal", "h-peak" ],
    nargs="*",
    type=str,
    action="store",
    help="regions to plot: z-peak, signal (h-peak OR h-sidebands), h-peak, h-sidebands, "
    "h-peak-115-135, h-sidebands-110-115-135-150 (alternative windows); data are always blinded in 120-130 GeV",
    )
    parser.add_argument(
    "-cat",
    "--category",
    dest="category",
    default="nocat",
    action="store",
    help="define production mode category. optionsare ggh, vbf and nocat (no category cut)",
    )
    parser.add_argument(
    "--remove_zpt_weights",
    dest="remove_zpt_weights",
    default=False,
    action=argparse.BooleanOptionalAction,
    help="If true, remove z-pt weights from the events",
    )
    parser.add_argument(
        "--use_dnn_zpt_weights",
        dest="use_dnn_zpt_weights",
        default=False,
        action=argparse.BooleanOptionalAction,
        help="If true, use DNN-based z-pt weights for the events",
    )
    parser.add_argument(
        "--njets",
        dest="njets",
        choices=["inclusive", "0", "1", "2"],
        default="inclusive",
        help="jet multiplicity selection: 'inclusive' or exactly '0', '1', or '2'",
    )
    parser.add_argument(
        "--jj-eta-region",
        dest="jj_eta_region",
        default="all",
        choices=["all", *selection.PAIR_JJ_ETA_REGIONS, *selection.SINGLE_JET_ETA_REGIONS],
        help=(
            "Select dijet eta topology using jet1_eta/jet2_eta. "
            "'central' = |eta|<2.5, 'he' = 2.5<|eta|<3.0, "
            "'fwd25' = |eta|>2.5, 'fwd30' = |eta|>3.0. Default: all"
        ),
    )
    parser.add_argument(
        "--jvm-event-veto",
        action="store_true",
        help=(
            "Drop events with a jet in a jet-veto-map region (Run 3, jet-mode stage-1; modules/selection.py). "
            "'JVMEventVeto' must be in the save path."
        ),
    )
    parser.add_argument(
        "--he-pt-cut",
        dest="he_pt_cut",
        default=None,
        type=float,
        help=(
            "Post-hoc HE-region (2.5<|eta|<=3.0) jet pT cut (GeV) this will"
            "migrate the events from VBF to ggH. However it won't remove jets"
            "kinematics from the ggH channel. I mean if the jet pT is < 50 GeV"
            "for the ggH still that jet and its derived quantities will be present."
        ),
    )
    parser.add_argument(
        "--hf-pt-cut",
        dest="hf_pt_cut",
        default=None,
        type=float,
        help="Same as --he-pt-cut but for the HF region (|eta|>3.0). Default: off (no cut).",
    )
    # add dnn score to the plotting variable list
    parser.add_argument(
     "--dnn-score",
     dest="dnn_score",
     default=False,
     action=argparse.BooleanOptionalAction,
     help="If true, include DNN score in the plots",
    )
    parser.add_argument(
     "--addVars",
     dest="addVars",
     default=False,
     action=argparse.BooleanOptionalAction,
     help="If true, add additional variables to the plots",
    )
    parser.add_argument(
        "--use-compacted",
        dest="use_compacted",
        default="",
        type=str,
       help="Path to the compacted parquet files"
    )
    parser.add_argument(
        "--force-compact",
        dest="force_compact",
        action="store_true",
        default=False,
        help="Redo compaction from scratch even if a compacted output already exists on disk",
    )
    parser.add_argument(
        "--plot-workers",
        dest="plot_workers",
        default=None,
        type=int,
        help=(
            "Number of worker processes to render PDF/txt plots in parallel "
            "(see _render_combo_plots_parallel). Default: auto-size to "
            "min(number of plots, cpu_count())."
        ),
    )

    # ---------------------------------------------------------
    # gather arguments
    args = parser.parse_args()
    logger.setLevel(args.log_level)
    logger.info(f"args: {args}")
    logger.info(f"region: {args.regions}")
    selection.check_jvm_label(args.jvm_event_veto, args.save_path)

    if args.remove_zpt_weights and args.use_dnn_zpt_weights:
        raise ValueError(
            "Use either --remove_zpt_weights or --use_dnn_zpt_weights, not both."
        )

    if (args.do_vbf_filter_study):
        #  Remove the "z-peak" region from the args.regions if it exists
        if "z-peak" in args.regions:
            logger.info("Removing z-peak region from the regions!")
            args.regions.remove("z-peak")
        else:
            logger.warning("z-peak region is not in the regions, nothing to remove!")

    # If the args.regions is empty, exit the program
    if len(args.regions) == 0:
        logger.error("No regions specified! Exiting the program.")
        raise ValueError("No regions specified!")

    status = args.status.replace("_", " ")
    do_logscale = not args.linear_scale

    years = [args.year]
    categories = [args.category]
    njets_options = [str(args.njets)]
    if args.remove_zpt_weights:
        zpt_option = "no_zpt"
    elif args.use_dnn_zpt_weights:
        zpt_option = "dnn_zpt"
    else:
        zpt_option = "default"
    zpt_options = [zpt_option]

    # gather variables to plot:
    kinematic_vars = ['pt', 'eta', 'phi']
    if args.minimum_set: kinematic_vars = ['pt', 'eta']
    # get the full list of variables from the config file; args.variables (a
    # VAR_SETS key list, e.g. "jet_id" for PU-DNN input vars) opts into extra
    # groups beyond the default set instead of replacing it, so it's dead-simple
    # to add one more plot group without changing anyone else's default run.
    variables2plot = get_all_vars(args.minimum_set)
    if args.variables:
        variables2plot += get_all_vars(args.minimum_set, only_groups=args.variables)
        variables2plot = unique_preserve_order(variables2plot)

    if "jj_mass_nominal" in variables2plot:
        variables2plot += ["jj_mass_nominal_range2"] # add another range to plot
    variables2plot += [f"{v}_range2" for v in ("mu1_pt", "mu2_pt", "dimuon_pt") if v in variables2plot]  # [0,100] zoom
    if "dimuon_mass" in variables2plot:
        variables2plot += ["dimuon_mass_zpeak"] # add another range to plot
    logger.debug(f"variables2plot: {variables2plot}")
    logger.info(f"{len(variables2plot)} variable(s) to plot")

    # sample_groups: fixed group-name list, independent of year (only the DYVBF
    # removal rule -- itself independent of year -- can change it).
    sample_groups = list(ALL_GROUP_NAMES) + ["other"]
    if not args.do_vbf_filter_study and "DYVBF" in sample_groups:
        sample_groups.remove("DYVBF")
    logger.info(f"sample_groups: {sample_groups}")

    plot_settings_by_category = {cat: load_plot_settings(cat) for cat in categories}

    logger.info("{style}Initializing histograms for each variable to be plotted.{style}".format(
        style="\n" + "="*50 + "\n",))
    hist_templates_by_category = {
        cat: build_hist_templates(
            variables2plot, plot_settings_by_category[cat], sample_groups, njets_options, zpt_options
        )
        for cat in categories
    }

    # define client for parallelization
    client = get_dask_client(args.use_gateway, cluster_index=args.cluster_index)
    logger.info(f"client: {client}")

    # record time
    time_step = time.time()

    group_dict_by_year = {}
    lumi_by_year = {}
    CM_energy_by_year = {}
    fileset = {}
    for year in years:
        year_ctx = resolve_year_context(
            year,
            args.background_samples,
            args.sig_samples,
            args.data_samples,
            args.do_vbf_filter_study,
            sample_config_path=args.sample_config,
            lumi_override=args.lumi,
        )
        group_dict_by_year[year] = year_ctx["group_dict"]
        lumi_by_year[year] = year_ctx["lumi"]
        CM_energy_by_year[year] = year_ctx["CM_energy"]
        logger.debug(f"{year} available_processes: {year_ctx['available_processes']}")
        logger.info(f"{year}: {len(year_ctx['available_processes'])} available process(es) resolved")

        year_fileset = build_fileset_for_year(
            year, args.load_path, year_ctx["available_processes"], args.use_compacted,
            force_compact=args.force_compact, jvm_event_veto=args.jvm_event_veto,
        )
        for process, entry in year_fileset.items():
            fileset[f"{year}{DATASET_SEPARATOR}{process}"] = entry
    logger.info("finished building fileset!")
    _warn_missing_vars_once(fileset, variables2plot)

    # fill the histograms: one coffea Runner pass, chunked and dask-parallelized,
    # filling every (category, njets, zpt_option, variable) combo per chunk (eager
    # hist.Hist, mirrors run_stage2_vbf.py's CoffeaStage2VBFProcessor pattern).
    logger.info("{style}Filling histograms for each variable.{style}".format(
        style="\n" + "="*50 + "\n",))
    processor_instance = ValidationHistProcessor(
        hist_templates_by_category=hist_templates_by_category,
        categories=categories,
        njets_options=njets_options,
        zpt_options=zpt_options,
        regions=args.regions,
        do_vbf_filter_study=args.do_vbf_filter_study,
        jj_eta_region=args.jj_eta_region,
        group_dict_by_year=group_dict_by_year,
        jvm_event_veto=args.jvm_event_veto,
    )
    results = run_validation_runner(fileset, processor_instance, client)

    # Reduce eagerly as each dataset's result comes back (running total per
    # (year, var), not a growing list summed at plot time) so memory stays
    # bounded by the number of distinct keys, not the number of processes.
    # categories/njets_options are both size-1 for this single-combo CLI path,
    # so generate_combo_plots()'s [year][var] lookup only ever needs to hold
    # this one category's histograms -- no per-category/per-njets nesting.
    category = categories[0]
    sample_hist_lookup = {
        year: {var: None for var in hist_templates_by_category[category]}
        for year in years
    }
    for dataset_key, output in results.items():
        result_year, _process = dataset_key.split(DATASET_SEPARATOR, maxsplit=1)
        for var, h in output["hist_by_category_var"][category].items():
            slot = sample_hist_lookup[result_year]
            if slot[var] is None:
                slot[var] = h
            else:
                slot[var] += h

    logger.info("{style}Generating plots.{style}".format(
        style="\n" + "="*50 + "\n",))
    last_save_path = args.save_path
    combo_args_list = [
        (
            year,
            category,
            njets,
            zpt_option,
            region_name,
            var,
            sample_hist_lookup[year].get(var),
            sample_groups,
            plot_settings_by_category[category],
            args.save_path,
            lumi_by_year[year],
            status,
            CM_energy_by_year[year],
            do_logscale,
            args.do_vbf_filter_study,
            args.jj_eta_region,
        )
        for year in years
        for category in categories
        for njets in njets_options
        if not (category == "vbf" and njets != "2")
        for zpt_option in zpt_options
        for region_name in args.regions
        for var in hist_templates_by_category[category]
    ]
    result_paths = _render_combo_plots_parallel(combo_args_list, max_workers=args.plot_workers)
    for result_path in result_paths:
        if result_path:
            last_save_path = result_path

    close_dask_client()
    logger.info("Plots are saved to %s", last_save_path)
    time_elapsed = round(time.time() - time_step, 3)
    logger.info(f"Finished in {time_elapsed} s.")
