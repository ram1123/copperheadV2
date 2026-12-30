import re
import numpy as np
import pandas as pd

# from python.workflow import parallelize
# from python.variable import Variable
# from python.io import load_stage2_output_hists, save_template, mkdir, load_stage2_output_df2hists

# import warnings

# warnings.simplefilter(action="ignore", category=FutureWarning)
# from uproot3_methods.classes.TH1 import from_numpy
import glob
import pickle
import itertools
import ROOT
import os
import hist as hist_lib

from modules.classify_year import MERGED_YEARS, component_years
from modules.stage1_checks import check_dy_histogram_names
from modules.utils import logger
from stage3.edit_datacard4DY_matchedJets import (
    ALL_MATCHED_DY_PROCESSES,
    stage2_histogram_directory,
)

class Variable(object):
    def __init__(self, name_, caption_, nbins_, xmin_, xmax_):
        self.name = name_
        self.caption = caption_
        self.nbins = nbins_
        self.xmin = xmin_
        self.xmax = xmax_

decorrelation_scheme = {
    "LHERen": [
        "DY", "DYVBF", *ALL_MATCHED_DY_PROCESSES,
        "EWK", "TT+ST", "VV", "ggH",
    ],
    "LHEFac": [
        "DY", "DYVBF", *ALL_MATCHED_DY_PROCESSES,
        "EWK", "TT+ST", "VV", "ggH",
    ],
    "pdf_unc": [
        "DY", "DYVBF", *ALL_MATCHED_DY_PROCESSES,
        "EWK", "VBF", "ggH", "TT+ST", "VV",
    ],
    # "pdf_unc": ["DY", "qqH_hmm", "ggH_hmm"],
    # PS ISR/FSR (stage-2 --ps_weights): no process gets them, as in the Run-2 VBF card; the shower
    # uncertainties are ps_herwig_VBF and ps_pythia_EWK below. Processes to re-enable: To-Do.md section 10.
    "ps_isr": [],
    "ps_fsr": [],
}
PS_VARIATION_CORES = ("ps_isr", "ps_fsr")

# Two-point generator-model systematics from alternate samples (run_stage3_vbf.py --alt_sample_systs;
# stage-2 --alt_samples). Up = group nominal x (up/ref) per bin ("shape") or x the ratio of integrals
# ("norm", for statistically small alternates); without a "down" sample, Down mirrors Up.
# "ref" may list candidates: the first with histograms is used (era-specific nominal names).
ALT_SAMPLE_SYSTS = {
    "qqH_hmm": [
        # 2022preEE/postEE VBF nominal is vbf_powheg_dipole, 2023+ vbf_powheg
        {"name": "ps_herwig_VBF", "ref": ("vbf_powheg", "vbf_powheg_dipole"), "up": "vbf_powheg_herwig",
         "down": None, "mode": "shape"},
        {"name": "tune_CP5_VBF", "ref": "vbf_aMCatNLO", "up": "vbf_aMCatNLO_TuneCP5Up",
         "down": "vbf_aMCatNLO_TuneCP5Down", "mode": "norm"},
    ],
    "ggH_hmm": [
        {"name": "tune_CP5_ggH", "ref": "ggh_amcatnlo", "up": "ggh_amcatnlo_TuneCP5Up",
         "down": "ggh_amcatnlo_TuneCP5Down", "mode": "norm"},
    ],
    "EWK": [
        # nominal EWK is Herwig7; the _mjj120 sample is its Pythia8 counterpart
        {"name": "ps_pythia_EWK", "ref": "ewk_mmjj_mll_105_160", "up": "ewk_mmjj_mll_105_160_mjj120",
         "down": None, "mode": "shape"},
    ],
}


def _ref_candidates(entry):
    ref = entry["ref"]
    return (ref,) if isinstance(ref, str) else tuple(ref)


def alt_sample_datasets():
    """Every dataset ALT_SAMPLE_SYSTS reads (refs that are not a group's nominal included)."""
    names = []
    for entries in ALT_SAMPLE_SYSTS.values():
        for e in entries:
            names += [d for d in (*_ref_candidates(e), e["up"], e["down"]) if d and d not in names]
    return names


def _dataset_nominal_values(hist_df, dataset, region, channel, var_name):
    """Summed nominal bin contents of one dataset, or None if it has no histograms."""
    hists = hist_df.loc[hist_df.dataset == dataset, "hist"].tolist()
    if not hists:
        return None
    total = hists[0]
    for h in hists[1:]:
        total = total + h
    slicer = {"region": region, "channel": channel, "variation": "nominal", "val_sumw2": "value"}
    return np.asarray(total[slicer].project(var_name).values(), dtype=np.float64)


def alt_sample_variations(group, nominal, hist_df, region, channel, var_name):
    """[(nuisance name, up, down)] for `group` from ALT_SAMPLE_SYSTS; entries with missing inputs are skipped."""
    out = []
    for e in ALT_SAMPLE_SYSTS.get(group, []):
        ref = next(
            (v for v in (_dataset_nominal_values(hist_df, d, region, channel, var_name) for d in _ref_candidates(e))
             if v is not None),
            None,
        )
        alts = {d: _dataset_nominal_values(hist_df, e[d], region, channel, var_name) for d in ("up", "down") if e[d]}
        if ref is None or any(v is None for v in alts.values()):
            logger.warning(f"alt-sample syst {e['name']} ({group} {region} {channel}): missing input histograms; skipped")
            continue
        shifted = {}
        for d, alt in alts.items():
            if not alt.sum() > 0:  # also catches NaN
                # empty alternate in a low-stat channel carries no information; a zero template makes Combine abort
                logger.warning(f"alt-sample syst {e['name']} ({group} {region} {channel}): {d} sample empty; ratio set to 1")
                ratio = 1.0
            elif e["mode"] == "norm":
                ratio = alt.sum() / ref.sum() if ref.sum() > 0 else 1.0
            else:
                ratio = np.divide(alt, ref, out=np.ones_like(ref), where=ref > 0)
            shifted[d] = np.clip(nominal * ratio, 0.0, None)
        if "down" not in shifted:
            shifted["down"] = np.clip(2.0 * nominal - shifted["up"], 0.0, None)
        for d in ("up", "down"):
            if nominal.sum() > 0 and not shifted[d].sum() > 0:
                logger.warning(f"alt-sample syst {e['name']} ({group} {region} {channel}): {d} template empty; set to nominal")
                shifted[d] = nominal.copy()
        logger.info(
            f"alt-sample syst {e['name']} {group} {region} {channel}: yield up/nom={shifted['up'].sum() / max(nominal.sum(), 1e-12):.4f} "
            f"down/nom={shifted['down'].sum() / max(nominal.sum(), 1e-12):.4f}"
        )
        out.append((e["name"], shifted["up"], shifted["down"]))
    return out

# Interim, opt-in (--signal_xsec_rescale): Run-3 signal stage-1 used BR(H->mumu) = 2.6e-4.
# Ratio of corrected sigma x BR (LHCHXSWG R5 + YR4 BR, mH = 125.38) to the value used; see stats skill signal-xsec-br.md.
SIGNAL_XSEC_BR_RESCALE = {
    "ggh_powhegPS": 51.45 * 2.1542e-4 / 0.0135096,
    "vbf_powheg": 4.099837482 * 2.1542e-4 / 0.00105742,
    "vbf_powheg_dipole": 4.099837482 * 2.1542e-4 / 0.00105742,  # 2022 VBF sample name
}

PDF_MEMBER_PREFIX = "wgt_pdfMemberHessEig" # Prefix of the per-eigenvector weight for PDF unc
PDF_N_EIGENVECTOR_MEMBERS = 100
PDF_UNC_COMBINATION = "hessian" # supported values are "hessian" or "rms"
# The two alpha_s members of the same set, LHEPdfWeight[101] (alpha_s(M_Z) = 0.116) and
# LHEPdfWeight[102] (alpha_s(M_Z) = 0.120), written by stage1 under their own prefix so
# they never count towards the 100 eigenvector members above.
PDF_ALPHA_S_PREFIX = "wgt_pdfAlphaS"
PDF_ALPHA_S_MEMBERS = ("wgt_pdfAlphaS101_up", "wgt_pdfAlphaS102_up")
ALPHA_S_UNC_SCALE = 1.0

# Groups whose QCD-scale (LHERen/LHEFac) variation keeps its normalization: they have no free
# rateParam, so it is their only normalization uncertainty. DY floats, so it stays shape-only.
# ggH: replaces the inclusive QCDscale_ggH lnN, which is too small for the VBF region.
LHE_SCALE_NORM_GROUPS = ("EWK", "TT+ST", "VV", "ggH_hmm")

shape_only = [
    "wgt_LHERen_up",
    "wgt_LHERen_down",
    "wgt_LHEFac_up",
    "wgt_LHEFac_down",
    "wgt_qgl_up",
    "wgt_qgl_down",
    "wgt_zpt_up",
    "wgt_zpt_down",
]

def merge_year_hists(hists_by_year, merged_year):
    """ For official recommendation to treat 2025 and 2026 as one single year.
    
    Sum one stage-2 histogram file across the component years of `merged_year`.

    Year-tagged variations (e.g. `Absolute_2025_up`, `Absolute_2026_up`) are renamed to
    `<src>_<merged_year>_up`, so each becomes one nuisance correlated across the
    components. A variation a component year lacks is filled with that year's nominal
    (that part of the sample is not shifted), never with zero.
    """
    renamed = {}
    for comp_year, h in hists_by_year.items():
        labels = [
            v.replace(f"_{comp_year}_", f"_{merged_year}_")
            for v in h.axes["variation"]
        ]
        if len(set(labels)) != len(labels):
            raise ValueError(
                f"merge_year_hists: renaming {comp_year} variations to {merged_year} "
                f"produced duplicate labels: {labels}"
            )
        renamed[comp_year] = labels

    union = []
    for labels in renamed.values():
        union += [v for v in labels if v not in union]

    merged = None
    for comp_year, h in hists_by_year.items():
        labels = renamed[comp_year]
        if "nominal" not in labels:
            raise ValueError(f"merge_year_hists: {comp_year} histogram has no 'nominal' variation")
        missing = [v for v in union if v not in labels]
        if missing:
            logger.info(
                f"merge_year_hists: {comp_year} lacks {len(missing)} variation(s) of "
                f"{merged_year}, filled with its nominal: {missing}"
            )
        var_axis_idx = [ax.name for ax in h.axes].index("variation")
        src_idx = [
            labels.index(v) if v in labels else labels.index("nominal") for v in union
        ]
        axes = list(h.axes)
        axes[var_axis_idx] = hist_lib.axis.StrCategory(
            union, name="variation", label=h.axes["variation"].label, growth=True
        )
        rebuilt = hist_lib.Hist(*axes, storage=h.storage_type())
        # the growth variation axis has no flow bins, so its flow view indexes 1:1 with labels
        rebuilt.view(flow=True)[...] = np.take(h.view(flow=True), src_idx, axis=var_axis_idx)
        # hist addition raises on mismatched binning, so the years can't be summed silently
        merged = rebuilt if merged is None else merged + rebuilt
    return merged


def load_stage2_output_hists(argset, parameters, dataset):
    year = argset["year"]
    var_name = argset["var_name"]
    global_path = parameters.get("global_path", None)
    global_path_postfix = parameters.get("global_path_postfix", None)
    no_variations = parameters.get("no_variations", False)

    if (global_path is None):
        logger.error("global_path is not set in parameters!")
        raise ValueError("global_path is not set in parameters!")
        # return

    # file name -> {component year: hist}; a merged year (e.g. 2025_2026) reads every
    # component year's directory and sums the same file across them
    comp_years = component_years(year)
    hists_by_file = {}
    for comp_year in comp_years:
        path = stage2_histogram_directory(
            global_path, var_name, global_path_postfix, no_variations, comp_year
        )
        check_dy_histogram_names(path)
        # exact name: a prefix glob would add e.g. vbf_powheg_herwig_hist.pkl to vbf_powheg
        paths = sorted(
            p for p in glob.glob(f"{path}/{dataset}*.pkl")
            if os.path.basename(p) in (f"{dataset}_hist.pkl", f"{dataset}.pkl")
        )
        logger.debug(f"dataset: {dataset}, var_name: {var_name}, path: {path}, paths: {paths}")
        for pkl_path in paths:
            with open(pkl_path, "rb") as handle:
                hists_by_file.setdefault(os.path.basename(pkl_path), {})[comp_year] = pickle.load(handle)

    rows = []
    for file_name, by_year in hists_by_file.items():
        if year in MERGED_YEARS:
            if len(by_year) != len(comp_years):
                logger.warning(
                    f"{file_name} exists only for {sorted(by_year)} of {year} "
                    f"({list(comp_years)}); its {year} template covers only that part."
                )
            hist_obj = merge_year_hists(by_year, year)
        else:
            hist_obj = by_year[year]
        rows.append({
            "year": year,
            "var_name": var_name,
            "dataset": dataset,
            "hist": hist_obj,
        })
        logger.debug(f"Loaded histogram {file_name} for {dataset} in {year} with variable {var_name}")
    if not rows:
        logger.debug(f"No histograms found for {dataset} in {year} with variable {var_name}")
        return pd.DataFrame()

    return pd.DataFrame(rows)

def getTH1D_from_numpy(group_hist, bin_edges, group_sumw2, centers, name):
    logger.debug("=================== getTH1D_from_numpy ============")
    logger.debug("Creating ROOT.TH1D histogram from numpy arrays")
    logger.debug(f"Group histogram: {group_hist}")
    logger.debug(f"Bin edges: {bin_edges}")
    logger.debug(f"Group sumw2: {group_sumw2}")
    logger.debug(f"Centers: {centers}")
    logger.debug(f"Histogram name: {name}")
    # Create a ROOT.TH1D histogram
    hist_values = group_hist
    hist_w2 = group_sumw2
    hist_name = name
    n_bins = len(hist_values)
    hist = ROOT.TH1D(hist_name, "", n_bins, bin_edges[0], bin_edges[-1])

    # Fill the ROOT.TH1D histogram with the bin contents
    logger.debug(f"Filling histogram {hist_name} with {n_bins} bins")
    for i, value in enumerate(hist_values):
        hist.SetBinContent(i + 1, value)  # Bin index starts at 1 in ROOT
        logger.debug(f"Set bin {i + 1} content to {value}")

    # Enable Sumw2 and overwrite it
    hist.Sumw2()  # Ensure Sumw2 is enabled
    sumw2_array = hist.GetSumw2()

    # Overwrite the Sumw2 array values
    # Overwrite Sumw2 with weights_squared
    for i, w2 in enumerate(hist_w2, start=1):  # Start at 1 for ROOT bin indexing
        # logger.debug(f"w2 {w2}, for idx {i}")
        sumw2_array[i] = w2

    # # Debugging: Verify the new Sumw2 values
    # logger.debug("Updated Sumw2 values:")
    # for i in range(0, n_bins + 1):
    #     logger.debug(f"Bin {i}, Sumw2: {sumw2_array[i]}")
    # logger.debug("Updated hist values:")
    # for i in range(0, n_bins + 1):
    #     logger.debug(f"Bin {i}, content: {hist.GetBinContent(i)}")
    return hist

def to_templates(parameters, hist_df=None):
    # datasets = list(parameters["datasets"]) # original
    # datasets = list(parameters["datasets"]) + ["ewk_lljj_mll105_160_py_dipole", "vbf_powheg_herwig"] # manually add partonShower
    datasets = list(parameters["datasets"])
    if parameters.get("alt_sample_systs", False):
        datasets += [d for d in alt_sample_datasets() if d not in datasets]
    log_level = parameters.get("log_level", "INFO")
    # reset logger with new log level
    logger.setLevel(log_level)

    if hist_df is None:
        logger.debug("Loading histograms from stage2 output")
        logger.debug(f"datasets: {datasets}")
        logger.debug(f"parameters: {parameters}")

        argset_load = {
            "year": parameters["years"][0],
            "var_name": parameters["templates_vars"][0],
            "dataset": datasets,
        }

        hist_rows = []
        for dataset in datasets:
            logger.info(f"Loading histograms for dataset: {dataset}")
            hist_row = load_stage2_output_hists(argset_load, parameters, dataset)
            logger.info(f"hist_row: {hist_row}")
            hist_rows.append(hist_row)

        hist_df = pd.concat(hist_rows).reset_index(drop=True)
        logger.debug(f"hist_df: {hist_df}")
        if hist_df.shape[0] == 0:
            logger.warning("No templates to create!")
            return []

    # argset = {
    #     "year": parameters["years"],
    #     "region": parameters["regions"],
    #     "channel": parameters["channels"],
    #     "var_name": [
    #         v for v in hist_df.var_name.unique() if v in parameters["templates_vars"]
    #     ],
    #     "hist_df": [hist_df],
    # }
    # yield_dfs = parallelize(make_templates, argset, client, parameters, seq=True)

    argset = {
        "year": parameters["years"],
        "region": parameters["regions"],
        "channel": parameters["channels"],
        "var_name": [
            v for v in hist_df.var_name.unique() if v in parameters["templates_vars"]
        ],
        "hist_df": [hist_df],
    }
    logger.debug(f"argset: {argset}")
    # generate all combinations within argset and loop through them

    combinations = list(itertools.product(*argset.values()))

    # Convert to list of dictionaries
    combination_dicts = [
        dict(zip(argset.keys(), combination)) for combination in combinations
    ]
    logger.debug(f"Generated {len(combination_dicts)} combinations from argset")
    logger.debug(f"Combination dicts: {combination_dicts}")

    # loop through combinations
    yield_dfs = []
    for combo in combination_dicts:
        logger.debug(f"argset combo: {combo}")
        yield_df = make_templates(combo, parameters)
        logger.debug(f"yield_df: {yield_df}")
        if yield_df is None or yield_df.empty:
            logger.error(f"argset combo: {combo}")
            logger.error(f"parameters: {parameters}")
            raise ValueError("No templates to create for this combination!")
        yield_dfs.append(yield_df)


    yield_df = pd.concat(yield_dfs).reset_index(drop=True)
    return yield_df


SIGNAL_GROUPS = ("qqH_hmm", "ggH_hmm")
EMPTY_BKG_BIN_FLOOR = 1e-5


def floor_empty_background_bins(templates, yield_rows, year, region, channel):
    """Give bins with no total background a tiny yield on the largest background.

    A bin with signal but zero background predicts a negative yield for r < 0, so a
    background-only (r=0) Asimov fit has a kink at its minimum and fails to converge.
    The floor goes on the process's nominal and every variation alike, so it adds no
    shape effect; that process's yields in yield_rows are updated to match.
    """
    by_name = {h.GetName(): h for h in templates}
    bkg_groups = sorted({
        row["group"] for row in yield_rows
        if row["variation"] == "nominal" and row["group"] not in SIGNAL_GROUPS + ("Data",)
        and row["group"] in by_name
    })
    if not bkg_groups:
        return
    n_bins = by_name[bkg_groups[0]].GetNbinsX()
    empty_bins = [
        b for b in range(1, n_bins + 1)
        if sum(by_name[g].GetBinContent(b) for g in bkg_groups) <= 0
    ]
    if not empty_bins:
        return
    target = max(bkg_groups, key=lambda g: by_name[g].Integral())
    logger.info(
        f"Flooring {len(empty_bins)} empty background bin(s) {[b - 1 for b in empty_bins]} "
        f"in {year} {region} {channel} to {EMPTY_BKG_BIN_FLOOR:g} on {target}"
    )
    for name, hist in by_name.items():
        if name == target or name.startswith(f"{target}_"):
            for b in empty_bins:
                hist.SetBinContent(b, max(hist.GetBinContent(b), EMPTY_BKG_BIN_FLOOR))
    for row in yield_rows:
        if row["group"] == target:
            name = target if row["variation"] == "nominal" else f"{target}_{row['variation']}"
            if name in by_name:
                row["yield"] = by_name[name].Integral()


def _split_pdf_alpha_s(parameters, year):
    """`split_pdf_alpha_s` for one era, as run_stage3_vbf.py read it from
    stage3/VBF/switches.yaml. Raises rather than defaulting, because the two settings
    produce differently named nuisances."""
    per_year = parameters.get("split_pdf_alpha_s")
    if per_year is None or year not in per_year:
        raise ValueError(
            f"make_templates: parameters['split_pdf_alpha_s'] has no entry for {year}; "
            f"it is read per year from stage3/VBF/switches.yaml by run_stage3_vbf.py and "
            f"decides whether alpha_s is its own nuisance."
        )
    return bool(per_year[year])


def make_templates(args, parameters={}):
    logger.debug("============= make_templates ============")
    logger.debug(f"args: {args}")
    logger.debug(f"parameters: {parameters}")
    year = args["year"]
    logger.debug(f"make_template year: {year}")
    logger.debug(f'args["hist_df"].year: {args["hist_df"].year}')

    region = args["region"]
    channel = args["channel"]
    var_name = args["var_name"]
    hist_df = args["hist_df"].loc[
        (args["hist_df"].var_name == var_name) & (args["hist_df"].year == year)
    ]
    logger.debug(f"hist_df: {hist_df}")
    if "2016" in year:
        year_savepath = year
        year = "2016"
    else:
        year_savepath = year

    # if var_name in parameters["variables_lookup"].keys():
    #     var = parameters["variables_lookup"][var_name]
    # else:
    #     var = Variable(var_name, var_name, 50, 0, 5)
    var = Variable(var_name, var_name, 50, 0, 5)

    if hist_df.shape[0] == 0:
        logger.error(f"No templates found for {var_name} in {year} for {region} and {channel}. Skipping!")
        return

    yield_rows = []
    templates = []

    groups = list(set(parameters["grouping"].values()))
    logger.debug(f"groups: {groups}")
    logger.debug(f"hist_df.dataset.unique(): {hist_df.dataset.unique()}")

    for group in groups:
        datasets = []
        for d in hist_df.dataset.unique():
            if d not in parameters["grouping"].keys():
                continue
            if parameters["grouping"][d] != group:
                continue
            datasets.append(d)

        if len(datasets) == 0:
            continue

        logger.debug(f"datasets: {datasets}")

        # make a list of systematics;
        # avoid situation where different datasets have incompatible systematics
        wgt_variations = []
        for dataset in datasets:
            n_partitions = len(hist_df.loc[hist_df.dataset == dataset, "hist"].values)
            for i in range(n_partitions):
                new_wgt_vars = list(
                    hist_df.loc[hist_df.dataset == dataset, "hist"]
                    .values[i]
                    .axes["variation"]
                )
                # logger.debug(f"new_wgt_vars: {new_wgt_vars}")
                if len(wgt_variations) == 0:
                    wgt_variations = new_wgt_vars
                else:
                    wgt_variations = list(set(wgt_variations) & set(new_wgt_vars))

        # logger.debug(f"wgt_variations: {wgt_variations}")
        # manually add parton shower variations start -------------------------------
        add_VBF_PartonShower = False
        add_EWK_PartonShower = False
        for wgt_variation in wgt_variations:
            if "qqH_hmm" ==group:
                add_VBF_PartonShower = False
                break
            elif "EWK" ==group:
                add_EWK_PartonShower = False
                break
        if add_VBF_PartonShower:
            wgt_variations += ["qqH_hmm_SignalPartonShowerUp", "qqH_hmm_SignalPartonShowerDown"]
        if add_EWK_PartonShower:
            wgt_variations += ["EWK_EWKPartonShowerUp", "EWK_EWKPartonShowerDown"]

        # logger.debug(f"add_VBF_PartonShower: {add_VBF_PartonShower}")
        # logger.debug(f"add_EWK_PartonShower: {add_EWK_PartonShower}")
        # manually add parton shower variations end -------------------------------
        logger.debug(f"wgt_variations: {wgt_variations}")

        # Aggregate PDF members by group and bin for Eq. (6.5), without emitting
        # individual nuisance templates; sort them for deterministic summation.
        pdf_member_variations = sorted(
            v for v in wgt_variations if v.startswith(PDF_MEMBER_PREFIX)
        )
        # The two alpha_s members are held out the same way.
        pdf_alpha_s_variations = sorted(
            v for v in wgt_variations if v.startswith(PDF_ALPHA_S_PREFIX)
        )
        wgt_variations = [
            v for v in wgt_variations
            if not (v.startswith(PDF_MEMBER_PREFIX) or v.startswith(PDF_ALPHA_S_PREFIX))
        ]
        pdf_member_hists = {}
        pdf_alpha_s_hists = {}
        pdf_nominal = None

        for variation in wgt_variations + pdf_member_variations + pdf_alpha_s_variations:
            logger.debug(f"variation: {variation}")
            logger.debug(f"channel: {channel}")

            group_hist = []
            group_sumw2 = []

            slicer_nominal = {
                "region": region,
                "channel": channel,
                "variation": "nominal",
                "val_sumw2": "value",
            }
            slicer_value = {
                "region": region,
                "channel": channel,
                "variation": variation,
                "val_sumw2": "value",
            }

            # Parton Shower case start -----------------------------
            if ("PartonShower" in variation):
                slicer_sumw2 = { # slicer_sumw2 needs to be overwritten
                    "region": region,
                    "channel": channel,
                    "variation": "nominal",
                    "val_sumw2": "sumw2",
                }
                if ("qqH_hmm" in variation):
                    baseline_dataset = "vbf_powheg_dipole"
                    variation_dataset = "vbf_powheg_herwig"
                elif ("EWK" in variation):
                    # ewk_lljj_mll50_mjj120_hist.pkl
                    # baseline_dataset = "ewk_lljj_mll50_mjj120"
                    baseline_dataset = "ewk_lljj"
                    variation_dataset = "ewk_lljj_mll105_160_py_dipole"
                else:
                    raise ValueError("no parton shower exists for this sample!")
                # vals_baseline = hist_df.loc[hist_df.dataset == baseline_dataset, "hist"].values
                logger.debug(f'hist_df.loc[hist_df.dataset == baseline_dataset, "hist"]: {hist_df.loc[hist_df.dataset == baseline_dataset, "hist"]}')
                # hist_baseline = hist_df.loc[hist_df.dataset == baseline_dataset, "hist"].values.sum()

                baseline_hists = hist_df.loc[hist_df.dataset == baseline_dataset, "hist"].tolist()
                if not baseline_hists:
                    raise ValueError(f"No histograms found for baseline dataset {baseline_dataset}")

                # now sum them via Python, which will invoke your hist + hist properly
                hist_baseline = sum(baseline_hists)

                logger.debug(f"{group} hist_baseline: {hist_baseline}")
                logger.debug(f"{group} hist_df: {hist_df}")
                logger.debug(f"{group} baseline_dataset: {baseline_dataset}")
                # var.name
                logger.debug(f"{group} var.name: {var.name}")

                the_hist_nominal_baseline = hist_baseline[slicer_nominal].project(var.name).values()
                the_sumw2_baseline = hist_baseline[slicer_sumw2].project(var.name).values()

                # logger.debug(f"{group} the_hist_nominal_baseline: {the_hist_nominal_baseline}")
                # logger.debug(f"{group} the_sumw2_baseline: {the_sumw2_baseline}")

                # vals_variation = hist_df.loc[hist_df.dataset == variation_dataset, "hist"].values
                # hist_variation = hist_df.loc[hist_df.dataset == variation_dataset, "hist"].values.sum() # no need to sum() different histograms yet

                variation_hists = hist_df.loc[hist_df.dataset == variation_dataset, "hist"].tolist()
                if not variation_hists:
                    logger.warning(f"No template found for {group} variation_dataset: {variation_dataset}. Skipping!")
                    continue

                hist_variation = sum(variation_hists)

                if not variation_hists:
                    continue

                logger.debug(f"{group} hist_variation: {hist_variation}")
                logger.debug(f"{group} hist_df: {hist_df}")
                logger.debug(f"{group} variation_dataset: {variation_dataset}")

                the_hist_nominal_variation = hist_variation[slicer_nominal].project(var.name).values()
                the_sumw2_variation = hist_variation[slicer_sumw2].project(var.name).values()

                logger.debug(f"{group} the_hist_nominal_variation: {the_hist_nominal_variation}")
                logger.debug(f"{group} the_sumw2_variation: {the_sumw2_variation}")
                logger.debug(f"{group} the_hist_nominal_variation: {type(the_hist_nominal_variation)}")
                logger.debug(f"{group} the_sumw2_variation: {type(the_sumw2_variation)}")

                edges = hist_baseline[slicer_nominal].project(var.name).axes[0].edges
                edges = np.array(edges)
                logger.debug(f"edges: {edges}")
                centers = (edges[:-1] + edges[1:]) / 2.0
                name = variation

                if "Up" in variation:
                    group_hist = the_hist_nominal_baseline - (the_hist_nominal_baseline -  the_hist_nominal_variation)
                elif "Down" in variation:
                    group_hist = the_hist_nominal_baseline + (the_hist_nominal_baseline -  the_hist_nominal_variation)
                else:
                    logger.warning("unknown variation in parton shower")
                    raise ValueError

                # logger.debug(f"group_hist: {group_hist}")
                # group_sumw2 = the_sumw2_variation*0
                group_sumw2 = 2*the_sumw2_baseline + the_sumw2_variation

                # logger.debug(f"variation name: {name}")
                th1 = from_numpy([group_hist, edges])
                th1._fName = name
                th1._fSumw2 = np.array(np.append([0], group_sumw2)) # -> np.array([0, group_sumw2])
                th1._fTsumw2 = np.array(group_sumw2).sum()
                th1._fTsumwx2 = np.array(group_sumw2 * centers).sum() #-> this is w2*x distibution
                templates.append(th1)

                # variation_fixed = variation.replace("VBF_", "").replace("EWK_", "")
                variation_fixed = variation.replace("qqH_hmm_", "").replace("EWK_", "")

                # logger.debug(f"variation_fixed: {variation_fixed}")
                yield_row = {
                        "var_name": var_name,
                        "group": group,
                        "region": region,
                        "channel": channel,
                        "year": year,
                        "variation": variation_fixed,
                        "yield": group_hist.sum(),
                }
                # logger.debug(f"yield_rows: {yield_rows}")
                yield_rows.append(yield_row)
                continue # done parton shower, skip the rest of the loop
            # Parton Shower case end -----------------------------
            # do the normal for loop if not PartonShower

            slicer_sumw2 = {
                "region": region,
                "channel": channel,
                "variation": variation,
                "val_sumw2": "sumw2",
            }
            logger.debug(f"datasets: {datasets}")
            logger.debug(f"slicer_value: {slicer_value}")
            logger.debug(f"slicer_nominal: {slicer_nominal}")
            logger.debug(f"hist_df: {hist_df}")
            for dataset in datasets:
                try:
                    # hist = hist_df.loc[hist_df.dataset == dataset, "hist"].values.sum()

                    # my attempt start -----------------------------------------------------------
                    vals = hist_df.loc[hist_df.dataset == dataset, "hist"].values
                    logger.debug(f"vals for dataset {dataset}: {vals}")
                    if len(vals) == 0:
                        logger.debug(f"No template found for {dataset} in {year}. Skipping!")
                        continue
                    # ---------------------------------------------------------
                    # available_axes = ['region', 'channel', 'val_sumw2', 'score_vbf', 'variation'] # debugging
                    # for axes in available_axes:
                    #     logger.debug(f"testing axes: {axes}")
                    #     projection = vals[slicer_value].project(var.name)#.values().sum()
                    #     logger.debug(f"testing projection: {projection}")
                    # logger.debug(f"make_templates vals: {vals}")
                    # sliced_val = vals[slicer_value]
                    # logger.debug(f"testing sliced_val: {sliced_val}")
                    # projection = vals[slicer_value].project(var.name).sum()
                    # logger.debug(f"testing projection: {projection}")
                    # ---------------------------------------------------------
                    # logger.debug(f"make_templates len vals: {len(vals)}")
                    # logger.debug(f"make_templates type(vals[0]): {type(vals[0])}")
                    # for histogram in list(vals)[:4]:
                    val_l = list(vals)
                    logger.debug(f"make_templates len(val_l): {len(val_l)}")
                    logger.debug(f"make_templates val_l: {val_l}")
                    # bad_idxs = [4, 6, 7, 8, 10, 13, 15, 16, 17, 25, 28, 34, 41, 42, 51, 53, 55, 58, 60, 73, 78, 80, 81, 82, 83, 91, 92, 99, 101, 102, 104, 121]
                    bad_idxs = []
                    hist_sum = val_l[0]
                    logger.debug(f"hist_sum: {hist_sum}")

                    for hist_idx in range(1, len(val_l)):
                        logger.debug(f"make_templates hist_idx: {hist_idx}")
                        histogram = val_l[hist_idx]
                        # axes_l = [axis.label for axis in histogram.axes]
                        # logger.debug(f"{hist_idx} axes_l: {axes_l}")
                        if hist_idx in bad_idxs:
                            logger.warning(f"Skipping bad histogram index {hist_idx} for dataset {dataset}")
                            continue
                        try:
                            hist_sum = hist_sum+histogram
                        except Exception as e:
                            bad_idxs.append(hist_idx)
                            logger.info(f"bad idx {hist_idx} with error {e}")
                        # logger.debug(f"make_templates histogram: {histogram}")
                        # logger.debug(f"make_templates histogram.axes: {histogram.axes}")
                        # np_val = histogram.values()
                        # logger.debug(f"make_templates histogram.values(): {np_val}")
                        # logger.debug(f"make_templates histogram.values().shape: {np_val.shape}")
                    # logger.debug(f"make_templates type(vals): {type(vals)}")
                    # logger.debug(f"make_templates axes: {vals.axes}")
                    # hist = np.sum(vals.values().flatten())
                    if len(bad_idxs) > 0:
                        logger.warning(f"{dataset} bad_idxs: {bad_idxs}")
                    # hist = vals.sum()
                    hist = hist_sum
                    # vals = list(vals)
                    # hist = np.array([val.values() for val in vals]).sum(axis=0)
                    # logger.debug(f"make_templates his.shapet: {hist.shape}")
                    # raise ValueError
                    # my attempt end -----------------------------------------------------------

                except Exception as e:
                    logger.warning(f"Could not merge histograms for {dataset} due to error {e}")
                    continue

                try:
                    logger.debug(f"hist_sum: {hist_sum}")
                    logger.debug(f"hist: {hist}")
                    logger.debug(f"slicer_value: {slicer_value}")
                    logger.debug(f"var.name: {var.name}")
                    # logger.debug(f"hist_sum.view(): {hist_sum.view()}")
                    # logger.debug(f"hist.view(): {hist.view()}")
                    # slicer_value["val_sumw2"] = "sumw2"
                    the_hist = hist[slicer_value].project(var.name).values()
                except Exception as e:
                    logger.warning(f"Could not project histograms for {dataset} due to error {e}")
                    continue
                the_hist_nominal = hist[slicer_nominal].project(var.name).values()
                the_sumw2 = hist[slicer_sumw2].project(var.name).values()

                lhe_norm = variation.startswith(("wgt_LHERen", "wgt_LHEFac")) and group in LHE_SCALE_NORM_GROUPS
                if variation in shape_only and not lhe_norm:
                    if the_hist.sum() != 0:
                        scale = the_hist_nominal.sum() / the_hist.sum()
                    else:
                        scale = 1.0
                    the_hist = the_hist * scale
                    the_sumw2 = the_sumw2 * scale

                xsec_rescale = SIGNAL_XSEC_BR_RESCALE.get(dataset) if parameters.get("signal_xsec_rescale", False) else None
                if xsec_rescale is not None:
                    the_hist = the_hist * xsec_rescale
                    the_hist_nominal = the_hist_nominal * xsec_rescale
                    the_sumw2 = the_sumw2 * xsec_rescale**2

                # temporary overwrite for TT+ST group ----------------
                # if group=="TT+ST":
                #     scale=1.081915477
                #     the_hist = the_hist * scale
                #     the_sumw2 = the_sumw2 * scale
                # if group=="Data":
                #     # logger.debug("data is present!")
                #     scale=3975.000/3939
                #     the_hist = the_hist * scale
                #     the_sumw2 = the_sumw2 * scale
                # # elif group=="DYJ01":
                # #     scale=1389.6971467649/2525.096684
                # #     the_hist = the_hist * scale
                # #     the_sumw2 = the_sumw2 * scale
                # # elif group=="DYJ2":
                # #     scale=2265.5777773395/1104.819084
                # #     the_hist = the_hist * scale
                # #     the_sumw2 = the_sumw2 * scale
                # elif group=="ggH":
                #     scale=9.240/9.599384
                #     the_hist = the_hist * scale
                #     the_sumw2 = the_sumw2 * scale
                # elif group=="VBF":
                #     scale=11.784/11.936208
                #     the_hist = the_hist * scale
                #     the_sumw2 = the_sumw2 * scale
                # elif group=="EWK":
                #     scale=125.749/126.96623
                #     the_hist = the_hist * scale
                #     the_sumw2 = the_sumw2 * scale
                # elif group=="VV":
                #     scale=78.102/80.901781
                #     the_hist = the_hist * scale
                #     the_sumw2 = the_sumw2 * scale

                # -------------------------------------

                logger.debug(f"the_hist: {the_hist}")

                if (the_hist.sum() < 0) or (the_sumw2.sum() < 0):
                    logger.debug(f"Negative histogram found for {group} in {year} for {region} and {channel}. Skipping!")
                    continue

                if len(group_hist) == 0:
                    group_hist = the_hist
                    group_sumw2 = the_sumw2
                else:
                    group_hist += the_hist
                    group_sumw2 += the_sumw2

                edges = hist[slicer_value].project(var.name).axes[0].edges
                edges = np.array(edges)
                centers = (edges[:-1] + edges[1:]) / 2.0
            logger.debug(f"group_hist: {group_hist}")

            if len(group_hist) == 0:
                logger.debug(f"No histograms found for group {group} in {year} for {region} and {channel}. Skipping!")
                continue
            if sum(group_hist) == 0:
                logger.debug(f"Sum of histogram for group {group} is zero in {year} for {region} and {channel}. Skipping!")
                continue

            # Negative-weight MC can leave negative bins, which Combine can't fit (e.g. a
            # background-only Asimov fit); clip to 0, keeping sumw2 so autoMCStats still sees the MC error.
            if group != "Data" and np.any(np.asarray(group_hist) < 0):
                neg_bins = np.flatnonzero(np.asarray(group_hist) < 0).tolist()
                logger.info(
                    f"Clipping negative bins {neg_bins} of {group} {variation} in {year} "
                    f"{region} {channel} to 0 (sum of negatives {np.asarray(group_hist)[neg_bins].sum():.4g})"
                )
                group_hist = np.clip(np.asarray(group_hist, dtype=np.float64), 0.0, None)

            # Copy the nominal reference for Eq. (6.5); reweighted members share
            # its MC statistics and inherit its sumw2.
            if variation == "nominal":
                pdf_nominal = (
                    np.array(group_hist, dtype=np.float64),
                    np.array(group_sumw2, dtype=np.float64), # sumw2 should not be relevant for calculating pdf uncertainty, but keep it in track for consistency with the rest of the templates.
                    np.array(edges, dtype=np.float64),
                    np.array(centers, dtype=np.float64),
                )

            # Intercept the eigenvector members before a TH1 is made for them.
            if variation.startswith(PDF_MEMBER_PREFIX):
                pdf_member_hists[variation] = np.array(group_hist, dtype=np.float64)
                continue
            if variation.startswith(PDF_ALPHA_S_PREFIX):
                pdf_alpha_s_hists[variation] = np.array(group_hist, dtype=np.float64)
                continue

            if group == "Data":
                name = "data_obs"
            else:
                name = group

            logger.debug(f"group: {group}")
            logger.debug(f"variation: {variation}")
            if variation == "nominal":
                # variation_core = variation.replace("wgt_", "")
                # variation_core = variation_core.replace("_up", "")
                # variation_core = variation_core.replace("_down", "")
                # logger.debug(f"variation_core: {variation_core}")

                # else:
                variation_fixed = variation
            else:
                variation_base = variation[4:] if variation.startswith("wgt_") else variation
                variation_core = variation_base.replace("_up", "")
                variation_core = variation_core.replace("_down", "")
                logger.debug(f"variation_core: {variation_core}")
                suffix = ""
                if variation_core in decorrelation_scheme.keys():
                    group_LHE = group
                    logger.debug(f"group_LHE: {group_LHE}")
                    if group_LHE == "DYJ2" or group_LHE == "DYJ01" :
                        group_LHE = "DY"
                    elif variation_core in PS_VARIATION_CORES and group_LHE in ALL_MATCHED_DY_PROCESSES:
                        group_LHE = "DY"
                    elif "qqH" in group_LHE :
                        group_LHE = "VBF"
                    elif "ggH" in group_LHE :
                        group_LHE = "ggH"
                    logger.debug(f"group_LHE after: {group_LHE}")
                    if group_LHE in decorrelation_scheme[variation_core]:
                        if variation_core == "pdf_unc" :
                            suffix = "_"+group_LHE  # same PDF set in every year: correlated
                            logger.debug(f"pdf_unc suffix: {suffix}")
                        else:
                            suffix = "_"+group_LHE
                    else:
                        continue
                elif variation_core in ["muID", "muIso", "muTrig"]:
                    suffix = str(year)
                elif variation_core in ["muID_stat", "muIso_stat", "muTrig_stat"]:
                    suffix = str(year)  # MUO stat component: uncorrelated across years
                elif variation_core in ["muID_syst", "muIso_syst", "muTrig_syst"]:
                    suffix = ""  # MUO syst component: correlated across years
                elif re.fullmatch(r"btagWP_(hf|lf)_uncorr", variation_core):
                    suffix = "_" + str(year)  # BTV statistical component: uncorrelated across years
                elif variation_core in ["mu_roccor", "mu_scale", "mu_resol"]:
                    suffix = str(year)
                elif re.fullmatch(r"jer\d?", variation_core):
                    suffix = "_" + str(year)  # JER SFs are derived per era: uncorrelated
                elif variation_core in ["pu", "l1prefiring"]:
                    suffix = "_wgt"+str(year)
                elif variation_core in ["qgl"]:
                    suffix = "_wgt"
                elif variation_core in ["qgl_wgt", "zpt_wgt"]:
                    suffix = ""

                # TODO: decorrelate LHE, QGL, PDF uncertainties
                variation_fixed = variation_base
                variation_fixed = variation_fixed.replace("_up", f"{suffix}Up")
                variation_fixed = variation_fixed.replace("_down", f"{suffix}Down")
                group_name = group
                name = f"{group_name}_{variation_fixed}"
                logger.debug(f"name: {name}")

            # logger.debug(f"variation name: {name}")
            # logger.debug(f"var_name: {var_name}")
            # logger.debug(f"variation_fixed: {variation_fixed}")
            # th1 = from_numpy([group_hist, edges])
            # th1._fName = name
            # th1._fSumw2 = np.array(np.append([0], group_sumw2)) # -> np.array([0, group_sumw2])
            # th1._fTsumw2 = np.array(group_sumw2).sum()
            # th1._fTsumwx2 = np.array(group_sumw2 * centers).sum() #-> this is w*(x**2) distibution
            logger.debug(f"Creating TH1D histogram for group {group} with variation {variation_fixed}")
            th1 = getTH1D_from_numpy(group_hist, edges, group_sumw2, centers, name)
            templates.append(th1)

            yield_rows.append(
                {
                    "var_name": var_name,
                    "group": group,
                    "region": region,
                    "channel": channel,
                    "year": year,
                    "variation": variation_fixed,
                    "yield": group_hist.sum(),
                }
            )

        # ---- two-point generator-model systematics (Herwig/Pythia, CP5 tune) ----
        if parameters.get("alt_sample_systs", False) and group in ALT_SAMPLE_SYSTS and pdf_nominal is not None:
            nom_hist, nom_sumw2, nom_edges, nom_centers = pdf_nominal
            for syst_name, up_hist, down_hist in alt_sample_variations(
                group, nom_hist, hist_df, region, channel, var.name
            ):
                for direction, shifted in (("Up", up_hist), ("Down", down_hist)):
                    templates.append(getTH1D_from_numpy(
                        shifted, nom_edges, nom_sumw2.copy(), nom_centers, f"{group}_{syst_name}{direction}"
                    ))
                    yield_rows.append({
                        "var_name": var_name, "group": group, "region": region, "channel": channel,
                        "year": year, "variation": f"{syst_name}{direction}", "yield": shifted.sum(),
                    })

        # ---- PDF member collapse, taken on the observable ----------------------
        # Estimator selected by PDF_UNC_COMBINATION; the shape below is Eq. (6.5).
        # arXiv:2203.05506 Sect. 6.3.2 defines the symmetric-Hessian uncertainty on
        # the observable:
        #
        #     delta F_b = sqrt( sum_{k=1..100} ( F_b^(k) - F_b^(0) )^2 )
        #
        # F_b^(k) is this group's bin-b yield reweighted by eigenvector member k
        if pdf_member_hists or pdf_alpha_s_hists:
            # alpha_s is part of the same uncertainty (PDF4LHC15 Eq. (28)), so the two
            # sets of members must arrive together.
            if not pdf_member_variations:
                raise ValueError(
                    f"make_templates: group '{group}' ({year}, {region}, {channel}) has "
                    f"alpha_s member histograms {pdf_alpha_s_variations} but no PDF "
                    f"eigenvector members; alpha_s is combined with the PDF uncertainty."
                )
            if tuple(pdf_alpha_s_variations) != PDF_ALPHA_S_MEMBERS:
                raise ValueError(
                    f"make_templates: group '{group}' ({year}, {region}, {channel}) has "
                    f"alpha_s member histograms {pdf_alpha_s_variations}, expected "
                    f"{list(PDF_ALPHA_S_MEMBERS)}. Stage1 output written before the "
                    f"alpha_s columns were added has none; re-run stage1 for it."
                )
            missing_alpha_s = [
                v for v in PDF_ALPHA_S_MEMBERS if v not in pdf_alpha_s_hists
            ]
            if missing_alpha_s:
                raise ValueError(
                    f"make_templates: group '{group}' ({year}, {region}, {channel}) is "
                    f"missing alpha_s member histogram(s) {missing_alpha_s} (empty or "
                    f"zero-sum); both are needed for the half-difference."
                )
            missing = [v for v in pdf_member_variations if v not in pdf_member_hists]
            if missing:
                # A member that got dropped (empty or zero-sum group histogram) would
                # silently drop its term from the sum and shrink the uncertainty, so
                # refuse rather than emit a number that is quietly too small.
                raise ValueError(
                    f"make_templates: group '{group}' ({year}, {region}, {channel}) is "
                    f"missing {len(missing)} PDF eigenvector member histogram(s), e.g. "
                    f"{missing[:3]}; every member must contribute to Eq. (6.5)."
                )
            if len(pdf_member_variations) != PDF_N_EIGENVECTOR_MEMBERS:
                raise ValueError(
                    f"make_templates: group '{group}' ({year}, {region}, {channel}) has "
                    f"{len(pdf_member_variations)} PDF eigenvector members, expected "
                    f"{PDF_N_EIGENVECTOR_MEMBERS}. A partial set underestimates the "
                    f"uncertainty; check that every dataset in the group carries all "
                    f"'{PDF_MEMBER_PREFIX}NNN_up' columns (excluded samples carry them "
                    f"set to unity so the per-group intersection keeps them)."
                )
            if pdf_nominal is None:
                raise ValueError(
                    f"make_templates: group '{group}' ({year}, {region}, {channel}) has "
                    f"PDF eigenvector members but no nominal histogram; Eq. (6.5) is "
                    f"defined relative to F^(0)."
                )

            pdf_hist_nominal, pdf_sumw2_nominal, pdf_edges, pdf_centers = pdf_nominal
            nominal_yield = pdf_hist_nominal.sum()

            pdf_shape_only = "wgt_pdf_unc_up" in shape_only

            delta_sq = np.zeros_like(pdf_hist_nominal)
            for member in pdf_member_variations:
                member_hist = pdf_member_hists[member]
                if pdf_shape_only:
                    member_yield = member_hist.sum()
                    if member_yield != 0:
                        member_hist = member_hist * (nominal_yield / member_yield)
                delta_sq += (member_hist - pdf_hist_nominal) ** 2

            if PDF_UNC_COMBINATION == "hessian":
                pdf_divisor = 1.0
            elif PDF_UNC_COMBINATION == "rms":
                pdf_divisor = float(len(pdf_member_variations) - 1)
            else:
                raise ValueError(
                    f"make_templates: PDF_UNC_COMBINATION is "
                    f"{PDF_UNC_COMBINATION!r}; expected 'hessian' or 'rms'."
                )
            pdf_delta_sq = delta_sq / pdf_divisor

            # ---- alpha_s, PDF4LHC15 (arXiv:1510.03865) Eqs. (27)-(28) ---------------
            #
            #     delta_alphas F_b = r * ( F_b(alpha_s = 0.120) - F_b(alpha_s = 0.116) ) / 2
            #
            # with r = ALPHA_S_UNC_SCALE. Taken on the bin like the PDF sum, and with
            # the same shape-only treatment. The PDF_UNC_COMBINATION divisor applies to
            # the 100-member sum only, never to this term.
            alpha_s_member_hists = []
            for member in PDF_ALPHA_S_MEMBERS:
                member_hist = pdf_alpha_s_hists[member]
                if pdf_shape_only:
                    member_yield = member_hist.sum()
                    if member_yield != 0:
                        member_hist = member_hist * (nominal_yield / member_yield)
                alpha_s_member_hists.append(member_hist)
            alpha_s_diff = (
                ALPHA_S_UNC_SCALE
                * (alpha_s_member_hists[1] - alpha_s_member_hists[0])
                / 2.0
            )
            alpha_s_delta_sq = alpha_s_diff**2

            # split_pdf_alpha_s true: two independent nuisances, whose widths add in
            # quadrature to the combined one. False: one nuisance, Eq. (28).
            if _split_pdf_alpha_s(parameters, year_savepath):
                pdf_deltas = {
                    "pdf_unc": np.sqrt(pdf_delta_sq),
                    "alpha_s_unc": np.sqrt(alpha_s_delta_sq),
                }
            else:
                pdf_deltas = {
                    "pdf_alpha_s_unc": np.sqrt(pdf_delta_sq + alpha_s_delta_sq),
                }

            # Same decorrelation and naming the normal path applies to `wgt_pdf_unc_*`.
            # All three nuisance names follow the `pdf_unc` scheme.
            group_LHE = group
            if group_LHE == "DYJ2" or group_LHE == "DYJ01":
                group_LHE = "DY"
            elif "qqH" in group_LHE:
                group_LHE = "VBF"
            elif "ggH" in group_LHE:
                group_LHE = "ggH"

            if group_LHE not in decorrelation_scheme["pdf_unc"]:
                logger.debug(
                    f"pdf_unc: group {group} (as {group_LHE}) is not in the "
                    f"decorrelation scheme; not emitting a template."
                )
            else:
                pdf_suffix = "_" + group_LHE  # correlated across years, like the normal path
                for nuisance, delta in pdf_deltas.items():
                    # Floor downward bin yields at zero per PDF4LHC21 Sect. 6.3.2.
                    pdf_variations = {
                        "up": pdf_hist_nominal + delta,
                        "down": np.maximum(pdf_hist_nominal - delta, 0.0),
                    }
                    for direction, pdf_hist in pdf_variations.items():
                        variation_fixed = nuisance + pdf_suffix + (
                            "Up" if direction == "up" else "Down"
                        )
                        name = f"{group}_{variation_fixed}"
                        logger.debug(
                            f"{nuisance} [{PDF_UNC_COMBINATION}, divisor {pdf_divisor:g}, "
                            f"alpha_s scale {ALPHA_S_UNC_SCALE:g}] "
                            f"{name}: nominal {nominal_yield:.6g}, "
                            f"{direction} {pdf_hist.sum():.6g}"
                        )
                        # The members are the same events reweighted, so they add no
                        # independent MC statistics: carry the nominal sumw2 across.
                        templates.append(
                            getTH1D_from_numpy(
                                pdf_hist,
                                pdf_edges,
                                pdf_sumw2_nominal,
                                pdf_centers,
                                name,
                            )
                        )
                        yield_rows.append(
                            {
                                "var_name": var_name,
                                "group": group,
                                "region": region,
                                "channel": channel,
                                "year": year,
                                "variation": variation_fixed,
                                "yield": pdf_hist.sum(),
                            }
                        )

    floor_empty_background_bins(templates, yield_rows, year, region, channel)

    if parameters["save_templates"]:
        out_dir = parameters["global_path"]
        # mkdir(out_dir)
        # out_dir += "/" + parameters["label"]
        # mkdir(out_dir)
        outpath_postfix = "_" + parameters["outpath_postfix"] if parameters["outpath_postfix"] else ""
        out_dir += (
            f"/stage3_datacards{outpath_postfix}/stage3_templates{outpath_postfix}"
        )
        # mkdir(out_dir)
        out_dir += "/" + var.name
        # mkdir(out_dir)
        os.makedirs(out_dir, exist_ok=True)

        # out_fn = f"{out_dir}/{channel}_{region}_{year}.root"
        out_fn = f"{out_dir}/{channel}_{region}_{year_savepath}.root"

        logger.debug(f"out_fn: {out_fn}")
        # save_template(templates, out_fn, parameters)

        # Save all histograms to the same ROOT file
        output_file = ROOT.TFile(out_fn, "RECREATE")
        for hist in templates:
            hist.Write()  # Write each histogram to the file
        # Close the file
        output_file.Close()

    yield_df = pd.DataFrame(yield_rows)
    return yield_df
