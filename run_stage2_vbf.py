"""
Stage-2 for the VBF channel: VBF DNN scores of the compacted stage-1 ntuples, filled into
per-sample histograms (stage2_histograms/score_<label>_<postfix>[_<jj region>][_NoSyst]/<year>/).
DY can be split into matched-jet components (stage2/VBF/switches.yaml + --dy_matched_jets).

How to run (repo root, `default` pixi env). Usually driven by `run_analysis_pipeline.sh -m 2`
(env DY_MATCHED_JETS -> --dy_matched_jets) or the Snakemake stage2 rule (config dy_matched_jets):
    ./run_in_pixi.sh default python run_stage2_vbf.py -y <year> -input <save_path> -l <label> \
        --model_tag <tag> --model_path <dnn model dir> -bkg DY ... --save_postfix <postfix> \
        [--no_variations] [--jj_eta_region <region>] [--dy_matched_jets reco_012|gen_2j] \
        [--ps_weights] [--alt_samples vbf_powheg_herwig ...]
    --ps_weights (env STAGE2_PS_WEIGHTS=1): PS ISR/FSR columns -> wgt_ps_* variations.
    --alt_samples (env STAGE2_ALT_SAMPLES=a,b): alternate-model samples, nominal only, for
    run_stage3_vbf.py --alt_sample_systs.

Example (2023 DY only, nominal, DY split by number of gen-matched VBF jets):
    ./run_in_pixi.sh default python run_stage2_vbf.py -y 2023 \
        -input /work/projects/hmm/$USER/hmm_ntuples/copperheadV1clean/<label> -l <label> \
        --model_tag trained_best_optuna_v1_multifold_050Trials \
        --model_path ./dnn/trained_models/<model label>/<years>_h-peak_vbf_all \
        -bkg DY --save_postfix DY012test --no_variations
"""
import argparse
import glob
import itertools
import logging
import os
import pickle
import time
from pathlib import Path

import awkward as ak
import hist
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import yaml
from cli.common_argparser import build_common_parser
from coffea import processor
from coffea.ml_tools.torch_wrapper import torch_wrapper
from coffea.nanoevents import BaseSchema
from modules import selection
from modules.classify_year import is_run2
from modules.dask_utils import enable_safe_coffea_progress, get_dask_client
from modules.utils import get_compacted_path, logger, fillEventNans
from modules.vbf_dnn_features import STORED_EXTRA, compute_extra_features, is_extra_feature, required_columns
from MVA_training.VBF_run3.utils.pre_scale_cleaning import pre_scaling_clean

# Columns pre_scaling_clean reads (training applies it before scaling; inference must match)
PRE_SCALING_COLUMNS = (
    "dimuon_mass", "dimuon_pt", "dimuon_rapidity", "dimuon_ebe_mass_res", "dimuon_ebe_mass_res_rel",
    "dimuon_cos_theta_cs", "dimuon_phi_cs", "jet1_pt_nominal", "jet1_eta_nominal", "jet1_phi_nominal",
    "jet2_pt_nominal", "jet2_eta_nominal", "jet2_phi_nominal", "jj_mass_nominal", "jj_dEta_nominal",
    "nsoftjets5_nominal", "htsoft2_nominal", "rpt_nominal", "ll_zstar_log_nominal",
    "mmj_min_dEta_nominal", "pt_centrality_nominal",
)
from modules.sample_config import get_bkg_sig_dicts
from modules.stage1_checks import check_stage1_dir
from modules.systematics import (  # noqa: F401
    discover_shape_systs,
    feature_name_for_variation,
    stage2_shape_variations,
    stage2_weight_variations,
)


DATASET_SEPARATOR = "::"
# DY split definitions (--dy_matched_jets); distinct file names so the two never mix.
#   gen_2j:   >=2 lepton-isolated gen jets (gjj_mass > 0) or not
#   reco_012: how many of the two selected reco jets have a matched gen jet
DY_MATCH_CATEGORIES_BY_SCHEME = {
    "gen_2j": ("matched01J", "matched2J"),
    "reco_012": ("recoMatched0J", "recoMatched1J", "recoMatched2J"),
}
# stage-1 do_ps_wgt ratio columns, histogrammed as wgt_<col> with --ps_weights
PS_WEIGHT_COLUMNS = ("ps_isr_up", "ps_isr_down", "ps_fsr_up", "ps_fsr_down")
# nominal-jet flags, used for every variation so an event stays in one DY component
RECO_MATCH_FIELDS = ("jet1_hasMatchedGenJet_nominal", "jet2_hasMatchedGenJet_nominal")

# --- optional transformer-based VBF channel (--use_transformer_vbf_channel) ---------

# The score and its working point both come from plotter/mva_A1xB2_scoring.py.
# Imported lazily so that the default kinematic path never pays the import cost and
# never fails if the scan artifact or the checkpoints are absent.
TRANSFORMER_SCORE_FIELD = "p_VBF_transformer"


def transformer_threshold():
    from plotter.mva_A1xB2_scoring import THRESHOLD

    return THRESHOLD


def add_transformer_score(events, year):
    """Attach out-of-fold p_VBF to every event in the chunk, once.

    The transformer's inputs resolve to the nominal jet columns, so p_VBF is the same
    number for every weight and shape variation of a given event. Scoring here rather
    than inside the variation loop therefore changes no result and avoids re-running
    the model 43 variations x 2 regions times per chunk. The consequence for
    systematics is worth stating plainly: shape variations still move events across
    the region and b-tag cuts, but never across the VBF/ggH boundary.
    """
    from plotter.mva_A1xB2_scoring import score_vbf_probability

    return ak.with_field(
        events, score_vbf_probability(events, year), TRANSFORMER_SCORE_FIELD
    )
# --- optional transformer-based VBF channel (--use_transformer_vbf_channel) ---------


def load_stage2_switches():
    """Per-era stage2 switches from stage2/VBF/switches.yaml, next to this script.

    Kept out of configs/parameters/ (which src/lib/get_parameters.py globs for stages 1
    and 3) because these switches only steer what stage2 writes."""
    path = Path(__file__).resolve().parent / "stage2" / "VBF" / "switches.yaml"
    with open(path) as switch_file:
        return yaml.safe_load(switch_file)["switches"]


def divide_dy_for_year(switch_per_year, year):
    """`divide_dy_into_matched_jets` for one era. Raises rather than defaulting, because
    the setting decides how many histogram files each DY sample produces, and stage3
    infers the split from those files."""
    if not switch_per_year or year not in switch_per_year:
        raise ValueError(
            f"divide_dy_into_matched_jets has no entry for {year}; it is read per year "
            f"from stage2/VBF/switches.yaml and decides whether DY histograms are split "
            f"into matched2J/matched01J."
        )
    return bool(switch_per_year[year])


def is_dy_sample(sample_name):
    """Return whether a Stage-1 sample name belongs to the DY family."""
    return sample_name.lower().startswith("dy")


def histogram_output_name(sample_name, histogram_category):
    """Return the output basename for one histogram category."""
    if histogram_category == "hist":
        return f"{sample_name}_hist.pkl"
    return f"{sample_name}_{histogram_category}_hist.pkl"


def histogram_output_names(sample_name, divide_dy_into_matched_jets=False, dy_matched_jets="reco_012"):
    """Return the output basenames expected for one Stage-2 sample."""
    if divide_dy_into_matched_jets and is_dy_sample(sample_name):
        return [
            histogram_output_name(sample_name, category)
            for category in DY_MATCH_CATEGORIES_BY_SCHEME[dy_matched_jets]
        ]
    return [histogram_output_name(sample_name, "hist")]


def dy_matched_jet_filters(events, dy_matched_jets="reco_012"):
    """Split events into the complementary DY categories of one scheme."""
    if dy_matched_jets == "gen_2j":
        matched2J_filter = ak.to_numpy(ak.materialize(events.gjj_mass > 0))
        return {
            "matched01J": ~matched2J_filter,
            "matched2J": matched2J_filter,
        }
    missing = [f for f in RECO_MATCH_FIELDS if f not in events.fields]
    if missing:
        raise KeyError(f"reco_012 DY split needs stage-1 columns {missing} (MC, nominal)")
    n_matched = sum(
        ak.to_numpy(ak.fill_none(ak.materialize(events[field]), False)).astype(int)
        for field in RECO_MATCH_FIELDS
    )
    return {f"recoMatched{n}J": n_matched == n for n in (0, 1, 2)}


def attach_reco_match_flags(events):
    """coffea's lazy parquet reader can't materialize nullable-bool columns (arrow gives dtype
    object), so read the two match flags of this chunk with pyarrow; null (no jet) -> False."""
    md = events.metadata
    table = pq.read_table(md["filename"], columns=list(RECO_MATCH_FIELDS)).slice(
        md["entrystart"], md["entrystop"] - md["entrystart"]
    )
    for field in RECO_MATCH_FIELDS:
        flags = table.column(field).fill_null(False).to_numpy().astype(bool)
        events = ak.with_field(events, flags, field)
    return events


def check_dy_scheme_not_mixed(hist_dir, dy_matched_jets):
    """Refuse to add one DY split's histograms next to the other's: the stage-2 plotter
    globs every pkl in the directory and would count DY twice."""
    for scheme, categories in DY_MATCH_CATEGORIES_BY_SCHEME.items():
        if scheme == dy_matched_jets:
            continue
        clashes = [
            f.name for c in categories for f in Path(hist_dir).glob(f"*_{c}_hist.pkl")
        ]
        if clashes:
            raise FileExistsError(
                f"{hist_dir} already holds DY histograms split with '{scheme}' "
                f"({clashes[:3]}...); use a new --save_postfix for --dy_matched_jets "
                f"{dy_matched_jets}."
            )


def check_ps_weights_cached(pkl_paths, stage1_files, sample, year, ps_weights, expect_ps):
    """Refuse to reuse histograms made with the other --ps_weights setting: skipping them would
    silently drop (or keep) the PS nuisances in stage-3. `expect_ps`: this sample gets wgt_ps_* now."""
    for path in pkl_paths:
        with open(path, "rb") as handle:
            variations = list(pickle.load(handle).axes["variation"])
        has_ps = any(v.startswith("wgt_ps_") for v in variations)
        if has_ps == expect_ps:
            continue
        if expect_ps and is_run2(year) and not set(PS_WEIGHT_COLUMNS) & set(pq.read_schema(stage1_files[0]).names):
            continue  # Run-2 stage-1 without PS columns (warned in main): nothing to add
        raise RuntimeError(
            f"{path} ({year} {sample}) was made {'with' if has_ps else 'without'} wgt_ps_* variations, but this "
            f"run has --ps_weights {'on' if ps_weights else 'off'}. Use a new --save_postfix, or move the old "
            "histograms aside."
        )


def get_variation(wgt_variation, sys_variation):
    if "nominal" in wgt_variation:
        if "nominal" in sys_variation:
            return "nominal"
        else:
            return sys_variation
    else:
        if "nominal" in sys_variation:
            return wgt_variation
        else:
            return None


SHIFTED_SELECTION_VARIABLES = {
    "njets",
    "nBtagLoose",
    "nBtagMedium",
    "jj_mass",
    "jj_dEta",
    "jet1_pt",
    # jet1_eta/jet2_eta: only needed when jj_eta_region != "all" (selection.applyRegionCatCuts
    # falls back to computing the region mask from these when no precomputed mask field exists
    # in events)
    "jet1_eta",
    "jet2_eta",
}

NOMINAL_SELECTION_VARIABLES = {
    "dimuon_mass",
    "event",
}

# Each of these is only read by applyRegionCatCuts under a condition this script
# never triggers, so a stage1 output that lacks the column is fine:
#   - gjj_mass: generator-level, DY MC only, and only when do_vbf_filter_study is set
#   - nfatJets_drmuon, MET_pt: only read when do_VH_veto=True, which this script
#     never passes (applyRegionCatCuts defaults it to False)
# Include them opportunistically instead of requiring them.
OPTIONAL_SELECTION_VARIABLES = {
    selection.VBF_TAG_FIELD,  # only in dedicated tagged ntuples (replaces the kinematic VBF cut)
    "gjj_mass",
    "nfatJets_drmuon",
    "MET_pt",
}


def resolve_variation_field(base, variation, fields):
    if base in NOMINAL_SELECTION_VARIABLES:
        if base in fields:
            logger.debug(
                f"[stage2][field-resolve] kind=selection variation={variation} "
                f"var={base} resolved={base} fallback=False"
            )
            return base
        raise KeyError(f"Missing nominal selection field '{base}'")

    if base in SHIFTED_SELECTION_VARIABLES:
        use_var = "nominal" if variation == "nominal" or variation.startswith("wgt") else variation
        candidates = [f"{base}_{use_var}"]
        if use_var != "nominal":
            candidates.append(f"{base}_nominal")
        candidates.append(base)

        for idx, candidate in enumerate(candidates):
            if candidate in fields:
                if idx > 0:
                    # the field's own nominal column (variation does not shift it): expected, and this runs per chunk
                    logger.debug(
                        f"[stage2] Selection field '{base}_{use_var}' unavailable for "
                        f"variation '{variation}'; falling back to '{candidate}'."
                    )
                logger.debug(
                # logger.warning(
                    f"[stage2][field-resolve] kind=selection variation={variation} "
                    f"var={base} resolved={candidate} fallback={idx > 0}"
                )
                return candidate

        raise KeyError(
            f"Selection field '{base}_{use_var}' for variation '{variation}' is "
            f"unavailable (tried: {candidates})."
        )

    raise KeyError(f"Unknown selection variable '{base}'")


def columns_for_selection(category, variation, fields):
    # minimal columns for cuts; add here if your selection changes
    base_names = [
        "event",
        "dimuon_mass",
        "njets",
        "nBtagLoose",
        "nBtagMedium",
        "jj_mass",
        "jj_dEta",
        "jet1_pt",
        "jet1_eta",
        "jet2_eta",
    ]
    cols = [resolve_variation_field(name, variation, fields) for name in base_names]
    cols += [name for name in OPTIONAL_SELECTION_VARIABLES if name in fields]
    return cols


class DNNWrapper(torch_wrapper):
    def _create_model(self):
        logger.debug(f"Loading model from {self.torch_jit}")
        logger.debug(f"torch_jit type: {type(self.torch_jit)}")
        model = torch.jit.load(self.torch_jit)
        model.eval()
        return model
    def prepare_awkward(self, arr):
        # The input is any awkward array with matching dimension

        # Soln #1
        default_none_val = 0
        arr = ak.fill_none(arr, value=default_none_val) # apply "fill_none" to arr in order to remove "?" label of the awkward array


        # Soln #2
        # arr = ak.drop_none(arr)


        # Soln #3
        # arr = ak.to_packed(arr)

        # logger.info(f"arr: {arr.compute()}")
        return [
            ak.values_astype(arr, "float32"), #only modification we do is is force float32
        ], {}


def sigmoid_ak(x):
    return 1.0 / (1.0 + np.exp(-x))


def clip_ak(x, min_value, max_value):
    return ak.where(x < min_value, min_value, ak.where(x > max_value, max_value, x))


def prepare_features(events, features, variation="nominal", year_onehot_features=None):
    features_var = []
    missing_features = []
    year_onehot_features = year_onehot_features or set()

    for feat in features:
        # One-hot year features (e.g. "year_2022preEE") don't exist as event
        # fields; the caller synthesizes their values separately.
        if feat in year_onehot_features:
            features_var.append(feat)
            continue

        # Protect soft drop features (don't apply variation)
        variation_current = "nominal" if "soft" in feat else variation
        feat_name = None
        if f"{feat}_{variation_current}" in events.fields:
            feat_name = f"{feat}_{variation_current}"
        elif f"{feat}_nominal" in events.fields:
            feat_name = f"{feat}_nominal"
        elif feat in events.fields:
            feat_name = feat

        if feat_name in events.fields:
            features_var.append(feat_name)
        else:
            missing_features.append(feat)

    if missing_features:
        logger.warning(f"Missing features in events: {missing_features}")
        raise ValueError(f"Critical features missing: {missing_features}")

    if not features_var:
        logger.critical("No valid features found after filtering! Exiting.")
        raise ValueError("prepare_features: No features to use!")

    return features_var


def getFoldFilter(events, fold_vals, nfolds):
    fold_filter = ak.zeros_like(events.event, dtype="bool")
    # logger.info(f" eval_filter b4: {eval_filter.compute()}")
    for fold_value in fold_vals:
        fold_filter = fold_filter | ((events.event % nfolds) == fold_value)
    return fold_filter


def dy_vbf_filter_is_available(stage1_path, year, sample_config):
    """Return True when DY VBF-filter samples exist in config and on disk."""
    direct_files = glob.glob(str(stage1_path / "dy_VBF_filter*" / "*" / "*.parquet"))
    if direct_files:
        logger.info(
            "Detected dy_VBF_filter with %d parquet files.",
            len(direct_files),
        )
        return True

    bkg_sample_dict, _, _ = get_bkg_sig_dicts(
        yaml_path=sample_config,
        year=year,
    )
    for sample in bkg_sample_dict.get("DYVBF", []):
        files = glob.glob(str(stage1_path / sample / "*" / "*.parquet"))
        if files:
            logger.info(
                "Detected DY VBF-filter sample %s with %d parquet files.",
                sample,
                len(files),
            )
            return True
    return False


def parse_years_option(year, years):
    """Return ordered years from -y/--year or --years."""
    raw_years = years if years != ["2018"] else [year]
    parsed_years = []
    for raw_year in raw_years:
        for candidate in str(raw_year).split(","):
            candidate = candidate.strip()
            if candidate and candidate not in parsed_years:
                parsed_years.append(candidate)
    if not parsed_years:
        raise ValueError("At least one year must be provided.")
    return tuple(parsed_years)


_MODEL_CACHE = {}


def load_torchscript_model(model_path):
    """Load each TorchScript model once per worker process."""
    if model_path not in _MODEL_CACHE:
        model = torch.jit.load(model_path, map_location="cpu")
        model.eval()
        _MODEL_CACHE[model_path] = model
    return _MODEL_CACHE[model_path]


class CoffeaStage2VBFProcessor(processor.ProcessorABC):
    """Evaluate the trained VBF DNN and fill Stage-2-shaped histograms."""

    def __init__(
        self,
        training_features,
        scalers,
        model_paths,
        nfolds,
        score_name,
        no_variations=False,
        do_vbf_filter_study=False,
        divide_dy_by_year=None,
        dy_matched_jets="reco_012",
        allow_nominal_feature_fallback=True,
        use_nominal_dnn_features_for_systs=False,
        use_transformer_vbf_channel=False,
        jj_eta_region="all",
        jvm_event_veto=False,
        dump_scores=False,
        binning=None,
        ps_weights=False,
        alt_samples=(),
    ):
        NO_SCALE_FEATURES = {
            "year",
            "nsoftjets5_nominal",
        }
        self.training_features = training_features
        self.scalers = scalers
        self.model_paths = model_paths
        self.nfolds = nfolds
        self.score_name = score_name
        self.no_variations = no_variations
        self.do_vbf_filter_study = do_vbf_filter_study
        # Per-era `divide_dy_into_matched_jets`; one stage2 run can span several eras,
        # so the switch is resolved per dataset in process(), not here.
        self.divide_dy_by_year = divide_dy_by_year
        self.dy_matched_jets = dy_matched_jets
        self.jj_eta_region = jj_eta_region
        self.jvm_event_veto = jvm_event_veto
        # also return the nominal per-event (score, weight), for DNN bin scans
        self.dump_scores = dump_scores
        # PS ISR/FSR ratio columns (stage-1 do_ps_wgt) -> wgt_ps_* weight variations
        self.ps_weights = ps_weights
        # alternate-model samples (Herwig, CP5 tune): nominal only, inputs of stage-3 two-point systs
        self.alt_samples = frozenset(alt_samples)
        # resolved on the driver (selection.resolve_dnn_binning); workers only see the default
        self.binning = np.asarray(selection.binning if binning is None else binning, dtype=float)
        self.allow_nominal_feature_fallback = allow_nominal_feature_fallback
        self.use_nominal_dnn_features_for_systs = use_nominal_dnn_features_for_systs
        self.use_transformer_vbf_channel = use_transformer_vbf_channel
        # One-hot year features (e.g. "year_2022preEE") don't exist as event
        # fields; they're synthesized in evaluate_scores() from the dataset's
        # metadata year string, so they're excluded from scaler lookup like
        # any other passthrough feature.
        self.year_onehot_features = {
            f for f in training_features if f.startswith("year_")
        }
        self.no_scale_features = NO_SCALE_FEATURES | self.year_onehot_features

    def add_extra_features(self, events, syst_variations, year):
        """Attach derived DNN inputs (modules/vbf_dnn_features.py) as {name}_{variation} fields."""
        # stored extended jet columns: None (empty jet set) -> the training fill, for every variation present
        for f in (f for f in self.training_features if f in STORED_EXTRA):
            base = f[: -len("_nominal")] if f.endswith("_nominal") else f
            for col in [c for c in events.fields if c == base or c.startswith(base + "_")]:
                values = ak.to_numpy(ak.materialize(events[col]), allow_missing=True)
                values = np.ma.filled(np.ma.asarray(values, dtype=np.float64), np.nan)
                events = ak.with_field(events, np.where(np.isfinite(values), values, STORED_EXTRA[f][1]), col)
        extra = [f for f in self.training_features if is_extra_feature(f)]
        if not extra:
            return events
        feat_vars = ["nominal"] if self.use_nominal_dnn_features_for_systs else list(syst_variations)
        arrays = {}
        for col in required_columns(extra, feat_vars, events.fields, years=[year]):
            values = ak.to_numpy(ak.materialize(events[col]), allow_missing=True)
            if np.ma.isMaskedArray(values):
                values = values.astype(np.float64).filled(np.nan)
            arrays[col] = values
        for var in dict.fromkeys(["nominal", *feat_vars]):
            for name, values in compute_extra_features(arrays, extra, var, year=year).items():
                events = ak.with_field(events, values, name)
        return events

    def evaluate_scores(self, events, variation, year):
        fields = set(events.fields)
        event_numbers = ak.to_numpy(ak.materialize(events.event))
        n_events = len(events)

        # Year is constant for the whole chunk and invariant across shape
        # variations, so the one-hot columns are synthesized directly from
        # dataset metadata rather than resolved from event fields.
        expected_year_col = f"year_{year}"
        if self.year_onehot_features and expected_year_col not in self.year_onehot_features:
            raise ValueError(
                f"Year '{year}' has no matching one-hot training feature. "
                f"Expected one of: "
                f"{sorted(f[len('year_'):] for f in self.year_onehot_features)}"
            )

        columns = {}
        for feature in self.training_features:
            if feature in self.year_onehot_features:
                value = 1.0 if feature == expected_year_col else 0.0
                columns[feature] = np.full(n_events, value, dtype=np.float64)
                continue

            source = feature_name_for_variation(
                feature,
                variation,
                fields,
                allow_nominal_fallback=self.allow_nominal_feature_fallback,
                nominal_only_features=self.no_scale_features,
            )
            logger.debug(
                "DNN feature mapping: variation=%s, feature=%s -> source=%s",
                variation,
                feature,
                source,
            )
            values = ak.materialize(events[source])
            fill_value = -10.0 if "phi" in feature else 0.0
            values = ak.fill_none(values, fill_value)
            columns[feature] = ak.to_numpy(values)

        # Same sentinels as training (keyed by nominal names): no-op unless njets<2 or non-finite.
        # Gate on the njets of the same variation as the inputs (JES/JER move events across njets).
        if "njets_nominal" in fields:
            njets_src = feature_name_for_variation(
                "njets_nominal", variation, fields,
                allow_nominal_fallback=self.allow_nominal_feature_fallback, warn=False,  # muon-only systs: nominal
            )
            if njets_src != f"njets_{variation}" and f"jet1_pt_{variation}" in fields:
                raise KeyError(f"[evaluate_scores] jet variation '{variation}' has no njets_{variation} column")
            clean = pd.DataFrame({f: np.asarray(v, dtype=np.float64) for f, v in columns.items()})
            for c in PRE_SCALING_COLUMNS:
                if c not in clean.columns:  # non-feature input: only feeds other features' sentinels
                    clean[c] = (ak.to_numpy(ak.fill_none(ak.materialize(events[c]), np.nan)).astype(np.float64)
                                if c in fields else np.nan)
            clean["njets_nominal"] = ak.to_numpy(ak.fill_none(ak.materialize(events[njets_src]), 0))
            clean = pre_scaling_clean(clean)
            for f in columns:
                columns[f] = clean[f].to_numpy()
        else:
            logger.warning("[evaluate_scores] njets_nominal not loaded; training sentinels not applied.")

        if logger.isEnabledFor(logging.DEBUG):
            n_preview = min(5, n_events)
            preview_df = pd.DataFrame(
                {feature: columns[feature][:n_preview] for feature in self.training_features}
            )
            preview_df.insert(0, "event", event_numbers[:n_preview])
            with pd.option_context("display.max_columns", None, "display.width", 200):
                logger.debug(
                    "[evaluate_scores] variation=%s year=%s pre-scaling feature preview (%d/%d rows):\n%s",
                    variation,
                    year,
                    n_preview,
                    n_events,
                    preview_df.to_string(index=False),
                )

        nan_val = -99.0
        input_columns = {
            feature: np.full(n_events, nan_val, dtype=np.float64)
            for feature in self.training_features
        }
        for fold in range(self.nfolds):
            fold_mask = (event_numbers % self.nfolds) == ((fold + 3) % self.nfolds)
            scaler = self.scalers[fold]
            missing_in_scaler = [
                feature
                for feature in self.training_features
                if feature not in scaler and feature not in self.no_scale_features
            ]
            if missing_in_scaler:
                raise ValueError(
                    "Features "
                    f"{missing_in_scaler} are missing in scaler and not in "
                    "NO_SCALE_FEATURES!"
                )

            for feature in self.training_features:
                values = columns[feature]
                if feature in scaler and feature not in self.no_scale_features:
                    mean, std = scaler[feature]
                    values = (values - mean) / std
                input_columns[feature][fold_mask] = values[fold_mask]

        inputs = np.column_stack(
            [input_columns[feature] for feature in self.training_features]
        ).astype(np.float32)

        logits = np.full(n_events, nan_val, dtype=np.float32)
        torch.set_num_threads(1)
        for fold in range(self.nfolds):
            fold_mask = (event_numbers % self.nfolds) == ((fold + 3) % self.nfolds)
            if not np.any(fold_mask):
                continue

            model = load_torchscript_model(self.model_paths[fold])
            with torch.inference_mode():
                fold_logits = model(torch.from_numpy(inputs)).reshape(-1).numpy()
            logits[fold_mask] = fold_logits[fold_mask]

            # has_non_finite = not np.isfinite(fold_logits).all()
            # if has_non_finite:
            #     nan_cols = np.isnan(inputs[~np.isfinite(fold_logits)]).any(axis=0)
            #     # raise ValueError("Found non-finite values in fold_logits. This may indicate a problem with the model or input data.")
            #     # raise ValueError(f"Found non-finite values in fold_logits for fold {fold}. with value {fold_logits[~np.isfinite(fold_logits)]} and input {inputs[~np.isfinite(fold_logits)]}.")
            #     # raise ValueError(f"Found non-finite values in fold_logits for fold {fold}. with value {fold_logits[~np.isfinite(fold_logits)]} and input {nan_cols.shape}, {self.training_features}.")
            #     from itertools import compress
            #     # raise ValueError(f"Found non-finite values in fold_logits for fold {fold}. with value {fold_logits[~np.isfinite(fold_logits)]} and input {list(compress(self.training_features, nan_cols))}.")
            #     jj_dEta_nan_arr = input_columns["jj_dEta_nominal"][~np.isfinite(fold_logits)]
            #     jj_dEta_variation_nan_arr = events[f"jj_dEta_{variation}"][~np.isfinite(fold_logits)]
            #     raise ValueError(f"Found non-finite values in fold_logits for fold {fold}. with value {fold_logits[~np.isfinite(fold_logits)]} and jj_dEta nominal {jj_dEta_nan_arr} and jj_dEta {variation} {jj_dEta_variation_nan_arr}.")


        # probabilities = torch.sigmoid(torch.from_numpy(logits)).numpy()
        has_non_finite = not np.isfinite(logits).all()
        # if has_non_finite:
        #     raise ValueError("Found non-finite values in logits. This may indicate a problem with the model or input data.")
        finite_mask = np.isfinite(logits)
        logits = np.where(finite_mask, logits, nan_val)
        dnn_score = sigmoid_ak(logits)
        # valid_mask = logits != nan_val
        # dnn_score = np.where(valid_mask, dnn_score, nan_val)
        # dnn_score = np.arctanh(clip_ak(dnn_score, 0.0, 0.999999))
        # dnn_score = np.where(valid_mask, dnn_score, nan_val)
        # # return np.arctanh(np.clip(probabilities, 0.0, 0.999999))
        # return dnn_score
        return np.arctanh(clip_ak(dnn_score, 0.0, 0.999999))


    def process(self, events):
        dataset_key = events.metadata["dataset"]
        sample_type = events.metadata.get("sample", dataset_key)
        year = events.metadata["year"]
        # events["MET_pt"] = events["PuppiMET_pt"]
        if self.use_transformer_vbf_channel:
            events = add_transformer_score(events, year)
        fields = set(events.fields)

        # --- Reconstruct wgt_zpt_up/down from existing stage-1 output ------------------
        # The zpt weight is applied as a pure multiplicative factor into
        # wgt_nominal, so the alternate total
        # weight is exactly wgt_nominal * (zpt_wgt_reco_{up,down} / zpt_wgt_reco)
        if (
            "zpt_wgt_reco" in fields
            and "zpt_wgt_reco_up" in fields
            and "zpt_wgt_reco_down" in fields
            and "wgt_nominal" in fields
            and "wgt_zpt_up" not in fields
            and "wgt_zpt_down" not in fields
        ):
            zpt_nom = events["zpt_wgt_reco"]
            safe_zpt_nom = ak.where(zpt_nom != 0, zpt_nom, ak.ones_like(zpt_nom))
            zpt_up_ratio = ak.where(
                zpt_nom != 0, events["zpt_wgt_reco_up"] / safe_zpt_nom, ak.ones_like(zpt_nom)
            )
            zpt_down_ratio = ak.where(
                zpt_nom != 0, events["zpt_wgt_reco_down"] / safe_zpt_nom, ak.ones_like(zpt_nom)
            )
            events = ak.with_field(events, events["wgt_nominal"] * zpt_up_ratio, "wgt_zpt_up")
            events = ak.with_field(events, events["wgt_nominal"] * zpt_down_ratio, "wgt_zpt_down")
            fields = set(events.fields)
        # ---------------------------------------------------------------------------------

        # ps_* are PSWeight / whole-sample mean (acceptance + shape); no wgt_ prefix in stage-1 so
        # they only become nuisances on request.
        if self.ps_weights and "wgt_nominal" in fields:
            # A Run-3 nominal MC sample without them would drop its group's PS nuisances in stage-3's
            # per-group variation intersection; Run-2 stage-1 has no PS columns by design (warned in main).
            missing_ps = [c for c in PS_WEIGHT_COLUMNS if c not in fields]
            if (
                missing_ps and "data" not in sample_type
                and sample_type not in self.alt_samples and not is_run2(year)
            ):
                raise ValueError(
                    f"--ps_weights: {dataset_key} ({year}) has no stage-1 PS column(s) {missing_ps}; "
                    "rerun stage-1 with do_ps_wgt (needs psSumwRatio in the prestage JSON) or drop --ps_weights"
                )
            for ps_col in PS_WEIGHT_COLUMNS:
                if ps_col in fields and f"wgt_{ps_col}" not in fields:
                    events = ak.with_field(events, events["wgt_nominal"] * events[ps_col], f"wgt_{ps_col}")
            fields = set(events.fields)

        if "data" in sample_type:
            wgt_variations = ["wgt_nominal"]
        else:
            # TODO: add the Run2 shape b-tag systematics (wgt_btag_*) back once validated.
            wgt_variations = stage2_weight_variations(fields)
            if self.no_variations:
                wgt_variations = ["wgt_nominal"]

        syst_variations = ["nominal"]
        if not self.no_variations:
            # JES "Total" is the quadrature sum of the split sources also histogrammed here;
            # keeping both would double-count JES in the datacard.
            syst_variations += [
                syst for syst in stage2_shape_variations(fields)
                if syst not in ("Total_up", "Total_down")
            ]
        if sample_type in self.alt_samples:
            wgt_variations = ["wgt_nominal"]
            syst_variations = ["nominal"]
            # # Restrict the discovered shape systematics to the reduced JEC and
            # # Rochester-correction set requested for Stage-2 evaluation.
            # syst_variations += [
            #     syst
            #     for syst in stage2_shape_variations(fields)
            #     if syst in {
            #         "Total_up",
            #         "Total_down",
            #         "mu_roccor_up",
            #         "mu_roccor_down",
            #     }
            # ]

        events = self.add_extra_features(events, syst_variations, year)

        variations = []
        for weight_variation, syst_variation in itertools.product(
            wgt_variations,
            syst_variations,
        ):
            variation = get_variation(weight_variation, syst_variation)
            if variation:
                variations.append(variation)

        def make_score_hist():
            return (
                hist.Hist.new.StrCat(["h-peak", "h-sidebands"], name="region")
                .StrCat(["vbf"], name="channel")
                .StrCat(["value", "sumw2"], name="val_sumw2")
                .StrCat(variations, name="variation", growth=True)
                .Var(self.binning, name=self.score_name)
                .Double()
            )

        divide_dy_sample = is_dy_sample(sample_type) and divide_dy_for_year(
            self.divide_dy_by_year, year
        )
        histogram_categories = (
            DY_MATCH_CATEGORIES_BY_SCHEME[self.dy_matched_jets]
            if divide_dy_sample else ("hist",)
        )
        score_hists = {
            category: make_score_hist() for category in histogram_categories
        }
        if divide_dy_sample and self.dy_matched_jets == "reco_012":
            events = attach_reco_match_flags(events)

        selected_events = 0
        score_dump = []
        # Reuse DNN scores across weight variations, which share the same selection
        # and input features, to avoid redundant inference.
        score_cache = {}
        for region, weight_variation, syst_variation in itertools.product(
            ["h-peak", "h-sidebands"],
            wgt_variations,
            syst_variations,
        ):
            variation = get_variation(weight_variation, syst_variation)
            if not variation:
                continue
            category= "vbf"
            sel_cols = columns_for_selection(category, variation, events.fields)
            needed_cols = set(sel_cols + [weight_variation])
            # DNN-input sentinels key on njets (evaluate_scores); dimuon_rapidity feeds them
            needed_cols.update(c for c in ("njets_nominal", "dimuon_rapidity") if c in events.fields)
            if "njets_nominal" in events.fields:
                needed_cols.add(feature_name_for_variation(
                    "njets_nominal",
                    "nominal" if self.use_nominal_dnn_features_for_systs else variation,
                    events.fields, allow_nominal_fallback=self.allow_nominal_feature_fallback, warn=False,
                ))
            if divide_dy_sample and self.dy_matched_jets == "reco_012":
                needed_cols.update(RECO_MATCH_FIELDS)
            if self.use_transformer_vbf_channel:
                needed_cols.add(TRANSFORMER_SCORE_FIELD)
            if self.jvm_event_veto:
                needed_cols.update(selection.JVM_FIELDS)

            # DNN inputs are evaluated with feature_variation (which may be pinned to
            # "nominal" via use_nominal_dnn_features_for_systs), not the raw selection
            # variation, so the columns fetched here must match what evaluate_scores()
            # will actually look up below.
            feature_variation = (
                "nominal" if self.use_nominal_dnn_features_for_systs else variation
            )

            # ----------------------------------
            feature_sources = []
            for feature in self.training_features:
                if feature in self.year_onehot_features:
                    # Synthesized from dataset metadata in evaluate_scores();
                    # no event field to fetch.
                    feature_sources.append(feature)
                    continue
                source = feature_name_for_variation(
                    feature,
                    feature_variation,
                    events.fields,
                    allow_nominal_fallback=self.allow_nominal_feature_fallback,
                    nominal_only_features=self.no_scale_features,
                )
                needed_cols.add(source)
                feature_sources.append(source)

            needed_cols4print = sorted(needed_cols)
            needed_cols = needed_cols & set(events.fields) # merge with existing fields
            needed_cols = sorted(needed_cols)
            # ----------------------------------
            debug_variations = {
                "Absolute_2017_up",
                "Absolute_up",
                "BBEC1_2017_up",
                "BBEC1_up",
                "EC2_2017_up",
                "EC2_up",
                "FlavorQCD_up",
                "HF_up",
                "RelativeBal_down",
                "RelativeBal_up",
                "RelativeSample_2017_down",
                "RelativeSample_2017_up",
                "Total_up",
            }
            # if variation in debug_variations:
            filtered_events = events[needed_cols]
            # if variation in debug_variations:
            #     raise ValueError(f"Needed columns for {variation}: {needed_cols4print} \n fields for {variation}: {fields}")
            region_events = selection.applyRegionCatCuts(
                filtered_events,
                process=sample_type,
                # Apply the b-jet veto before transformer-based VBF selection,
                # matching the control-plot categories.
                category="bJetVeto" if self.use_transformer_vbf_channel else category,
                region_name=region,
                do_vbf_filter_study=self.do_vbf_filter_study,
                variation=variation,
                jj_eta_region=self.jj_eta_region,
                year=year,
                jvm_event_veto=self.jvm_event_veto,
            )
            if self.use_transformer_vbf_channel:
                region_events = region_events[
                    region_events[TRANSFORMER_SCORE_FIELD] >= transformer_threshold()
                ]
            # before fillEventNans: its fill_none(0) turns the ?bool match flags into a bool|int union
            reco_dy_filters = (
                dy_matched_jet_filters(region_events, "reco_012")
                if divide_dy_sample and self.dy_matched_jets == "reco_012" else None
            )
            region_events = fillEventNans(region_events, category=category)
            if region == "h-sidebands":
                # Pin nominal and shifted dimuon masses to 125 GeV so sideband DNN
                # scoring uses the signal-region mass hypothesis for every variation.
                dimuon_mass_fields = [
                    f for f in region_events.fields if f.startswith("dimuon_mass")
                ]
                for f in dimuon_mass_fields:
                    region_events = ak.with_field(
                        region_events,
                        125.0 * ak.ones_like(region_events[f]),
                        f,
                    )
            if variation == "nominal":
                selected_events += len(region_events)

            # Score caching method.
            selection_key = "nominal" if variation.startswith("wgt") else variation
            score_cache_key = (region, selection_key, tuple(feature_sources))
            cached = score_cache.get(score_cache_key)
            if cached is not None and len(cached) == len(region_events):
                scores = cached
            else:
                if cached is not None:
                    # Same key but a different row count means the selection was not
                    # bit-identical to the cached one, so the cached score is invalid and must be recomputed.
                    logger.warning(
                        "[stage2][score-cache] row-count mismatch for key %s "
                        "(cached %d, now %d); rescoring.",
                        score_cache_key, len(cached), len(region_events),
                    )
                scores = self.evaluate_scores(region_events, feature_variation, year)
                score_cache[score_cache_key] = scores
            weights = ak.to_numpy(ak.materialize(region_events[weight_variation]))
            fill_common = {
                "region": region,
                "channel": "vbf",
                "variation": variation,
                self.score_name: scores,
            }
            if reco_dy_filters is not None:
                category_filters = reco_dy_filters
            elif divide_dy_sample:
                category_filters = dy_matched_jet_filters(region_events, self.dy_matched_jets)
            else:
                category_filters = {"hist": np.ones(len(scores), dtype=bool)}

            for histogram_category, category_filter in category_filters.items():
                category_fill = {
                    **fill_common,
                    self.score_name: scores[category_filter],
                }
                category_weights = weights[category_filter]
                score_hists[histogram_category].fill(
                    **category_fill,
                    val_sumw2="value",
                    weight=category_weights,
                )
                score_hists[histogram_category].fill(
                    **category_fill,
                    val_sumw2="sumw2",
                    weight=category_weights * category_weights,
                )
                if self.dump_scores and variation == "nominal":
                    score_dump.append({
                        "region": region,
                        "category": histogram_category,
                        "score": np.asarray(scores[category_filter], dtype=np.float64),
                        "weight": np.asarray(category_weights, dtype=np.float64),
                    })

        return {
            dataset_key: {
                "events": processor.value_accumulator(int, selected_events),
                "chunks": processor.value_accumulator(int, 1),
                "score_hists": score_hists,
                # a list, so coffea's accumulate concatenates the chunks
                "score_dump": score_dump,
            }
        }

    def postprocess(self, accumulator):
        return accumulator


def save_dnn_binning_config(dest_dir, edges, entry_key, entry, model_label, jj_eta_region):
    """
    Write the DNN binning these histograms are filled with next to them: the edges,
    the config entry they came from (default or models/<model>/<region>) and its
    metadata, so the plots and later scans read exactly what stage-2 used.
    """
    dest = Path(dest_dir) / Path(selection.DNN_BINNING_YAML).name
    payload = {
        "key": entry_key,
        "model_label": model_label,
        "jj_eta_region": jj_eta_region,
        "n_bins": len(edges) - 1,
        "edges": [float(e) for e in edges],
        "metadata": {
            "source_config": str(selection.DNN_BINNING_YAML),
            **((entry or {}).get("metadata") or {}),
        },
    }
    with open(dest, "w") as f:
        yaml.safe_dump(payload, f, sort_keys=False, default_flow_style=False)
    logger.info(f"Saved DNN binning ({len(edges) - 1} bins, {entry_key}) to {dest}")
    return dest


def getStage1Samples(stage1_path, year, sample_config, data_samples=[], sig_samples=[], bkg_samples=[], do_vbf_filter_study=False, alt_samples=()):
    """
    sig samples: VBF, GGH
    bkg smaples: DY, TT, ST, VV, EWK
    """
    logger.info(f"stage1_path: {stage1_path}")
    data_l = []
    return_filelist_dict = {}
    for data_letter in data_samples:
        data_l.append(f"data_{data_letter.upper()}")

    data_filelist = []
    for sample in data_l:
        data_filelist += glob.glob(str(stage1_path / sample / "*" / "*.parquet"))

    if len(data_filelist) != 0:
        return_filelist_dict["data"] = data_filelist # keep data as one sample list for speedup

    # ------------------------------------
    # work on sig MC
    # ------------------------------------
    bkg_sample_dict, sig_sample_dict, combined_sample_dict = get_bkg_sig_dicts(
        yaml_path=sample_config,
        year=year,
    )

    sig_sample_l = []
    logger.info(f"sig_sample_dict: {sig_sample_dict}")
    logger.info(f"sig_samples: {sig_samples}")
    for sig_sample in sig_samples:
        logger.info(f"sig_sample: {sig_sample}")
        sig_sample = sig_sample.upper()
        if sig_sample in sig_sample_dict.keys():
            sig_sample_l += sig_sample_dict[sig_sample]
    logger.info(f"sig_sample_l: {sig_sample_l}")

    for sample in sig_sample_l:
        sample_filelist = glob.glob(str(stage1_path / sample / "*" / "*.parquet"))
        if len(sample_filelist) == 0:
            logger.warning(f"No {sample} files were found!")
            continue
        return_filelist_dict[sample] = sample_filelist

    # ------------------------------------
    # work on bkg MC
    # ------------------------------------
    bkg_sample_l = []
    for bkg_sample in bkg_samples:
        bkg_sample = bkg_sample.upper()
        if bkg_sample in bkg_sample_dict.keys():
            bkg_sample_l += bkg_sample_dict[bkg_sample]
            if (
                do_vbf_filter_study
                and bkg_sample == "DY"
                and "DYVBF" in bkg_sample_dict
            ):
                logger.info(
                    "Adding DYVBF samples because --vbf_filter_study was passed."
                )
                bkg_sample_l += bkg_sample_dict["DYVBF"]
    logger.info(f"bkg_sample_l: {bkg_sample_l}")
    bkg_sample_l = sorted(list(set(bkg_sample_l)))# safeguard against repetitions of MC samples for whatever reason
    for sample in bkg_sample_l:
        if "dy_vbf_filter" in sample.lower() and not do_vbf_filter_study:
            logger.info(
                "Skipping sample %s because --vbf_filter_study was not passed.",
                sample,
            )
            continue
        sample_filelist = glob.glob(str(stage1_path / sample / "*" / "*.parquet"))
        logger.info(f"sample: {sample}, number of files: {len(sample_filelist)}")
        logger.info(f"bkg_sample_l: {bkg_sample_l}")
        logger.debug(f"sample_filelist: {sample_filelist}")
        if len(sample_filelist) == 0:
            logger.debug(f"No {sample} files were found!")
            continue
        return_filelist_dict[sample] = sample_filelist

    # every configured nominal, not only the groups of this run: the nominal-only pickle of an alt sample
    # would be reused by a later run of its group, without systematics
    nominal_samples = {s for group in combined_sample_dict.values() for s in group}
    for sample in alt_samples:
        if sample in nominal_samples:
            raise ValueError(f"--alt_samples {sample} is a nominal sample of a process group in {year}")
        sample_filelist = glob.glob(str(stage1_path / sample / "*" / "*.parquet"))
        if len(sample_filelist) == 0:
            logger.warning(f"No files for alternate sample {sample}; skipping it.")
            continue
        return_filelist_dict[sample] = sample_filelist

    return return_filelist_dict


if __name__ == "__main__":
    t0 = time.perf_counter()
    parser = build_common_parser()
    parser.add_argument(
        "-m_tag",
        "--model_tag",
        dest="model_tag",
        required=True,
        action="store",
        help="Unique training label used to identify the model. Should match the label used in training.",
    )
    parser.add_argument(
        "-m_p",
        "--model_path",
        dest="model_path",
        default="test",
        action="store",
        help="path where model tag is saved on",
    )
    parser.add_argument(
        "-nv",
        "--no_variations",
        dest="no_variations",
        default=False,
        action=argparse.BooleanOptionalAction,
        help="If true, runs with all variations, otherwise only nominal",
    )
    parser.add_argument(
        "-nfolds",
        "--nfolds",
        dest="nfolds",
        default=4,
        type=int,
        action="store",
        help="Number of folds for cross-validation (default: 4)",
    )
    parser.add_argument(
        "--allow_default_dnn_binning",
        dest="allow_default_dnn_binning",
        default=False,
        action=argparse.BooleanOptionalAction,
        help=(
            "Use the 'default' DNN binning when configs/MVA/VBF/dnn_binning.yaml has no "
            "entry for this model label and jj region (otherwise stage-2 stops)."
        ),
    )
    parser.add_argument(
        "--dump_scores",
        dest="dump_scores",
        default=False,
        action=argparse.BooleanOptionalAction,
        help=(
            "Also save the nominal per-event DNN score and weight (per region and DY "
            "category) to <hist dir>/<year>/scores/<sample>_scores.parquet, the input "
            "of MVA_training/VBF_run3/scan_bins_for_dnn.py --stage2-scores."
        ),
    )
    parser.add_argument(
        "--allow_nominal_feature_fallback",
        dest="allow_nominal_feature_fallback",
        default=True,
        action=argparse.BooleanOptionalAction,
        help=(
            "Allow shape variations to use nominal DNN input features when the "
            "shifted feature branch is missing."
        ),
    )
    parser.add_argument(
        "--use_nominal_dnn_features_for_systs",
        dest="use_nominal_dnn_features_for_systs",
        default=False,
        action=argparse.BooleanOptionalAction,
        help=(
            "Use nominal DNN input features for systematic variations instead "
            "of shifted ones, even though shifted event selection and weights "
            "are still applied. Disabled by default: DNN features use the "
            "shifted branch for the current variation, falling back to "
            "nominal/base when that branch doesn't exist. Pass "
            "--use_nominal_dnn_features_for_systs to pin DNN inputs to nominal "
            "for all variations instead."
        ),
    )
    parser.add_argument(
        "-nw",
        "--n_workers",
        dest="n_workers",
        default=12,
        type=int,
        action="store",
        help=(
            "Local Dask worker count (ignored with --use_gateway). Exposes the "
            "parameter get_dask_client already takes; the default is its own default, "
            "so nothing changes unless this is set. Worth raising for the transformer "
            "VBF channel, which is several times heavier per chunk."
        ),
    )
    parser.add_argument(
        "--use_transformer_vbf_channel",
        dest="use_transformer_vbf_channel",
        default=False,
        action=argparse.BooleanOptionalAction,
        help=(
            "Define the VBF channel by the 2017 three-class transformer's "
            "out-of-fold p_VBF (see plotter/mva_A1xB2_scoring.py) instead of the "
            "kinematic jj_mass/jj_dEta/jet1_pt cut. Off by default; the DNN score "
            "and the datacard binning are unaffected either way. 2017 only -- the "
            "ensemble is 2017-trained and carries no year feature."
        ),
    )
    parser.add_argument(
        "--dy_matched_jets",
        dest="dy_matched_jets",
        default="reco_012",
        choices=sorted(DY_MATCH_CATEGORIES_BY_SCHEME),
        help=(
            "How DY is split when divide_dy_into_matched_jets (stage2/VBF/switches.yaml) is on. "
            "'reco_012' (default): <sample>_recoMatched0J/1J/2J = number of the two selected reco "
            "jets with a matched gen jet (nominal jets). "
            "'gen_2j': <sample>_matched01J/matched2J on gjj_mass > 0 (>=2 gen jets). "
            "Stage-3 detects the scheme from the file "
            "names; the two can't share one histogram directory (use a new --save_postfix)."
        ),
    )
    parser.add_argument(
        "--jj_eta_region",
        dest="jj_eta_region",
        default="all",
        # No SINGLE_JET_ETA_REGIONS: the kinematic vbf_cut needs >=2 jets.
        choices=["all"] + selection.PAIR_JJ_ETA_REGIONS,
        action="store",
        help=(
            "Restrict the VBF category selection to a dijet |eta| phase space "
            "(see modules.selection.applyRegionCatCuts). Default 'all' applies no "
            "restriction, matching prior behavior. Non-'all' values append "
            "'_<jj_eta_region>' to the output histogram directory name so different "
            "phase-space runs don't collide."
        ),
    )
    parser.add_argument(
        "--ps_weights",
        dest="ps_weights",
        default=False,
        action="store_true",
        help="Histogram the stage-1 PS ISR/FSR ratio columns (ps_{isr,fsr}_{up,down}) as wgt_ps_* variations.",
    )
    parser.add_argument(
        "--alt_samples",
        dest="alt_samples",
        nargs="*",
        default=[],
        help=(
            "Alternate-model samples (e.g. vbf_powheg_herwig, vbf_aMCatNLO_TuneCP5Up) histogrammed "
            "nominal-only for stage-3 two-point systematics (run_stage3_vbf.py --alt_sample_systs)."
        ),
    )
    parser.add_argument(
        "--jvm_event_veto",
        action="store_true",
        help=(
            "Drop events with a jet in a jet-veto-map region (modules/selection.py). Needs jet-mode stage-1; "
            "'JVMEventVeto' must be in --save_postfix."
        ),
    )
    args = parser.parse_args()
    if args.dump_scores and args.alt_samples:
        parser.error("--dump_scores with --alt_samples would add alternate samples to the DNN bin scan")
    selection.check_jvm_label(args.jvm_event_veto, args.save_postfix)

    logger.setLevel(args.log_level)
    t1 = time.perf_counter()
    logger.info(f"[timing] Argument parsing time: {t1 - t0:.2f} seconds")

    # Per-era stage2 switches (e.g. divide_dy_into_matched_jets); no CLI equivalent, so
    # that a produced set of histograms always matches a recorded configuration.
    stage2_switches = load_stage2_switches()
    logger.info(f"stage2 switches (stage2/VBF/switches.yaml): {stage2_switches}")
    logger.info(f"DY matched-jet split scheme (--dy_matched_jets): {args.dy_matched_jets}")

    start_time = time.time()
    client = get_dask_client(
        args.use_gateway, n_workers=args.n_workers, cluster_index=args.cluster_index
    )

    t2 = time.perf_counter()
    logger.info(f"[timing] Dask client creation time: {t2 - t1:.2f} seconds")

    base_path = Path(args.input_path)
    years = parse_years_option(args.year, args.years)
    logger.info(f"Years scheduled together: {years}")
    if args.ps_weights and any(is_run2(y) for y in years):
        logger.warning(
            "--ps_weights: Run-2 MC without stage-1 PS columns (do_ps_wgt off) gets no wgt_ps_* variations: "
            f"{[y for y in years if is_run2(y)]}"
        )

    bkg_samples = args.bkg_samples
    sig_samples = args.sig_samples
    data_samples = args.data_samples
    logger.info(f"data_samples: {data_samples}")

    histDirName = f"score_{args.label}" if args.save_postfix == "" else f"score_{args.label}_{args.save_postfix}"
    if args.do_vbf_filter_study:
        histDirName = f"{histDirName}_vbf_filter_study"
    if args.jj_eta_region != "all":
        histDirName = f"{histDirName}_{args.jj_eta_region}"
    if args.no_variations:
        histDirName = f"{histDirName}_NoSyst"

    # model label = dnn/trained_models/<MODEL_LABEL>/<years>_<region>_<category>_<jj region>
    dnn_model_label = Path(args.model_path).parent.name
    dnn_edges, dnn_binning_key, dnn_binning_entry = selection.resolve_dnn_binning(
        dnn_model_label, args.jj_eta_region, allow_default=args.allow_default_dnn_binning,
    )
    logger.info(
        f"DNN binning: {dnn_binning_key} ({len(dnn_edges) - 1} bins) for model "
        f"'{dnn_model_label}', jj region '{args.jj_eta_region}'"
    )

    sample_dict_by_year = {}
    for year in years:
        stage1_path = base_path / "stage1_output" / year / "f1_0"
        stage1_path = get_compacted_path(stage1_path) # get compacted stage1 output if they exist
        logger.info(f"{year} stage1 path: {stage1_path}")
        if not os.path.exists(stage1_path):
            logger.critical(f"Stage1 path {stage1_path} does not exist! Exiting!")
            raise FileNotFoundError(f"Stage1 path {stage1_path} does not exist! Run the compaction script first.")

        check_stage1_dir(stage1_path, args.jvm_event_veto)

        if dy_vbf_filter_is_available(stage1_path, year, args.sample_config):
            if not args.do_vbf_filter_study:
                logger.info(
                    "Setting do_vbf_filter_study=True because dy_VBF_filter "
                    "samples are available."
                )
            args.do_vbf_filter_study = True

        hist_save_path = base_path / "stage2_histograms" / histDirName / year
        os.makedirs(hist_save_path, exist_ok=True)
        logger.info(f"{year} histograms will be saved to: {hist_save_path}")
        # keep the binning that produced these histograms alongside them
        save_dnn_binning_config(
            hist_save_path, dnn_edges, dnn_binning_key, dnn_binning_entry,
            dnn_model_label, args.jj_eta_region,
        )

        full_sample_dict = getStage1Samples(stage1_path, year, args.sample_config, data_samples=data_samples, sig_samples=sig_samples, bkg_samples=bkg_samples, do_vbf_filter_study=args.do_vbf_filter_study, alt_samples=args.alt_samples)

        sample_dict_by_year[year] = full_sample_dict
        logger.debug(f"{year} full_sample_dict: {full_sample_dict}")
        logger.info(f"{year} full_sample_dict: {full_sample_dict.keys()}")
    t3 = time.perf_counter()
    logger.info(f"[timing] sample dict processing time: {t3 - t2:.2f} seconds")

    model_trained_path = Path(args.model_path).resolve()
    training_dir = (model_trained_path / args.model_tag).resolve()
    feature_dir = model_trained_path
    nfolds = args.nfolds

    missing = []
    for fold in range(nfolds):
        model_path = training_dir / f"fold{fold}" / "best_torchscript.pt"
        scaler_path = model_trained_path / f"scalers_{fold}.npz"
        if not model_path.is_file():
            missing.append(f"missing model: {model_path}")
        if not scaler_path.is_file():
            missing.append(f"missing scaler: {scaler_path}")
    if missing:
        raise FileNotFoundError("\n".join(missing))

    with open(feature_dir / "training_features.pkl", "rb") as feature_file:
        training_features = pickle.load(feature_file)
    logger.info(f"len training_features: {len(training_features)}")

    scalers = []
    model_paths = []
    for fold in range(nfolds):
        scaler_path = model_trained_path / f"scalers_{fold}.npz"
        with np.load(scaler_path, allow_pickle=True) as scaler_file:
            features = [str(feature) for feature in scaler_file["features"]]
            means = scaler_file["mean"].astype(np.float64)
            stds = scaler_file["std"].astype(np.float64)
        scalers.append(dict(zip(features, zip(means, stds))))
        model_paths.append(
            (training_dir / f"fold{fold}" / "best_torchscript.pt").as_posix()
        )

    fileset = {}
    skipped_existing = []
    for year, full_sample_dict in sample_dict_by_year.items():
        hist_save_path = base_path / "stage2_histograms" / histDirName / year
        check_dy_scheme_not_mixed(hist_save_path, args.dy_matched_jets)
        for sample_type, sample_l in full_sample_dict.items():
            output_pkl_paths = [
                hist_save_path / output_name
                for output_name in histogram_output_names(
                    sample_type,
                    divide_dy_for_year(stage2_switches["divide_dy_into_matched_jets"], year),
                    args.dy_matched_jets,
                )
            ]
            existing_output_paths = [
                output_path
                for output_path in output_pkl_paths
                if output_path.exists()
            ]
            if len(existing_output_paths) == len(output_pkl_paths):
                expect_ps = (
                    args.ps_weights and not args.no_variations
                    and "data" not in sample_type and sample_type not in args.alt_samples
                )
                check_ps_weights_cached(existing_output_paths, sample_l, sample_type, year, args.ps_weights, expect_ps)
                logger.warning(
                    f"Output pkl file(s) {output_pkl_paths} already exist. "
                    f"Skipping {year} {sample_type}."
                )
                skipped_existing.append(f"{year}{DATASET_SEPARATOR}{sample_type}")
                continue
            if existing_output_paths:
                raise FileExistsError(
                    f"Only part of the expected output set exists for {year} "
                    f"{sample_type}: {existing_output_paths}. Refusing to "
                    "overwrite it while creating the missing output."
                )
            if len(sample_l) == 0:
                logger.critical(f"No files for {year} {sample_type} is found! Skipping!")
                continue
            dataset_key = f"{year}{DATASET_SEPARATOR}{sample_type}"
            fileset[dataset_key] = {
                "files": sample_l,
                "treename": "Events",
                "metadata": {"year": year, "sample": sample_type},
            }

    logger.info(f"Samples skipped because outputs exist: {skipped_existing}")
    if fileset:
        enable_safe_coffea_progress()  # DaskExecutor's default progress bar crashes on cancelled tasks
        runner = processor.Runner(
            executor=processor.DaskExecutor(client=client),
            schema=BaseSchema,
            format="parquet",
            chunksize=50_000,
        )
        t4 = time.perf_counter()
        results = runner(
            fileset,
            processor_instance=CoffeaStage2VBFProcessor(
                training_features=training_features,
                scalers=scalers,
                model_paths=model_paths,
                nfolds=nfolds,
                score_name=f"score_{args.label}",
                no_variations=args.no_variations,
                do_vbf_filter_study=args.do_vbf_filter_study,
                divide_dy_by_year=stage2_switches["divide_dy_into_matched_jets"],
                dy_matched_jets=args.dy_matched_jets,
                allow_nominal_feature_fallback=args.allow_nominal_feature_fallback,
                use_nominal_dnn_features_for_systs=args.use_nominal_dnn_features_for_systs,
                use_transformer_vbf_channel=args.use_transformer_vbf_channel,
                jj_eta_region=args.jj_eta_region,
                jvm_event_veto=args.jvm_event_veto,
                dump_scores=args.dump_scores,
                binning=dnn_edges,
                ps_weights=args.ps_weights,
                alt_samples=args.alt_samples,
            ),
        )
        t5 = time.perf_counter()
        logger.info(f"[timing] Coffea Runner time: {t5 - t4:.2f} seconds")

        for dataset_key, output in results.items():
            year, sample_type = dataset_key.split(DATASET_SEPARATOR, maxsplit=1)
            hist_save_path = base_path / "stage2_histograms" / histDirName / year
            for histogram_category, score_hist in output["score_hists"].items():
                output_name = histogram_output_name(
                    sample_type,
                    histogram_category,
                )
                output_pkl_path = hist_save_path / output_name
                with open(output_pkl_path, "wb") as file:
                    pickle.dump(score_hist, file)
                logger.info(
                    f"{year} {sample_type} histogram on {output_pkl_path}; "
                    f"chunks={output['chunks'].value}; "
                    f"selected events={output['events'].value}"
                )
            if args.dump_scores:
                dump = output["score_dump"]
                dump_df = pd.DataFrame({
                    "region": np.concatenate([np.full(len(d["score"]), d["region"]) for d in dump]) if dump else [],
                    "category": np.concatenate([np.full(len(d["score"]), d["category"]) for d in dump]) if dump else [],
                    "score": np.concatenate([d["score"] for d in dump]) if dump else [],
                    "weight": np.concatenate([d["weight"] for d in dump]) if dump else [],
                })
                dump_path = hist_save_path / "scores" / f"{sample_type}_scores.parquet"
                dump_path.parent.mkdir(parents=True, exist_ok=True)
                dump_df.to_parquet(dump_path, index=False)
                logger.info(f"{year} {sample_type} per-event scores ({len(dump_df)}) on {dump_path}")
    else:
        logger.warning("No samples left to process after existing-output checks.")

    logger.info("Success!")
    end_time = time.time()
    execution_time = end_time - start_time
    logger.info(f"Execution time : {execution_time:.4f} seconds")
    raise SystemExit(0)

    logger.info("Success!")
    end_time = time.time()
    execution_time = end_time - start_time
    logger.info(f"Execution time : {execution_time:.4f} seconds")
