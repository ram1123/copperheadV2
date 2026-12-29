from functools import lru_cache, reduce
from pathlib import Path
from typing import NamedTuple

import numpy as np
import awkward as ak
import pandas as pd
import yaml
from modules.classify_year import is_run3
from modules.utils import logger

# repo_root/modules/selection.py -> repo_root
REPO_ROOT = Path(__file__).resolve().parents[1]
DNN_BINNING_YAML = REPO_ROOT / "configs" / "MVA" / "VBF" / "dnn_binning.yaml"
TRANSFORMER_CATEGORIZER_YAML = REPO_ROOT / "configs" / "MVA" / "transformer_categorizer.yaml"

# Each kind of option is defined once, in the dict below that implements it; the
# public name lists/tuples are derived from those dicts.

# dimuon-mass regions: region -> windows [lo, hi) in GeV, the region being their union
_MASS_REGION_WINDOWS = {
    "z-peak": [(70.0, 110.0)],
    "h-peak": [(120.0, 130.0)],
    "h-sidebands": [(110.0, 120.0), (130.0, 150.0)],
    "signal": [(110.0, 120.0), (130.0, 150.0), (120.0, 130.0)],  # h-sidebands + h-peak
    "full": [(70.0, 110.0), (110.0, 120.0), (130.0, 150.0), (120.0, 130.0)],  # z-peak + signal
    # alternative: the wider peak that was the default h-peak / h-sidebands until 2026-12-22
    "h-peak-115-135": [(115.0, 135.0)],
    "h-sidebands-110-115-135-150": [(110.0, 115.0), (135.0, 150.0)],
}

# Production categories (see _select):
#   nocat        all events, no cut
#   bJetVeto     events passing the VH/ttH veto: no b-tagged jets, and, if
#                do_VH_veto, no fat jet and MET < 150 GeV (_other_production_veto)
#     vbf        bJetVeto events that are VBF-tagged
#     ggh        bJetVeto events that are not VBF-tagged
# so vbf + ggh = bJetVeto.
CATEGORIES = ("nocat", "vbf", "ggh", "bJetVeto")

# jet multiplicity (njets_selection): value -> mask from njets; "inclusive" = no cut
_NJETS_SELECTION_MASKS = {
    "0": lambda njets: njets == 0,
    "1": lambda njets: njets == 1,
    "2": lambda njets: njets >= 2,
}

# jet-eta regions (jj_eta_region); "all" = no cut.
# Name -> |eta| band (see _EtaBands): "fwd25" = forward (HE or HF, |eta| > 2.5),
# "he" = HE only (2.5 < |eta| <= 3.0), "fwd30" = HF only (|eta| > 3.0).
#
# two-jet regions (jet1 AND jet2, only meaningful for njets>=2):
# mask from the _EtaBands of jet1 (j1) and jet2 (j2)
_PAIR_REGION_MASKS = {
    "jj_both_central": lambda j1, j2: j1.central & j2.central,
    "jj_non_central": lambda j1, j2: ~(j1.central & j2.central),
    # one forward (HE or HF) + one central
    "jj_one_fwd25_one_central": lambda j1, j2: (j1.forward & j2.central) | (j2.forward & j1.central),
    # one HE + one central
    "jj_one_he_one_central": lambda j1, j2: (j1.he & j2.central) | (j2.he & j1.central),
    # one HF + one central
    "jj_one_fwd30_one_central": lambda j1, j2: (j1.hf & j2.central) | (j2.hf & j1.central),
    # both forward (HE or HF)
    "jj_both_fwd25": lambda j1, j2: j1.forward & j2.forward,
    # both HE
    "jj_both_he": lambda j1, j2: j1.he & j2.he,
    # both HF
    "jj_both_fwd30": lambda j1, j2: j1.hf & j2.hf,
    # one HE + one HF
    "jj_one_he_one_fwd30": lambda j1, j2: (j1.he & j2.hf) | (j2.he & j1.hf),
}

# single-jet regions (njets==1 is part of the region): region -> _EtaBands field of
# jet1, the one real jet
_SINGLE_REGION_BAND = {
    "single_central": "central",
    "single_fwd25": "forward",  # HE or HF
    "single_he": "he",
    "single_fwd30": "hf",
}

VALID_MASS_REGIONS = tuple(_MASS_REGION_WINDOWS)
VALID_NJETS_SELECTIONS = ("inclusive", *_NJETS_SELECTION_MASKS)
PAIR_JJ_ETA_REGIONS = list(_PAIR_REGION_MASKS)
SINGLE_JET_ETA_REGIONS = list(_SINGLE_REGION_BAND)
VALID_JJ_ETA_REGIONS = ["all", *PAIR_JJ_ETA_REGIONS, *SINGLE_JET_ETA_REGIONS]

# Precomputed per-event VBF tag (e.g. a transformer-score cut baked into a dedicated ntuple);
# when present it replaces the kinematic jj_mass/jj_dEta/jet1_pt VBF cut, and unlike that
# cut it can also tag 0/1-jet events.
VBF_TAG_FIELD = "vbf_tag_override"

# Jet veto maps (JVM), event mode applied after stage-1 (jvm_event_veto=True): stage-1 in jet mode
# drops the flagged jet, keeps the event and saves JVM_FLAG_FIELD; dropping the flagged events here
# gives the same sample as a stage-1 run in event mode, so one production serves both.
JVM_FLAG_FIELD = "jvm_has_vetoed_jet"
# fallback for jet-mode ntuples made before the flag: stage-1 set PuppiMET to 0 in flagged events
JVM_FALLBACK_FIELD = "PuppiMET_sumEt"
JVM_FIELDS = (JVM_FLAG_FIELD, JVM_FALLBACK_FIELD)
# must be in the output label of every run with the veto, and only of those (check_jvm_label)
JVM_LABEL_TAG = "JVMEventVeto"

# applyRegionCatCutsByScore: VBF if vbf_score / (vbf_score + ggh_score) is above this
TRANSFORMER_VBF_FRACTION_CUT = 0.92522


# Binary ggH-vs-VBF transformer (MVA_training/transformer_binary); its own score column, separate from the
# vbf/ggh-score fraction cut above.
@lru_cache(maxsize=None)
def transformer_config() -> dict:
    """TRANSFORMER_CATEGORIZER_YAML, read once."""
    with open(TRANSFORMER_CATEGORIZER_YAML) as stream:
        return yaml.safe_load(stream)


def transformer_score_field() -> str:
    """Stage-1 column of the binary transformer score (yaml score_field)."""
    return transformer_config()["score_field"]


def _quoted(names):
    return ", ".join(f"'{n}'" for n in names)


def _mass_region_mask(events, region):
    if isinstance(events, pd.DataFrame):
        fields = events.columns
    else:  # awkward zip
        fields = events.fields
    if "dimuon_mass" not in fields:
        raise ValueError("dimuon_mass not found in events fields for region selection.")
    if region not in _MASS_REGION_WINDOWS:
        raise ValueError(
            f"Invalid region selection: {region}. Valid options are: {_quoted(VALID_MASS_REGIONS)}."
        )
    dimuon_mass = events["dimuon_mass"]
    return reduce(
        lambda a, b: a | b,
        ((dimuon_mass >= lo) & (dimuon_mass < hi) for lo, hi in _MASS_REGION_WINDOWS[region]),
    )


def filterRegion(events, region="h-peak"):
    """Dimuon-mass window cut. Returns (mask, events[mask])."""
    mask = _mass_region_mask(events, region)
    return mask, events[mask]


# Why eta/dEta are rounded before every eta-boundary cut (|eta| 2.5/3.0, jj_dEta > 2.5):
# NanoAOD stores jet eta with reduced float precision (~1e-3 steps), so many jets sit at
# exactly |eta| = 2.5. Stage-1 recomputes the JES/JER-varied jet eta from the shifted
# four-vector in float64, which adds ~1e-8 noise (2.5 -> 2.50000004). JES/JER only scale
# pT, so that noise alone moved boundary jets across the jj_eta_region / HE-HF cuts for
# EVERY jet variation, giving a fake, identical Up == Down shift even for sources with no
# effect in the region.
# Motivation: found in the Oct 2026 stage-3 template audit (scripts/plot_template_systematics.py
# on the Oct04_2026_Syst VBF templates): 321 process/nuisance pairs had Up == Down != nominal;
# e.g. 2023 ttjets_dl, jj_both_central SB: HF, HF_2023, jer5, jer6 all -0.649%, traced to 3
# events with jet |eta| = 2.5 nominal vs 2.50000004 varied. Rounding to 1e-4 (finer than
# NanoAOD's eta precision) removes the noise without merging genuinely different eta values.
ETA_CUT_DECIMALS = 4


def _round_for_cut(x):
    # Same arithmetic as np.round (rint(x*10^d)/10^d), but via the rint ufunc so it also
    # works on dask-awkward arrays (preprocess_dnn.py); np.round raises NotImplementedError there.
    scale = 10.0**ETA_CUT_DECIMALS
    return np.rint(x * scale) / scale


def _abs_eta_for_cut(eta):
    return _round_for_cut(abs(eta))


# Jet |eta| bands (boundaries in rounded |eta|, see ETA_CUT_DECIMALS):
#   central :              |eta| <= 2.5   (tracker acceptance)
#   HE      : 2.5        < |eta| <= 3.0   (endcap calorimeter beyond the tracker)
#   HF      : 3.0        < |eta|          (forward calorimeter)
#   forward : HE or HF  -> |eta| >  2.5
# The jj_eta_region / single-jet region names predate these labels and are kept
# as-is (they appear in configs, DNN model dirs and output paths):
#   "fwd25" = forward (HE or HF), "he" = HE only, "fwd30" = HF only.
ETA_CENTRAL_MAX = 2.5  # central/HE boundary
ETA_HE_MAX = 3.0  # HE/HF boundary


class _EtaBands(NamedTuple):
    """Detector |eta| bands of one jet; central, he and hf are disjoint."""

    central: object  # |eta| <= 2.5
    he: object  # 2.5 < |eta| <= 3.0
    hf: object  # |eta| > 3.0
    forward: object  # HE or HF, |eta| > 2.5  (region names: "fwd25")


def _eta_bands(eta):
    a = _abs_eta_for_cut(eta)
    he = (a > ETA_CENTRAL_MAX) & (a <= ETA_HE_MAX)
    hf = a > ETA_HE_MAX
    return _EtaBands(central=a <= ETA_CENTRAL_MAX, he=he, hf=hf, forward=he | hf)


def _make_varcol(events, variation):
    """
    Return varcol(base): the column '{base}_{var}', else '{base}_nominal', else '{base}'.

    Weight variations ('wgt*') do not change the event kinematics, so they read the
    nominal columns. Raises KeyError if no candidate column exists.
    """
    use_var = "nominal" if (isinstance(variation, str) and variation.startswith("wgt")) else variation
    fields = set(events.fields)

    def varcol(base):
        for cand in (f"{base}_{use_var}", f"{base}_nominal", base):
            if cand in fields:
                return events[cand]
        raise KeyError(
            f"[selection] Missing required field for selection: tried {base}_{use_var}, {base}_nominal, {base}"
        )

    return varcol


def check_jvm_label(jvm_event_veto, label):
    """Stop if the output label does not say whether the JVM event veto is on: existing outputs are
    skipped or globbed, so the two selections must never share a directory."""
    if bool(jvm_event_veto) != (JVM_LABEL_TAG in str(label)):
        raise ValueError(
            f"JVM event veto is {'on' if jvm_event_veto else 'off'} but the output label is '{label}': "
            f"'{JVM_LABEL_TAG}' must be in the label if and only if the veto is on."
        )


@lru_cache(maxsize=1)  # once per process, not per chunk
def _warn_jvm_fallback():
    logger.warning(
        f"No '{JVM_FLAG_FIELD}' column: using {JVM_FALLBACK_FIELD} == 0 instead. Only valid for "
        "stage-1 run with do_jet_veto_maps_filterJets; without it this cut does nothing."
    )


def jvm_event_veto_mask(events, year):
    """Pass mask of the JVM event veto: False for events with a jet in a vetoed region.
    events: awkward / dask-awkward array, or pandas / dask DataFrame."""
    if not is_run3(year):
        raise ValueError(f"jvm_event_veto is a Run-3 selection (year={year}).")
    if hasattr(events, "map_partitions") and hasattr(events, "columns") or isinstance(events, pd.DataFrame):
        if JVM_FLAG_FIELD in events.columns:
            return events[JVM_FLAG_FIELD] == False  # noqa: E712 (missing value: event dropped)
        if JVM_FALLBACK_FIELD in events.columns:
            _warn_jvm_fallback()
            return events[JVM_FALLBACK_FIELD].fillna(0) != 0
        raise KeyError(f"jvm_event_veto needs '{JVM_FLAG_FIELD}' (or '{JVM_FALLBACK_FIELD}'); neither is loaded")
    if JVM_FLAG_FIELD in events.fields:
        return ak.fill_none(events[JVM_FLAG_FIELD] == False, value=False)  # noqa: E712 (awkward)
    if JVM_FALLBACK_FIELD in events.fields:
        _warn_jvm_fallback()
        return ak.fill_none(events[JVM_FALLBACK_FIELD] != 0, value=False)
    raise KeyError(f"jvm_event_veto needs '{JVM_FLAG_FIELD}' (or '{JVM_FALLBACK_FIELD}'); neither is loaded")


def _other_production_veto(events, varcol, njets, do_VH_veto, year=None):
    """Pass mask for events NOT claimed by other Higgs production modes (VH, ttH).

    Always: the b-jet veto. Drop events with >= 2 loose b-tagged jets, or >= 1 medium b-tagged jet:
    in Run 3 at any njets (agreed between groups), in Run 2 only together with >= 2 jets (AN-19-124).
    If do_VH_veto: also drop events with a fat jet (nfatJets_drmuon > 0) or
    MET_pt >= 150 GeV. These columns are only read when the VH veto is on.
    """
    btag_loose = ak.fill_none(varcol("nBtagLoose") >= 2, value=False)
    if is_run3(year):
        btag_medium = ak.fill_none(varcol("nBtagMedium") >= 1, value=False)
    else:
        btag_medium = ak.fill_none(varcol("nBtagMedium") >= 1, value=False) & ak.fill_none(
            njets >= 2, value=False
        )
    keep = ~(btag_loose | btag_medium)
    if do_VH_veto:
        logger.debug("Applying VH veto!")
        keep = keep & ak.fill_none(events.nfatJets_drmuon == 0, value=False)
        keep = keep & ak.fill_none(events.MET_pt < 150, value=False)
    return keep


def _dy_vbf_filter_mask(events, process, year):
    """DY VBF-filter overlap removal; None for non-DY processes (no cut)."""
    process_lower = process.lower()
    if not process_lower.startswith("dy"):
        return None
    gjj_threshold = 300 if (year is not None and is_run3(year)) else 350
    vbf_filter = ak.fill_none((events.gjj_mass > gjj_threshold), value=False)
    if "dy_vbf_filter" in process_lower:
        return vbf_filter
    return ~vbf_filter


def _passes_he_hf_ptcut(pt, eta, he_ptcut, hf_ptcut):
    """False for a jet in HE (HF) with pT below he_ptcut (hf_ptcut); a None cut is not applied."""
    bands = _eta_bands(eta)
    fail_he = (bands.he & (pt < he_ptcut)) if he_ptcut is not None else (bands.he & False)
    fail_hf = (bands.hf & (pt < hf_ptcut)) if hf_ptcut is not None else (bands.hf & False)
    return ~(fail_he | fail_hf)


def _he_hf_ptcut_mask(varcol, njets, he_ptcut, hf_ptcut):
    """HE/HF jet-pT cut on the leading two jets; a jet the event does not have passes."""
    jet1_pass = ak.fill_none(_passes_he_hf_ptcut(varcol("jet1_pt"), varcol("jet1_eta"), he_ptcut, hf_ptcut), False)
    jet2_pass = ak.fill_none(_passes_he_hf_ptcut(varcol("jet2_pt"), varcol("jet2_eta"), he_ptcut, hf_ptcut), False)
    return ak.fill_none(((njets == 0) | jet1_pass) & ((njets < 2) | jet2_pass), value=False)


def _jet_selection_mask(events, varcol, njets, njets_selection, jj_eta_region):
    """
    Jet-multiplicity (njets_selection) and jet-eta-region (jj_eta_region) cut.

    Pair topology for njets>=2, single-jet topology for njets==1; a 0-jet event
    has nothing to region-split. Returns None if neither cut applies.
    """
    if njets_selection not in VALID_NJETS_SELECTIONS:
        raise ValueError(
            f"Invalid njets_selection='{njets_selection}'. Valid options: {_quoted(VALID_NJETS_SELECTIONS)}."
        )
    # A 0-jet selection can never satisfy any region mask,
    # reject rather than silently return an empty, confusing looking selection
    if njets_selection == "0" and jj_eta_region != "all":
        raise ValueError(
            f"jj_eta_region='{jj_eta_region}' is incompatible with njets_selection='0' "
            "-- a 0-jet selection has no jets to region-split; use jj_eta_region='all'."
        )
    # A 1-jet selection only has a single real jet (jet2 is null), so a
    # PAIR_JJ_ETA_REGIONS mask (needs jet1 AND jet2) can only ever be empty
    # there -- reject rather than silently return zero events.
    if njets_selection == "1" and jj_eta_region in PAIR_JJ_ETA_REGIONS:
        raise ValueError(
            f"jj_eta_region='{jj_eta_region}' is a two-jet condition, incompatible with "
            f"njets_selection='1' -- use one of {SINGLE_JET_ETA_REGIONS} instead."
        )
    # Symmetric case: a SINGLE_JET_ETA_REGIONS mask bakes njets==1 into its
    # own definition, so it can only ever be empty against a njets>=2
    # selection -- reject for the same "don't silently return zero events" reason.
    if njets_selection == "2" and jj_eta_region in SINGLE_JET_ETA_REGIONS:
        raise ValueError(
            f"jj_eta_region='{jj_eta_region}' is a single-jet (njets==1) condition, "
            f"incompatible with njets_selection='2' -- use one of {PAIR_JJ_ETA_REGIONS} "
            "(or 'all') instead."
        )

    mask = None
    if njets_selection != "inclusive":
        mask = ak.fill_none(_NJETS_SELECTION_MASKS[njets_selection](njets), value=False)

    if jj_eta_region != "all":
        if jj_eta_region in events.fields:
            # prefer a precomputed mask column if present
            region_mask = events[jj_eta_region]
        elif jj_eta_region in _SINGLE_REGION_BAND:
            # njets==1 => jet1 is the one real jet
            j1 = _eta_bands(varcol("jet1_eta"))
            region_mask = (njets == 1) & getattr(j1, _SINGLE_REGION_BAND[jj_eta_region])
        elif jj_eta_region in _PAIR_REGION_MASKS:
            # computed from the (variation-dependent) jet1_eta/jet2_eta
            j1 = _eta_bands(varcol("jet1_eta"))
            j2 = _eta_bands(varcol("jet2_eta"))
            region_mask = _PAIR_REGION_MASKS[jj_eta_region](j1, j2)
        else:
            raise ValueError(
                f"Invalid jj_eta_region='{jj_eta_region}'. Valid: {', '.join(VALID_JJ_ETA_REGIONS)}"
            )
        region_mask = ak.fill_none(region_mask, value=False)
        mask = region_mask if mask is None else (mask & region_mask)

    return mask


def _cutbased_vbf_tag(events, varcol, he_ptcut=None, hf_ptcut=None):
    """
    Per-event VBF tag for applyRegionCatCuts: VBF_TAG_FIELD if the events have it,
    else jj_mass > 400, jj_dEta > 2.5 and jet1_pt > 35.

    Optional HE/HF jet-pT cut (he_ptcut, hf_ptcut; see _EtaBands): a VBF event with
    a soft HE/HF jet loses its tag and moves to ggH. It does not change the ggH
    jets, so its effect should be judged on the VBF events only.
    """
    if VBF_TAG_FIELD in events.fields:
        is_vbf = ak.fill_none(events[VBF_TAG_FIELD], value=False)
    else:
        is_vbf = (varcol("jj_mass") > 400) & (_round_for_cut(varcol("jj_dEta")) > 2.5) & (varcol("jet1_pt") > 35)
        is_vbf = ak.fill_none(is_vbf, value=False)
    if he_ptcut is not None or hf_ptcut is not None:
        """
        Apply optional HE/HF jet-pT cut on the leading two jets: a VBF event with a soft HE/HF jet loses its tag and moves to ggH
        """
        is_vbf = is_vbf & _he_hf_ptcut_mask(varcol, varcol("njets"), he_ptcut, hf_ptcut)
    return is_vbf


def _score_vbf_tag(events):
    """Per-event VBF tag for applyRegionCatCutsByScore: vbf / (vbf + ggh) transformer score above the cut."""
    vbf_score = ak.fill_none(events["transf_vbf_score"], float("-inf"))
    ggh_score = ak.fill_none(events["transf_ggh_score"], float("-inf"))
    return ak.fill_none((vbf_score / (vbf_score + ggh_score)) > TRANSFORMER_VBF_FRACTION_CUT, value=False)


def _select(
    events,
    varcol,
    category,
    region_name,
    process,
    is_vbf,
    do_vbf_filter_study,
    do_VH_veto,
    jj_eta_region,
    njets_selection,
    year,
    jvm_event_veto=False,
):
    """
    The selection shared by applyRegionCatCuts and applyRegionCatCutsByScore.
    They differ only in how they compute is_vbf, the per-event VBF tag, which is
    only needed (and only passed, else None) for the vbf and ggh categories.
    """
    # do mass region cut
    region = _mass_region_mask(events, region_name)
    njets = varcol("njets")

    prod_cat_cut = ak.ones_like(region, dtype="bool")
    if jvm_event_veto:  # every category, nocat included, as if stage-1 had removed the events
        prod_cat_cut = prod_cat_cut & jvm_event_veto_mask(events, year)

    # do category cut (see CATEGORIES)
    if category != "nocat":
        # vbf, ggh and bJetVeto: drop events that belong to VH/ttH
        prod_cat_cut = prod_cat_cut & _other_production_veto(events, varcol, njets, do_VH_veto, year)
        if category == "vbf":
            prod_cat_cut = prod_cat_cut & is_vbf
        elif category == "ggh":
            prod_cat_cut = prod_cat_cut & (~is_vbf)

    if do_vbf_filter_study:
        dy_mask = _dy_vbf_filter_mask(events, process, year)
        if dy_mask is not None:
            prod_cat_cut = prod_cat_cut & dy_mask

    jet_mask = _jet_selection_mask(events, varcol, njets, njets_selection, jj_eta_region)
    if jet_mask is not None:
        prod_cat_cut = prod_cat_cut & jet_mask

    category_selection = prod_cat_cut & region
    return events[category_selection]


def _normalize_jet_args(jj_eta_region, njets_selection):
    # None/"" mean no region cut; accept njets_selection as int (0, 1, 2) too
    return (jj_eta_region or "all"), str(njets_selection)


def _check_category(category):
    if category not in CATEGORIES:
        raise ValueError(f"Invalid category option! Valid options are: {_quoted(CATEGORIES)}.")


# Only these categories look at the VBF tag; bJetVeto and nocat never compute it.
_CATEGORIES_USING_VBF_TAG = ("vbf", "ggh")


def applyRegionCatCuts(
    events,
    category: str,
    region_name: str,
    process: str,
    variation: str,
    do_vbf_filter_study: bool = False,
    do_VH_veto: bool = False,
    jj_eta_region: str = "all",
    njets_selection: str = "inclusive",  # one of VALID_NJETS_SELECTIONS
    year: str | None = None,
    # Below two cuts:
    # For applying pT cut on the HE/HF jets, it will affect the events migration from VBF to ggH.
    # But the jets properties of the ggH won't affect at all.
    # So, with this cut we should evaluate only the VBF events.
    vbf_he_ptcut: float | None = None,
    vbf_hf_ptcut: float | None = None,
    jvm_event_veto: bool = False,  # drop events with a jet in a jet-veto-map region (Run 3)
):
    """
    Select the events of one (mass region, production category, jet region).

    category: one of CATEGORIES. The VBF tag is VBF_TAG_FIELD if present, else the
    kinematic cut jj_mass > 400, jj_dEta > 2.5, jet1_pt > 35 (optionally with the
    HE/HF jet-pT cut). JES/JER-affected columns are read for `variation`
    (see _make_varcol). Returns the selected events.
    """
    _check_category(category)
    jj_eta_region, njets_selection = _normalize_jet_args(jj_eta_region, njets_selection)
    if category == "vbf" and njets_selection in ("0", "1") and VBF_TAG_FIELD not in events.fields:
        # the kinematic cut never selects 0/1-jet events: a missing tag column must not pass silently
        raise KeyError(
            f"category='vbf' with njets_selection='{njets_selection}' needs the '{VBF_TAG_FIELD}' column (not loaded)"
        )

    varcol = _make_varcol(events, variation)
    is_vbf = None
    if category in _CATEGORIES_USING_VBF_TAG:
        is_vbf = _cutbased_vbf_tag(events, varcol, vbf_he_ptcut, vbf_hf_ptcut)

    return _select(
        events, varcol, category, region_name, process, is_vbf,
        do_vbf_filter_study, do_VH_veto, jj_eta_region, njets_selection, year,
        jvm_event_veto,
    )


def applyRegionCatCutsByScore(
    events,
    category: str,
    region_name: str,
    process: str,
    variation: str,
    do_vbf_filter_study: bool = False,
    year: str | None = None,
    do_VH_veto: bool = False,
    jj_eta_region: str = "all",
    njets_selection: str = "inclusive",
    jvm_event_veto: bool = False,
):
    """
    Apply the same region-level selection as `applyRegionCatCuts`, but assign
    ggH/VBF categories using transformer scores instead of the cut-based VBF
    definition.

    Strategy:
    - tag as VBF if transf_vbf_score / (transf_vbf_score + transf_ggh_score)
      > TRANSFORMER_VBF_FRACTION_CUT
    - otherwise tag as ggH
    """
    _check_category(category)
    jj_eta_region, njets_selection = _normalize_jet_args(jj_eta_region, njets_selection)
    required_fields = {"transf_vbf_score", "transf_ggh_score"}
    missing_fields = sorted(required_fields - set(events.fields))
    if missing_fields:
        raise KeyError(
            "Missing transformer score field(s) required for score-based "
            f"categorization: {missing_fields}"
        )

    varcol = _make_varcol(events, variation)
    is_vbf = _score_vbf_tag(events) if category in _CATEGORIES_USING_VBF_TAG else None

    return _select(
        events, varcol, category, region_name, process, is_vbf,
        do_vbf_filter_study, do_VH_veto, jj_eta_region, njets_selection, year,
        jvm_event_veto,
    )


# ------------------------------------------------------------------
# Active DNN binning.
# Derived by MVA_training/VBF_run3/scan_bins_for_dnn.py and kept in
# configs/MVA/VBF/dnn_binning.yaml as a `default` entry plus one entry per
# DNN model label and jj region (`models: {<model label>: {<jj region>: ...}}`).
# The overhead on the upper-most edge is already baked into the YAML. Stage-2
# requires the model/region entry (jj region "all" included); `default` is only
# used on request (--allow_default_dnn_binning) and as `selection.binning` (lazy).
# ------------------------------------------------------------------
class MissingDnnBinningError(LookupError):
    """No binning entry for the (model label, jj region) stage-2 is about to use."""


def _read_binning_config(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"DNN binning config not found: {path}. "
            "Generate it by running MVA_training/VBF_run3/scan_bins_for_dnn.py."
        )
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    # pre-model-keyed format: the whole file is the default entry
    if "edges" in cfg:
        cfg = {"default": cfg}
    return cfg


def _checked_edges(entry, where):
    edges = (entry or {}).get("edges")
    if edges is None or len(edges) < 2:
        raise ValueError(f"'edges' is missing or has fewer than 2 entries in {where}")
    edges = np.asarray(edges, dtype=float)
    if np.any(np.diff(edges) <= 0):
        raise ValueError(f"'edges' in {where} must be strictly increasing: {edges}")
    return edges


def load_dnn_binning(path=DNN_BINNING_YAML):
    """
    Load the `default` VBF DNN bin edges from the YAML config.

    Parameters:
    - path: binning YAML (see scan_bins_for_dnn.py)
    Returns:
    - edges: np.ndarray of strictly increasing bin edges
    """
    cfg = _read_binning_config(path)
    if "default" not in cfg:
        raise ValueError(f"No 'default' DNN binning entry in {path}")
    return _checked_edges(cfg["default"], f"{path} [default]")


def resolve_dnn_binning(model_label, jj_eta_region="all", path=DNN_BINNING_YAML, allow_default=False):
    """
    Pick the DNN binning for one model and jj region.

    Uses `models[model_label][jj_eta_region]`, for every jj region including "all".
    A missing entry raises MissingDnnBinningError unless allow_default is set, so
    no model is silently filled with bins scanned for another one (that is how the
    Run 2 binning ended up on the Run 3 per-region models, docs/known_issues.md).
    Returns (edges, entry_key, entry), entry_key being "default" or
    "models/<model_label>/<jj_eta_region>".
    """
    cfg = _read_binning_config(path)
    entry = ((cfg.get("models") or {}).get(model_label) or {}).get(jj_eta_region)
    if entry is not None:
        key = f"models/{model_label}/{jj_eta_region}"
        return _checked_edges(entry, f"{path} [{key}]"), key, entry
    if not allow_default:
        raise MissingDnnBinningError(
            f"No DNN binning for model '{model_label}' / jj region '{jj_eta_region}' in {path}. "
            "Run MVA_training/VBF_run3/scan_bins_for_dnn.py --write-config for it, or pass "
            "--allow_default_dnn_binning to use the 'default' binning on purpose."
        )
    if "default" not in cfg:
        raise ValueError(f"No 'default' DNN binning entry in {path}")
    logger.warning(
        f"Using the 'default' DNN binning for model '{model_label}' / jj region "
        f"'{jj_eta_region}' (--allow_default_dnn_binning)"
    )
    return _checked_edges(cfg["default"], f"{path} [default]"), "default", cfg["default"]


# `selection.binning` (the `default` edges, used by legacy Run 2 scripts) is read from
# the YAML on first access, not at import (PEP 562 module __getattr__): importing this
# module must not need the binning file, nor re-read it on every import.
_binning_cache = None


def __getattr__(name):
    global _binning_cache
    if name == "binning":
        if _binning_cache is None:
            _binning_cache = load_dnn_binning()
        return _binning_cache
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
