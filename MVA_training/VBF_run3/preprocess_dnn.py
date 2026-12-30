#!/usr/bin/env python3
"""
preprocess_dnn.py

Reads stage-1 compacted parquet files, applies region/category cuts, cleaning,
defines 4-fold splits, performs weighted scaling (train-only), and writes
per-fold parquet files (train/validation/evaluation) + scaler artifacts.

Design goals:
- Config-driven (YAML) for features/samples/behavior
- Base path comes from CLI (NOT from config)
- Deterministic CV split based on event number (optionally hashed shuffle)
- Supports per-year process names (DY etc)
- Produces ONE combined dataset across requested years
- Derived features listed in modules/vbf_dnn_features.py (e.g. mmj1_mass_nominal) are built
  from their stored inputs by the same function stage-2 uses (nominal only here)

How to run (repo root, default pixi env; --use-dask-gateway needs a running Gateway cluster):
    ./run_in_pixi.sh default python MVA_training/VBF_run3/preprocess_dnn.py --config <yaml> \\
        --base-path <.../stage1_output> --tag <label> --years <years> [--use-dask-gateway]

Example (2024, new-feature superset):
    ./run_in_pixi.sh default python MVA_training/VBF_run3/preprocess_dnn.py \\
        --config configs/dnn_run3_vbf_newfeat_superset.yaml --use-dask-gateway --years 2024 \\
        --base-path /work/projects/hmm/shar1172/hmm_ntuples/copperheadV1clean/Run3_nanoAODv15_FilterEvents_Oct26_tightPassLepVeto_OfficialRecomendation_Systematics_LumiSplit/stage1_output \\
        --tag Run3_nanoAODv15_FilterEvents_Oct26_tightPassLepVeto_OfficialRecomendation_Systematics_LumiSplit_DNN2024NewFeat

Older example:
python preprocess_dnn.py \
  --config configs/dnn_run3_vbf.yaml \
  --base-path /depot/cms/hmm/shar1172/hmm_ntuples/copperheadV1clean/Run3_nanoAODv12_23Jan_JVMFilterJets/stage1_output \
  --tag kfold_shuffleTrue \
  --years 2022preEE,2022postEE,2023BPix \
  --out-root dnn/trained_models \
  --log-level INFO
"""
import argparse
import glob as _glob
import json
import os
import pickle
import time
from concurrent.futures import CancelledError
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple
from typing import Iterator

import awkward as ak
import dask_awkward as dak
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml
from distributed.comm.core import CommClosedError
from modules.dask_utils import close_dask_client, get_dask_client
from modules.git_utils import get_git_commit, get_git_state
from modules.selection import JVM_FIELDS, applyRegionCatCuts, check_jvm_label
from modules.stage1_checks import check_dy_folder_names, check_jvm_event_veto
from modules.systematics import (
    VARIATION_COL_SEP,
    VARIATION_SETS,
    assert_matches_stage2,
    canonical_variation_name,
    resolve_variation_columns,
    select_variations,
    split_variation,
    stage2_shape_variations,
    variation_column_name,
)
from modules.utils import logger
from modules.vbf_dnn_features import (
    STORED_EXTRA,
    compute_extra_features,
    fill_stored_extra,
    is_extra_feature,
    nominal_input_columns,
)
from MVA_training.VBF_run3.utils.pre_scale_cleaning import pre_scaling_clean

# Optional: keep your existing diagnostic plots (safe to disable from CLI)
try:
    from MVA_training.VBF_run3.utils.scaling_helper import (
        plot_before_after_scaling,
        plot_corr_before_after,
        plot_scaled_mean_std,
        plot_scaled_outliers,
        plot_feature_hists_from_fold_dfs,
        plot_feature_hists_compare_folds,
    )

    HAVE_SCALING_PLOTS = True
except Exception:
    HAVE_SCALING_PLOTS = False


# --------------------------------------------------------------------------------------
# Dataclasses
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class PreprocessConfig:
    """Typed view of the YAML config (minimal fields used by this preprocessor)."""

    seed: int
    dtype: str

    category: str
    region: str
    jj_eta_region: str

    required_columns: List[str]
    allow_missing_columns: bool

    weight_col: str

    n_folds: int
    strategy: str
    shuffle: bool

    glob_template: str

    # Samples are stored as dicts so we can resolve per-year.
    # signal_spec: {"label": int, "processes": [...], "processes_per_year": {year: [...]}}
    signal_spec: Dict[str, Any]
    # background_groups_spec: {group: {"processes": [...], "processes_per_year": {year: [...]}}}
    background_groups_spec: Dict[str, Dict[str, Any]]
    background_label: int

    training_features: List[str]
    do_not_scale_features: List[str]

    jvm_event_veto: bool = False  # drop events with a jet in a jet-veto-map region (--jvm-event-veto)

# --------------------------------------------------------------------------------------
# YAML + sample resolution helpers
# --------------------------------------------------------------------------------------
def _load_yaml(path: str) -> Dict[str, Any]:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def procs_for_year(spec: Dict[str, Any], year: str) -> List[str]:
    """
    Resolve processes for a given year with clear precedence:
      - if processes_per_year exists and contains `year` => use that
      - else use `processes` (default)
    """
    per = spec.get("processes_per_year") or {}
    if year in per:
        return list(per[year])
    return list(spec.get("processes", []))

def load_config(cfg_path: str) -> PreprocessConfig:
    cfg = _load_yaml(cfg_path)

    seed = int(cfg["meta"]["seed"])
    dtype = str(cfg["meta"].get("dtype", "float32"))

    category = str(cfg["analysis"]["category"])
    region = str(cfg["analysis"]["region"])
    # Which jet(s)-eta topology to restrict the VBF dijet pair to, passed straight through
    # to applyRegionCatCuts's jj_eta_region (modules/selection.py: "all" plus the
    # PAIR_JJ_ETA_REGIONS names -- jj_both_central, jj_non_central, jj_one_fwd25_one_central,
    # jj_one_he_one_central, jj_one_fwd30_one_central, jj_both_fwd25, jj_both_he,
    # jj_both_fwd30, jj_one_he_one_fwd30). Invalid values raise ValueError there, not here.
    # "all" here is only a fallback for configs predating this key;
    # configs/dnn_run3_vbf.yaml defines analysis.jj_eta_region explicitly and is
    # the source of truth (run_analysis_pipeline.sh's JJ_ETA_REGION env var, or
    # this script's --jj-eta-region, override it per-run).
    jj_eta_region = str(cfg["analysis"].get("jj_eta_region", "all"))

    required_columns = list(cfg["data"]["parquet"].get("required_columns", []))
    allow_missing_columns = bool(
        cfg["data"]["parquet"].get("allow_missing_columns", False)
    )

    weight_col = str(cfg["data"]["weights"]["weight_col"])

    n_folds = int(cfg["data"]["cv"]["n_folds"])
    strategy = str(cfg["data"]["cv"]["strategy"])
    shuffle = bool(cfg["data"]["cv"]["shuffle"])

    glob_template = str(cfg["samples"]["glob_template"])

    signal_spec = dict(cfg["samples"]["signal"])  # includes label, processes, processes_per_year
    background_label = int(cfg["samples"]["background"]["label"])
    background_groups_spec = dict(cfg["samples"]["background"]["groups"])  # group -> spec dict

    training_features = list(cfg["features"]["training"])
    do_not_scale_features = list(cfg["features"].get("do_not_scale_features", []))

    return PreprocessConfig(
        seed=seed,
        dtype=dtype,
        category=category,
        region=region,
        jj_eta_region=jj_eta_region,
        required_columns=required_columns,
        allow_missing_columns=allow_missing_columns,
        weight_col=weight_col,
        n_folds=n_folds,
        strategy=strategy,
        shuffle=shuffle,
        glob_template=glob_template,
        signal_spec=signal_spec,
        background_groups_spec=background_groups_spec,
        background_label=background_label,
        training_features=training_features,
        do_not_scale_features=do_not_scale_features,
    )

def resolve_glob(base_path: str, year: str, glob_template: str, process: str) -> List[str]:
    # tokens: {BASE}, {YEAR}, {PROCESS}
    patt = (
        glob_template.replace("{BASE}", base_path)
        .replace("{YEAR}", year)
        .replace("{PROCESS}", process)
    )
    patt = Path(patt).as_posix() # ensure no // issues in the path
    files = sorted(_glob.glob(patt))
    if files:
        return files

    fallback_patterns = []
    if "/compacted/" in patt:
        fallback_patterns.append(patt.replace("/compacted/", "/f1_0/"))
    if "/f1_0/" in patt:
        fallback_patterns.append(patt.replace("/f1_0/", "/compacted/"))

    for fallback_patt in fallback_patterns:
        fallback_files = sorted(_glob.glob(fallback_patt))
        if fallback_files:
            logger.info(
                "[resolve_glob] No files for %s; using fallback pattern %s",
                patt,
                fallback_patt,
            )
            return fallback_files

    return files


# --------------------------------------------------------------------------------------
# Systematic-variation augmentation (opt-in, --include-systematic-variations)
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class VariationPlan:
    """What to load and how to rename it, for one (year, process) input."""

    #: Discovered per-event shape variations, in Stage-1 naming.
    variations: Tuple[str, ...]
    #: Year-agnostic slot names, aligned 1:1 with `variations`.
    canonical: Tuple[str, ...]
    #: Extra Stage-1 columns to read.
    load_columns: Tuple[str, ...]
    #: Stage-1 column -> augmented fold-parquet column.
    rename: Dict[str, str]
    #: augmented column -> the nominal training feature it is a variation of.
    nominal_of: Dict[str, str]


_LOGGED_NOMINAL_ONLY: set = set()


def _log_nominal_only_summary(
    physical_features: List[str], variations: List[str], resolved: Dict[str, Dict[str, str]]
) -> None:
    """Log once per distinct pattern which features stay nominal under each variation source.

    Replaces Stage-2's per-feature fallback warnings (which repeat for every sample).
    Expected: JES/JER leave the dimuon features nominal and muon sources leave jet
    features nominal; a feature stage-1 never stores shifted (CS angles, the mixed
    muon+jet features under mu_scale/mu_resol) also lands here, as in Stage-2.
    """
    by_source: Dict[str, Tuple[str, ...]] = {}
    for variation in variations:
        source, _ = split_variation(variation)
        by_source[source] = tuple(
            f for f in physical_features if f not in resolved[variation]
        )
    groups: Dict[Tuple[str, ...], List[str]] = {}
    for source, feats in by_source.items():
        groups.setdefault(feats, []).append(source)
    for feats, sources in groups.items():
        key = (tuple(sorted(sources)), feats)
        if key in _LOGGED_NOMINAL_ONLY:
            continue
        _LOGGED_NOMINAL_ONLY.add(key)
        logger.info(
            "[variations] %d source(s) %s keep %d feature(s) at nominal: %s",
            len(sources), sorted(sources), len(feats), list(feats),
        )


# Connection drops to a Dask Gateway scheduler (via its proxy) seen in stage-1 and preprocessing.
_TRANSIENT_DASK_ERRORS = (CancelledError, CommClosedError, TimeoutError)
_RECONNECT = None  # set by main(): re-creates the Dask client after a dropped connection


def _compute_with_retry(coll, what: str, tries: int = 4, wait_s: float = 60.0):
    """coll.compute(), retried after a dropped scheduler connection (one chunk, not the run, is lost)."""
    for attempt in range(1, tries + 1):
        try:
            return coll.compute()
        except _TRANSIENT_DASK_ERRORS as exc:
            if attempt == tries:
                raise
            logger.warning(
                "[dask] %s: %s: %s -- retry %d/%d in %.0f s",
                what, type(exc).__name__, str(exc).splitlines()[0][:200], attempt, tries - 1, wait_s,
            )
            time.sleep(wait_s)
            if _RECONNECT is not None:
                try:
                    from distributed import get_client

                    alive = get_client().status == "running"
                except ValueError:
                    alive = False
                if not alive:
                    _RECONNECT()
    raise AssertionError("unreachable")


def plan_variations(
    example_file: str,
    physical_features: List[str],
    variation_set: str,
) -> VariationPlan:
    """Build the per-input variation plan from a Stage-1 parquet's schema.

    Uses the *Stage-2* discovery path (``modules.systematics``) so training and
    inference agree on what a variation is, then maps each per-year JEC source
    onto a year-agnostic canonical slot (``Absolute_2018_up`` and
    ``Absolute_2016APV_up`` both land in ``Absolute_yearDecor_up``).  That is what
    lets a four-year training set carry one homogeneous variation axis: every
    event supplies its own year's decorrelated source in the same slot.
    """
    fields = set(pq.ParquetFile(example_file).schema_arrow.names)
    variations = select_variations(stage2_shape_variations(fields), variation_set)

    # Fail loudly if our resolution ever disagrees with Stage-2's.
    assert_matches_stage2(physical_features, variations, fields)

    resolved = resolve_variation_columns(physical_features, variations, fields)
    _log_nominal_only_summary(physical_features, variations, resolved)

    load_columns: List[str] = []
    rename: Dict[str, str] = {}
    nominal_of: Dict[str, str] = {}
    canonical: List[str] = []
    for variation in variations:
        canon = canonical_variation_name(variation)
        canonical.append(canon)
        for feat, col in resolved[variation].items():
            aug = variation_column_name(feat, canon)
            load_columns.append(col)
            rename[col] = aug
            nominal_of[aug] = feat
        # varied njets gates the sentinels only (_clean_variation_columns); not in nominal_of = not a feature
        if f"njets_{variation}" in fields:
            load_columns.append(f"njets_{variation}")
            rename[f"njets_{variation}"] = variation_column_name("njets_nominal", canon)

    return VariationPlan(
        variations=tuple(variations),
        canonical=tuple(canonical),
        load_columns=tuple(sorted(set(load_columns))),
        rename=rename,
        nominal_of=nominal_of,
    )


def _clean_variation_columns(
    df: pd.DataFrame,
    canonical_variations: List[str],
    physical_features: List[str],
    nominal_of: Dict[str, str],
) -> pd.DataFrame:
    """Apply the *same* pre-scaling sentinels to varied columns as to nominal.

    ``pre_scaling_clean`` is written against the nominal column names, so for each
    variation we build a temporary nominal-named view (varied values where the
    variation shifts a feature, nominal values elsewhere), run the untouched
    cleaning function on it, and write the result back.  Reusing the function
    rather than reimplementing its sentinels is what keeps varied and nominal
    inputs on the same footing.  The sentinels are gated on the *varied* njets
    (``njets_<variation>``), as stage-2 inference does, falling back to nominal njets.
    """
    for canon in canonical_variations:
        # Group by an EXACT separator split, matching
        # train_dnn.load_variation_spec. An endswith() test would be enough for
        # today's 26 canonical names (none is a suffix of another) but would
        # silently mis-group a future name that is.
        cols_for_var = {
            aug: nominal_of[aug]
            for aug in nominal_of
            if aug in df.columns
            and VARIATION_COL_SEP in aug
            and aug.rsplit(VARIATION_COL_SEP, 1)[1] == canon
        }
        if not cols_for_var:
            continue
        view = pd.DataFrame(
            {feat: df[feat].to_numpy(copy=True) for feat in physical_features},
            index=df.index,
        )
        # njets of this variation (rows/inputs without it keep nominal njets)
        nj = df["njets_nominal"].to_numpy(dtype=np.float64, copy=True)
        nj_aug = variation_column_name("njets_nominal", canon)
        if nj_aug in df.columns:
            nj_var = df[nj_aug].to_numpy(dtype=np.float64, copy=False)
            nj = np.where(np.isfinite(nj_var), nj_var, nj)
        view["njets_nominal"] = nj
        for aug, feat in cols_for_var.items():
            view[feat] = df[aug].to_numpy(copy=True)
        view = pre_scaling_clean(view)
        for aug, feat in cols_for_var.items():
            df[aug] = view[feat].to_numpy(copy=False)
        del view
    return df


def _fill_missing_variation_columns(
    df: pd.DataFrame,
    plans: List[VariationPlan],
) -> Tuple[pd.DataFrame, List[str], Dict[str, str]]:
    """Guarantee every augmented column exists for every row.

    A sample/year that lacks a given variation column, or a row that came from an
    input where the feature falls back to nominal, is filled with the *nominal*
    value.  That is the documented fallback: an absent variation contributes
    exactly zero to the consistency term because ``pred_i == pred_nominal``.
    Non-finite varied values are filled the same way, which is the NaN/Inf guard.
    """
    nominal_of: Dict[str, str] = {}
    for plan in plans:
        nominal_of.update(plan.nominal_of)

    aug_cols = sorted(nominal_of)
    filled_from_nominal: Dict[str, int] = {}
    for aug in aug_cols:
        feat = nominal_of[aug]
        nominal_vals = df[feat].to_numpy(dtype=np.float64, copy=False)
        if aug not in df.columns:
            df[aug] = nominal_vals
            filled_from_nominal[aug] = len(df)
            continue
        vals = df[aug].to_numpy(dtype=np.float64, copy=True)
        bad = ~np.isfinite(vals)
        n_bad = int(bad.sum())
        if n_bad:
            vals[bad] = nominal_vals[bad]
            df[aug] = vals
            filled_from_nominal[aug] = n_bad
    if filled_from_nominal:
        logger.warning(
            "[variations] %d augmented column(s) had missing/non-finite entries "
            "filled from nominal; worst: %s",
            len(filled_from_nominal),
            sorted(filled_from_nominal.items(), key=lambda kv: -kv[1])[:5],
        )
    return df, aug_cols, nominal_of


#: A varied column is treated as degenerate when this share of its finite entries
#: sit on a single value while the nominal counterpart does not. Chosen from the
#: measured separation on the Run-2 inputs, which is enormous: the 48 JEC-varied
#: QvG columns span 0.9941-1.0000, every one of the other 324 varied columns is
#: <= 0.0022, and nominal QvG itself is <= 0.5723. Any threshold in [0.90, 0.99]
#: gives the identical split, so this is not a tuned knob.
DEGENERATE_MODAL_SHARE = 0.99


def _modal_share(a: np.ndarray) -> Tuple[float, float]:
    """Return ``(modal_value, share)`` for the most common value in ``a``.

    Exact whenever the true modal share exceeds 0.5, which is all this function is
    used for: a value occupying >50% of the entries is necessarily the median, so
    the median is the mode and counting matches against it gives the true share.
    Below 0.5 the returned share can only *under*-state the mode, which cannot
    produce a false positive at any threshold above 0.5. O(n) via
    ``np.median``'s introselect, rather than the O(n log n) full sort a
    ``np.unique`` count would need on ~3M rows x 372 columns.
    """
    if a.size == 0:
        return float("nan"), 0.0
    candidate = float(np.median(a))
    return candidate, float(np.count_nonzero(a == candidate) / a.size)


def find_degenerate_variation_columns(
    df: pd.DataFrame,
    variation_columns: List[str],
    nominal_of: Dict[str, str],
    modal_share_threshold: float = DEGENERATE_MODAL_SHARE,
) -> Dict[str, Dict[str, Any]]:
    """Flag varied columns that are effectively a constant sentinel.

    Measured on the Run-2 Stage-1 inputs, ``jet1/jet2_btagUParTAK4QvG_<JEC>_up/down``
    are a ``-1`` sentinel for essentially every event while the nominal branch spans
    the full discriminant range. A variation like that is not a physical shift; it
    is a missing branch wearing a legal value. Left in, it dominates the
    consistency term (its per-event delta is ~1 sigma against ~0.03-0.09 sigma for
    the genuine JEC shifts) and the network would learn to ignore the feature
    outright.

    The test is on the *modal share*, not on ``n_unique == 1``. A strict
    uniqueness test misses these columns as soon as a handful of rows get their
    nominal value back through the missing/non-finite fallback: on the real inputs
    11 of the 48 QvG columns reach ``n_unique`` in the hundreds while still being
    >99.4% sentinel, so a uniqueness test would silently leave them in the
    "degenerate dropped" comparison set and hollow out that comparison.

    Detection only -- the caller decides whether to drop, so the default stays
    faithful to what Stage-2 actually feeds its own DNN at inference.
    """
    flagged: Dict[str, Dict[str, Any]] = {}
    for col in variation_columns:
        feat = nominal_of[col]
        v = df[col].to_numpy(dtype=np.float64, copy=False)
        x = df[feat].to_numpy(dtype=np.float64, copy=False)
        both = np.isfinite(v) & np.isfinite(x)
        if not both.any():
            continue
        v_fin = v[both]
        x_fin = x[both]
        modal_value, share_var = _modal_share(v_fin)
        _, share_nom = _modal_share(x_fin)
        # The nominal-side guard keeps a genuinely spiky feature (one with a real
        # sentinel of its own, e.g. a pt set to 0 when the jet is absent) from
        # being flagged just because its variation inherits the same spike.
        if share_var >= modal_share_threshold > share_nom:
            flagged[col] = {
                "nominal_feature": feat,
                "modal_value": modal_value,
                "modal_share_variation": share_var,
                "modal_share_nominal": share_nom,
                "n_unique_variation": int(np.unique(v_fin).size),
                "n_unique_nominal": int(np.unique(x_fin).size),
                "mean_abs_delta_vs_nominal": float(np.mean(np.abs(v_fin - x_fin))),
            }
    return flagged


def stage1_sample_dirs(year_dir: Path, glob_template: str) -> Dict[str, Path]:
    """{sample: folder that resolve_glob reads}: the template's f1_0 or compacted, else the other one."""
    subs = ["f1_0", "compacted"] if "/compacted/" in glob_template else ["compacted", "f1_0"]
    return {d.name: d for sub in subs for d in sorted((year_dir / sub).glob("*/")) if any(d.glob("*/*.parquet"))}


def jvm_cols(path: str, cfg: PreprocessConfig) -> List[str]:
    """Columns the JVM event veto reads (those the file has); only used in the selection."""
    if not cfg.jvm_event_veto:
        return []
    names = pq.read_schema(path).names
    return [c for c in JVM_FIELDS if c in names]


def events_to_dataframe(
    events: dak.Array,
    keep_cols: List[str],
    cfg: PreprocessConfig,
    process: str,
    label_int: int,
    group: str,
    year: str,
    variation_rename: Dict[str, str] | None = None,
    stitch_dy_vbf_filter: bool = False,
) -> pd.DataFrame:
    """
    Apply selection, convert to pandas, attach label + group + process (+ year if requested).
    stitch_dy_vbf_filter: GEN-mjj stitching of dy_VBF_filter with the other DY samples, as stage 2.
    """
    events = applyRegionCatCuts(
        events,
        category=cfg.category,
        region_name=cfg.region,
        process=process,
        variation="nominal",
        do_vbf_filter_study=stitch_dy_vbf_filter,
        do_VH_veto=False,
        jj_eta_region=cfg.jj_eta_region,
        year=year,  # sets the b-jet veto rule (Run 2 vs Run 3) and the stitching gjj threshold (Run 3: 300, Run 2: 350)
        jvm_event_veto=cfg.jvm_event_veto,
    )

    arr = _compute_with_retry(events, f"{year} {process}")
    arr = arr[~ak.is_none(arr)]

    present_cols = [c for c in keep_cols if c in arr.fields]
    missing_cols = sorted(list(set(keep_cols) - set(present_cols)))
    if missing_cols and (not cfg.allow_missing_columns):
        raise KeyError(f"Missing columns in '{process}': {missing_cols}")

    data: Dict[str, np.ndarray] = {}
    for c in present_cols:
        col = arr[c]
        data[c] = ak.to_numpy(col)

    df = pd.DataFrame(data)

    # Stage-1 variation branches carry per-year names (e.g. "jet1_pt_Absolute_2018_up").
    # Rename them to the year-agnostic augmented columns so the four years concat
    # onto one homogeneous variation axis.
    if variation_rename:
        present = {src: dst for src, dst in variation_rename.items() if src in df.columns}
        if present:
            df = df.rename(columns=present)

    df["label"] = float(label_int)
    df["process"] = str(process)
    df["process_group"] = str(group)
    df["_year"] = str(year)  # per-row year for derived features (jj_btag_* tagger); dropped after use

    # One-hot year encoding: `year` is exact for every row built in this call,
    # so it's set directly from the loop variable rather than round-tripped
    # through any per-event column.
    year_onehot_cols = [f for f in cfg.training_features if f.startswith("year_")]
    if year_onehot_cols:
        matching_col = f"year_{year}"
        if matching_col not in year_onehot_cols:
            raise ValueError(
                f"Year '{year}' has no matching one-hot training feature. "
                f"Expected one of: {sorted(c[len('year_'):] for c in year_onehot_cols)}"
            )
        for col in year_onehot_cols:
            df[col] = 1.0 if col == matching_col else 0.0

    # Ensure event exists for deterministic folds
    if "event" not in df.columns:
        raise KeyError(
            "Column 'event' is required for deterministic folds (event % n_folds). "
            "Add it to features2load."
        )

    return df


def weighted_std(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """
    Weighted std (per feature).

    mean = sum(w_i * x_i)/sum(w_i)
    weighted variance square = (sum(w_i* (x_i - mean)^2)) / sum(w_i)

    NOTE: Uses |w| for stability with negative weights. We can play with this and check the performance.

    """
    w = np.asarray(weights, dtype=np.float64)
    w = np.abs(w)
    x = np.asarray(values, dtype=np.float64)

    wsum = np.sum(w)
    if wsum <= 0:
        # fall back to unweighted
        return np.std(x, axis=0)

    mean = np.sum(w[:, None] * x, axis=0) / wsum
    var = np.sum(w[:, None] * (x - mean) ** 2, axis=0) / wsum
    return np.sqrt(np.maximum(var, 0.0))

# --------------------------------------------------------------------------------------
# IO helpers
# --------------------------------------------------------------------------------------
def _compute_fold_ids(
    df: pd.DataFrame, n_folds: int, seed: int, shuffle: bool
) -> np.ndarray:
    ev = df["event"].to_numpy(dtype=np.uint64, copy=False)

    if not shuffle:
        logger.debug("[_compute_fold_ids] shuffle=False: using event %% n_folds")
        return (ev.astype(np.int64) % int(n_folds)).astype(np.int64)

    logger.debug("[_compute_fold_ids] shuffle=True: using hashed shuffle with seed=%d", seed)

    # deterministic hashed shuffle based on event and seed (stable across years)
    seed_u = np.uint64(seed)
    x = ev ^ seed_u
    x ^= x >> np.uint64(33)
    x *= np.uint64(0xFF51AFD7ED558CCD)
    x ^= x >> np.uint64(33)
    x *= np.uint64(0xC4CEB9FE1A85EC53)
    x ^= x >> np.uint64(33)
    return (x % np.uint64(n_folds)).astype(np.int64)


def make_output_dir(
    out_root: str, tag: str, years: str, region: str, category: str, jj_eta_region: str
) -> str:
    years_slug = years.replace(",", "-").replace(" ", "")
    out = Path(out_root) / tag / f"{years_slug}_{region}_{category}_{jj_eta_region}"
    out.mkdir(parents=True, exist_ok=True)
    return str(out)


def preprocess_output_is_complete(out_dir: str, n_folds: int) -> bool:
    """
    True if `out_dir` already holds a complete, successful preprocess_dnn.py
    """
    out = Path(out_dir)
    if not (out / "preprocess_manifest.json").exists():
        return False
    for split in ("train", "validation", "evaluation"):
        for i in range(n_folds):
            if not (out / f"data_df_{split}_{i}.parquet").exists():
                return False
    return True


def _has_variation_set(out_dir: str, variation_set: str) -> bool:
    """True if out_dir's manifest says it already holds `variation_set`'s variation columns."""
    with open(Path(out_dir) / "preprocess_manifest.json") as f:
        block = json.load(f).get("systematic_variations") or {}
    return bool(block.get("enabled")) and block.get("variation_set") == variation_set


def save_feature_list(save_dir: str, features: List[str]) -> None:
    with open(os.path.join(save_dir, "training_features.pkl"), "wb") as f:
        pickle.dump(features, f)
    with open(os.path.join(save_dir, "training_features.json"), "w") as f:
        json.dump(features, f, indent=2)


def save_scaler_npz(
    save_dir: str,
    fold_idx: int,
    scale_features: List[str],
    mean: np.ndarray,
    std: np.ndarray,
    final_features: List[str],
) -> str:
    out = os.path.join(save_dir, f"scalers_{fold_idx}.npz")
    np.savez(
        out,
        features=np.array(scale_features, dtype=object),
        mean=mean,
        std=std,
        final_features=np.array(final_features, dtype=object),
    )
    return out


# --------------------------------------------------------------------------------------
# Core logic
# --------------------------------------------------------------------------------------
def chunk_list(items: List[str], chunk_size: int) -> Iterator[List[str]]:
    """Yield successive chunks from a list."""
    for i in range(0, len(items), chunk_size):
        yield items[i : i + chunk_size]


def preprocess(
    cfg: PreprocessConfig,
    base_path: str,
    out_dir: str,
    years: str,
    make_plots: bool,
    include_variations: bool = False,
    variation_set: str = "full",
    files_per_chunk: int = 0,
) -> None:
    years_list = [y.strip() for y in years.split(",") if y.strip()]
    if not years_list:
        raise ValueError("No years provided.")

    # columns to load. One-hot year columns (e.g. "year_2022preEE") don't exist
    # in the stage1 parquet -- they're synthesized per-sample in
    # events_to_dataframe() from the known `year` loop variable below.
    physical_training_features = [
        f for f in cfg.training_features if not f.startswith("year_")
    ]
    # derived features (modules/vbf_dnn_features.py) are built after loading, from their inputs
    extra_features = [f for f in physical_training_features if is_extra_feature(f)]
    if extra_features and include_variations:
        raise NotImplementedError(
            f"Derived features {extra_features} are nominal-only in preprocessing; "
            "--include-systematic-variations does not build their shifted columns."
        )
    stored_features = [f for f in physical_training_features if f not in extra_features]
    features2load = list(dict.fromkeys(
        stored_features + nominal_input_columns(extra_features, years_list) + ["event", cfg.weight_col]
    ))

    logger.info("[preprocess] years: %s", years_list)
    logger.info("[preprocess] base_path: %s", base_path)
    logger.info(
        "[preprocess] category=%s region=%s jj_eta_region=%s",
        cfg.category, cfg.region, cfg.jj_eta_region,
    )
    logger.info("[preprocess] features2load: %s", features2load)

    if include_variations:
        logger.info(
            "[preprocess] systematic-variation augmentation ON (variation_set=%s)",
            variation_set,
        )

    # ---- build combined dataframe across years ----
    dfs: List[pd.DataFrame] = []
    plans: List[VariationPlan] = []

    for year in years_list:
        # per-year load list: jj_btag_* reads this year's b-score only (PNet 2022-23, UParT 2024-26)
        year_load = list(dict.fromkeys(
            stored_features + nominal_input_columns(extra_features, [year]) + ["event", cfg.weight_col]
        ))
        for sub in ("compacted", "f1_0"):  # resolve_glob reads either
            check_dy_folder_names(Path(base_path) / year / sub)
        if cfg.jvm_event_veto:
            check_jvm_event_veto(stage1_sample_dirs(Path(base_path) / year, cfg.glob_template))
        # resolve processes per year
        sig_label = int(cfg.signal_spec["label"])
        sig_procs = procs_for_year(cfg.signal_spec, year)

        bkg_groups = cfg.background_groups_spec
        all_bkg_procs: List[Tuple[str, str]] = []  # (group, proc)
        for group_name, gspec in bkg_groups.items():
            procs = procs_for_year(gspec, year)
            for p in procs:
                all_bkg_procs.append((group_name, p))
        # dy_VBF_filter in the training set -> stitch it with the other DY samples on gjj_mass
        stitch_dy = any(p.lower().startswith("dy_vbf_filter") for _, p in all_bkg_procs)
        # without dy_VBF_filter files the other DY would still lose gjj > threshold: fail instead
        for _, p in all_bkg_procs:
            if stitch_dy and p.lower().startswith("dy_vbf_filter") and not resolve_glob(base_path, year, cfg.glob_template, p):
                raise FileNotFoundError(f"[year {year}] no files for {p}: DY gjj_mass stitching would drop phase space")

        logger.info("------------------------------------------------------------")
        logger.info("[year %s] signal procs: %s", year, sig_procs)
        logger.info(
            "[year %s] background groups: %s",
            year,
            {g: procs_for_year(s, year) for g, s in bkg_groups.items()},
        )
        logger.info("[year %s] DY / dy_VBF_filter gjj_mass stitching: %s", year, stitch_dy)

        # signal
        for proc in sig_procs:
            files = resolve_glob(base_path, year, cfg.glob_template, proc)
            if not files:
                logger.warning(
                    "[year %s] Missing files for signal proc=%s. Skipping.", year, proc
                )
                continue
            logger.info("[year %s] Reading %d files: %s", year, len(files), proc)
            plan = None
            extra_cols: List[str] = []
            if include_variations:
                plan = plan_variations(files[0], physical_training_features, variation_set)
                plans.append(plan)
                extra_cols = list(plan.load_columns)
                logger.info(
                    "[year %s] proc=%s: %d variations, %d extra columns",
                    year,
                    proc,
                    len(plan.variations),
                    len(extra_cols),
                )
            events = dak.from_parquet(
                files, columns=year_load + cfg.required_columns + extra_cols + jvm_cols(files[0], cfg)
            )

            # required columns check (best effort)
            if cfg.required_columns:
                missing_req = [
                    c for c in cfg.required_columns if c not in events.fields
                ]
                if missing_req and (not cfg.allow_missing_columns):
                    raise KeyError(
                        f"[year {year}] Process '{proc}' missing required columns: {missing_req}"
                    )

            df = events_to_dataframe(
                events=events,
                keep_cols=year_load + cfg.required_columns + extra_cols,
                cfg=cfg,
                process=proc,
                label_int=sig_label,
                group="vbf",
                year=year,
                variation_rename=(plan.rename if plan else None),
            )
            dfs.append(df)

        # backgrounds
        for group_name, proc in all_bkg_procs:
            files = resolve_glob(base_path, year, cfg.glob_template, proc)
            if not files:
                logger.warning(
                    "[year %s] Missing files for bkg group=%s proc=%s. Skipping.",
                    year,
                    group_name,
                    proc,
                )
                continue

            plan = None
            extra_cols = []
            if include_variations:
                plan = plan_variations(files[0], physical_training_features, variation_set)
                plans.append(plan)
                extra_cols = list(plan.load_columns)
                logger.info(
                    "[year %s] proc=%s: %d variations, %d extra columns",
                    year,
                    proc,
                    len(plan.variations),
                    len(extra_cols),
                )

            # Chunking bounds the transient, not the final concat (every chunk's
            # frame is retained until the end either way). The augmented column
            # set is 2x (sweep) to 10x (full) wider per file, so the default
            # shrinks when augmentation is on; --files-per-chunk overrides it.
            stitch_cols = ["gjj_mass"] if (stitch_dy and proc.lower().startswith("dy")) else []
            chunk_size = files_per_chunk if files_per_chunk else (25 if include_variations else 50)
            for ichunk, files_chunk in enumerate(chunk_list(files, chunk_size=chunk_size)):
                logger.info(
                    "[year %s] proc=%s chunk %d/%d (nfiles=%d)",
                    year,
                    proc,
                    ichunk + 1,
                    (len(files) - 1) // chunk_size + 1,
                    len(files_chunk),
                )
                events = dak.from_parquet(
                    files_chunk,
                    columns=year_load + cfg.required_columns + extra_cols + stitch_cols + jvm_cols(files_chunk[0], cfg),
                )

                if cfg.required_columns:
                    missing_req = [
                        c for c in cfg.required_columns if c not in events.fields
                    ]
                    if missing_req and (not cfg.allow_missing_columns):
                        raise KeyError(
                            f"[year {year}] Process '{proc}' missing required columns: {missing_req}"
                        )

                df = events_to_dataframe(
                    events=events,
                    keep_cols=year_load + cfg.required_columns + extra_cols,
                    cfg=cfg,
                    process=proc,
                    label_int=cfg.background_label,
                    group=str(group_name).lower(),
                    year=year,
                    variation_rename=(plan.rename if plan else None),
                    stitch_dy_vbf_filter=bool(stitch_cols),
                )
                dfs.append(df)

    if not dfs:
        raise RuntimeError(
            "No dataframes produced. Check base_path/template/process names/cuts."
        )

    df_total = pd.concat(dfs, axis=0, ignore_index=True)
    logger.info("[preprocess] Combined dataframe: N=%d", len(df_total))

    # ---- basic checks / cleaning ----
    if cfg.weight_col not in df_total.columns:
        raise KeyError(
            f"Weight column '{cfg.weight_col}' not found in merged dataframe."
        )

    row_years = df_total.pop("_year").to_numpy()
    if extra_features:
        df_total = df_total.assign(**compute_extra_features(df_total, extra_features, "nominal", year=row_years))
        logger.info("[preprocess] Built %d derived features: %s", len(extra_features), extra_features)
    stored_extra = [f for f in physical_training_features if f in STORED_EXTRA]
    if stored_extra:
        # empty jet sets are None in stage-1; same fill as run_stage2_vbf.add_extra_features
        df_total = df_total.assign(**fill_stored_extra(df_total, stored_extra))

    for f in cfg.training_features:
        if f not in df_total.columns:
            raise KeyError(
                f"Training feature '{f}' missing from merged dataframe. (Check year feature or parquet columns.)"
            )

    logger.info("[preprocess] Running pre_scaling_clean...")
    df_total = pre_scaling_clean(df_total)

    # numeric check AFTER cleaning: missing-jet nulls (njets<2 regions) get their sentinels first
    for f in cfg.training_features:
        non_numeric = pd.to_numeric(df_total[f], errors="coerce").isna().any()
        if non_numeric:
            raise ValueError(f"Non-numeric values found in feature column '{f}'.")

    # ---- systematic-variation columns: complete, clean, and register ----
    variation_columns: List[str] = []
    variation_nominal_of: Dict[str, str] = {}
    canonical_variations: List[str] = []
    degenerate: Dict[str, Dict[str, Any]] = {}
    if include_variations:
        if not plans:
            raise RuntimeError(
                "--include-systematic-variations was requested but no input produced a "
                "variation plan. Refusing to write nominal-only folds under an "
                "augmented tag."
            )
        canonical_sets = {tuple(sorted(set(p.canonical))) for p in plans}
        if len(canonical_sets) != 1:
            raise RuntimeError(
                "Inputs disagree on the canonical variation set; refusing to build a "
                f"ragged variation axis. Distinct sets: {canonical_sets}"
            )
        canonical_variations = sorted(set(plans[0].canonical))
        df_total, variation_columns, variation_nominal_of = _fill_missing_variation_columns(
            df_total, plans
        )
        logger.info(
            "[preprocess] %d canonical variations, %d augmented columns",
            len(canonical_variations),
            len(variation_columns),
        )
        logger.info("[preprocess] Running pre_scaling_clean on varied columns...")
        df_total = _clean_variation_columns(
            df_total,
            canonical_variations,
            physical_training_features,
            variation_nominal_of,
        )

        degenerate = find_degenerate_variation_columns(
            df_total, variation_columns, variation_nominal_of
        )
        if degenerate:
            logger.warning(
                "[variations] %d varied column(s) are effectively a CONSTANT sentinel "
                "(>=%.1f%% of entries on one value) while their nominal counterpart is "
                "not -- almost certainly unfilled Stage-1 branches, not physical "
                "shifts: %s",
                len(degenerate),
                100.0 * DEGENERATE_MODAL_SHARE,
                sorted(degenerate),
            )
            logger.warning(
                "[variations] Keeping them, to match what Stage-2 feeds its DNN at "
                "inference. A feature whose varied branches are a sentinel should be "
                "dropped from the config's training features instead -- that is what "
                "the no-QvG configs do."
            )

    # Save training feature list
    save_feature_list(out_dir, cfg.training_features)

    # ---- scaling plan ----
    do_not_scale_features = set(cfg.do_not_scale_features)
    scale_features = [f for f in cfg.training_features if f not in do_not_scale_features]
    passthrough_features = [f for f in cfg.training_features if f in do_not_scale_features]

    logger.info(
        "[preprocess] Scaling %d features, passing through %d features",
        len(scale_features),
        len(passthrough_features),
    )
    logger.debug("[preprocess] scale_features: %s", scale_features)
    logger.debug("[preprocess] passthrough_features: %s", passthrough_features)
    final_features = scale_features + passthrough_features

    # ---- folds ----
    n_folds = int(cfg.n_folds)
    if n_folds < 2:
        raise ValueError("n_folds must be >= 2")

    fold_ids = _compute_fold_ids(
        df_total, n_folds=n_folds, seed=cfg.seed, shuffle=cfg.shuffle
    )
    df_total["_fold_id"] = fold_ids

    # ---- write fold parquet outputs ----
    for i in range(n_folds):
        m = df_total["_fold_id"] == i
        n = int(m.sum())
        sw = float(np.abs(df_total.loc[m, cfg.weight_col]).sum())
        logger.info("[fold_id check] fold=%d  N=%d  sum|w|=%.6e", i, n, sw)

        # scheme: train=[i,i+1], val=[i+2], eval=[i+3]
        train_folds = [(i + f) % n_folds for f in (0, 1)]
        val_folds = [(i + 2) % n_folds]
        eval_folds = [(i + 3) % n_folds]

        logger.info("------------------------------------------------------------")
        logger.info(
            "[fold %d] train=%s val=%s eval=%s", i, train_folds, val_folds, eval_folds
        )

        fold_id = df_total["_fold_id"]  # pandas Series

        train_mask = fold_id.isin(train_folds)
        val_mask = fold_id.isin(val_folds)
        eval_mask = fold_id.isin(eval_folds)

        df_train = df_total.loc[train_mask].copy()
        df_val = df_total.loc[val_mask].copy()
        df_eval = df_total.loc[eval_mask].copy()

        # Scaling (weighted) computed on TRAIN only (on scale_features only)
        w_train = df_train[cfg.weight_col].to_numpy(dtype=np.float64, copy=False)
        x_scale_train = df_train[scale_features].to_numpy(dtype=np.float64, copy=False)

        # weighted mean/std
        w_abs = np.abs(w_train)
        wsum = float(np.sum(w_abs))
        if wsum > 0:
            mean = np.sum(w_abs[:, None] * x_scale_train, axis=0) / wsum
        else:
            mean = np.mean(x_scale_train, axis=0)

        std = weighted_std(x_scale_train, w_train)
        std = np.where(std < 1e-6, 1.0, std)

        scale_index = {f: k for k, f in enumerate(scale_features)}

        def _apply_scale(df_in: pd.DataFrame) -> None:
            x = df_in[scale_features].to_numpy(dtype=np.float64, copy=True)
            x = (x - mean) / std
            df_in.loc[:, scale_features] = x.astype(
                np.float32 if cfg.dtype == "float32" else np.float64
            )
            if not variation_columns:
                return
            # Varied features are standardized with the NOMINAL feature's
            # mean/std -- never their own statistics. Re-standardizing a
            # variation with its own moments would absorb the very shift the
            # consistency term is supposed to see, making the adversarial term
            # meaningless.
            for aug in variation_columns:
                feat = variation_nominal_of[aug]
                k = scale_index.get(feat)
                if k is None:
                    continue  # do-not-scale feature: passthrough, as for nominal
                v = df_in[aug].to_numpy(dtype=np.float64, copy=True)
                v = (v - mean[k]) / std[k]
                df_in[aug] = v.astype(
                    np.float32 if cfg.dtype == "float32" else np.float64
                )

        _apply_scale(df_train)
        _apply_scale(df_val)
        _apply_scale(df_eval)

        # stable column order for training
        keep_cols = final_features + [
            "label",
            cfg.weight_col,
            "event",
            "process",
            "process_group",
        ] + variation_columns
        # If you created a year feature, ensure it remains (only if it is in training_features).
        df_train = df_train[keep_cols]
        df_val = df_val[keep_cols]
        df_eval = df_eval[keep_cols]

        scaler_path = save_scaler_npz(
            save_dir=out_dir,
            fold_idx=i,
            scale_features=scale_features,
            mean=mean,
            std=std,
            final_features=final_features,
        )
        logger.info("[fold %d] Saved scaler: %s", i, scaler_path)

        logger.debug("[preprocess] scaling plots enabled: %s", make_plots and HAVE_SCALING_PLOTS)
        if make_plots and HAVE_SCALING_PLOTS:
            try:
                sanity_dir = os.path.join(out_dir, "sanity_feature_plots")
                plot_before_after_scaling(
                    x_scale_train, w_train, mean, std, scale_features, sanity_dir
                )
                plot_scaled_mean_std(
                    df_train[scale_features].to_numpy(),
                    w_train,
                    scale_features,
                    sanity_dir,
                )
                plot_corr_before_after(
                    x_scale_train, df_train[scale_features].to_numpy(), sanity_dir
                )
                plot_scaled_outliers(
                    df_train[scale_features].to_numpy(), scale_features, sanity_dir
                )

                plot_feature_hists_from_fold_dfs(
                    df_train=df_train,
                    df_val=df_val,
                    df_eval=df_eval,
                    features=final_features,   # scaled + passthrough in stable order
                    label_col="label",
                    weight_col=cfg.weight_col,
                    outdir=os.path.join(sanity_dir, "sanity_feature_plots"),
                    fold_idx=i,
                    bins=60,
                    logy=False,  # set True for logy PDFs
                )
                logger.info("[fold %d] Scaling plots done.", i)

            except Exception as exc:
                logger.warning(
                    "[fold %d] Scaling plots failed (continuing): %s", i, str(exc)
                )

        # Write fold parquet files
        df_train.to_parquet(
            os.path.join(out_dir, f"data_df_train_{i}.parquet"), index=False
        )
        df_val.to_parquet(
            os.path.join(out_dir, f"data_df_validation_{i}.parquet"), index=False
        )
        df_eval.to_parquet(
            os.path.join(out_dir, f"data_df_evaluation_{i}.parquet"), index=False
        )

        logger.info(
            "[fold %d] Wrote parquets: train=%d val=%d eval=%d",
            i,
            len(df_train),
            len(df_val),
            len(df_eval),
        )

    # ---- cross-fold feature distribution comparisons ----
    if make_plots and HAVE_SCALING_PLOTS:
        logger.info("------------------------------------------------------------")
        logger.info("[preprocess] Generating cross-fold feature distribution comparisons...")
        sanity_dir = os.path.join(out_dir, "sanity_feature_plots")
        # Compare folds for TRAIN background (most stable)
        plot_feature_hists_compare_folds(
            fold_parquet_dir=out_dir,
            features=final_features,
            label_col="label",
            weight_col=cfg.weight_col,
            outdir=sanity_dir,
            n_folds=cfg.n_folds,
            split="train",
            cls=0,  # 0=bkg
            bins=60,
            logy=False,
        )

        # Compare folds for VAL background
        plot_feature_hists_compare_folds(
            fold_parquet_dir=out_dir,
            features=final_features,
            label_col="label",
            weight_col=cfg.weight_col,
            outdir=sanity_dir,
            n_folds=cfg.n_folds,
            split="validation",
            cls=0,
            bins=60,
            logy=False,
        )

        # Optional: signal overlays too (can be noisy if low stats)
        plot_feature_hists_compare_folds(
            fold_parquet_dir=out_dir,
            features=final_features,
            label_col="label",
            weight_col=cfg.weight_col,
            outdir=sanity_dir,
            n_folds=cfg.n_folds,
            split="train",
            cls=1,  # 1=sig
            bins=60,
            logy=False,
        )

    # ---- manifest for reproducibility ----
    manifest = {
        "pipeline": {
            "preprocessor_version": "v1.1",
            "git_commit": get_git_commit(),
            "git_state": get_git_state(out_dir),
        },
        "base_path": str(base_path),
        "category": cfg.category,
        "region": cfg.region,
        "jj_eta_region": cfg.jj_eta_region,
        "jvm_event_veto": cfg.jvm_event_veto,
        "years": years_list,
        "n_folds": cfg.n_folds,
        "cv": {
            "type": cfg.strategy,
            "shuffle": cfg.shuffle,
            "seed": cfg.seed,
            "n_folds": cfg.n_folds,
        },
        "weight_col": cfg.weight_col,
        "training_features": cfg.training_features,
        "scale_features": scale_features,
        "do_not_scale_features": sorted(list(do_not_scale_features)),
        "systematic_variations": {
            "enabled": bool(include_variations),
            "variation_set": variation_set if include_variations else None,
            # Stage-1 suffixes seen per input, before year-canonicalization.
            "discovered_variations_per_input": (
                sorted({v for p in plans for v in p.variations}) if include_variations else []
            ),
            # The homogeneous per-event variation axis the training sums over.
            "canonical_variations": canonical_variations,
            "n_variations": len(canonical_variations),
            "n_augmented_columns": len(variation_columns),
            # augmented column -> the nominal training feature it varies.
            "column_to_nominal_feature": variation_nominal_of,
            "degenerate_columns": degenerate if include_variations else {},
            "degenerate_modal_share_threshold": DEGENERATE_MODAL_SHARE,
            "scaling": (
                "varied columns standardized with the nominal feature's mean/std"
                if include_variations
                else None
            ),
        },
        "samples": {
            "signal": {
                "label": int(cfg.signal_spec["label"]),
                "processes": cfg.signal_spec.get("processes", []),
                "processes_per_year": cfg.signal_spec.get("processes_per_year", {}),
            },
            "background": {
                "label": int(cfg.background_label),
                "groups": cfg.background_groups_spec,
            },
        },
        "yields": {
            "total": {
                "n_events": int(len(df_total)),
                "sumw": float(df_total[cfg.weight_col].sum()),
            },
            "signal": {
                "n_events": int((df_total["label"] == 1).sum()),
                "sumw": float(
                    df_total.loc[df_total["label"] == 1, cfg.weight_col].sum()
                ),
            },
            "background": {
                "n_events": int((df_total["label"] == 0).sum()),
                "sumw": float(
                    df_total.loc[df_total["label"] == 0, cfg.weight_col].sum()
                ),
            },
        },
    }

    out_manifest = os.path.join(out_dir, "preprocess_manifest.json")
    with open(out_manifest, "w") as f:
        json.dump(manifest, f, indent=2)
    logger.info("[preprocess] Saved manifest: %s", out_manifest)


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------
def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="DNN preprocessing: cuts -> cleaning -> folds -> scaling -> fold-parquets (multi-year combined)"
    )
    p.add_argument(
        "--config", required=True, help="YAML config file (features/samples/etc.)"
    )

    # base path comes from CLI
    p.add_argument(
        "--base-path",
        required=True,
        help="Base path containing YEAR subdirs (e.g. .../stage1_output).",
    )
    p.add_argument("--tag", required=True, help="Run tag (used under --out-root).")
    p.add_argument(
        "--years",
        required=True,
        help="Comma-separated list of years to process (e.g. '2022preEE,2022postEE,2023BPix').",
    )
    p.add_argument(
        "--out-root", default="dnn/trained_models", help="Output root directory"
    )
    p.add_argument(
        "--no-plots", action="store_true", help="Disable scaling diagnostic plots"
    )
    p.add_argument("--log-level", default="INFO", help="Logging level")

    # quick overrides (without editing YAML)
    p.add_argument(
        "--category", default=None, help="Override analysis.category from YAML"
    )
    # dask_gateway and cluster index for Dask
    p.add_argument(
        "--cluster-index", type=int, default=0, help="Dask cluster index (default: 0)"
    )
    p.add_argument("--use-dask-gateway", action="store_true", help="Use Dask Gateway")
    p.add_argument("--region", default=None, help="Override analysis.region from YAML")

    # opt-in systematic-variation augmentation (for adversarial DNN training)
    p.add_argument(
        "--include-systematic-variations",
        action="store_true",
        help=(
            "For systematic aware DNN training. Additionally write, per training feature, the resolved shape-variation "
            "columns for every discovered up/down variation, plus a manifest entry "
            "listing them. Off by default; the nominal-only output is byte-identical "
            "to before when this is not passed."
        ),
    )
    p.add_argument(
        "--variation-set",
        default="full",
        choices=list(VARIATION_SETS),
        help=(
            "Which variations to write when --include-systematic-variations is on. "
            "'sweep' = JEC Total + mu_roccor, up/down (4 variations); "
            "'full' = every discovered shape variation (26 per event for Run 2)."
        ),
    )
    p.add_argument(
        "--files-per-chunk",
        type=int,
        default=0,
        help=(
            "Stage-1 files read per background chunk. 0 (default) picks 50 for "
            "nominal-only and 25 when --include-systematic-variations is on. Lower "
            "this if Dask workers die, rather than raising worker_memory."
        ),
    )
    p.add_argument(
        "--jj-eta-region",
        default=None,
        help=(
            "Override analysis.jj_eta_region from YAML. 'all' or one of "
            "modules.selection.PAIR_JJ_ETA_REGIONS (e.g. jj_both_central, "
            "jj_non_central, jj_both_he, ...); invalid values raise ValueError "
            "inside applyRegionCatCuts."
        ),
    )
    p.add_argument(
        "--jvm-event-veto",
        action="store_true",
        help=(
            "Drop events with a jet in a jet-veto-map region (Run 3, jet-mode stage-1; "
            "modules/selection.py). 'JVMEventVeto' must be in --tag."
        ),
    )
    p.add_argument(
        "--force",
        action="store_true",
        help=(
            "Re-run preprocessing even if the target output directory already has a "
            "complete result"
        ),
    )
    return p


def main() -> None:
    args = build_argparser().parse_args()
    logger.setLevel(args.log_level)

    cfg = load_config(args.config)
    if args.category is not None:
        object.__setattr__(
            cfg, "category", str(args.category)
        )  # pylint: disable=protected-access
    if args.region is not None:
        object.__setattr__(
            cfg, "region", str(args.region)
        )  # pylint: disable=protected-access
    if args.jj_eta_region is not None:
        object.__setattr__(
            cfg, "jj_eta_region", str(args.jj_eta_region)
        )  # pylint: disable=protected-access

    check_jvm_label(args.jvm_event_veto, args.tag)
    object.__setattr__(cfg, "jvm_event_veto", args.jvm_event_veto)

    out_dir = make_output_dir(
        out_root=args.out_root,
        tag=args.tag,
        years=args.years,
        region=cfg.region,
        category=cfg.category,
        jj_eta_region=cfg.jj_eta_region,
    )

    logger.info("[main] Output directory: %s", out_dir)
    logger.info(
        "[main] category=%s region=%s jj_eta_region=%s years=%s",
        cfg.category, cfg.region, cfg.jj_eta_region, args.years,
    )

    # Skip when the output is already complete. With --include-systematic-variations only if it
    # already holds that variation set; nominal-only parquets there hit the refusal below instead.
    if (
        not args.force
        and preprocess_output_is_complete(out_dir, cfg.n_folds)
        and (
            not args.include_systematic_variations
            or _has_variation_set(out_dir, args.variation_set)
        )
    ):
        logger.info(
            "[main] Complete output already found in %s (preprocess_manifest.json + "
            "all %d folds' parquets present) -- skipping preprocessing. Pass --force "
            "to re-run anyway.",
            out_dir,
            cfg.n_folds,
        )
        return

    client = get_dask_client(args.use_dask_gateway, cluster_index=args.cluster_index)
    global _RECONNECT
    _RECONNECT = lambda: get_dask_client(args.use_dask_gateway, cluster_index=args.cluster_index)  # noqa: E731

    if args.include_systematic_variations:
        existing = sorted(Path(out_dir).glob("data_df_train_*.parquet"))
        if existing:
            raise SystemExit(
                f"[main] Refusing to overwrite existing fold parquets in {out_dir}: "
                f"{[p.name for p in existing]}. The variation-augmented output must go "
                "to a NEW --tag."
            )

    preprocess(
        cfg=cfg,
        base_path=args.base_path,
        out_dir=out_dir,
        years=args.years,
        make_plots=(not args.no_plots),
        include_variations=bool(args.include_systematic_variations),
        variation_set=str(args.variation_set),
        files_per_chunk=int(args.files_per_chunk),
    )

    logger.info("[main] Done. Success.")
    close_dask_client()


if __name__ == "__main__":
    main()
