"""
Stage-1 parquet -> transformer inputs (training and scoring), exactly as b-hive's build_model_inputs at d57c342.
Nominal kinematics only (`<name>_nominal`, else `<name>`), so the score does not move with JES/JER.
"""

import glob
import os

import awkward as ak
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from MVA_training.transformer_binary import config
from MVA_training.transformer_binary.folds import event_folds, year_index
from MVA_training.transformer_binary.model import GLOBAL_FEATURES, OBJECT_FEATURES, OBJECT_IDS, OBJECTS
from modules.selection import JVM_FALLBACK_FIELD, JVM_FIELDS, JVM_FLAG_FIELD, JVM_LABEL_TAG, applyRegionCatCuts
from modules.stage1_checks import check_jvm_event_veto

MUON_MASS = 0.1056583755  # GeV
LOG_FLOOR = 1.0e-12

MODEL_INPUTS = (
    *(f"{obj}_{var}" for obj in ("mu1", "mu2", "dimuon") for var in ("pt", "eta", "phi")),
    *(f"{jet}_{var}" for jet in ("jet1", "jet2") for var in ("pt", "eta", "phi", "mass")),
    "htsoft2", "htsoft5", "MET_pt", "MET_phi", "njets",
)
EVENT_ID = ("run", "luminosityBlock", "event")
SELECTION_INPUTS = ("dimuon_mass", "nBtagLoose", "nBtagMedium", "wgt_nominal")
COLUMN_ALIASES = {"MET_pt": ("PuppiMET_pt",), "MET_phi": ("PuppiMET_phi",)}


def resolve_columns(available, names):
    """Map each canonical name to the stage1 column holding its nominal value."""
    available = set(available)
    resolved = {}
    for name in names:
        candidates = [f"{base}{suffix}" for base in (name, *COLUMN_ALIASES.get(name, ())) for suffix in ("_nominal", "")]
        match = next((c for c in candidates if c in available), None)
        if match is None:
            raise KeyError(f"stage1 has none of {candidates}")
        resolved[name] = match
    return resolved


def sample_files(stage1_root, year, sample, subdir="compacted"):
    files = sorted(glob.glob(os.path.join(stage1_root, year, subdir, sample, "**", "*.parquet"), recursive=True))
    if not files:
        raise FileNotFoundError(f"no parquet under {os.path.join(stage1_root, year, subdir, sample)}")
    return files


def read_columns(files, names):
    """Read canonical `names` from parquet files as a dict of numpy arrays (nulls -> 0; a null JVM flag -> vetoed)."""
    resolved = resolve_columns(pq.read_schema(files[0]).names, names)
    table = pa.concat_tables(pq.read_table(f, columns=list(resolved.values())) for f in files)
    out = {}
    for name, column in resolved.items():
        values = pc.fill_null(table[column].combine_chunks(), name == JVM_FLAG_FIELD or 0)
        out[name] = values.to_numpy(zero_copy_only=False)
    return out


def _log(values):
    return np.log(np.maximum(values, LOG_FLOOR)).astype(np.float32)


def build_inputs(columns, year):
    """
    columns: dict with MODEL_INPUTS (numpy, any numeric dtype)
    returns  global_features (N, 7) float32, year_idx (N,) int64, objects (N, 5, 10) float32
    """
    f32 = {name: np.asarray(columns[name], dtype=np.float32) for name in MODEL_INPUTS}
    bad = {name: int((~np.isfinite(values)).sum()) for name, values in f32.items() if not np.isfinite(values).all()}
    if bad:  # absent objects are nulls -> 0 (read_columns); NaN/inf here means an upstream problem
        raise ValueError(f"{year}: non-finite stage1 inputs (column: events): {bad}")
    n_events = len(f32["mu1_pt"])

    tokens = []
    for obj in OBJECTS:
        pt, eta, phi = f32[f"{obj}_pt"], f32[f"{obj}_eta"], f32[f"{obj}_phi"]
        if obj in ("mu1", "mu2"):
            mass = np.full(n_events, MUON_MASS, dtype=np.float32)
        elif obj == "dimuon":
            mass = np.zeros(n_events, dtype=np.float32)
        else:
            mass = f32[f"{obj}_mass"]
        energy = np.sqrt((pt * np.cosh(eta)) ** 2 + mass**2).astype(np.float32)
        obj_id = np.where(pt == 0.0, 0, OBJECT_IDS[obj]).astype(np.float32)
        tokens.append(np.stack([_log(pt), _log(energy), eta, np.sin(phi), np.cos(phi), obj_id, pt, eta, phi, energy], axis=1))
    objects = np.stack(tokens, axis=1).astype(np.float32)

    met_pt, met_phi = f32["MET_pt"], f32["MET_phi"]
    global_features = np.stack(
        [
            _log(f32["htsoft2"]),
            _log(f32["htsoft5"]),
            _log(met_pt),
            _log(np.abs(met_pt)),  # MET token energy; MET is massless with eta = 0
            np.sin(met_phi),
            np.cos(met_phi),
            f32["njets"],
        ],
        axis=1,
    ).astype(np.float32)

    assert objects.shape[1:] == (len(OBJECTS), len(OBJECT_FEATURES))
    assert global_features.shape[1] == len(GLOBAL_FEATURES)
    if not (np.isfinite(objects).all() and np.isfinite(global_features).all()):
        raise ValueError("non-finite transformer inputs")
    return global_features, np.full(n_events, year_index(year), dtype=np.int64), objects


# part of train.py's data-cache key and run config: change it with training_selection, so old caches/checkpoints are not reused
SELECTION_TAG = "m115-135_btagveto-by-run"


def selection_tag(jvm_event_veto=False):
    """SELECTION_TAG, plus the JVM event veto if it is on (unchanged otherwise: old caches stay valid)."""
    return f"{SELECTION_TAG}_{JVM_LABEL_TAG}" if jvm_event_veto else SELECTION_TAG


def jvm_column(files):
    """The column the JVM event veto reads: the stage-1 flag, else its fallback."""
    return JVM_FLAG_FIELD if JVM_FLAG_FIELD in pq.read_schema(files[0]).names else JVM_FALLBACK_FIELD


def training_selection(columns, year, jvm_event_veto=False):
    """Mask of the analysis bJetVeto category (veto rule of `year`) in 115-135 GeV, wider than the analysis h-peak; any njets."""
    names = ["dimuon_mass", "nBtagLoose", "nBtagMedium", "njets"]
    if jvm_event_veto:
        names += [name for name in JVM_FIELDS if name in columns]
    events = ak.Array({**{name: columns[name] for name in names}, "row": np.arange(len(columns["njets"]))})
    kept = applyRegionCatCuts(events, category="bJetVeto", region_name="h-peak-115-135", process="signal", variation="nominal", year=year,
                              jvm_event_veto=jvm_event_veto)
    mask = np.zeros(len(events), dtype=bool)
    mask[ak.to_numpy(kept["row"])] = True
    return mask


def load_signal(stage1_root, years, subdir="compacted", jvm_event_veto=False):
    """Selected ggH and VBF signal events of `years`, with inputs, label, weight, year and fold."""
    if jvm_event_veto:
        check_jvm_event_veto({f"{year}/{sample}": os.path.join(stage1_root, year, subdir, sample) for year in years
                              for samples in config.signal_samples(year).values() for sample in samples})
    parts = []
    for year in years:
        for class_name, samples in config.signal_samples(year).items():  # the score is the ggH probability
            label = 1.0 if class_name == "ggH" else 0.0
            for sample in samples:
                files = sample_files(stage1_root, year, sample, subdir)
                jvm_columns = (jvm_column(files),) if jvm_event_veto else ()
                columns = read_columns(files, MODEL_INPUTS + EVENT_ID + SELECTION_INPUTS + jvm_columns)
                keep = training_selection(columns, year, jvm_event_veto)
                columns = {name: values[keep] for name, values in columns.items()}
                global_features, year_idx, objects = build_inputs(columns, year)
                parts.append(
                    dict(
                        global_features=global_features,
                        year_idx=year_idx,
                        objects=objects,
                        is_ggH=np.full(len(year_idx), label, dtype=np.float32),
                        abs_weight=np.abs(columns["wgt_nominal"]).astype(np.float64),
                        fold=event_folds(year_idx, sample, columns["run"], columns["luminosityBlock"], columns["event"]),
                        sample=np.full(len(year_idx), sample),
                        **{name: columns[name] for name in EVENT_ID},
                    )
                )
    return {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}
