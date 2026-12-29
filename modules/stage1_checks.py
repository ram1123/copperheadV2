"""Driver-side checks of a stage-1 directory (<year>/f1_0 or compacted) before stage-2, DNN, plots and yields."""
import glob
import os
import re
from concurrent.futures import ThreadPoolExecutor

import pyarrow.parquet as pq

from modules.utils import logger

# a sample below this may have no event with a jet in a vetoed region by chance (typical rate: 2-7%)
JVM_MIN_EVENTS = 1000

# DY sample names until 2026-12-24 -> names with the MC generator (scripts/rename_dy_samples.py)
DY_RENAMES = {
    "dyTo2Mu_M-105To160": "dyTo2Mu_M-105To160_aMCatNLO",
    "dy_VBF_filter": "dy_VBF_filter_aMCatNLO",
    "dyTo2L_M-50_incl": "dyTo2L_M-50_incl_aMCatNLO",
    **{f"dyTo{lep}_M-50_{n}j": f"dyTo{lep}_M-50_{n}j_aMCatNLO" for lep in ("2L", "2Mu") for n in "012"},
    **{f"dyTo2Mu_MLL_{m}": f"dyTo2Mu_MLL_{m}_powheg" for m in ("10To50", "50To120", "120To200")},
    **{f"dy_PtZ_{p}": f"dy_PtZ_{p}_aMCatNLO"
       for p in ("0To50", "50To100", "100To250", "250To400", "400To650", "650ToInf")},
}
_OLD_FOLDERS = {**DY_RENAMES, "dy_M-50": "dy_M-50_MiNNLO"}  # NanoAODv9


def _raise_old_names(where, old):
    raise ValueError(
        f"{where} has DY samples with their old names, which would be skipped and leave DY out: "
        + ", ".join(f"{o} -> {_OLD_FOLDERS[o]}" for o in sorted(old))
        + ". Rename them, or remake them, first."
    )


def check_dy_folder_names(stage1_dir):
    """Stop on old DY folder names: a missing sample is only skipped later, so DY would be lost silently."""
    old = [o for o in _OLD_FOLDERS if os.path.isdir(os.path.join(str(stage1_dir), o))]
    if old:
        _raise_old_names(stage1_dir, old)


def check_dy_histogram_names(hist_dir):
    """The same for stage-2 histograms (<sample>[_recoMatchedNJ|_matchedNJ]_hist.pkl) read by stage-3."""
    names = [os.path.basename(p) for p in glob.glob(os.path.join(str(hist_dir), "dy*.pkl"))]
    old = [o for o in _OLD_FOLDERS
           if any(re.match(re.escape(o) + r"_(hist|recoMatched|matched)", n) for n in names)]
    if old:
        _raise_old_names(hist_dir, old)


def _jvm_flag_state(files, flag):
    """True/False if all files have/lack the flag column, None if mixed. Compacted samples are uniform: 1 file read."""
    if os.path.basename(os.path.dirname(os.path.dirname(os.path.dirname(files[0])))) == "compacted":
        files = files[:1]
    with ThreadPoolExecutor(16) as pool:
        states = set(pool.map(lambda path: flag in pq.read_schema(path).names, files))
    return states.pop() if len(states) == 1 else None


def _count_jvm_marked(files, field):
    """(events read, True if one has field == 0) over parquet files; stops at the first such event."""
    n_events = 0
    for path in files:
        if field not in pq.read_schema(path).names:
            return n_events, False
        values = pq.read_table(path, columns=[field])[field].to_numpy()
        n_events += len(values)
        if (values == 0).any():
            return n_events, True
    return n_events, False


def check_jvm_event_veto(sample_dirs):
    """
    Stop if the JVM event veto can't work on one of the samples ({name: directory}). A sample without the flag
    column relies on PuppiMET_sumEt == 0, which only jet-mode stage-1 sets, so it must have at least one such
    event. Each sample is judged on its own: one vetoed sample says nothing about the others.
    """
    from modules.selection import JVM_FALLBACK_FIELD, JVM_FLAG_FIELD

    bad, mixed, n_with_files = [], [], 0
    for name, sample_dir in sorted(sample_dirs.items()):
        files = sorted(glob.glob(os.path.join(str(sample_dir), "**", "*.parquet"), recursive=True))
        if not files:
            continue
        n_with_files += 1
        has_flag = _jvm_flag_state(files, JVM_FLAG_FIELD)
        if has_flag is None:
            mixed.append(name)
        if has_flag is not False:
            continue
        n_events, marked = _count_jvm_marked(files, JVM_FALLBACK_FIELD)
        if marked:
            continue
        if n_events < JVM_MIN_EVENTS and JVM_FALLBACK_FIELD in pq.read_schema(files[0]).names:
            logger.warning(
                f"JVM event veto: {name} has no '{JVM_FLAG_FIELD}' column and none of its {n_events} events has "
                f"{JVM_FALLBACK_FIELD} == 0; too few events to tell whether stage-1 ran in jet mode."
            )
        else:
            bad.append(name)
    if not n_with_files:
        raise ValueError(f"JVM event veto requested, but no parquet file found for {sorted(sample_dirs)}")
    if mixed:
        raise ValueError(
            f"JVM event veto requested, but only some files of {', '.join(mixed)} have '{JVM_FLAG_FIELD}' (stage-1 "
            "resumed after the flag was added). Run the compaction, which fills it, and read the compacted files."
        )
    if bad:
        raise ValueError(
            f"JVM event veto requested, but {len(bad)} sample(s) have neither '{JVM_FLAG_FIELD}' nor an event with "
            f"{JVM_FALLBACK_FIELD} == 0, so nothing would be vetoed in them: {', '.join(bad)}. Their stage-1 was "
            "not run with do_jet_veto_maps_filterJets (or was already run in event mode)."
        )


def check_stage1_dir(stage1_dir, jvm_event_veto=False):
    check_dy_folder_names(stage1_dir)
    if jvm_event_veto:
        samples = glob.glob(os.path.join(str(stage1_dir), "*", ""))
        if not samples:
            raise ValueError(f"JVM event veto requested, but {stage1_dir} has no sample folder")
        check_jvm_event_veto({os.path.basename(os.path.normpath(d)): d for d in samples})
