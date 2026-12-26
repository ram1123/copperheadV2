"""Driver-side checks of a stage-1 directory (<year>/f1_0 or compacted) before stage-2, DNN, plots and yields."""
import glob
import os
import re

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
