"""
Weighted histograms for the inter-group Run-3 H->mumu comparison, made from compacted stage-1 output.

One TH1D (Sumw2, weighted events) per sample x mass region x category x variable, named
<sample>__<region>__<category>__<var>, with the bin edges of a group binning JSON. Overflow is merged
into the last bin (binning-JSON rule); underflow is not merged and stays in the underflow bin.
Writes a ROOT file, a JSON file with the same numbers, and a weights table listing the event
weights each sample carries.

Regions (--region-map): ZSB = 70-110, HSB = 110-120 + 130-150, SR = 120-130 GeV (windows from
modules/selection.py). Categories: the cut-based ones of modules.selection.applyRegionCatCuts.
Both require the b-jet veto; VBF = m_jj > 400, |dEta_jj| > 2.5, pT(j1) > 35 GeV; ggF = the rest
(any njets). Data are never filled in SR (blinded).

Samples: the merged processes of the binning JSON (DY, ggH, VBF, VH, ttH, EWKZ, TTbar, Data) plus one
histogram per input dataset (DY_MLL50, DY_MLL105to160, DY_VBFfilter, TTbar_2L2Nu, ...), the latter
without any overlap cut. DY = MLL50 with gen m_jj <= 300 + VBF-filter with gen m_jj > 300 (the stage-2
stitching), except in ZSB where DY = MLL50 alone (the VBF-filter sample covers gen m_ll 105-160 only);
DY_MLL105to160 is an alternative to MLL50 and is not in the DY sum. A stage-1 sample with
no compacted output, or whose compaction is not finished (f1_0 still present), is skipped and listed
under "missing" in the outputs.

--unweighted: the same histograms filled with weight 1 (raw counts), in group_hists_unweighted_<year>.*.
--trees: per-event TTrees, one file per dataset (<trees-dir>/<dataset>.root), one tree per
<dataset>__<region>__<category> (same selection as the histograms; no Data tree in SR), with branches
run, luminosityBlock, event, the binning variables (-999 when the event lacks that jet), njets and the weights
wgt_nominal = wgt_norm * wgt_zpt * wgt_rest: wgt_norm = xsec * kfactor * lumi / sum(genWeight) (per sample),
wgt_zpt = DY Z-pT weight (1 otherwise), wgt_rest = genWeight * pileup * muon ID/iso/trigger SFs (* NNLOPS for ggH);
the existing ntuples do not store those last factors separately. gen_sign = sign(wgt_rest) (= sign(genWeight)).
in_process_sum = 1 if the event enters the merged-process histogram (DY stitching), else 0.

Plots: one .png + .pdf per histogram in <out-dir>/plots/<region>__<category>/<sample>__<var>.*, with an
index.html per folder (PNG shown whole, linked to the PDF). Each plot shows one sample, so Data are never
drawn against MC here (Data/MC plots: plotter/validation_plotter_unified.py).

How to run (worktree root; reads local parquet only, no Dask):
    ./run_in_pixi.sh default python scripts/make_group_comparison_hists.py \
        --label <stage-1 label> --year <year> --binning binning.json [--workers N] [--no-zpt]

Example:
    ./run_in_pixi.sh default python scripts/make_group_comparison_hists.py \
        --label Run3_nanoAODv15_FilterJets_Dec14_UsingBaseline_NoSyst --year 2024 \
        --binning binning.json --workers 16
    # -> validation/group_comparison/Run3_nanoAODv15_FilterJets_Dec14_UsingBaseline_NoSyst/2024/
    # quick test: add --max-files 2 --out-dir validation/group_comparison/test_max2files
    # plots only, redrawn from the JSON written by an earlier run (no parquet read); add --plot-log for log-y too
    ./run_in_pixi.sh default python scripts/make_group_comparison_hists.py \
        --label Run3_nanoAODv15_FilterJets_Dec14_UsingBaseline_NoSyst --year 2024 --binning binning.json --plots-only
    # unweighted histograms + per-event trees with the weights as branches (trees: several GB)
    ./run_in_pixi.sh default python scripts/make_group_comparison_hists.py \
        --label Run3_nanoAODv15_FilterJets_Dec14_UsingBaseline_NoSyst --year 2024 --binning binning.json \
        --unweighted --trees --workers 16
"""

import argparse
import datetime
import glob
import hashlib
import json
import os
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path
from zoneinfo import ZoneInfo

import awkward as ak
import hist
import numpy as np
import pyarrow.parquet as pq
import uproot
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from modules import selection  # noqa: E402
from modules.get_sample_info import get_sample_info, get_total_lumi  # noqa: E402

DEFAULT_NTUPLE_BASE = f"/work/projects/hmm/{os.environ.get('USER', 'shar1172')}/hmm_ntuples/copperheadV1clean"
DEFAULT_DATASET_YAML = "configs/datasets/dataset_nanoAODv15_run3.yaml"
SF_FILELIST = REPO_ROOT / "configs" / "parameters" / "SF_filelist.yaml"

# output sample -> (merged process or None, stage-1 sample names); "DATA" is expanded from the dataset YAML
COMPONENTS = {
    "ggH": ("ggH", ["ggh_amcatnlo"]),
    "VBF": ("VBF", ["vbf_powheg"]),
    "DY_MLL50": ("DY", ["dyTo2Mu_M-50_aMCatNLO"]),
    "DY_VBFfilter": ("DY", ["dy_VBF_filter"]),
    "DY_MLL105to160": (None, ["dyTo2Mu_M-105To160"]),
    "EWKZ": ("EWKZ", ["ewk_mmjj_mll_105_160_mjj120"]),
    "TTbar_2L2Nu": ("TTbar", ["ttjets_dl"]),
    "TTbar_LNu2Q": ("TTbar", ["ttjets_sl"]),
    "TTbar_4Q": ("TTbar", ["ttjets_fh"]),
    "VH_WplusH": ("VH", ["wph_powheg"]),
    "VH_WminusH": ("VH", ["wmh_powheg"]),
    "VH_ZH": ("VH", ["zh_powheg"]),
    "ttH": ("ttH", ["tth_powheg"]),
    "Data": ("Data", ["DATA"]),
}
# DY datasets that enter the DY sum with the gen-m_jj overlap cut (selection._dy_vbf_filter_mask)
STITCHED_COMPONENTS = {"DY_MLL50", "DY_VBFfilter"}
# The VBF-filter sample only covers gen m_ll 105-160: in a region reaching outside it (ZSB) the stitching
# would drop MLL50's gen m_jj > 300 events with nothing replacing them, so there DY = DY_MLL50 alone.
STITCH_MLL_RANGE = (105.0, 160.0)

DEFAULT_REGION_MAP = {"ZSB": "z-peak", "HSB": "h-sidebands-110-120-130-150", "SR": "h-peak-120-130"}
DEFAULT_CATEGORY_MAP = {"ggF": "ggh", "VBF": "vbf"}
BLINDED_DATA_REGIONS = {"SR"}

# binning-JSON variable -> stage-1 column (jet columns carry the JES/JER variation suffix)
VAR_COLUMNS = {
    "mu1_pt": "mu1_pt", "mu2_pt": "mu2_pt", "mu1_eta": "mu1_eta", "mu2_eta": "mu2_eta",
    "mll": "dimuon_mass", "ptll": "dimuon_pt", "etall": "dimuon_eta",
    "jet1_pt": "jet1_pt_nominal", "jet2_pt": "jet2_pt_nominal",
    "jet1_eta": "jet1_eta_nominal", "jet2_eta": "jet2_eta_nominal",
    "jet1_phi": "jet1_phi_nominal", "jet2_phi": "jet2_phi_nominal",
    "mjj": "jj_mass_nominal", "ptjj": "jj_pt_nominal", "etajj": "jj_eta_nominal",
}
# read by applyRegionCatCuts (category / b-veto / VBF tag / DY stitching)
SELECTION_COLUMNS = [
    "dimuon_mass", "njets_nominal", "nBtagLoose_nominal", "nBtagMedium_nominal",
    "jj_mass_nominal", "jj_dEta_nominal", "jet1_pt_nominal",
]
WEIGHT_COLUMNS = ["wgt_nominal", "fraction", "separate_wgt_zpt", "gjj_mass"]
TREE_ID_COLUMNS = ["run", "luminosityBlock", "event"]
DEFAULT_PRESTAGE = "prestage_output/processor_samples_{year}_NanoAODv15_LumiSplit.json"
TREE_MISSING = -999.0
# factors that are not in wgt_rest (their own branches, or not a weight)
NOT_IN_REST = {"1/sum(genWeight)", "xs * lumi", "DY pT(ll) (Z-pT) reweighting", "not applied"}


def tree_branch_types(var_names):
    types = {"run": np.uint32, "luminosityBlock": np.uint32, "event": np.uint64}
    types.update({v: np.float32 for v in var_names})
    types.update({"njets": np.int32, "wgt_nominal": np.float64, "wgt_norm": np.float64, "wgt_zpt": np.float64,
                  "wgt_rest": np.float64, "gen_sign": np.int8, "in_process_sum": np.int8})
    return types


def _now_eastern():
    return datetime.datetime.now(ZoneInfo("America/New_York")).strftime("%Y-%m-%d %H:%M %Z")


def _git_head(path):
    try:
        sha = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
        dirty = subprocess.check_output(["git", "-C", str(path), "status", "--porcelain", "--", "scripts", "modules"], text=True)
        return sha + ("+dirty(scripts/modules)" if dirty.strip() else "")
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def _parse_map(text, default):
    if not text:
        return dict(default)
    out = {}
    for item in text.split(","):
        key, _, val = item.partition("=")
        if not key or not val:
            raise ValueError(f"bad map entry '{item}' (want NAME=value,NAME=value)")
        out[key.strip()] = val.strip()
    return out


def bin_values(values, weights, edges):
    """(sumw, sumw2, entries) in flow layout [underflow, bins..., overflow]; overflow merged into the last bin."""
    nb = len(edges) - 1
    idx = np.searchsorted(edges, values, side="right") - 1  # -1 underflow, nb overflow (x == high included)
    idx = np.where(idx >= nb, nb - 1, idx) + 1
    sumw = np.bincount(idx, weights=weights, minlength=nb + 2)
    sumw2 = np.bincount(idx, weights=weights * weights, minlength=nb + 2)
    entries = np.bincount(idx, minlength=nb + 2).astype(np.float64)
    return np.stack([sumw, sumw2, entries])


def tree_arrays(sel, task, reg_name):
    """Branch arrays of one (region, category) selection for the per-event trees."""
    arrs = {c: ak.to_numpy(sel[c]).astype(t) for c, t in
            (("run", np.uint32), ("luminosityBlock", np.uint32), ("event", np.uint64))}
    for var, spec in task["var_specs"].items():
        arrs[var] = ak.to_numpy(ak.fill_none(sel[spec["column"]], TREE_MISSING)).astype(np.float32)
    arrs["njets"] = ak.to_numpy(ak.fill_none(sel["njets_nominal"], 0)).astype(np.int32)
    wn = ak.to_numpy(ak.fill_none(sel["wgt_nominal"], 0.0)).astype(np.float64)
    ones = np.ones(len(wn))
    if task["is_data"]:
        norm, zpt, rest = ones, ones, wn
    else:
        norm = ones * task["wgt_norm"]
        zpt = ak.to_numpy(sel["separate_wgt_zpt"]).astype(np.float64) if "separate_wgt_zpt" in sel.fields else ones
        rest = np.divide(wn, norm * zpt, out=np.zeros_like(wn), where=(norm * zpt) != 0)
    comp = task["component"]
    if comp in STITCHED_COMPONENTS:
        if reg_name in task["stitchable"]:
            flag = ak.to_numpy(ak.fill_none(sel["__stitch"], False))
        else:  # outside the filter sample's m_ll range the DY sum is MLL50 alone
            flag = ones.astype(bool) if comp == "DY_MLL50" else ~ones.astype(bool)
    else:
        flag = ones.astype(bool) if COMPONENTS[comp][0] is not None else ~ones.astype(bool)
    arrs.update({"wgt_nominal": wn, "wgt_norm": norm, "wgt_zpt": zpt, "wgt_rest": rest,
                 "gen_sign": np.sign(rest).astype(np.int8), "in_process_sum": flag.astype(np.int8)})
    return arrs


def fill_file(task):
    """Histogram one parquet file: {(variant, region, category, var): array[3, nb+2]}, plus tree arrays if asked."""
    events = ak.from_parquet(task["path"], columns=task["columns"])
    if task["trees"] and task["component"] in STITCHED_COMPONENTS:
        events["__stitch"] = selection._dy_vbf_filter_mask(events, task["sample"], task["year"])
    out, trees = {}, {}
    for variant in task["variants"]:
        for reg_name, reg_key in task["region_map"].items():
            if task["is_data"] and reg_name in BLINDED_DATA_REGIONS:
                continue
            for cat_name, cat_key in task["category_map"].items():
                sel = selection.applyRegionCatCuts(
                    events, cat_key, reg_key, task["sample"], "nominal",
                    do_vbf_filter_study=(variant == "stitched"), year=task["year"],
                )
                w = ak.to_numpy(ak.fill_none(sel["wgt_nominal"], 0.0)).astype(np.float64)
                if task["is_data"]:
                    # same convention as plotter/validation_plotter_unified.py
                    w = w / ak.to_numpy(sel["fraction"]).astype(np.float64)
                elif task["no_zpt"] and "separate_wgt_zpt" in sel.fields:
                    w = w / ak.to_numpy(sel["separate_wgt_zpt"]).astype(np.float64)
                if task["unweighted"]:
                    w = np.ones_like(w)
                if task["trees"] and variant == "raw":
                    trees[(reg_name, cat_name)] = tree_arrays(sel, task, reg_name)
                for var, spec in task["var_specs"].items():
                    v = ak.to_numpy(ak.fill_none(sel[spec["column"]], np.nan)).astype(np.float64)
                    ok = np.isfinite(v)  # jet variables are None when the event has fewer jets
                    out[(variant, reg_name, cat_name, var)] = bin_values(v[ok], w[ok], spec["edges"])
    return task["component"], task["sample"], out, trees


class TreeWriter:
    """One ROOT file per dataset, one TTree per (region, category); filled as file results arrive."""

    def __init__(self, trees_dir, region_names, category_names, var_names):
        self.dir, self.regions, self.cats = Path(trees_dir), region_names, category_names
        self.types = tree_branch_types(var_names)
        self.files, self.trees, self.entries = {}, {}, defaultdict(int)
        self.dir.mkdir(parents=True, exist_ok=True)

    def add(self, comp, arrays_by_rc):
        if comp not in self.files:
            self.files[comp] = uproot.recreate(self.dir / f"{comp}.root", compression=uproot.ZLIB(1))
            for reg in self.regions:
                for cat in self.cats:
                    if comp == "Data" and reg in BLINDED_DATA_REGIONS:
                        continue
                    name = f"{comp}__{reg}__{cat}"
                    self.trees[name] = self.files[comp].mktree(name, self.types, title=name)
        for (reg, cat), arrs in arrays_by_rc.items():
            if len(arrs["event"]):
                name = f"{comp}__{reg}__{cat}"
                self.trees[name].extend({b: arrs[b] for b in self.types})
                self.entries[name] += len(arrs["event"])

    def close(self, meta):
        for comp, fout in self.files.items():
            fout["metadata_json"] = json.dumps(meta)
            fout.close()
        return dict(self.entries)


def find_files(stage1_dir, sample, include_unverified, max_files):
    """(files, reason-if-missing) for one stage-1 sample's compacted parquet."""
    comp_dir = stage1_dir / "compacted" / sample
    files = sorted(glob.glob(str(comp_dir / "0" / "*.parquet")))
    if not files:
        reason = "no compacted output"
        if (stage1_dir / "f1_0" / sample).exists():
            reason += " (f1_0 exists: stage-1 done, compaction pending)"
        return [], reason
    if (stage1_dir / "f1_0" / sample).exists() and not include_unverified:
        return [], "f1_0 still present: compaction not finished/verified (use --include-unverified)"
    return (files[:max_files] if max_files else files), None


def _switch(switches, key, year, default=None):
    val = switches.get(key, default)
    if isinstance(val, dict):
        val = val.get(year, val.get(str(year), default))
    return val


def weight_factors(sample, is_data, year, switches, sf_cfg, info, lumi, has_zpt_col):
    """
    Factors in wgt_nominal for one stage-1 sample, following src/copperhead_processor.py
    (Weights block ~L1795-1925, zpt ~L2448-2512) and the switches the production used.
    """
    if is_data:
        return [
            {"weight": "none", "detail": "wgt_nominal = 1 (golden-JSON lumi mask is a selection); divided by the "
             "'fraction' column (1 for full-era processing)"},
        ]
    sel = lambda k: (sf_cfg.get(k) or {}).get(year)  # noqa: E731
    xsec, kfac = info.get("cross_section_pb"), info.get("kfactor_value")
    f = [
        {"weight": "gen weight", "detail": "sign(genWeight)" if "MiNNLO" in sample else
         "full genWeight (MG5_aMC: |w| constant, i.e. the gen sign; POWHEG: as stored)"},
        {"weight": "1/sum(genWeight)", "detail": "sumGenWgts of the NanoAOD files processed for this year (prestage metadata)"},
        {"weight": "xs * lumi", "detail": f"xsec = {xsec} pb x kfactor {kfac} (source: {info.get('cross_section_source')}); "
         f"lumi = {lumi} pb^-1"},
    ]
    if _switch(switches, "do_pu_wgt", year):
        f.append({"weight": "pileup", "detail": f"LUM correctionlib, nominal: {sel('pu_file_mc')}"})
    musf = (sf_cfg.get("muSFFileList") or {}).get(year) or {}
    f.append({"weight": "muon ID/iso/trigger SFs", "detail": (
        f"MUO correctionlib {musf.get('json_file')}: {musf.get('id')} x {musf.get('iso')} x {musf.get('trig')} "
        f"(below the medium/tight pT split: {musf.get('id_lowpt')} x {musf.get('iso_lowpt')} x {musf.get('trig_lowpt')}); "
        "trigger SF combined for either muon firing")})
    if _switch(switches, "do_nnlops", year) and "ggh" in sample:
        mode = "mcatnlo" if "amc" in sample else "powheg"
        f.append({"weight": "NNLOPS (ggH)", "detail": f"{sel('nnlops_file')} in '{mode}' mode (Higgs pT, njets30)"})
    if _switch(switches, "do_zpt", year) and "dy" in sample:
        key = "new_zpt_weights_file_MiNNLO" if "MiNNLO" in sample else "new_zpt_weights_file_aMCatNLO"
        f.append({"weight": "DY pT(ll) (Z-pT) reweighting", "detail": (
            f"reco-njets 3-region fit, {sel(key)}; separate_wgt_zpt column present: {has_zpt_col}")})
    if _switch(switches, "do_l1prefiring_wgts", year):
        f.append({"weight": "L1 prefiring", "detail": "L1PreFiringWeight.Nom if the branch exists"})
    for key, name in (("apply_jet_PUID_wgt", "jet PU-ID SF"), ("do_qgl_wgt", "QGL weight"), ("do_btag_wgt", "b-tag SF")):
        if _switch(switches, key, year):
            f.append({"weight": name, "detail": f"switch {key} on"})
    f.append({"weight": "not applied", "detail": (
        "no NNLO/k-factor beyond the xsec (kfactor above); no L1 prefiring, jet PU-ID, QGL or b-tag SFs unless listed; "
        "LHE scale, PDF, THU and parton-shower weights are variations only (nominal = 1)")})
    return f


def load_stage1_switches(stage1_dir):
    files = sorted(stage1_dir.glob("switches_used_*.yaml"))
    if not files:
        raise FileNotFoundError(f"no switches_used_*.yaml in {stage1_dir}")
    loaded = [yaml.safe_load(open(p))["switches"] for p in files]
    differ = [str(p.name) for p, s in zip(files, loaded) if s != loaded[-1]]
    return loaded[-1], [p.name for p in files], differ


def write_outputs(out_dir, year, hists, meta, binning, write_root, write_json, unweighted=False):
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"group_hists_unweighted_{year}" if unweighted else f"group_hists_{year}"
    if write_json:
        jout = {"metadata": meta, "histograms": {}}
        for name, (arr, var, edges) in hists.items():
            nb = len(edges) - 1
            jout["histograms"][name] = {
                "variable": var, "label": binning["variables"][var].get("label", var), "edges": list(map(float, edges)),
                "sumw": arr[0, 1:nb + 1].tolist(), "sumw2": arr[1, 1:nb + 1].tolist(), "entries": arr[2, 1:nb + 1].tolist(),
                "underflow": {"sumw": float(arr[0, 0]), "sumw2": float(arr[1, 0]), "entries": float(arr[2, 0])},
                "integral_in_range": float(arr[0, 1:nb + 1].sum()),
            }
        with open(out_dir / f"{tag}.json", "w") as fh:
            json.dump(jout, fh, indent=1)
    if write_root:
        with uproot.recreate(out_dir / f"{tag}.root") as fout:
            for name, (arr, var, edges) in hists.items():
                xlabel = binning["variables"][var].get("label", var)
                h = hist.Hist(hist.axis.Variable(edges, name=var, label=xlabel),
                              storage=hist.storage.Weight(), name=name, label=name)
                view = h.view(flow=True)
                view.value[...] = arr[0]
                view.variance[...] = arr[1]
                fout[name] = h
            fout["metadata_json"] = json.dumps(meta)
    with open(out_dir / (f"weights_unweighted_{year}.md" if unweighted else f"weights_{year}.md"), "w") as fh:
        fh.write(f"# Event weights per sample ({year}, {meta['label']})\n\n")
        if unweighted:
            fh.write(f"Histograms in {tag}.* are UNWEIGHTED (raw counts). The weights below are those of "
                     "stage-1 `wgt_nominal`, stored per event in the trees as wgt_nominal = wgt_norm * wgt_zpt * wgt_rest. ")
        else:
            fh.write(f"Weight = stage-1 `wgt_nominal`{' / separate_wgt_zpt (--no-zpt)' if meta['no_zpt'] else ''}. ")
        fh.write("Switches: " + ", ".join(meta["switches_files"]) + "\n\n")
        for comp, entry in meta["samples"].items():
            for s in entry["stage1_samples"]:
                fh.write(f"## {comp}: {s['name']}  ({'MISSING: ' + s['missing'] if s.get('missing') else str(s['n_files']) + ' files'})\n\n")
                for w in s.get("weights", []):
                    fh.write(f"- **{w['weight']}**: {w['detail']}\n")
                if "wgt_norm" in s:
                    fh.write(f"- tree branches: wgt_norm = {s['wgt_norm']:.6g} (sumGenWgts {s['sumGenWgts']:.6g}); "
                             f"wgt_rest = {' x '.join(s['wgt_rest_factors'])}\n")
                fh.write("\n")
    return out_dir / f"{tag}.root", out_dir / f"{tag}.json"


def specs_from_hists(hists, binning):
    """Plot inputs from the in-memory histograms: name -> (edges, sumw, sumw2, underflow sumw, x label)."""
    out = {}
    for name, (arr, var, edges) in hists.items():
        nb = len(edges) - 1
        out[name] = (list(map(float, edges)), arr[0, 1:nb + 1], arr[1, 1:nb + 1], float(arr[0, 0]),
                     binning["variables"][var].get("label", var))
    return out


def specs_from_json(path):
    j = json.load(open(path))
    out = {name: (h["edges"], np.asarray(h["sumw"]), np.asarray(h["sumw2"]), h["underflow"]["sumw"], h["label"])
           for name, h in j["histograms"].items()}
    return out, j["metadata"]


def _plot_one(task):
    """Draw one histogram (step + sqrt(sumw2) errors; Data as points) to every requested format."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import mplhep as hep

    plt.style.use(hep.style.CMS)
    name, (edges, sumw, sumw2, under, xlabel), base, formats, log, lumi_fb, status, region_text = task
    sample, region, category, _ = name.split("__")
    is_data = sample == "Data"
    sumw, err = np.asarray(sumw, dtype=float), np.sqrt(np.clip(np.asarray(sumw2, dtype=float), 0, None))
    written = []
    for logy in ([False, True] if log else [False]):
        if logy and not np.any(sumw > 0):
            continue
        fig, ax = plt.subplots(figsize=(10, 8))
        if is_data:
            centers = 0.5 * (np.asarray(edges[1:]) + np.asarray(edges[:-1]))
            ax.errorbar(centers, sumw, yerr=err, fmt="o", color="black", markersize=4, label=sample)
        else:
            hep.histplot(sumw, edges, yerr=err, ax=ax, histtype="step", color="tab:blue", label=sample)
        ax.set_xlim(edges[0], edges[-1])
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Events / bin")
        if logy:
            ax.set_yscale("log")
            ax.set_ylim(bottom=max(sumw[sumw > 0].min() * 0.5, 1e-6))
        else:
            ax.set_ylim(bottom=0)
        note = [f"{region}: {region_text}", f"category {category}", f"integral {sumw.sum():.4g} (overflow in last bin)"]
        if under:
            note.append(f"underflow {under:.4g} (not drawn)")
        ax.legend(title="\n".join(note), title_fontsize=13, fontsize=15, loc="upper right")
        try:  # mplhep >= 1.0 renamed label= to text=
            hep.cms.label(text=status, data=is_data, lumi=lumi_fb, com=13.6, ax=ax, fontsize=18)
        except TypeError:
            hep.cms.label(label=status, data=is_data, lumi=lumi_fb, com=13.6, ax=ax, fontsize=18)
        for fmt in formats:
            out = f"{base}{'_log' if logy else ''}.{fmt}"
            fig.savefig(out, bbox_inches="tight")
            written.append(out)
        plt.close(fig)
    return written


def _write_index(folder, formats):
    """index.html showing every PNG whole (scaled, linked to the PDF when there is one)."""
    pngs = sorted(f for f in os.listdir(folder) if f.endswith(".png"))
    cells = []
    for png in pngs:
        stem = png[:-4]
        target = f"{stem}.pdf" if "pdf" in formats else png
        cells.append(f'<figure><a href="{target}"><img src="{png}" loading="lazy" '
                     f'style="max-width:100%;max-height:85vh;height:auto"></a><figcaption>{stem}</figcaption></figure>')
    with open(os.path.join(folder, "index.html"), "w") as fh:
        fh.write("<!DOCTYPE html><html><head><meta charset='utf-8'><title>" + os.path.basename(folder) + "</title>"
                 "<style>body{font-family:sans-serif}main{display:grid;grid-template-columns:repeat(auto-fill,minmax(420px,1fr));"
                 "gap:12px}figure{margin:0}figcaption{font-size:13px}</style></head><body><h2>" + os.path.basename(folder)
                 + "</h2><main>" + "".join(cells) + "</main></body></html>")


def make_plots(specs, meta, out_dir, formats, log, status, workers):
    lumi_fb = round(meta["lumi_pb"] / 1000.0, 1)
    region_text = {r: " + ".join(f"{lo:g}-{hi:g}" for lo, hi in v["windows_GeV"]) + " GeV" for r, v in meta["regions"].items()}
    tasks = []
    for name, spec in specs.items():
        sample, region, category, var = name.split("__")
        folder = out_dir / "plots" / f"{region}__{category}"
        folder.mkdir(parents=True, exist_ok=True)
        tasks.append((name, spec, str(folder / f"{sample}__{var}"), formats, log, lumi_fb, status, region_text.get(region, "")))
    n_files = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for written in pool.map(_plot_one, tasks, chunksize=8):
            n_files += len(written)
    if "png" in formats:
        for folder in sorted((out_dir / "plots").iterdir()):
            if folder.is_dir():
                _write_index(str(folder), formats)
    print(f"wrote {n_files} plot files for {len(tasks)} histograms under {out_dir / 'plots'}")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--label", required=True, help="stage-1 label, e.g. Run3_nanoAODv15_FilterJets_Dec14_UsingBaseline_NoSyst")
    p.add_argument("--year", required=True)
    p.add_argument("--binning", default="binning.json", help="group binning JSON (variables, regions, categories, samples)")
    p.add_argument("--ntuple-base", default=DEFAULT_NTUPLE_BASE)
    p.add_argument("--stage1-dir", default=None, help="override <ntuple-base>/<label>/stage1_output/<year>")
    p.add_argument("--dataset-yaml", default=DEFAULT_DATASET_YAML, help="cross sections / lumi / data eras")
    p.add_argument("--out-dir", default=None, help="default validation/group_comparison/<label>/<year>")
    p.add_argument("--region-map", default="", help="NAME=selection-region,... (default ZSB=z-peak,"
                   "HSB=h-sidebands-110-120-130-150,SR=h-peak-120-130)")
    p.add_argument("--category-map", default="", help="NAME=selection-category,... (default ggF=ggh,VBF=vbf)")
    p.add_argument("--samples", default="", help="comma list of output samples to make (default: all known)")
    p.add_argument("--format", choices=["root", "json", "both"], default="both")
    p.add_argument("--no-zpt", action="store_true", help="divide the Z-pT weight out of DY (records it in the metadata)")
    p.add_argument("--include-unverified", action="store_true", help="also read samples whose f1_0 still exists")
    p.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 1))
    p.add_argument("--max-files", type=int, default=0, help="test mode: first N files per sample (normalisation wrong)")
    p.add_argument("--plot-formats", nargs="+", default=["png", "pdf"], help="plot file formats")
    p.add_argument("--plot-log", action="store_true", help="also write log-y versions (<name>_log.*)")
    p.add_argument("--no-plots", action="store_true", help="histogram files only")
    p.add_argument("--plots-only", action="store_true", help="redraw the plots from <out-dir>/group_hists_<year>.json")
    p.add_argument("--status", default="Private Work", help="CMS label text")
    p.add_argument("--unweighted", action="store_true", help="fill the histograms with weight 1 (group_hists_unweighted_*); no plots")
    p.add_argument("--trees", action="store_true", help="also write per-event TTrees with the variables and weights")
    p.add_argument("--trees-dir", default=None, help="default <ntuple-base>/<label>/group_comparison/<year>/trees")
    p.add_argument("--prestage", default=DEFAULT_PRESTAGE, help="prestage JSON with the sumGenWgts stage-1 used ({year})")
    args = p.parse_args()

    year = str(args.year)
    binning = json.load(open(args.binning))
    stage1_dir = Path(args.stage1_dir or f"{args.ntuple_base}/{args.label}/stage1_output/{year}")
    out_dir = Path(args.out_dir or REPO_ROOT / "validation" / "group_comparison" / args.label / year)
    if args.plots_only:
        specs, meta = specs_from_json(out_dir / f"group_hists_{year}.json")
        make_plots(specs, meta, out_dir, args.plot_formats, args.plot_log, args.status, args.workers)
        return
    region_map = _parse_map(args.region_map, DEFAULT_REGION_MAP)
    category_map = _parse_map(args.category_map, DEFAULT_CATEGORY_MAP)
    for name in binning.get("regions", []):
        if name not in region_map:
            raise SystemExit(f"binning region '{name}' has no --region-map entry")
    for name in binning.get("categories", []):
        if name not in category_map:
            raise SystemExit(f"binning category '{name}' has no --category-map entry")
    region_map = {k: region_map[k] for k in binning.get("regions", region_map)}
    category_map = {k: category_map[k] for k in binning.get("categories", category_map)}
    bad = [v for v in region_map.values() if v not in selection.VALID_MASS_REGIONS]
    if bad:
        raise SystemExit(f"unknown selection regions {bad}; valid: {selection.VALID_MASS_REGIONS}")
    missing_vars = [v for v in binning["variables"] if v not in VAR_COLUMNS]
    if missing_vars:
        raise SystemExit(f"no stage-1 column known for binning variables {missing_vars}; extend VAR_COLUMNS")
    var_specs = {v: {"column": VAR_COLUMNS[v], "edges": np.asarray(spec["edges"], dtype=np.float64)}
                 for v, spec in binning["variables"].items()}
    for v, spec in var_specs.items():
        if np.any(np.diff(spec["edges"]) <= 0):
            raise SystemExit(f"edges of {v} are not increasing")

    dataset_yaml = str(REPO_ROOT / args.dataset_yaml)
    lumi = get_total_lumi(dataset_yaml, year)
    year_block = yaml.safe_load(open(dataset_yaml))["years"][year]
    data_eras = sorted(k for k, v in (year_block.get("Data") or {}).items() if isinstance(v, dict) and k.startswith("data_"))
    switches, switches_files, switches_differ = load_stage1_switches(stage1_dir)
    if switches_differ:
        print(f"WARNING: switches files differ from the latest one: {switches_differ}")
    sf_cfg = yaml.safe_load(open(SF_FILELIST))

    wanted = [s for s in args.samples.split(",") if s] or list(COMPONENTS)
    unknown = [s for s in wanted if s not in COMPONENTS]
    if unknown:
        raise SystemExit(f"unknown samples {unknown}; known: {list(COMPONENTS)}")

    stitchable = {r for r, key in region_map.items()
                  if all(STITCH_MLL_RANGE[0] <= lo and hi <= STITCH_MLL_RANGE[1]
                         for lo, hi in selection._MASS_REGION_WINDOWS[key])}
    prestage_path = REPO_ROOT / args.prestage.format(year=year)
    prestage = json.load(open(prestage_path)) if args.trees else {}
    trees_dir = Path(args.trees_dir or f"{args.ntuple_base}/{args.label}/group_comparison/{year}/trees")

    tasks, meta_samples = [], {}
    for comp in wanted:
        process, stage1_samples = COMPONENTS[comp]
        names = data_eras if stage1_samples == ["DATA"] else stage1_samples
        entry = {"process": process, "stitched_in_DY": comp in STITCHED_COMPONENTS, "stage1_samples": []}
        for sample in names:
            is_data = sample.startswith("data")
            files, reason = find_files(stage1_dir, sample, args.include_unverified, args.max_files)
            rec = {"name": sample, "n_files": len(files)}
            if reason:
                rec["missing"] = reason
                print(f"MISSING {comp}/{sample}: {reason}")
                entry["stage1_samples"].append(rec)
                continue
            schema = set(pq.read_schema(files[0]).names)
            info = {} if is_data else (get_sample_info(dataset_yaml, sample, year) or {})
            rec["weights"] = weight_factors(sample, is_data, year, switches, sf_cfg, info, lumi, "separate_wgt_zpt" in schema)
            wgt_norm = 1.0
            if not is_data:
                rec["cross_section_pb"], rec["kfactor"] = info.get("cross_section_pb"), info.get("kfactor_value")
                if args.trees:
                    if sample not in prestage:
                        raise SystemExit(f"{sample} not in {prestage_path}: cannot compute wgt_norm")
                    sumw = prestage[sample]["metadata"]["sumGenWgts"]
                    wgt_norm = info["cross_section_pb"] * info["kfactor_value"] * lumi / sumw
                    rec.update({"wgt_norm": wgt_norm, "sumGenWgts": sumw,
                                "wgt_rest_factors": [w["weight"] for w in rec["weights"] if w["weight"] not in NOT_IN_REST]})
            entry["stage1_samples"].append(rec)
            columns = sorted({*SELECTION_COLUMNS, *(s["column"] for s in var_specs.values()),
                              *(c for c in WEIGHT_COLUMNS if c in schema), *(TREE_ID_COLUMNS if args.trees else [])})
            absent = [c for c in columns if c not in schema]
            if absent:
                raise SystemExit(f"{sample}: columns missing in {files[0]}: {absent}")
            variants = ["raw", "stitched"] if comp in STITCHED_COMPONENTS else ["raw"]
            if comp in STITCHED_COMPONENTS and "gjj_mass" not in schema:
                raise SystemExit(f"{sample}: gjj_mass needed for the DY stitching is missing")
            for path in files:
                tasks.append({"path": path, "columns": columns, "component": comp, "sample": sample, "year": year,
                              "is_data": is_data, "variants": variants, "region_map": region_map,
                              "category_map": category_map, "var_specs": var_specs, "no_zpt": args.no_zpt,
                              "unweighted": args.unweighted, "trees": args.trees, "wgt_norm": wgt_norm,
                              "stitchable": stitchable})
        meta_samples[comp] = entry

    print(f"{len(tasks)} files to read from {stage1_dir} with {args.workers} workers")
    acc = defaultdict(lambda: None)  # (component, variant, region, category, var) -> array
    writer = TreeWriter(trees_dir, list(region_map), list(category_map), list(var_specs)) if args.trees else None
    done = 0
    # bounded number of files in flight: each result can hold ~50 MB of tree arrays
    pending, inflight = iter(tasks), set()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for t in [t for _, t in zip(range(2 * args.workers), pending)]:
            inflight.add(pool.submit(fill_file, t))
        while inflight:
            finished, inflight = wait(inflight, return_when=FIRST_COMPLETED)
            for fut in finished:
                comp, _, out, trees = fut.result()
                for (variant, reg, cat, var), arr in out.items():
                    key = (comp, variant, reg, cat, var)
                    acc[key] = arr if acc[key] is None else acc[key] + arr
                if writer is not None:
                    writer.add(comp, trees)
                done += 1
                if done % 50 == 0 or done == len(tasks):
                    print(f"  {done}/{len(tasks)} files")
                nxt = next(pending, None)
                if nxt is not None:
                    inflight.add(pool.submit(fill_file, nxt))
            del finished

    hists = {}
    present = {c for (c, *_rest) in acc}

    def put(name, comp_variants, reg, cat, var):
        arrs = [acc.get((c, v, reg, cat, var)) for c, v in comp_variants]
        arrs = [a for a in arrs if a is not None]
        if arrs:
            hists[f"{name}__{reg}__{cat}__{var}"] = (sum(arrs), var, var_specs[var]["edges"])

    processes = list(dict.fromkeys([*binning.get("samples", []), *(p for p, _ in COMPONENTS.values() if p)]))
    meta_processes = {}
    for reg in region_map:
        for cat in category_map:
            for var in var_specs:
                for comp in wanted:  # per-dataset histograms, no overlap cut
                    if COMPONENTS[comp][0] != comp:
                        put(comp, [(comp, "raw")], reg, cat, var)
                for proc in processes:
                    members = [c for c in wanted if COMPONENTS[c][0] == proc]
                    if reg in stitchable:
                        cv = [(c, "stitched" if c in STITCHED_COMPONENTS else "raw") for c in members]
                    else:
                        cv = [(c, "raw") for c in members if c != "DY_VBFfilter"]
                    put(proc, cv, reg, cat, var)
    for proc in processes:
        members = [c for c in COMPONENTS if COMPONENTS[c][0] == proc]
        meta_processes[proc] = {
            "components": members,
            "present": [c for c in members if c in present],
            "incomplete": [c for c in members if c not in present],
        }

    yields = {}
    for name, (arr, var, _) in hists.items():
        if var == "mll":
            yields[name] = {"sumw_all": float(arr[0].sum()), "entries_all": float(arr[2].sum())}
    meta = {
        "created": _now_eastern(), "label": args.label, "year": year, "stage1_dir": str(stage1_dir),
        "code_commit": _git_head(REPO_ROOT), "stage1_git_info": sorted(p.name for p in stage1_dir.glob("git_info_*.txt")),
        "switches_files": switches_files, "binning_file": str(Path(args.binning).resolve()),
        "binning_sha256": hashlib.sha256(open(args.binning, "rb").read()).hexdigest(),
        "lumi_pb": lumi, "naming": "<sample>__<region>__<category>__<var>",
        "regions": {k: {"selection_region": v, "windows_GeV": selection._MASS_REGION_WINDOWS[v]} for k, v in region_map.items()},
        "categories": {k: v for k, v in category_map.items()},
        "category_definition": "both: b-jet veto (no event with >=2 loose b-jets, or >=1 medium b-jet with njets>=2); "
                               "VBF: m_jj > 400 GeV, |dEta_jj| > 2.5, pT(j1) > 35 GeV; ggF: the rest (any njets)",
        "jets": "jet1/jet2 = the two leading-pT selected jets (stage-1 jet selection); jet/dijet histograms only get "
                "events that have the jet(s)",
        "data_blinding": f"Data not filled in {sorted(BLINDED_DATA_REGIONS)}",
        "overflow": "merged into the last bin; underflow kept in the underflow bin (not merged)",
        "DY_stitching": {
            "regions_stitched": sorted(stitchable),
            "rule": "in regions_stitched: DY = DY_MLL50 (gen m_jj <= 300) + DY_VBFfilter (gen m_jj > 300); in the other "
                    "regions (reaching outside the filter sample's gen m_ll 105-160): DY = DY_MLL50 alone. Per-dataset "
                    "DY_* histograms have no cut; DY_MLL105to160 is never in DY",
        },
        "no_zpt": args.no_zpt, "max_files": args.max_files, "unweighted_histograms": args.unweighted,
        "prestage_for_wgt_norm": str(prestage_path) if args.trees else None,
        "tree_branches": {
            "run/luminosityBlock/event": "event id (not unique alone in some Summer24 samples)",
            "<variables>": f"binning-JSON variables; {TREE_MISSING:g} when the event lacks that jet (see njets)",
            "njets": "number of selected jets",
            "wgt_nominal": "stage-1 total event weight (the weight of the weighted histograms)",
            "wgt_norm": "xsec * kfactor * lumi / sum(genWeight), per sample (1 for Data)",
            "wgt_zpt": "DY Z-pT weight (1 for non-DY and Data)",
            "wgt_rest": "wgt_nominal / (wgt_norm * wgt_zpt) = genWeight * pileup * muon ID/iso/trigger SFs (* NNLOPS for ggH)",
            "gen_sign": "sign(wgt_rest) = sign(genWeight) (pileup and SFs are positive); 0 where wgt_nominal = 0",
            "in_process_sum": "1 if the event enters the merged-process histogram (DY stitching), else 0",
        } if args.trees else None,
        "samples": meta_samples, "processes": meta_processes, "yields_from_mll_incl_flow": yields,
    }
    root_path, json_path = write_outputs(out_dir, year, hists, meta, binning,
                                         args.format in ("root", "both"), args.format in ("json", "both"),
                                         unweighted=args.unweighted)
    if writer is not None:
        entries = writer.close(meta)
        print(f"\nwrote {len(entries)} non-empty trees ({sum(entries.values()):,} events) to {trees_dir}")
    if not args.no_plots and not args.unweighted:
        make_plots(specs_from_hists(hists, binning), meta, out_dir, args.plot_formats, args.plot_log,
                   args.status, args.workers)

    print(f"\nwrote {len(hists)} histograms to {out_dir}")
    print(f"{'sample':16s} " + " ".join(f"{r}/{c:>4s}".rjust(18) for r in region_map for c in category_map))
    for proc in [*processes, *(c for c in wanted if COMPONENTS[c][0] != c)]:
        row = [yields.get(f"{proc}__{r}__{c}__mll", {}).get("sumw_all") for r in region_map for c in category_map]
        if any(v is not None for v in row):
            print(f"{proc:16s} " + " ".join(("-" if v is None else f"{v:.4g}").rjust(18) for v in row))
    missing = [(c, s["name"], s["missing"]) for c, e in meta_samples.items() for s in e["stage1_samples"] if s.get("missing")]
    if missing:
        print("\nMISSING stage-1 samples (not in the histograms):")
        for c, s, r in missing:
            print(f"  {c}: {s}: {r}")
    if args.max_files:
        print(f"\nTEST MODE: only {args.max_files} file(s) per sample were read; yields are not normalised to the full sample")


if __name__ == "__main__":
    main()
