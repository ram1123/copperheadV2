"""
Prestage: resolve a dataset YAML into processor_samples_<year>_NanoAODv<N>.json (file list, chunk steps,
and per-sample metadata: nGenEvts, sumGenWgts, sumLHEPdfWgts, negGenWgtFrac, psSumwRatio for MC; data_entries for data).
negGenWgtFrac = fraction of events with genWeight < 0, counted from Events/genWeight over all files.
psSumwRatio = whole-sample mean of each PSWeight entry (genWeight-weighted; sign(genWeight) for MiNNLO), which
stage-1 do_ps_wgt divides by; None when the sample has no 4-entry PSWeight (e.g. Herwig7 dummy).

How to run (normally via run_analysis_pipeline.sh -m 0, which builds this command):
    python run_prestage.py -y <year> --yaml <dataset.yaml> --NanoAODv <N> \
        --data <eras> --background <groups> --signal <groups> [--chunksize N]

Example:
    ./run_in_pixi.sh default python run_prestage.py -y 2024 \
        --yaml configs/datasets/dataset_nanoAODv15_run3.yaml --NanoAODv 15 \
        --data C D E F G H I --background DY Top VV EWK VVV --signal Higgs --chunksize 600000
"""
import argparse
import copy
import glob
import json
import multiprocessing
import os
import re
import shutil
import subprocess
import time
import uuid

import awkward as ak
import dask
import numpy as np
import tqdm
import uproot
from coffea.dataset_tools import DataGroupSpec, rucio_utils
from coffea.dataset_tools.preprocess import preprocess
from omegaconf import OmegaConf

from cli.common_argparser import build_common_parser, resolve_dataset_yaml_file
from modules.dask_utils import close_dask_client, get_dask_client
from modules.git_utils import get_git_state
from modules.prestage_json import samples_only, with_run_provenance
from modules.utils import logger
from modules.xrootd_utils import AAA_ERROR_FRAGMENTS, AAA_REDIRECTORS, normalize_paths

# import warnings
# warnings.filterwarnings("error", module="coffea.*")

dask.config.set({'logging.distributed': 'error'})


def _count_events_for_file(fname, n_tries=3):
    # Retry transient XRootD drops per file so one flaky read doesn't fail the whole sample.
    for i in range(n_tries):
        try:
            with uproot.open(f"{fname}:Events") as tree:
                return tree.num_entries
        except Exception as e:
            if i == n_tries - 1 or not any(frag in str(e) for frag in AAA_ERROR_FRAGMENTS):
                raise
            time.sleep(5 * (i + 1))


def _minnlo_genweight_metadata_for_file(args):
    fname, uproot_options, _ = args
    sum_gen_wgts = 0.0
    n_gen_evts = 0
    n_neg = 0
    pdf_sumw = None

    # Sum PDF members with sign(genWeight) to match the MiNNLO normalisation;
    # extreme raw weights in some files distort the Runs-tree LHEPdfSumw ratios.
    # ref: https://cms-talk.web.cern.ch/t/huge-event-weights-in-dy-powhegminnlo/8718/9
    ps_counts, ps_sumw = set(), None
    with uproot.open(f"{fname}:Events", **uproot_options) as tree:
        has_pdf = "LHEPdfWeight" in tree.keys()
        has_ps = "PSWeight" in tree.keys()
        branches = ["genWeight"] + (["LHEPdfWeight"] if has_pdf else []) + (["PSWeight"] if has_ps else [])
        for batch in tree.iterate(branches, step_size="100 MB"):
            signs = np.sign(ak.to_numpy(batch["genWeight"]).astype(np.float64))
            sum_gen_wgts += float(signs.sum())
            n_gen_evts += len(signs)
            n_neg += int((signs < 0).sum())
            if has_ps and len(signs):
                counts = set(np.unique(ak.to_numpy(ak.num(batch["PSWeight"], axis=1))).tolist())
                ps_counts |= counts
                if counts == {PS_N_WEIGHTS}:
                    ps = ak.to_numpy(ak.to_regular(batch["PSWeight"])).astype(np.float64)
                    contribution = (ps * signs[:, None]).sum(axis=0)
                    ps_sumw = contribution if ps_sumw is None else ps_sumw + contribution
            if has_pdf:
                members = ak.to_numpy(
                    ak.to_regular(batch["LHEPdfWeight"])
                ).astype(np.float64)
                contribution = (members * signs[:, None]).sum(axis=0)
                pdf_sumw = (
                    contribution if pdf_sumw is None else pdf_sumw + contribution
                )

    if len(ps_counts) > 1:
        raise ValueError(f"[prestage] {fname}: PSWeight entry counts differ between events: {sorted(ps_counts)}")
    ps = (next(iter(ps_counts), 0), None if ps_sumw is None else ps_sumw.tolist())
    return sum_gen_wgts, n_gen_evts, (None if pdf_sumw is None else pdf_sumw.tolist()), (n_neg, n_gen_evts), ps


def merge_with_existing_json_dict(filename, updates):
    if not os.path.exists(filename):
        return updates

    with open(filename) as file:
        existing = json.load(file)

    if not isinstance(existing, dict):
        raise ValueError(f"Existing output JSON is not a dictionary: {filename}")

    logger.info(
        f"[prestage] merging {len(updates)} updated samples into existing JSON: {filename}"
    )
    existing.update(updates)  # keeps the existing "_provenance" block; with_run_provenance updates it
    return existing


def _pdf_sumw_for_runs_tree(tree, keys):
    """Inclusive sum of genWeight * LHEPdfWeight[k] over the runs in one file.

    The LHEPdfSumw branch title is "Sum of genEventWeight * LHEPdfWeight[i],
    divided by genEventSumw" -- divided by *that run's* genEventSumw -- so each
    run is multiplied back by it before the runs are added. 
    
    Returns a plain list of floats for JSON, or None when the file carries no
    LHE PDF weights; add_pdf_variations is never reached for those samples.
    """
    if "LHEPdfSumw" not in keys:
        return None

    gen_key = "genEventSumw" if "genEventSumw" in keys else "genEventSumw_"
    if gen_key not in keys:
        return None

    pdf_sumw = tree["LHEPdfSumw"].array()
    n_members = np.unique(ak.to_numpy(ak.num(pdf_sumw, axis=1))).tolist()
    if len(n_members) != 1:
        raise ValueError(
            f"[prestage] LHEPdfSumw has inconsistent member counts {n_members} "
            f"across the runs of one file; it was produced with more than one "
            f"PDF set and cannot be summed."
        )
    # Some production blocks have the branch but no LHE weights at all (e.g. one
    # 2022preEE ZZZ file); stage1 gives those events unity PDF members.
    if n_members == [0]:
        logger.warning(
            f"[prestage] {tree.file.file_path} has empty LHEPdfSumw; "
            f"excluding it from the PDF member sums"
        )
        return None

    members = ak.to_numpy(ak.to_regular(pdf_sumw)).astype(np.float64)
    weights = ak.to_numpy(tree[gen_key].array()).astype(np.float64)
    return (members * weights[:, None]).sum(axis=0).tolist()


def _accumulate_pdf_sumw(total, addition):
    """Add one file's per-member sums into the running total across files."""
    if addition is None:
        return total
    if total is None:
        return list(addition)
    if len(total) != len(addition):
        raise ValueError(
            f"[prestage] files of one sample disagree on LHEPdfSumw length "
            f"({len(total)} vs {len(addition)}); they were produced with "
            f"different PDF sets."
        )
    return [a + b for a, b in zip(total, addition)]


PS_N_WEIGHTS = 4  # NanoAOD PSWeight: [0] isr x2, [1] fsr x2, [2] isr x0.5, [3] fsr x0.5


def _ps_sumw_for_runs_tree(tree, keys, gen_key):
    """(PSSumw entry count, per-entry sum of PSSumw * genEventSumw) for one file.

    PSSumw is "Sum of genEventWeight * PSWeight[i], divided by genEventSumw" per run, so each run
    is multiplied back by its genEventSumw, as for LHEPdfSumw. Sums are None unless 4 entries.
    """
    if "PSSumw" not in keys:
        return 0, None
    ps = tree["PSSumw"].array()
    counts = np.unique(ak.to_numpy(ak.num(ps, axis=1))).tolist()
    if len(counts) > 1:
        raise ValueError(f"[prestage] {tree.file.file_path}: PSSumw entry counts differ between runs: {counts}")
    count = counts[0] if counts else 0
    if count != PS_N_WEIGHTS:
        return count, None
    gen = ak.to_numpy(tree[gen_key].array()).astype(np.float64)
    ps = ak.to_numpy(ak.to_regular(ps)).astype(np.float64)
    return PS_N_WEIGHTS, (ps * gen[:, None]).sum(axis=0).tolist()


def _accumulate_ps_sumw(total, addition):
    """Add one file's (entry count, PS sums) into the running (set of counts, sums) of a sample."""
    counts, sumw = total if total is not None else (set(), None)
    count, file_sumw = addition
    counts = counts | {count}
    if file_sumw is not None:
        sumw = list(file_sumw) if sumw is None else [a + b for a, b in zip(sumw, file_sumw)]
    return counts, sumw


def _ps_sumw_ratio(total, sum_gen_wgts, sample_name=""):
    """Whole-sample PSWeight means (psSumwRatio) from the accumulated sums; None when the sample has
    no 4-entry PSWeight (dummy/absent, e.g. Herwig7). Mixed or invalid samples raise."""
    if total is None:
        return None
    counts, sumw = total
    if counts != {PS_N_WEIGHTS}:
        if PS_N_WEIGHTS in counts:
            raise ValueError(f"[prestage] {sample_name}: files mix {PS_N_WEIGHTS}-entry and dummy PSWeight ({sorted(counts)})")
        return None
    ratio = np.asarray(sumw, dtype=np.float64) / sum_gen_wgts if sum_gen_wgts else None
    if ratio is None or not np.all(np.isfinite(ratio)) or np.any(ratio <= 0):
        raise ValueError(f"[prestage] {sample_name}: invalid PS mean weights {ratio}")
    return ratio.tolist()


def _neg_genwgt_count_for_file(fname, uproot_options):
    """(n_negative, n_events) of Events/genWeight; the Runs tree has no sign info."""
    n_neg = 0
    n_evts = 0
    with uproot.open(f"{fname}:Events", **uproot_options) as tree:
        for batch in tree.iterate(["genWeight"], step_size="100 MB"):
            w = ak.to_numpy(batch["genWeight"])
            n_neg += int((w < 0).sum())
            n_evts += len(w)
    return n_neg, n_evts


def _runs_tree_metadata_for_file(args):
    fname, uproot_options, count_neg = args
    with uproot.open(f"{fname}:Runs", **uproot_options) as tree:
        keys = tree.keys()
        if "genEventSumw" in keys:
            sum_gen_wgts = float(ak.sum(tree["genEventSumw"].array()))
            n_gen_evts = int(ak.sum(tree["genEventCount"].array()))
            gen_key = "genEventSumw"
        else:  # nanoAODv6
            sum_gen_wgts = float(ak.sum(tree["genEventSumw_"].array()))
            n_gen_evts = int(ak.sum(tree["genEventCount_"].array()))
            gen_key = "genEventSumw_"
        pdf_sumw = _pdf_sumw_for_runs_tree(tree, keys)
        ps = _ps_sumw_for_runs_tree(tree, keys, gen_key)
    neg = _neg_genwgt_count_for_file(fname, uproot_options) if count_neg else (0, 0)
    return sum_gen_wgts, n_gen_evts, pdf_sumw, neg, ps


def _with_redirector_retries(sample_name: str, kind: str, fn):
    """
    Call fn(host_prefix, attempt) once per redirector in AAA_REDIRECTORS,
    stopping at the first success. Only retries with the next redirector when
    the failure looks like a transient XRootD/TLS issue (AAA_ERROR_FRAGMENTS);
    any other exception, or exhausting all redirectors, propagates.
    """
    for attempt, host_prefix in enumerate(AAA_REDIRECTORS, start=1):
        try:
            return fn(host_prefix, attempt)
        except Exception as e:
            msg = str(e)
            tls_bad = any(frag in msg for frag in AAA_ERROR_FRAGMENTS)
            logger.warning(
                f"[prestage] {kind} {sample_name}: attempt {attempt} failed "
                f"with {host_prefix}: {type(e).__name__}: {e}"
            )
            if tls_bad and attempt < len(AAA_REDIRECTORS):
                logger.warning(f"[prestage] retrying {kind} with next redirector...")
                continue
            # Non-AAA error or no more redirectors
            raise


def runs_tree_metadata_with_redirector(fnames, host_prefix, attempt, uproot_options, count_neg=True):
    """
    Read per-file genEventSumw/genEventCount (or the nanoAODv6 genEventSumw_/
    genEventCount_ names) directly with uproot and sum across files.

    Avoids NanoEventsFactory.from_root, whose default mode="virtual" (as of the
    latest coffea) only accepts a single file via uproot.open() and raises on
    the multi-file dict input a sample's full file list requires.
    """
    sum_gen_wgts = 0.0
    n_gen_evts = 0
    sum_pdf_wgts = None
    ps_total = None
    n_neg, n_neg_den = 0, 0

    normalized_fnames = normalize_paths(fnames, host_prefix)
    if len(normalized_fnames) == 0:
        logger.warning(f"[prestage] Runs-tree attempt {attempt} has no files to read")
        return {
            "sumGenWgts": sum_gen_wgts,
            "nGenEvts": n_gen_evts,
            "sumLHEPdfWgts": sum_pdf_wgts,
            "negGenWgtFrac": None,
            "psSumwRatio": None,
        }

    max_n_workers = 20  # NOTE added as a soft cap for stability. Increase if higher throughput is needed.
    n_workers = min(len(normalized_fnames), multiprocessing.cpu_count(), max_n_workers)

    logger.info(
        f"[prestage] Runs-tree attempt {attempt} reading genEventSumw/genEventCount with {n_workers} workers"
    )
    worker_args = [(fname, uproot_options, count_neg) for fname in normalized_fnames]
    with multiprocessing.Pool(processes=n_workers) as pool:
        for file_sum_gen_wgts, file_n_gen_evts, file_pdf_wgts, (file_neg, file_den), file_ps in pool.imap_unordered(
            _runs_tree_metadata_for_file,
            worker_args,
        ):
            sum_gen_wgts += file_sum_gen_wgts
            n_gen_evts += file_n_gen_evts
            sum_pdf_wgts = _accumulate_pdf_sumw(sum_pdf_wgts, file_pdf_wgts)
            ps_total = _accumulate_ps_sumw(ps_total, file_ps)
            n_neg += file_neg
            n_neg_den += file_den

    logger.info(
        f"[prestage] Runs-tree attempt {attempt} succeeded to read metadata with {host_prefix}"
    )
    return {
        "sumGenWgts": sum_gen_wgts,
        "nGenEvts": n_gen_evts,
        "sumLHEPdfWgts": sum_pdf_wgts,
        "negGenWgtFrac": n_neg / n_neg_den if n_neg_den else None,
        "psSumwRatio": _ps_sumw_ratio(ps_total, sum_gen_wgts, normalized_fnames[0]),
    }


def minnlo_genweight_metadata_with_redirector(fnames, host_prefix, attempt, uproot_options, count_neg=True):
    """
    Read MiNNLO genWeight metadata directly with uproot.

    MiNNLO samples can have spurious genWeight magnitudes, so this keeps only
    the signs while avoiding multi-file NanoEvents input in virtual mode.
    """
    sum_gen_wgts = 0.0
    n_gen_evts = 0
    sum_pdf_wgts = None
    ps_total = None
    n_neg, n_neg_den = 0, 0

    logger.info(f"[prestage] MiNNLO attempt {attempt} using redirector {host_prefix}")
    normalized_fnames = normalize_paths(fnames, host_prefix)
    if len(normalized_fnames) == 0:
        logger.warning(f"[prestage] MiNNLO attempt {attempt} has no files to read")
        return {
            "sumGenWgts": sum_gen_wgts,
            "nGenEvts": n_gen_evts,
            "sumLHEPdfWgts": sum_pdf_wgts,
            "negGenWgtFrac": None,
            "psSumwRatio": None,
        }

    max_n_workers = 20  # NOTE added as a soft cap for stability. Increase if higher throughput is needed.
    n_workers = min(len(normalized_fnames), multiprocessing.cpu_count(), max_n_workers)

    logger.info(
        f"[prestage] MiNNLO attempt {attempt} reading genWeight with {n_workers} workers"
    )
    worker_args = [(fname, uproot_options, count_neg) for fname in normalized_fnames]
    with multiprocessing.Pool(processes=n_workers) as pool:
        for file_sum_gen_wgts, file_n_gen_evts, file_pdf_wgts, (file_neg, file_den), file_ps in pool.imap_unordered(
            _minnlo_genweight_metadata_for_file,
            worker_args,
        ):
            sum_gen_wgts += file_sum_gen_wgts
            n_gen_evts += file_n_gen_evts
            sum_pdf_wgts = _accumulate_pdf_sumw(sum_pdf_wgts, file_pdf_wgts)
            ps_total = _accumulate_ps_sumw(ps_total, file_ps)
            n_neg += file_neg
            n_neg_den += file_den

    logger.info(
        f"[prestage] MiNNLO attempt {attempt} succeeded to read genWeight metadata with {host_prefix}"
    )
    return {
        "sumGenWgts": sum_gen_wgts,
        "nGenEvts": n_gen_evts,
        "sumLHEPdfWgts": sum_pdf_wgts,
        "negGenWgtFrac": n_neg / n_neg_den if n_neg_den else None,
        "psSumwRatio": _ps_sumw_ratio(ps_total, sum_gen_wgts, normalized_fnames[0]),
    }


def preprocess_with_redirectors(
    final_output, step_size: int, align_clusters: bool, skip_bad_files: bool
):
    """
    Run coffea.dataset_tools.preprocess, retrying with different AAA redirectors
    if we hit typical XRootD / LZMA issues.
    """
    sample_label = ", ".join(final_output.keys())

    def _attempt(host_prefix, attempt):
        # Normalize file URLs inside "files" dicts
        norm_final_output = {
            sname: {"files": normalize_paths(sinfo["files"], host_prefix)}
            for sname, sinfo in final_output.items()
        }
        logger.info(
            f"[prestage] preparing files: attempt {attempt} with redirector {host_prefix}"
        )
        # DataGroupSpec input avoids coffea's dict deprecation path; save_form=False skips reading every
        # file's schema (default True since coffea 2026.11), which stage-1's processor.Runner never uses.
        files_available, files_updated = preprocess(
            DataGroupSpec.model_validate(norm_final_output),
            step_size=step_size,
            align_clusters=align_clusters,
            skip_bad_files=skip_bad_files,
            save_form=False,
        )
        return files_available.model_dump(), files_updated.model_dump()

    return _with_redirector_retries(sample_label, "preprocess", _attempt)


def getBadFile(fname):
    try:
        up_file = uproot.open(fname)
        tmp_path = f"/tmp/{uuid.uuid4().hex}.parquet"
        if "Muon_pt" in up_file["Events"].keys():
            # apply parquet tests for lzma error
            ak.to_parquet(up_file["Events"]['Muon_pt'].array(),tmp_path)
            ak.to_parquet(up_file["Events"]['Muon_eta'].array(),tmp_path)
            ak.to_parquet(up_file["Events"]['Muon_phi'].array(),tmp_path)
            ak.to_parquet(up_file["Events"]['Muon_mass'].array(),tmp_path)
            ak.to_parquet(up_file["Events"]['Jet_pt'].array(),tmp_path)
            ak.to_parquet(up_file["Events"]['Jet_eta'].array(),tmp_path)
            ak.to_parquet(up_file["Events"]['Jet_phi'].array(),tmp_path)
            ak.to_parquet(up_file["Events"]['Jet_mass'].array(),tmp_path)
            ak.to_parquet(up_file["Events"]['Electron_pt'].array(),tmp_path)
            ak.to_parquet(up_file["Events"]['Electron_eta'].array(),tmp_path)

            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            return "" # if no problem, return empty string
        else:
            return fname # bad file
    except Exception as e:
        msg = str(e)
        if any(frag in msg for frag in AAA_ERROR_FRAGMENTS):
            # Looks like a transient XRootD/network issue, not file
            # corruption -- don't misclassify it as a bad file and have
            # --skipBadFiles permanently drop a perfectly good file.
            logger.warning(
                f"[prestage] getBadFile: transient error reading {fname}, "
                f"not marking as bad: {type(e).__name__}: {e}"
            )
            return ""
        logger.warning(f"[prestage] getBadFile: {fname} looks bad: {type(e).__name__}: {e}")
        return fname # bad file

# def getBadFileParallelize(filelist, max_workers=60)
#     with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
#         # Submit each file check to the executor
#         results = list(executor.map(getBadFile, filelist))

#     bad_file_l = []
#     for result in results:
#         if result != "":
#             # print(result)
#             bad_file_l.append(result)

#     return bad_file_l

def getBadFileParallelizeDask(filelist):
    """
    We assume that the dask client has already been initialized
    """
    lazy_results = []
    for fname in filelist:
        lazy_result = dask.delayed(getBadFile)(fname)
        lazy_results.append(lazy_result)
    results = dask.compute(*lazy_results)

    bad_file_l = []
    for result in results:
        if result != "":
            # print(result)
            bad_file_l.append(result)
    logger.info(f"[prestage] bad_file_l: {bad_file_l}")
    return bad_file_l

def removeBadFiles(filelist):
    bad_filelist = getBadFileParallelizeDask(filelist)
    clean_filtlist = list(set(filelist) - set(bad_filelist)) # remove bad files from the filelist
    return clean_filtlist, bad_filelist


def getDatasetRootFilesViaDasgoclient(single_dataset_name: str) -> list:
    dasgoclient = shutil.which("dasgoclient")
    if dasgoclient is None:
        raise RuntimeError(
            "dasgoclient is not available, so the fallback file-discovery path cannot run."
        )

    cmd = [
        dasgoclient,
        "--query",
        f"file dataset={single_dataset_name}",
    ]
    logger.warning(
        "[prestage] Falling back to dasgoclient for dataset discovery on %s",
        single_dataset_name,
    )
    result = subprocess.run(
        cmd,
        check=True,
        capture_output=True,
        text=True,
    )

    files = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    if not files:
        raise RuntimeError(
            f"dasgoclient returned no files for dataset {single_dataset_name}"
        )

    # Build explicit ROOT paths ourselves so downstream code does not depend on
    # coffea's failing SITECONF/xrootd site-map parser.
    return normalize_paths(files, AAA_REDIRECTORS[0])

def getDatasetRootFiles(single_dataset_name: str, allowlist_sites: list)-> list:
    # logger.info(f"dataset name: {single_dataset_name}")
    # single_dataset_name = single_dataset_name["path"]
    logger.info(f"dataset name: {single_dataset_name}")
    if single_dataset_name.startswith("/eos"):
        fnames = glob.glob(f"{single_dataset_name}/*.root")
        logger.debug(f"fnames: {fnames}")
        fnames = [fname.replace("/eos/purdue", "root://eos.cms.rcac.purdue.edu/") for fname in fnames] # replace to xrootd bc sometimes eos mounts timeout when reading
    elif single_dataset_name.startswith("/depot") or single_dataset_name.startswith("test"):
        fnames = glob.glob(f"{single_dataset_name}/*.root")
        logger.debug(f"fnames: {fnames}")
    else:
        das_query = single_dataset_name

        # Wrap the whole rucio path (client setup, dataset query, and replica
        # lookup) so any failure in it -- not just the replica lookup -- falls
        # back to dasgoclient instead of crashing the run.
        try:
            rucio_client = rucio_utils.get_rucio_client() # INFO: Why rucio?

            outlist, outtree = rucio_utils.query_dataset(
                das_query,
                client=rucio_client,
                tree=True,
                scope="cms",
            )
            if not outlist:
                raise RuntimeError(f"rucio query_dataset found no match for {das_query}")

            outfiles,outsites,sites_counts =rucio_utils.get_dataset_files_replicas(
                outlist[0],
                allowlist_sites=allowlist_sites,
                mode="full",
                client=rucio_client,
                # partial_allowed=True
            )
            fnames = [file[0] for file in outfiles if file != []]
        except Exception as exc:
            logger.warning(
                "[prestage] Rucio lookup failed for %s with %s: %s",
                single_dataset_name,
                type(exc).__name__,
                exc,
            )
            fnames = getDatasetRootFilesViaDasgoclient(single_dataset_name)

    return fnames

def get_Xcache_filelist(fnames: list):
    new_fnames = []
    logger.debug(f"fnames: {fnames}")
    for fname in fnames:
        root_file = re.findall(r"/store.*", fname)[0]
        x_cache_fname = "root://xcache.cms.rcac.purdue.edu/" + root_file
        new_fnames.append(x_cache_fname)
    # logger.debug(f"new_fnames: {new_fnames}")
    return new_fnames

if __name__ == "__main__":
    parser = build_common_parser()
    parser.add_argument(
    "-ch",
    "--chunksize",
    dest="chunksize",
    default="10000",
    action="store",
    help="chunksize",
    )
    parser.add_argument(
    "--xcache",
    dest="xcache",
    default=False,
    action=argparse.BooleanOptionalAction,
    help="If true, uses xcache root file paths",
    )
    parser.add_argument(
    "--skipBadFiles",
    dest="skipBadFiles",
    default=False,
    action=argparse.BooleanOptionalAction,
    help="If true, uses skips bad files when calling preprocessing",
    )
    parser.add_argument( # temp flag to test the 2 percent data discrepancy in ggH cat between mine and official workspace
    "--run2_rereco",
    dest="run2_rereco",
    default=False,
    action=argparse.BooleanOptionalAction,
    help="If true, uses skips bad files when calling preprocessing",
    )
    parser.add_argument(
        "--prestage_output",
        dest="prestage_output",
        default="./prestage_output",
        action="store",
        help="path to prestage output directory",
    )
    parser.add_argument(
        "--sync",
        dest="sync",
        default=False,
        action=argparse.BooleanOptionalAction,
        help="If true, syncs files before preprocessing",
    )

    args = parser.parse_args()

    time_step = time.time()
    logger.setLevel(args.log_level)
    year = args.year
    args.dataset_yaml_file = resolve_dataset_yaml_file(
        args.dataset_yaml_file, year, args.NanoAODv
    )
    logger.info(f"Using dataset YAML: {args.dataset_yaml_file}")
    logger.info(f"year: {year}")

    if args.fraction is None: # do the normal prestage setup
        total_events = 0

        # Save some metadata
        run_timestamp = time.strftime("%Y%m%d_%H%M%S")
        provenance_rel_dir = os.path.join(
            "_provenance",
            f"{year}_NanoAODv{args.NanoAODv}{'_sync' if args.sync else ''}_{run_timestamp}",
        )
        git_state = get_git_state(os.path.join(args.prestage_output, provenance_rel_dir))
        run_provenance = {
            "timestamp": run_timestamp,
            "commit": git_state["commit"],
            "dirty": git_state["dirty"],
            "diff_file": (
                os.path.join(provenance_rel_dir, git_state["diff_file"])
                if git_state["diff_file"]
                else None
            ),
        }

        client = get_dask_client(args.use_gateway, cluster_index=args.cluster_index)

        big_sample_info = {}
        # load dataset sample paths from yaml files
        datasets = OmegaConf.load(args.dataset_yaml_file)
        logger.debug(f'dataset: {datasets}')
        logger.debug(f'datasets.years: {datasets.years}')
        logger.debug(f'datasets.years.keys(): {datasets.years.keys()}')
        if args.run2_rereco: # temp condition for RERECO data case
            year_node = datasets.years[f"{year}_RERECO"]
        else: # normal
            year_node = datasets.years[f"{year}"]
        new_sample_list = []

        # 1) DATA: allow -data C D ... (matches keys like data_C, data_D)
        if "Data" in year_node:
            data_keys = [k for k in year_node["Data"].keys() if k.lower().startswith("data_")]
            logger.debug(data_keys)
            data_samples = args.data_samples
            logger.info(f"data_samples to read: {data_samples}")
            if len(args.data_samples) > 0:
                for data_letter in args.data_samples:
                    for sample_name in data_keys:
                        if sample_name.lower().endswith(data_letter.lower()):
                            new_sample_list.append(sample_name)
            else:
                logger.warning("No -data letters specified; skipping data.")
        else:
            logger.warning("No 'Data' block found in YAML for this year.")

        # 2) BKG/SIG groups: allow -bkg DY TT EWK VV VVV and -sig ggH VBF
        group_keys = [k for k in year_node.keys() if k != "Data"]
        logger.debug(f"Signal and background MC group keys: {group_keys}")

        def _append_group_samples(requested_names):
            for wanted in requested_names:
                for g in group_keys:
                    if g == wanted:
                        new_sample_list.extend(list(year_node[g].keys()))

        # backgrounds
        if len(args.bkg_samples) > 0:
            _append_group_samples(args.bkg_samples)

        # signals (group names should also be top-level like ggH, VBF if present)
        if len(args.sig_samples) > 0:
            _append_group_samples(args.sig_samples)

        logger.debug(f"Loaded samples (names): {new_sample_list}")

        # --- flatten YAML for just the selected samples into a dict {sample_name: sample_dict} ----
        dataset = {}

        logger.debug(f"new_sample_list: {new_sample_list}")
        for name in new_sample_list:
            # search in Data first
            if "Data" in year_node and name in year_node["Data"]:
                dataset[name] = year_node["Data"][name]
                continue
            # then search in each signal/bkg MC group
            for g in group_keys:
                if name in year_node[g]:
                    # Copy rather than alias year_node[g][name]: it's shared
                    # OmegaConf state, and adding "__group__" below would
                    # otherwise mutate the source YAML tree in place.
                    dataset[name] = copy.deepcopy(year_node[g][name])
                    dataset[name]["__group__"] = g
                    break

        logger.debug(f"Number of selected samples: {len(dataset)}")
        logger.debug(f"Selected sample keys: {list(dataset.keys())}")
        logger.debug(f"Selected sample: {dataset}")
        if not dataset:
            raise RuntimeError("No samples matched your selection. Check -data/-bkg/-sig arguments vs YAML.")

        logger.info(f"Final selected dataset keys: {list(dataset.keys())}")

        for sample_name in tqdm.tqdm(dataset.keys()):
            is_data =  ("data" in sample_name)
            logger.debug(f"Sample Name: {sample_name}")
            logger.debug(f"dataset[sample_name]: {dataset[sample_name]}")
            logger.debug(f"is data?: {is_data}")

            allowlist_sites = ["T2_DE_DESY", "T2_AT_Vienna", "T2_DE_RWTH", "T2_IT_Legnaro",
                                "T2_US_Caltech", "T2_UL_Florida", "T2_US_MIT", "T2_US_Purdue", "T2_US_Wisconsin", "T2_US_Nebraska", "T2_US_Vanderbilt",
                                "T2_BE_UCL", "T2_BR_SPRACE", "T2_EE_Estonia",
                                "T2_ES_CIEMAT", "T2_ES_IFCA", "T2_FR_IPHC", "T2_PL_Swierk",
                                "T2_FR_GRIF", "T2_IN_TIFR", "T2_RU_JINR", "T2_BE_IIHE", "T2_CH_CSCS",
                                ]

            logger.debug(f"allowlist_sites: {allowlist_sites}")

            # print(f"type(dataset_name): {type(dataset_name)}")
            sample_cfg = dataset[sample_name]

            logger.debug(f"sample_name: {sample_name}")
            logger.debug(f"sample_cfg: {sample_cfg}")

            logger.debug(f"type(sample_cfg): {type(sample_cfg)}")

            skip_sample = False
            # extract list of DAS paths or local files
            if OmegaConf.is_dict(sample_cfg) and "datasets" in sample_cfg:
                ds_list = OmegaConf.to_container(sample_cfg["datasets"], resolve=True)
                if "skip_sample" in sample_cfg:
                    skip_sample = sample_cfg["skip_sample"]
                    logger.debug(f"Sample {sample_name} has skip_sample = {skip_sample}")
                    if skip_sample:
                        logger.warning(f"Skipping sample {sample_name} as per skip_sample flag.")
                        continue

            elif OmegaConf.is_list(sample_cfg):
                ds_list = OmegaConf.to_container(sample_cfg, resolve=True)
            elif isinstance(sample_cfg, str):
                ds_list = [sample_cfg]
            else:
                raise ValueError(f"Unexpected sample_cfg type {type(sample_cfg)} for {sample_name}")

            # resolve files
            fnames = []
            das_datasets_used = []  # only the ones actually queried, "None" entries excluded
            for single_dataset_name in ds_list:
                if single_dataset_name is None or single_dataset_name == "None":
                    logger.warning(f"Sample {sample_name} has 'None' dataset; skipping.")
                    continue
                das_datasets_used.append(single_dataset_name)
                fnames += getDatasetRootFiles(single_dataset_name, allowlist_sites)

            if len(fnames) == 0:
                logger.error(f"No files found for sample {sample_name}. Skipping this sample.")
                continue

            n_files_requested = len(fnames)
            bad_files = []
            if args.skipBadFiles: # if we want to skip bad files
                logger.info("Skipping bad files")
                logger.info(f"Number of files before removing bad files: {len(fnames)}")
                fnames, bad_files = removeBadFiles(fnames)
                logger.info(f"Number of files after removing bad files: {len(fnames)}")

            # convert to xcachce paths if requested
            if is_data:
                args.xcache = False # FIXME: force turn off xcache for data. This is temporary solution, until hadded for customnanod is fixed for the data files
            if args.xcache:
                fnames = get_Xcache_filelist(fnames)

            # FIXME: Below search replace is a fix for some of files that has this string (not sure why)
            # if fnames contains `/eos/vbc/experiments/cms` remove it.
            fnames = [f.replace("/eos/vbc/experiments/cms", "") if "/eos/vbc/experiments/cms" in f else f for f in fnames]

            logger.debug(f"sample_name: {sample_name}")
            logger.debug(f"file names: {fnames}")
            logger.debug(f"len(fnames): {len(fnames)}")

            """
            run through each file and collect total number of
            """
            preprocess_metadata = {
                "sumLHEPdfWgts" : None,
                "sumGenWgts" : None,
                "nGenEvts" : None,
                "negGenWgtFrac" : None,
                "psSumwRatio" : None,
                "data_entries" : None,
                "das_datasets" : das_datasets_used,
                "n_files_requested" : n_files_requested,
                "n_files_used" : len(fnames),
                "bad_files" : bad_files,
            }
            if is_data:  # data sample
                def _read_data_entries(host_prefix, attempt):
                    file_input = normalize_paths(fnames, host_prefix)
                    logger.info(
                        f"[prestage] data sample {sample_name}: attempt {attempt} using {host_prefix}"
                    )
                    logger.debug(f"file_input: {file_input}")
                    futures = client.map(_count_events_for_file, file_input)
                    return sum(client.gather(futures))

                data_entries = _with_redirector_retries(sample_name, "data sample", _read_data_entries)
                preprocess_metadata["data_entries"] = data_entries
                total_events += data_entries
                logger.info(f"[prestage] data sample {sample_name}: success, entries = {data_entries}")
            else: # if MC
                def _read_mc_metadata(host_prefix, attempt):
                    if "MiNNLO" in sample_name: # We have spurious gen weight issue. ref: https://cms-talk.web.cern.ch/t/huge-event-weights-in-dy-powhegminnlo/8718/9
                        return minnlo_genweight_metadata_with_redirector(
                            fnames=fnames,
                            host_prefix=host_prefix,
                            attempt=attempt,
                            uproot_options={"timeout": 4 * 2400},
                        )
                    return runs_tree_metadata_with_redirector(
                        fnames=fnames,
                        host_prefix=host_prefix,
                        attempt=attempt,
                        uproot_options={"timeout": 4 * 2400},
                    )

                mc_metadata = _with_redirector_retries(sample_name, "MC sample", _read_mc_metadata)
                preprocess_metadata["sumGenWgts"] = mc_metadata["sumGenWgts"]
                preprocess_metadata["nGenEvts"] = mc_metadata["nGenEvts"]
                preprocess_metadata["sumLHEPdfWgts"] = mc_metadata["sumLHEPdfWgts"]
                preprocess_metadata["negGenWgtFrac"] = mc_metadata["negGenWgtFrac"]
                preprocess_metadata["psSumwRatio"] = mc_metadata["psSumwRatio"]
                logger.info(f"[prestage] MC sample {sample_name}: success")

                total_events += preprocess_metadata["nGenEvts"]

            val = "Events"
            file_dict = {}
            for file in fnames:
                file_dict[file] = val
            final_output = {
                sample_name :{"files" :file_dict}
            }
            step_size = int(args.chunksize)
            files_available, _ = preprocess_with_redirectors(
                final_output,
                step_size=step_size,
                align_clusters=False,
                skip_bad_files=args.skipBadFiles,
            )
            pre_stage_data = files_available

            # add in metadata
            pre_stage_data[sample_name]['metadata'] = preprocess_metadata
            # add in faction -> for later use
            pre_stage_data[sample_name]['metadata']['fraction'] = 1.0
            pre_stage_data[sample_name]['metadata']['original_fraction'] = 1.0
            # if preprocess_metadata["data_entries"] is not None: # Data
            if "data" in sample_name: # data sample
                pre_stage_data[sample_name]['metadata']["is_mc"] = False
            else: # MC
                pre_stage_data[sample_name]['metadata']["is_mc"] = True
            pre_stage_data[sample_name]['metadata']["dataset"] = sample_name
            big_sample_info.update(pre_stage_data)

        # save the sample info
        directory = args.prestage_output
        filename = directory+"/processor_samples_"+year+"_NanoAODv"+str(args.NanoAODv)+".json" # INFO: Hardcoded filename
        if args.sync:
            filename = filename.replace(".json", "_sync.json") # INFO: Hardcoded filename
        if not os.path.exists(directory):
            os.makedirs(directory)
        new_samples = list(big_sample_info)
        big_sample_info = merge_with_existing_json_dict(filename, big_sample_info)
        # run info once per file (top-level "_provenance"), not repeated in every sample's metadata
        big_sample_info = with_run_provenance(big_sample_info, run_provenance, new_samples)
        with open(filename, "w") as file:
            json.dump(big_sample_info, file, indent=2, sort_keys=True)

        close_dask_client()

        elapsed = round(time.time() - time_step, 3)
        logger.info(f"Finished everything in {elapsed} s.")
        logger.info(f"Total Events in files {total_events}.")

    else: # take the pre existing samples.json and prune off files we don't need
        fraction = float(args.fraction)
        directory = args.prestage_output
        sample_path = directory+"/processor_samples_"+year+"_NanoAODv"+str(args.NanoAODv)+".json" # INFO: Hardcoded filename
        with open(sample_path) as file:
            prestage = json.loads(file.read())
        samples = samples_only(prestage)
        new_samples = copy.deepcopy(prestage) # copy old sample (and its "_provenance"), overwrite it later
        if fraction < 1.0: # else, just save the original samples and new samples
            for sample_name, sample in tqdm.tqdm(samples.items()):
                is_data = "data" in sample_name
                tot_N_evnts = sample['metadata']["data_entries"] if is_data else sample['metadata']["nGenEvts"]
                new_N_evnts = int(tot_N_evnts*fraction)
                old_N_evnts = new_samples[sample_name]['metadata']["data_entries"] if is_data else new_samples[sample_name]['metadata']["nGenEvts"]
                if is_data:
                    logger.debug("data!")
                    new_samples[sample_name]['metadata']["data_entries"] = new_N_evnts
                else:
                    new_samples[sample_name]['metadata']["nGenEvts"] = new_N_evnts
                    new_samples[sample_name]['metadata']["sumGenWgts"] *= new_N_evnts/old_N_evnts # just directly multiply by fraction for this since this is already float and this is much faster
                # new_samples[sample_name]['metadata']["fraction"] = fraction
                # state new fraction
                new_samples[sample_name]['metadata']['fraction'] = new_N_evnts/old_N_evnts
                logger.debug(f"new_samples[sample_name]['metadata']['fraction']: {new_samples[sample_name]['metadata']['fraction']}")
                # new_samples[sample_name]['metadata']["original_fraction"] = fraction

                # loop through the files to correct the steps
                event_counter = 0 # keeps track of events of multiple root files
                stop_flag = False
                new_files = {}
                for file, file_dict in sample["files"].items():
                    if stop_flag:
                        del new_samples[sample_name]["files"][file] # delete the exess files
                        continue
                    new_steps = []
                    # loop through step sizes to correct fractions
                    for step_iteration in file_dict["steps"]:
                        new_step_lim = new_N_evnts-event_counter
                        if step_iteration[1] < new_step_lim:
                            new_steps.append(step_iteration)
                        else:  # change the upper limit
                            new_steps.append([
                                step_iteration[0],
                                new_step_lim
                            ])
                            stop_flag = True
                            break
                    new_samples[sample_name]["files"][file]["steps"] = new_steps # overwrite new steps
                    # add the end step val to the event_counter
                    if not stop_flag: # update variables and move to next file
                        end_idx = len(file_dict["steps"])-1
                        event_counter += file_dict["steps"][end_idx][1]

        # save the sample info
        filename = directory+"/fraction_processor_samples_"+year+"_NanoAODv"+str(args.NanoAODv)+".json" # INFO: Hardcoded filename
        with open(filename, "w") as file:
            json.dump(new_samples, file, indent=2, sort_keys=True)

        elapsed = round(time.time() - time_step, 3)
        logger.info(f"Finished everything in {elapsed} s.")
