import argparse
import copy
import glob
import json
import os
import shutil
import subprocess
import sys
import time
import uuid
import warnings
from contextlib import contextmanager, nullcontext
from datetime import datetime
from itertools import islice

import awkward as ak
import coffea
import dask
import numpy as np
import tqdm
from coffea import processor as coffea_processor_module
from coffea.nanoevents import NanoAODSchema, NanoEventsFactory
from dask.distributed import performance_report
from omegaconf import DictConfig, ListConfig, OmegaConf

# from coffea.processor import ProcessorABC
from cli.common_argparser import build_common_parser, resolve_dataset_yaml_file
from configs.skip_stage1_run import samples_to_run, samples_to_skip
from src.stage1.runner_adapter import CopperheadRunnerAdapter
from modules.dask_utils import close_dask_client, get_dask_client
from modules.get_sample_info import get_golden_json
from modules.job_status import JobStatus, write_stage1_summary
from modules.utils import absolutize_config, get_git_info, logger
from modules.xrootd_utils import AAA_ERROR_FRAGMENTS, AAA_REDIRECTORS, normalize_paths
from scripts.build_processed_lumi_json import build_report as build_processed_lumi_report
from src.copperhead_processor import EventProcessor
from src.lib.get_parameters import getParametersForYr
from pathlib import Path

dask.config.set(annotations={"retries": 5})
dask.config.set({"distributed.scheduler.default-task-retries": 5})
dask.config.set({"distributed.scheduler.worker-saturation": 1.0})

warnings.filterwarnings("ignore", category=RuntimeWarning)

np.set_printoptions(threshold=sys.maxsize)

ENABLE_DASK_REPORT = os.environ.get("ENABLE_DASK_REPORT", "1") == "1"

MAX_FILE_LEN = 50000
CHUNK_SIZE = 250_000
# Retries against the *same* redirector before giving up on it / moving to the next
# one in AAA_REDIRECTORS. Needed because AAA_REDIRECTORS currently has only one
# entry, which made the old "cycle to next redirector on tls_bad" logic a no-op --
# any transient read error (even a spurious FileNotFoundError from a momentary
# EOS/XRootD hiccup) permanently failed the whole dataset with zero retries.
MAX_ATTEMPTS_PER_REDIRECTOR = 1
RETRY_BACKOFF_SECONDS = 20
DATASET_ELEMENT_LIMITS = {
    "data_": MAX_FILE_LEN,  # None means no limit (use uproot's default behavior)
    "dy": MAX_FILE_LEN,
    "ttjets_dl": MAX_FILE_LEN,
    "ttjets_sl": MAX_FILE_LEN,
}


@contextmanager
def optional_performance_report(filename="dask-report.html"):
    """
    Wrap Dask's performance report so dashboard/template issues never fail stage-1.
    """
    if not ENABLE_DASK_REPORT:
        with nullcontext():
            yield
        return

    report_cm = performance_report(filename=filename)
    try:
        report_cm.__enter__()
    except Exception as err:
        logger.warning("Could not start Dask performance report: %s", err)
        yield
        return

    exc_info = (None, None, None)
    try:
        yield
    except Exception as err:
        exc_info = (type(err), err, err.__traceback__)
        raise
    finally:
        try:
            report_cm.__exit__(*exc_info)
        except Exception as err:
            logger.warning("Ignoring Dask performance report shutdown failure: %s", err)


def should_process_dataset(dataset, args, samples_to_skip=None, samples_to_run=None):
    """
    Decide whether a dataset should be processed.
    Returns True if it should run, False if it should be skipped.
    """

    # --sync runs read a dedicated small sample list (*_sync.json); the
    # production run/skip lists in configs/skip_stage1_run.py don't apply to
    # it.
    if args.sync:
        return True

    # If explicit run-list is provided → highest priority
    if samples_to_run:
        return dataset in samples_to_run

    # Else, apply skip list if requested
    if args.skipSamples and samples_to_skip:
        return dataset not in samples_to_skip

    # Default → run
    return True

def get_expected_events_from_files_dict(files_dict):
    """
    Count expected input events from prestage file dict.

    Supports:
      {file: {"steps": [[start, stop], ...], ...}}
    and falls back to num_entries if needed.
    """
    total = 0

    for _, finfo in files_dict.items():
        if isinstance(finfo, dict):
            if "steps" in finfo and finfo["steps"] is not None:
                for step in finfo["steps"]:
                    total += int(step[1]) - int(step[0])
            elif "num_entries" in finfo:
                total += int(finfo["num_entries"])
    return int(total)

# #-------------------------------------------------------------------

def getSavePath(start_path: str, dataset_dict: dict, file_idx: int):
    """
    Small wrapper function that returns the directory path to save the parquets
    from stage1
    """
    # Lumi-split MC is a complete, independently normalized sample for its year, not a debug subset:
    # keep it under f1_0 so compaction and every f1_0-based reader pick it up.
    if "split_provenance" in dataset_dict["metadata"]:
        fraction = 1.0
    else:
        fraction = round(dataset_dict["metadata"]["fraction"], 3)
    fraction_str = str(fraction).replace('.', '_')
    save_path = start_path + f"/f{fraction_str}/{dataset_dict['metadata']['dataset']}/{file_idx}"
    return save_path


STAGE1_PROGRESS = os.environ.get("STAGE1_PROGRESS", "1") == "1"


def _enable_safe_dask_progress():
    """
    coffea's RichProgressBar._draw_stop reads exception.__traceback__, but a task lost with its
    worker reports no exception object, so the bar raised AttributeError and aborted the sample
    instead of letting Dask retry (why stage-1 ran with status=False). Print a warning instead;
    the result (or the real error) still comes from the future.
    """
    from coffea.processor import _dask
    from distributed.core import clean_exception

    if getattr(_dask.RichProgressBar, "_copperhead_safe", False):
        return
    original = _dask.RichProgressBar._draw_stop

    def _draw_stop(self, remaining, all, status, exception=None, **kwargs):
        if status == "error" and clean_exception(exception)[1] is None:
            self.pbar.console.print("[yellow]A Dask task failed without an exception (lost worker?); "
                                    "waiting for Dask's retries and the result.")
            self.pbar.stop()
            return
        original(self, remaining, all, status, exception=exception, **kwargs)

    _dask.RichProgressBar._draw_stop = _draw_stop
    _dask.RichProgressBar._copperhead_safe = True


if STAGE1_PROGRESS:
    _enable_safe_dask_progress()


PRELOAD_COLUMNS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "configs", "stage1_preload_columns.yaml")


def _preload_columns():
    """
    Branches to read in one bulk request per chunk instead of lazily, one XRootD round trip per
    branch (2024 profile: data chunk 120 -> 26 s, DY 127 -> 57 s on a Gateway worker). Unlisted
    branches still load lazily. STAGE1_PRELOAD=0 disables it, e.g. if EOS can't keep up.
    """
    if os.environ.get("STAGE1_PRELOAD", "1") != "1" or not os.path.exists(PRELOAD_COLUMNS_FILE):
        return None
    return list(OmegaConf.load(PRELOAD_COLUMNS_FILE).columns)


def _prestage_metadata_cache(dataset_name, files, user_metadata):
    """
    Runner metadata cache filled from the prestage JSON (num_entries, uuid), so coffea skips its
    per-file preprocessing (re-opening every file over XRootD; up to ~1400 s per sample when the
    cluster is shared). Returns {} (coffea preprocesses as before) if any file lacks the fields,
    or if STAGE1_PREPROCESS_FROM_PRESTAGE=0.
    """
    if os.environ.get("STAGE1_PREPROCESS_FROM_PRESTAGE", "1") != "1":
        return {}
    cache = {}
    for fpath, finfo in files.items():
        n, file_uuid = finfo.get("num_entries"), finfo.get("uuid")
        if not isinstance(n, int) or not file_uuid:
            logger.info(f"{dataset_name}: {fpath} has no prestage num_entries/uuid; using coffea preprocessing")
            return {}
        # coffea replaces the file's metadata with this entry, so it must carry the user metadata too;
        # prestage_numentries is not a coffea-reserved key, so it reaches each chunk's events.metadata
        cache[coffea_processor_module.executor.FileMeta(dataset_name, fpath, "Events")] = {
            **user_metadata,
            "prestage_numentries": n,
            "numentries": n,
            "uuid": uuid.UUID(file_uuid).bytes,  # coffea stores the raw 16-byte fUUID
        }
    return cache


def dataset_loop(processor, dataset_dict, file_idx=0, test=False, save_path=None,  isCutflow=False, dataset_yaml_file="configs/datasets/dataset.yaml", client=None):
    if save_path is None:
        username = os.environ.get("USER") or os.environ.get("USERNAME")
        save_path = f"/depot/cms/users/{username}/results/stage1/test/" # default
        os.makedirs(save_path, exist_ok=True)
    logger.debug(f"dataset: {dataset_dict}")
    logger.debug(f"dataset_dict[files]: {dataset_dict['files']}")
    logger.debug(f"file index: {file_idx}")
    logger.debug(f"test: {test}")
    logger.debug(f"Output path: {save_path}")
    os.makedirs(save_path, exist_ok=True)

    dataset_name = dataset_dict["metadata"]["dataset"]

    files_for_factory = {
        fpath: finfo["object_path"]
        for fpath, finfo in dataset_dict["files"].items()
    }

    # Filter out Runner-reserved keys from metadata before passing to fileset
    RUNNER_RESERVED_KEYS = {"dataset", "filename", "treename", "entrystart", "entrystop"}

    user_metadata = {
        k: v for k, v in dataset_dict["metadata"].items()
        if k not in RUNNER_RESERVED_KEYS
    }

    # Wrap EventProcessor in the Runner-compatible adapter
    # adapter = CopperheadRunnerAdapter(processor, dataset_yaml_file)
    adapter = CopperheadRunnerAdapter(
        config=processor.config,      # plain dict — picklable
        dataset_yaml_file=dataset_yaml_file,
        save_path=save_path,
        log_level=logger.level,
        test_mode=processor.test_mode,
        isCutflow=processor.isCutflow,
    )

    metadata_cache = _prestage_metadata_cache(dataset_name, dataset_dict["files"], user_metadata)

    runner = coffea_processor_module.Runner(
        # coffea's rich progress bar, one per sample (Runner labels it "chunk" but it counts Dask tasks:
        # chunks + reduce steps); its lost-worker crash is patched in _enable_safe_dask_progress.
        # In a log file it prints one final line.
        executor=coffea_processor_module.DaskExecutor(
            client=client,  # reuse existing client
            status=STAGE1_PROGRESS,
            desc=dataset_name,
        ),
        schema=NanoAODSchema,
        chunksize=CHUNK_SIZE,
        skipbadfiles=False,
        metadata_cache=metadata_cache,
    )

    fileset = {
        dataset_name: {
            "files": list(files_for_factory.keys()),
            "treename": "Events",
            "metadata": user_metadata,
        }
    }
    preload = _preload_columns()
    if preload:
        fileset[dataset_name]["preload"] = preload

    result = runner(fileset, processor_instance=adapter)
    total_processed = int(result["__n_processed__"])

    return total_processed


def divide_chunks(data: dict, SIZE: int):
   it = iter(data)
   for i in range(0, len(data), SIZE):
      yield {k:data[k] for k in islice(it, SIZE)}


def _run(cmd):
    return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

def eos_mkdirs(eos_path: str, retries: int = 3, sleep: float = 2.0):
    """Create directories on EOS if they do not exist.

    To create directory use gfal command:
    gfal-mkdir davs://eos.cms.rcac.purdue.edu:9000/store/user/<username>/<directoryname>

    Args:
        eos_path (str): The EOS path where directories should be created.
        retries (int, optional): Number of retries in case of failure. Defaults to 3.
        sleep (float, optional): Sleep time between retries in seconds. Defaults to 2.0.

    FIXME: This function currently does not handle /store paths correctly. As gfal-mkdir command does not work with coffea_latest environment.
    """
    if eos_path.startswith("/depot") or eos_path.startswith("/work") or eos_path.startswith("test"):
        os.makedirs(eos_path, exist_ok=True)
        return
    if not eos_path.startswith("/store") and not eos_path.startswith("davs"):
        raise RuntimeError("Path does not starts with /depot or /work or /store or davs. Please check path.")
    if not eos_path.startswith("davs://eos.cms.rcac.purdue.edu:9000/"):
        eos_path = f"davs://eos.cms.rcac.purdue.edu:9000/{eos_path.lstrip('/')}"
    logger.info(f"Creating EOS directory: {eos_path}")
    cmd = ["gfal-mkdir", "-p", eos_path]
    for attempt in range(retries):
        logger.info(f"command: {' '.join(cmd)}")
        result = _run(cmd)
        if result.returncode == 0:
            logger.info(f"Successfully created EOS directory: {eos_path}")
            return
        else:
            logger.warning(f"Attempt {attempt + 1} to create EOS directory failed: {result.stderr}")
            time.sleep(sleep)
    logger.error(f"Failed to create EOS directory after {retries} attempts: {eos_path}")
    raise RuntimeError(f"Failed to create EOS directory: {eos_path}")


def _parquet_dir_has_files(p: str) -> bool:
    try:
        return any(fn.endswith(".parquet") for fn in os.listdir(p))
    except Exception:
        return False


if __name__ == "__main__":
    t0 = time.perf_counter()
    parser = build_common_parser()
    parser.add_argument(
        "-maxfile",
        "--max_file_len",
        dest="max_file_len",
        type=int,
        default = MAX_FILE_LEN,
        help = "How many maximum files to process simultaneously.",
    )
    parser.add_argument(
        "--test_mode",
        action="store_true",
        help="If need to run over fractional dataset samples for test run"
    )
    # add parser to turn on the cut-flow
    parser.add_argument(
        "--isCutflow",
        action="store_true",
        help="Get the cutflow",
    )
    parser.add_argument(
        "--rerun",
        action="store_true",
        help="If true, deletes the existing stage1 output directory and reruns stage1",
    )
    parser.add_argument(
        "--skipSamples",
        action="store_true",
        help="If true, skips samples listed in configs/skip_stage1_run.py",
    )
    parser.add_argument(
        "--sync",
        dest="sync",
        default=False,
        action=argparse.BooleanOptionalAction,
        help="If true, syncs files before preprocessing",
    )
    parser.add_argument(
        "--prestage-tag",
        dest="prestage_tag",
        default="",
        help="Read prestage_output/processor_samples_<year>_NanoAODv<v>_<tag>.json instead of the plain file "
             "(e.g. LumiSplit, written by scripts/split_prestage_by_year_lumi.py)",
    )
    args = parser.parse_args()

    logger.setLevel(args.log_level)
    args.dataset_yaml_file = resolve_dataset_yaml_file(
        args.dataset_yaml_file, args.year, args.NanoAODv
    )
    # Make the dataset YAML path absolute so gateway workers can find it
    if not os.path.isabs(args.dataset_yaml_file):
        args.dataset_yaml_file = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            args.dataset_yaml_file,
        )
    logger.info(f"Using dataset YAML: {args.dataset_yaml_file}")

    if not os.path.exists(args.dataset_yaml_file):
        raise FileNotFoundError(
            f"dataset_yaml_file not found on submit node: {args.dataset_yaml_file}"
        )

    test_mode = args.test_mode
    logger.debug(f"Test mode: {test_mode}")

    # make NanoAODv into an interger variable
    logger.info(f"coffea version: {coffea.__version__}")
    logger.info(f"args.NanoAODv: {args.NanoAODv}")
    logger.info(f"args.year: {args.year}")
    t1 = time.perf_counter()
    logger.info(f"[Timing] Time taken to parse arguments: {round(t1 - t0, 3)} seconds")

    time_step = time.time()

    warnings.filterwarnings('ignore')
    """
    Coffea Dask automatically uses the Dask Client that has been defined above
    """

    if "2018" in args.year:
        yearForConfig = "2018" # use 2018 parameters for 2018PR as well
    else:
        yearForConfig = args.year

    switches_source_path = args.switches_yaml
    logger.info(f"Switches yaml for this run: {switches_source_path}")
    config = getParametersForYr("./configs/parameters/", yearForConfig, switches_path=args.switches_yaml)
    logger.debug(f"stage1 config: {config}")

    # Convert OmegaConf -> plain dict/list so the walker recurses correctly
    # and so the config is cleanly picklable for dask workers.
    if isinstance(config, (DictConfig, ListConfig)):
        config = OmegaConf.to_container(config, resolve=True)
    # Golden JSON lives in the dataset YAML, next to the total_lumi_pb it certifies.
    config["lumimask"] = get_golden_json(args.dataset_yaml_file, args.year)
    logger.info(f"Golden JSON for {args.year}: {config['lumimask']}")

    PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
    config = absolutize_config(config, PROJECT_ROOT)
    logger.info("Resolved relative config paths to absolute against project root")

    coffea_processor = EventProcessor(config, test_mode=test_mode, isCutflow=args.isCutflow)

    client = get_dask_client(args.use_gateway, cluster_index=args.cluster_index)

    if not test_mode: # full scale implementation
        t2 = time.perf_counter()
        logger.info(f"[Timing] Time taken to create Dask Client: {round(t2 - t1, 3)} seconds")
        # -------------------------------------------------------------------------------------
        sample_path = "./prestage_output/processor_samples_"+args.year+"_NanoAODv"+str(args.NanoAODv)+".json" # INFO: Hardcoded filename
        if args.prestage_tag:
            sample_path = sample_path.replace(".json", f"_{args.prestage_tag}.json")
        logger.info(f"Prestage sample file: {sample_path}")
        if args.sync:
            sample_path = sample_path.replace(".json", "_sync.json") # INFO: Hardcoded sample_path
        logger.info(f"Sample path: {sample_path}")
        with open(sample_path) as file:
            samples = json.loads(file.read())

        logger.debug(f'samples: {samples}')
        # add in NanoAODv info into samples metadata for coffea processor
        for dataset in samples.keys():
            samples[dataset]["metadata"]["NanoAODv"] = args.NanoAODv
        start_save_path = f"{args.save_path}/stage1_output/{args.year}"
        logger.info(f"start_save_path: {start_save_path}")
        # make the directory if it doesn't exist
        eos_mkdirs(start_save_path)
        # Resumability markers ------------------------------------------------
        jobstat = JobStatus(status_dir=os.path.join(start_save_path, "_status"))

        # Get git information; for the log. Also, it will help with debugging, if needed.
        git_commit_hash, branch_name, diff = get_git_info()
        # save this information in a file in the `start_save_path` directory
        # add timestamp to the filename to avoid overwriting in case of multiple runs
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        git_info_path = os.path.join(start_save_path, f"git_info_{timestamp}.txt")
        with open(git_info_path, "w") as f:
            f.write(f"Git commit hash: {git_commit_hash}\n")
            f.write(f"Branch name: {branch_name}\n")
            f.write(f"Diff:\n{diff}\n")
        logger.info(f"git_info_path: {git_info_path}")

        # Save a literal copy of the switches yaml actually used for this run alongside `git_info_*.txt`. 
        switches_used_path = os.path.join(start_save_path, f"switches_used_{timestamp}.yaml")
        try:
            shutil.copyfile(switches_source_path, switches_used_path)
            logger.info(f"switches_used_path: {switches_used_path}")
        except Exception as err:
            logger.error(f"Could not save a copy of the switches yaml used (non-fatal): {err}")

        # if True:
        with optional_performance_report():
            for dataset, sample in tqdm.tqdm(samples.items(), desc="Processing datasets"):
                if not should_process_dataset(dataset, args, samples_to_skip, samples_to_run):
                    logger.info(f"Skipping year={args.year}, dataset={dataset} (excluded by --skipSamples/run-list)")
                    continue

                logger.info(
                    "\n%s\n===         Processing dataset: %-20s ===\n"
                    "===         NanoAODv: %-2s                    ===\n"
                    "===         Year: %-10s                   ===\n%s\n",
                    "=" * 51, dataset, args.NanoAODv, args.year, "=" * 51,
                )

                sample_step = time.time()
                if any(key in dataset for key in DATASET_ELEMENT_LIMITS.keys()):
                    args.max_file_len = DATASET_ELEMENT_LIMITS[[key for key in DATASET_ELEMENT_LIMITS.keys() if key in dataset][0]]
                else:
                    args.max_file_len = MAX_FILE_LEN

                # split the sample files into smaller chunks of size args.max_file_len
                # # use only 1/4 of the total files available in sample for test mode
                # if True:
                #     total_files = len(sample["files"])
                #     print(f"total_files for {dataset}: {total_files}")
                #     print(f"files: {sample['files']}")
                #     test_files = sample["files"][100]
                #     sample["files"] = test_files
                #     logger.info(f"Test mode: Using only 1/4 of total files for {dataset}. total_files: {total_files}, test_files used: {len(test_files)}")
                smaller_files = list(divide_chunks(sample["files"], args.max_file_len))
                logger.info(
                    f"{dataset}: max_file_len={args.max_file_len}, split into {len(smaller_files)} chunk group(s)"
                )
                for idx in tqdm.tqdm(range(len(smaller_files)), leave=False):
                    # Skip if already done (unless user wants a full rerun)
                    if not args.rerun and not jobstat.should_run(dataset, idx):
                        logger.info(f"[resume] skip {dataset}[{idx}] (done marker present)")
                        continue

                    smaller_sample = copy.deepcopy(sample)
                    smaller_sample["files"] = smaller_files[idx]
                    var_step = time.time()
                    save_path = getSavePath(start_save_path, smaller_sample, idx)
                    ExpectedEvents_from_prestage = get_expected_events_from_files_dict(smaller_sample["files"])
                    logger.debug(f"ExpectedEvents_from_prestage: {ExpectedEvents_from_prestage}")

                    processed_event_count = 0

                    # Try up to several times, cycling through redirectors defined in AAA_REDIRECTORS
                    jobstat.mark_running(dataset, idx,
                        meta={
                            "split count": len(smaller_files),
                            "max_attempts": len(AAA_REDIRECTORS),
                            "args.max_file_len": args.max_file_len,
                            "redirector": None,
                            "path": save_path,
                            "git_commit_hash": git_commit_hash,
                            "git_branch": branch_name,
                            "git patch path": git_info_path,
                            })
                    file_idx_succeeded = False
                    for attempt, host_prefix in enumerate(AAA_REDIRECTORS, start=1):
                        for retry_num in range(1, MAX_ATTEMPTS_PER_REDIRECTOR + 1):
                            try:
                                logger.info(f"[resume] attempt {attempt} (retry {retry_num}/{MAX_ATTEMPTS_PER_REDIRECTOR}) for {dataset}[{idx}] using {host_prefix}")
                                # build fresh file list with this redirector
                                alt_sample = copy.deepcopy(smaller_sample)
                                # logger.info(f"alt_sample['files']: {alt_sample['files']}")

                                alt_sample["files"] = normalize_paths(smaller_sample["files"], host_prefix=host_prefix)

                                logger.debug(f"alt_sample['files']: {alt_sample['files']}")

                                # clean partial output from previous tries
                                save_dir_path = Path(save_path)
                                if save_dir_path.is_dir():
                                    time.sleep(30) # NOTE: wait 30 seconds if removing directory. If immediately re-running run_stage1.py after crash, it may return `Directory not empty` error because there's still some parquet files being saved.
                                    os.system(f"rm -rf '{save_path}'")
                                    logger.info(f"rm command executed for: {save_path}")
                                eos_mkdirs(save_path)

                                # rebuild the events/out collections for this attempt
                                processed_event_count = dataset_loop(coffea_processor, alt_sample, file_idx=idx, test=test_mode, save_path=save_path, isCutflow=args.isCutflow, dataset_yaml_file=args.dataset_yaml_file, client=client)

                                logger.info(f"Expected  events: {ExpectedEvents_from_prestage}")
                                logger.info(f"Processed events: {processed_event_count}")

                                # to_persist = to_persist.persist()
                                # to_persist.to_parquet(save_path, write_metadata_file=False) # INFO: Find out difference between below and this line
                                # to_persist.to_parquet(save_path)

                                if not _parquet_dir_has_files(save_path):
                                    raise RuntimeError("Parquet write produced no files.")

                                if ExpectedEvents_from_prestage != processed_event_count:
                                    raise ValueError(
                                        f"Number of processed events does not match expected events: "
                                        f"expected {ExpectedEvents_from_prestage}, processed {processed_event_count} "
                                        f"(dataset={dataset}, file_idx={idx}, save_path={save_path})"
                                    )

                                jobstat.mark_done(
                                    dataset,
                                    idx,
                                    meta={
                                        "split count": len(smaller_files),
                                        "attempt": attempt,
                                        "retry": retry_num,
                                        "max_attempts": len(AAA_REDIRECTORS),
                                        "args.max_file_len": args.max_file_len,
                                        "redirector": host_prefix,
                                        "path": save_path,
                                        "git_commit_hash": git_commit_hash,
                                        "git_branch": branch_name,
                                        "git patch path": git_info_path,
                                        "Expected events from pre-stage": ExpectedEvents_from_prestage,
                                        "Processed events from stage-1": processed_event_count,
                                    },
                                )
                                logger.info(f"[resume] success on attempt {attempt} retry {retry_num} with {host_prefix}")
                                file_idx_succeeded = True
                                break  # stop retrying this redirector once successful

                            except Exception as e:
                                msg = str(e)
                                tls_bad = any(frag in msg for frag in AAA_ERROR_FRAGMENTS)
                                logger.warning(
                                    f"[resume] attempt {attempt} retry {retry_num} failed for {dataset}[{idx}] "
                                    f"({type(e).__name__}: {e})"
                                )
                                # save the list of files that were attempted in this failure for debugging,
                                # with the redirector info in the filename
                                # as well as the error message for this failure
                                timestamp = time.strftime("%Y%m%d-%H%M%S")
                                error_info_path = os.path.join(
                                    start_save_path,
                                    "_status",
                                    f"error_{dataset}_{idx}_{timestamp}.txt",
                                )
                                with open(error_info_path, "w") as f:
                                    f.write(f"Error message: {msg}\n")
                                    f.write(f"Attempted files with {host_prefix}:\n")
                                    f.write(f"Total files attempted: {len(alt_sample['files'])}\n")
                                    for i, file in enumerate(alt_sample["files"]):
                                        f.write(f"{i:4}: {file}\n")
                                logger.info(f"Saved error info to {error_info_path}")

                                is_last_retry_for_redirector = retry_num == MAX_ATTEMPTS_PER_REDIRECTOR
                                is_last_redirector = attempt == len(AAA_REDIRECTORS)

                                if not is_last_retry_for_redirector:
                                    # Retry the same redirector -- most failures seen in practice
                                    # (including a plain FileNotFoundError on a file that is
                                    # actually readable) are transient EOS/XRootD hiccups, not a
                                    # genuinely missing file, so it's always worth a couple more
                                    # tries before concluding otherwise.
                                    logger.warning(
                                        f"Retrying {dataset}[{idx}] with same redirector {host_prefix} "
                                        f"in {RETRY_BACKOFF_SECONDS}s (retry {retry_num + 1}/{MAX_ATTEMPTS_PER_REDIRECTOR}) ..."
                                    )
                                    time.sleep(RETRY_BACKOFF_SECONDS)
                                    continue  # next retry, same redirector
                                elif not is_last_redirector and tls_bad:
                                    logger.warning(f"Retrying {dataset}[{idx}] with next redirector ...")
                                    break  # exhaust retries for this redirector, move to next one
                                else:
                                    jobstat.mark_failed(
                                        dataset,
                                        idx,
                                        e,
                                        meta={
                                            "split count": len(smaller_files),
                                            "attempt": attempt,
                                            "retry": retry_num,
                                            "max_attempts": len(AAA_REDIRECTORS),
                                            "args.max_file_len": args.max_file_len,
                                            "redirector": host_prefix,
                                            "path": save_path,
                                            "git_commit_hash": git_commit_hash,
                                            "git_branch": branch_name,
                                            "git patch path": git_info_path,
                                            "Expected events from pre-stage": ExpectedEvents_from_prestage,
                                            "Processed events from stage-1": processed_event_count,
                                        },
                                    )
                                    logger.exception(
                                        f"[resume] write failed after {attempt} redirector(s) x {retry_num} retries for {dataset}[{idx}]"
                                    )
                        if file_idx_succeeded:
                            break  # stop trying other redirectors once successful

                    var_elapsed = round(time.time() - var_step, 3)
                    logger.info(f"{dataset}[{idx}]: finished in {var_elapsed} s. (success={file_idx_succeeded})")
                sample_elapsed = round(time.time() - sample_step, 3)
                logger.info(f"Finished sample {dataset} in {sample_elapsed} s.")

    else:
        # FIXME: update this for /store usage
        sample_path = "./prestage_output/fraction_processor_samples_"+args.year+"_NanoAODv"+str(args.NanoAODv)+".json" # INFO: Hardcoded filename
        with open(sample_path) as file:
            samples = json.loads(file.read())
        logger.debug(f'samples: {samples}')

        for dataset in samples.keys():
            samples[dataset]["metadata"]["NanoAODv"] = args.NanoAODv

        start_save_path = f"{args.save_path}/stage1_output_test/{args.year}"
        logger.info(f"start_save_path: {start_save_path}")
        os.makedirs(start_save_path, exist_ok=True)
        with optional_performance_report():
            for dataset, sample in tqdm.tqdm(samples.items()):
                logger.debug(f"dataset: {dataset}")
                save_path = getSavePath(start_save_path, sample, 0)

                logger.info(f"save_path: {save_path}")
                if not os.path.exists(save_path):
                    logger.debug(f"Path: {save_path} is going to be created")
                    os.makedirs(save_path)
                else:
                    # remove previously existing files and make path if doesn't exist
                    filelist = glob.glob(f"{save_path}/*.parquet")
                    logger.debug(f"Going to delete files: len(filelist): {len(filelist)}")
                    for file in filelist:
                        os.remove(file)
                logger.debug("Directory created or cleaned")
                dataset_loop(coffea_processor, sample, test=test_mode, save_path=save_path, dataset_yaml_file=args.dataset_yaml_file, client=client)

    elapsed = round(time.time() - time_step, 3)

    write_stage1_summary(
        status_dir=os.path.join(start_save_path, "_status"),
        out_json_path=os.path.join(start_save_path, "_status", "stage1_summary.json"),
        logger=logger,
    )

    # CRAB-style processed-lumi report: merge the per-chunk processedlumis_*.json
    # shards (written for data only, see src/stage1/lumi_io.py) into one
    # processedLumis.json, and check it against this year's certified lumimask
    # so we can ensure if the whole data processed successfully.
    try:
        lumi_report = build_processed_lumi_report(
            start_save_path,
            golden_json_path=config.get("lumimask"),
        )
        logger.info(f"[processed-lumi report]\n{lumi_report}")
    except Exception as err:
        logger.error(f"Processed-lumi report failed (non-fatal): {err}")

    close_dask_client()
    logger.info(f"Finished everything in {elapsed} s.")
