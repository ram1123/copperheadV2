import glob
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
# Versioned per-run dataset YAMLs; the sync/old/v9 files are excluded on purpose.
DATASET_YAML_GLOB = "configs/datasets/dataset_nanoAODv*_run[23].yaml"


def _all_years(yaml_file):
    # not cached: long-lived Dask workers must see edits of the YAML
    with open(yaml_file, "r") as f:
        data = yaml.safe_load(f)
    return data.get("years") or {}


def _year_block(yaml_file, year):
    return _all_years(yaml_file).get(year) or {}


def _data_block(yaml_file, year):
    return _year_block(yaml_file, year).get("Data") or {}


def get_total_lumi(yaml_file, year):
    """Integrated luminosity (pb^-1) of `year`: Data.total_lumi_pb in the dataset YAML."""
    lumi = _data_block(yaml_file, year).get("total_lumi_pb")
    if not isinstance(lumi, (int, float)) or lumi <= 0:
        raise ValueError(f"No valid Data.total_lumi_pb for year '{year}' in {yaml_file}")
    return float(lumi)


def get_golden_json(yaml_file, year):
    """Golden JSON lumimask path of `year`: Data.golden_json in the dataset YAML."""
    golden_json = _data_block(yaml_file, year).get("golden_json")
    if not golden_json or str(golden_json).upper() == "NONE":
        raise ValueError(f"No Data.golden_json for year '{year}' in {yaml_file}")
    return golden_json


def find_total_lumi(year, yaml_glob=DATASET_YAML_GLOB):
    """
    total_lumi_pb of `year` for callers that don't know which dataset YAML holds it
    (plotters): searches every versioned dataset YAML and refuses conflicting values.
    """
    found = {}
    for yaml_file in sorted(glob.glob(str(REPO_ROOT / yaml_glob))):
        try:
            found[yaml_file] = get_total_lumi(yaml_file, year)
        except ValueError:
            continue
    if not found:
        raise ValueError(f"No Data.total_lumi_pb for year '{year}' in any of {yaml_glob}")
    if len(set(found.values())) > 1:
        raise ValueError(f"Conflicting total_lumi_pb for year '{year}': {found}")
    return next(iter(found.values()))


def lumi_fb(years):
    """Summed integrated luminosity (fb^-1) of a list of years."""
    return round(sum(find_total_lumi(year) for year in years) / 1000.0, 2)


def stage2_years(stage2_path, year="all"):
    """Years behind `year` in the ggH chain; "all" = those with output in <stage2_path>/<year>/ (run_stage2.py)."""
    if year == "2016":
        return ["2016preVFP", "2016postVFP"]
    if year != "all":
        return [year]
    years = sorted({Path(f).parent.name for f in glob.glob(f"{stage2_path}/*/processed_events_*.parquet")})
    if not years:
        raise FileNotFoundError(f"No ggH stage-2 output in {stage2_path}")
    return years


def get_sample_info(yaml_file, sample_name, year_key="2022preEE"):
    """
    Retrieve info (cross section or lumi) for a given sample and year.

    Works for both MC (e.g. 'dyTo2L_M-50_0j_aMCatNLO', 'tt_inclusive') and Data ('data_C', 'data_D').

    Parameters
    ----------
    yaml_file : str
        Path to the YAML configuration file.
    sample_name : str
        Sample key (e.g. 'dyTo2L_M-50_0j_aMCatNLO', 'tt_inclusive', 'data_C').
    year_key : str, optional
        Year or era key (default '2022preEE').

    Returns
    -------
    dict or None
        Dictionary with relevant fields (cross section or lumi, kfactor, references, etc.).
    """
    for process_group, samples in _year_block(yaml_file, year_key).items():
        if not isinstance(samples, dict):
            continue

        for sample, info in samples.items():
            if sample == sample_name:
                result = {
                    "year": year_key,
                    "process_group": process_group,
                    "sample": sample,
                    "total_lumi_pb": get_total_lumi(yaml_file, year_key),
                }

                # --- Data samples ---
                if process_group.lower() == "data":
                    result.update({
                        "lumi_pb": info.get("lumi_pb"),
                        "datasets": info.get("datasets", []),
                        "das_request": info.get("das_request"),
                        "golden_json": info.get("golden_json"),
                        "references": info.get("references", {}),
                    })
                    return result

                # --- MC samples ---
                result.update({
                    "cross_section_pb": info.get("cross_section_pb"),
                    "cross_section_source": info.get("cross_section_source"),
                    "kfactor_value": info.get("kfactor", {}).get("value"),
                    "kfactor_source": info.get("kfactor", {}).get("source"),
                    "filter_efficiency": info.get("filter_efficiency"),
                    "references": info.get("references", []),
                    "notes": info.get("notes"),
                })
                return result

    print(f"[Warning] Sample '{sample_name}' not found in year '{year_key}'.")
    return None


def list_all_datasets(yaml_file):
    """
    Print the DAS name of every dataset (data and MC, all years) in a dataset YAML,
    one per line after a two-line header. Used to get the sample list for RUCIO requests.

    Entries without a dataset ("None") are skipped.

    Parameters
    ----------
    yaml_file : str
        Path to the dataset YAML, e.g. configs/datasets/dataset_nanoAODv15_run3.yaml.

    Example (from the repository root; tail drops the header)
    -------
    python -c "from modules.get_sample_info import list_all_datasets as l; l('configs/datasets/dataset_nanoAODv15_run3.yaml')" | tail -n +3 | sort -u
    """
    years = _all_years(yaml_file)

    header = (
        f"{'Year':10} {'Group':10} {'Sample':29} {'Dataset':150} {'XS_pb/Lumi_pb':>9}"
    )
    print(header)
    print("-" * len(header))

    count = 0
    for year_key, year_block in years.items():
        if not isinstance(year_block, dict):
            continue
        # if "2017" not in year_key:
        # continue
        for process_group, samples in year_block.items():
            if not isinstance(samples, dict):
                continue

            for sample_name, info in samples.items():
                if not isinstance(info, dict):
                    continue

                datasets = info.get("datasets", [])
                if isinstance(datasets, str):
                    datasets = [datasets]

                # Decide what to print in the last column
                if process_group.lower() == "data":
                    value = info.get("lumi_pb", "")
                else:
                    value = info.get("cross_section_pb", "")
                for ds in datasets:
                    if "None" in ds:
                        continue
                    count += 1
                    # logger.debug(f"{year_key:10} {process_group:10} {sample_name:29} {ds:150} {str(value):>9}")

                    # For the RUCIO requests
                    print(f'{ds}')
                    # print(f'dy{count}=( $(dasgoclient --query="dataset = {ds}"))')
                    # print('dy1+=(${dy' + str(count) + '[@]})')

# print("\n-----------------------\n")
# List all datasets
# list_all_datasets("./configs/datasets/dataset_nanoAODv15_run2.yaml")
# list_all_datasets("./configs/datasets/dataset_nanoAODv12_run3.yaml")
# list_all_datasets("./configs/datasets/dataset_nanoAODv15_run3.yaml")
