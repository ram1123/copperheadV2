#!/bin/bash
set -euo pipefail

# """
# Refresh stage-1 sync reference txt files under test/reference/.

# This script follows the same basic flow as .github/workflows/sync-stage1.yml:
# 1. run the sync stage-1 sample for one or more years
# 2. dump sync text files for data, DY, and VBF
# 3. copy the dumped text files, cutflow JSONs and per-category yields into test/reference/

# Example:
#     bash scripts/update_sync_references.sh "2017,2022preEE"
#     bash scripts/update_sync_references.sh "2017,2022preEE" --use-reference-switches
# """


years_csv="${1:-2017,2022preEE}"
switch_mode="${2:-}"
dataset_yaml="configs/datasets/sync_dataset_nanoAODv12.yaml"
nanoaodv="12"
label="label_output"
output_root="test/output"
reference_dir="test/reference"
reference_switches_file="test/reference/switches_official.yaml"

IFS=',' read -r -a years <<< "$years_csv"

rm -rf "${output_root:?}/${label}"
mkdir -p "$reference_dir"

for year in "${years[@]}"; do
    echo "Refreshing sync references for ${year}"

    case "$year" in
        2017)
            data_sample="data_B"
            dy_sample="dy_M-50_aMCatNLO"
            ;;
        2022preEE)
            data_sample="data_D"
            dy_sample="dyTo2L_M-50_incl"
            ;;
        *)
            echo "Unsupported sync reference year for cutflow copy: ${year}" >&2
            exit 1
            ;;
    esac

    vbf_sample="vbf_powheg_dipole"

    bash run_analysis_pipeline.sh \
        -c "$dataset_yaml" \
        -v "$nanoaodv" \
        -l "$label" \
        -y "$year" \
        -m 1 \
        -z \
        -Z \
        -w "$reference_switches_file" \
        -S "$output_root"

    year_root="${output_root}/${label}/stage1_output/${year}"
    f1_root="${year_root}/f1_0"

    python scripts/sync_parquet_dimuon.py \
        "${f1_root}"/data_*/ \
        -o "${year_root}/${year}_data_eventKinematics.txt"

    python scripts/sync_parquet_dimuon.py \
        "${f1_root}"/dy*/0/ \
        -o "${year_root}/${year}_dy_eventKinematics.txt"

    python scripts/sync_parquet_dimuon.py \
        "${f1_root}/vbf_powheg_dipole/0/" \
        -o "${year_root}/${year}_vbf_eventKinematics.txt"

    cp "${year_root}/${year}_data_eventKinematics.txt" "$reference_dir/"
    cp "${year_root}/${year}_dy_eventKinematics.txt" "$reference_dir/"
    cp "${year_root}/${year}_vbf_eventKinematics.txt" "$reference_dir/"
    # The actual cutflow JSON filename embeds the input file's UUID + entry
    # range (see runner_adapter.py::_build_shard_id), not a literal "_0" file
    # index -- e.g. cutflow_data_D_<uuid>_NanoAOD_0_5420.json. Glob for it
    # rather than assuming the old literal name, same as
    # .github/workflows/sync-stage1.yml's find_cutflow_file() already does.
    # The *destination* name in test/reference/ stays the plain "_0.json"
    # form, matching what that CI workflow expects to diff against.
    find_cutflow_file() {
        local sample_dir="$1" sample_name="$2"
        local matches=()
        while IFS= read -r path; do
            matches+=("$path")
        done < <(find "$sample_dir" -maxdepth 1 -type f -name "cutflow_${sample_name}_*.json" | sort)
        if [ "${#matches[@]}" -ne 1 ]; then
            echo "Expected exactly one cutflow JSON for ${sample_name} in ${sample_dir}, found ${#matches[@]}" >&2
            printf "%s\n" "${matches[@]}" >&2
            exit 1
        fi
        printf "%s\n" "${matches[0]}"
    }

    cp "$(find_cutflow_file "${f1_root}/${data_sample}/0" "${data_sample}")" \
        "${reference_dir}/${year}_cutflow_${data_sample}_0.json"
    cp "$(find_cutflow_file "${f1_root}/${dy_sample}/0" "${dy_sample}")" \
        "${reference_dir}/${year}_cutflow_${dy_sample}_0.json"
    cp "$(find_cutflow_file "${f1_root}/${vbf_sample}/0" "${vbf_sample}")" \
        "${reference_dir}/${year}_cutflow_${vbf_sample}_0.json"

    # Per-category yields (stage-2 selection on the stage-1 parquet); same call and
    # selection grid as .github/workflows/sync-stage1.yml.
    python scripts/get_yields.py \
        -y "$year" \
        --no-dask --keep-zpt-weight --no-summary \
        --samples \
            "${data_sample}=${f1_root}/${data_sample}/0" \
            "${dy_sample}=${f1_root}/${dy_sample}/0" \
            "${vbf_sample}=${f1_root}/${vbf_sample}/0" \
        --regions z-peak h-sidebands h-peak \
        --categories every \
        --jj-eta-regions every \
        --njets-selections every \
        --output-csv "${year_root}/${year}_category_yields.csv" \
        --json-output "${reference_dir}/${year}_category_yields.json"
done
