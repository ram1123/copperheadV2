---
title: Workflow Management
---

# Workflow management

This page documents the Snakemake-based analysis workflow in [workflow/Snakefile](../workflow/Snakefile).

The workflow is an orchestration layer. It does not reimplement the analysis itself. Most heavy steps are delegated to:

- [run_analysis_pipeline.sh](../run_analysis_pipeline.sh)
- [validation_plotter_unified.py](../plotter/validation_plotter_unified.py)

## References

- [CMS CAT hackathon](https://indico.cern.ch/event/1623559/timetable/?view=standard)
- [Snakemake CMS Tutorial](https://alefisico.github.io/snakemake-cms-tutorial/index.html)

## Files

- Main workflow: [workflow/Snakefile](../workflow/Snakefile)
- Main config: [workflow/config.yaml](../workflow/config.yaml)
- Summary helper: [workflow/summary_table.py](../workflow/summary_table.py)

## Environment

Run Snakemake from the repository root inside the default analysis environment. Interactively:

```bash
./enter_pixi.sh default
```

From a non-interactive context (`nohup`, a background job, an agent), `enter_pixi.sh` hangs waiting on
stdin. Use `run_in_pixi.sh` instead, which runs one command and exits:

```bash
./run_in_pixi.sh default snakemake -s workflow/Snakefile <target> ...
```

## Rules

Rules run by the default target `all`:

1. `stage1`
2. `stage1Compact`
3. `plots`
4. `zpt0`
5. `zpt1`
6. `zpt2`
7. `summary`

Opt-in rules (not part of `all`; request them explicitly):

- `pu_dnn_train`
- `dnn_pre` -> `dnn_hpo` -> `dnn_train` (VBF DNN)
- `stage2` -> `stage2_plot`, `stage2_plot_run3`, `stage3` -> `stage3_validate`
- `MassCalibrationMC`, `MassCalibrationMCClosure`, `MassCalibrationData`, `MassCalibrationDataClosure`
  (their lines in `all` are commented out)

The aggregate convenience targets are:

- `all`
- `all_stage1` (`stage1` + `stage1Compact` + `plots`)
- `DY_ReRun` (`stage1` + `stage1Compact` only)
- `plot_all` (`plots` only)
- `vbf_dnn` (VBF DNN chain)
- `stage23_all` (`stage2_plot` + `stage3` + `stage3_validate` for every year in `years`, plus the
  merged stage-3 year `2025_2026` when both components are in `years`, plus `stage2_plot_run3`
  when `years` has more than one Run 3 year)

## What each rule does

- `stage1`
  Runs stage-1 production through [run_analysis_pipeline.sh](../run_analysis_pipeline.sh) with `-m 1 -Z`
  (`-Z` also writes the cutflow), using `switches_yaml` if set.

- `stage1Compact`
  Runs the compaction step through [run_analysis_pipeline.sh](../run_analysis_pipeline.sh) with `-m compact`, then validates the compacted outputs with [compact_sanity_check.py](../scripts/compact_sanity_check.py).
  If `cleanup_f1_0_after_compact` is true, it then **deletes** the raw `f1_0` stage-1 output for that year (see [Configuration](#configuration)).

- `plots`
  Runs [validation_plotter_unified.py](../plotter/validation_plotter_unified.py) on the compacted stage-1
  outputs, once per combination of the `plot_*` config fields.

- `zpt0`, `zpt1`, `zpt2`
  Run the Z pT fitting/training flow through [run_analysis_pipeline.sh](../run_analysis_pipeline.sh) using:
  - `-m zpt_fit0`
  - `-m zpt_fit1`
  - `-m zpt_fit2`

- `MassCalibrationMC`, `MassCalibrationMCClosure`
  Run the MC mass calibration steps through [run_analysis_pipeline.sh](../run_analysis_pipeline.sh) using:
  - `-m calib`
  - `-m calib_closure`

- `MassCalibrationData`, `MassCalibrationDataClosure`
  Run the data mass calibration steps through [run_analysis_pipeline.sh](../run_analysis_pipeline.sh) using:
  - `-m calib`
  - `-m calib_closure`

- `pu_dnn_train`
  Retrains the jet-level pileup DNN for one year with `-m pu_dnn_train`. Depends on `stage1Compact`.

- `dnn_pre`, `dnn_hpo`, `dnn_train`
  VBF DNN preprocess / Optuna HPO / final training (`-m dnn_pre|dnn_hpo|dnn_train`). One job for all
  `dnn_years` together (default: `years`), so these rules have no `{year}` wildcard. `dnn_pre` depends on
  `stage1Compact` for every year in `dnn_years`.

- `dnn_preprocess`, `dnn_region`, `dnn_scoredump`, `dnn_binscan` (with `dnn_chain: true`, one job per `jj_eta_regions` entry)
  Make the region's fold tables on Dask Gateway (`use_gateway`), run its HPO and final trainings (on Ray with
  `dnn_hpo_backend: ray`), dump its nominal stage-2 scores under `<save_postfix>_ScoreDump`, and scan its
  binning into `configs/MVA/VBF/dnn_binning.yaml` (report in `validation/dnn_binning_scan/`). `stage2` then
  waits for the binning. `dnn_scoredump` refuses an existing dump directory: move it aside or change
  `save_postfix`. `dnn_binscan` refuses to replace a binning entry unless `FORCE_BINSCAN=1` is exported.
  A region with an `OK` line in `logs/<run_tag>/dnn_status.log` is not trained again. The line also stores a hash
  of the training YAML (`cfg=`): if the YAML has changed since, the rule stops instead of reusing the old model
  (`workflow/dnn_config_check.py`; comments don't count, older lines without `cfg=` are accepted).
  On Ray, the job fails if trials run but none finishes for 6 h, if one fold trains longer than 6 h, or if a
  GPU task was restarted more than 20 times; waiting for a GPU does not count (`hpo_ray.py --stall-hours`,
  `--max-restarts`).

- `stage2`, `stage2_plot`, `stage3`
  Per-year stage-2 histograms (`-m 2`), stage-2 plots (`-m 2p`) and stage-3 datacards (`-m 3`). `stage2`
  depends on `stage1Compact` for its year and on `dnn_train`, because it evaluates the VBF DNN.

- `stage2_plot_run3`
  Stage-2 data/MC plot of the VBF DNN score summed over all Run 3 years in `years` (nominal
  histograms, luminosity summed from the dataset YAMLs' `Data.total_lumi_pb`). Runs `-m 2p` over those
  years, which also redoes the cheap per-year plots. All stage-2 DNN plots go to
  `validation/stage2_dnn_score/<label>/<save_postfix>[_<jj_eta_region>][_NoSyst]/<year>/DNN_score_vbf_<region>[_log].{pdf,txt}`
  (`<year>` = `Run3` for this rule).

- `stage3_validate`
  Mandatory check of the stage-3 shape templates before any fit, one job per stage-3 year. It runs
  [plot_template_systematics.py](../scripts/plot_template_systematics.py) (one PNG+PDF per nuisance,
  showing nominal/Up/Down per process with Up/nominal and Down/nominal ratios, plus
  `systematics_summary.csv`) and
  [plot_template_negative_bins.py](../scripts/plot_template_negative_bins.py) (nominal shapes per
  process, negative bins marked). Outputs go to
  `validation/stage3_templates/<label>/<save_postfix>[_<jj_eta_region>]/`:
  `template_systematics/<year>/` and `templates_nominal_<year>.pdf`. The job **fails** on a hard
  error -- a non-finite bin, or a negative bin in any non-data template (stage-3 clips negative
  bins to zero, so one surviving means the templates are broken); the errors are listed in
  `template_systematics/<year>/validation_errors.txt`. Everything else is a warning in the CSV and
  the log, to review before trusting a fit: `missing Up/Down`, `up==down!=nominal` (a variation
  whose effect does not depend on its direction -- usually a bug, see
  [known issues](known_issues.md)), `same-sign shift`, and a yield shift above 50%.

- `summary`
  Prints the SUCCESS/FAILED counts from `logs/<run_tag>/failed_jobs.log` and fails if any job failed.

## Configuration

The workflow behavior is controlled through [workflow/config.yaml](../workflow/config.yaml). Update it
before launching large runs. Every field can also be set per invocation without editing the file, e.g.
`--config use_existing_stage1=True`.

General:

- `hmm_base` -- filesystem base for the ntuple area.
- `years` -- years to run over.
- `run_tag` -- names the output, `logs/<run_tag>/` and `state/<run_tag>/` directories.
- `use_gateway`, `cluster_index` -- run on the Dask Gateway cluster with this index.

Stage-1:

- `switches_yaml` -- standalone switches file used by `stage1` instead of
  `configs/switches/switches_official.yaml`.
- `prestage_tag` -- stage-1 reads `prestage_output/processor_samples_<year>_NanoAODv<v>_<tag>.json` instead of
  the plain file (passed as `PRESTAGE_TAG`). Use `LumiSplit` for the Summer24 MC split across 2024/2025/2026 by
  luminosity (see [2024 / 2025-26 Year Grouping and MC Split](Run3_2024_2025_2026_MC_split.md)). Empty = plain file.
  Default is a per-year map: `LumiSplit` for 2024/2025/2026, plain file for all other years. A plain string
  (`--config prestage_tag=<tag>`) applies to **all** years, so don't pass `LumiSplit` when running 2022/2023.
- `cleanup_f1_0_after_compact` -- after `stage1Compact` passes its sanity check, `rm -rf` the raw `f1_0`
  output for that year. **Irreversible**; only the compacted output is kept.

Skipping upstream steps:

- `use_existing_stage1` -- skip the stage-1 / `stage1Compact` dependencies of `plots`, `zpt0`, the
  `MassCalibration*` rules, `dnn_pre`, `pu_dnn_train` and `summary`, and drop stage-1 from `all` /
  `all_stage1`. Use when stage-1 output for `run_tag` already exists.
- `stage23_standalone` -- drop all inputs of `stage2` (`stage1Compact` and `dnn_train`), so stage-2/3 run on their own.
- `plots_standalone` -- drop only the `stage1Compact` input of `plots`, so plots run on existing `compacted/`
  output (e.g. after `cleanup_f1_0_after_compact` removed `f1_0` and the compact marker is gone). Unlike
  `use_existing_stage1`, every other rule keeps its stage-1 dependencies.

`use_existing_stage1`, `stage23_standalone` and `plots_standalone` only remove Snakemake's dependency checks: they do not
confirm that the stage-1 output or DNN model actually exist. If they are missing, the job fails when it runs.

VBF DNN:

- `dnn_config`, `dnn_years`, `dnn_jj_eta_region` -- VBF DNN training config, the years it is trained on,
  and an optional `JJ_ETA_REGION` override.
- `dnn_chain`, `dnn_hpo_trials` -- per-region DNN chain (see `dnn_region` above) and its number of HPO trials
  (default 50), which also sets the HPO label `v1_multifold_<trials>Trials`. Needs `dnn_model_label: ""`.
- `dnn_hpo_backend: ray` -- HPO and final trainings on the AF Ray GPU cluster (session without a GPU), with up to
  `dnn_ray_max_workers` (15) workers of `dnn_ray_cpus_per_worker` (8) CPUs and `dnn_ray_ram_per_worker_gb` (32) GB;
  4 CPUs + 16 GB gets more GPUs.
- `dnn_use_existing_models` -- with `dnn_chain`, skip training: `dnn_scoredump` uses the models already in
  `dnn/trained_models/<label>/`, e.g. to scan the binning only by requesting `state/<run_tag>/dnn_binscan_<region>.done`.
- `dnn_model_label` -- load the stage-2 VBF DNN from `dnn/trained_models/<dnn_model_label>/` instead of
  this `run_tag`'s label (passed to the pipeline as `MODEL_LABEL`). Training output is unaffected.
- `dnn_model_years` -- years part of the model directory name to load (passed as `MODEL_YEARS`), e.g. all
  Run-3 years to use the combined-year model. Empty means each stage-2 job looks for a model named after its own year.

Stage-2 / stage-3:

- `with_variations` -- run `stage2`, `stage2_plot` and `stage3` with systematic variations (passed as
  `WITH_VARIATIONS=1`). Default `false` = nominal only, and the stage-2 output directory gets a `_NoSyst` suffix.
- `save_postfix` -- output-directory postfix shared by `stage2`, `stage2_plot` and `stage3` (the `-o` flag
  of `run_analysis_pipeline.sh`). Empty = the date the Snakemake command started, e.g. `Sep29_2026`.
- `jvm_event_veto` -- `true` drops events with a jet in a jet-veto-map region (Run 3, jet-mode stage-1) in the plots,
  Z-pT, mass calibration, VBF DNN and stage-2/3. Stage-1 and compaction are shared with a run without the veto; every
  later step writes to `*_JVMEventVeto` directories and `state|logs/<run_tag>_JVMEventVeto`. The tag is also added to
  `save_postfix` and `dnn_model_label`, so that DNN must have been trained with the veto. Do not export
  `JVM_EVENT_VETO` yourself; Snakemake refuses it.
- `jj_eta_region` -- dijet |eta| phase space for `stage2`, `stage2_plot` and `stage3` (passed as
  `JJ_ETA_REGION`): `all` (default) or one of `PAIR_JJ_ETA_REGIONS` in
  [modules/selection.py](../modules/selection.py), e.g. `jj_both_central`, `jj_non_central`. It also selects
  the DNN model directory `<model years>_h-peak_vbf_<jj_eta_region>`.
- `dy_matched_jets` -- how `stage2` splits every DY sample (DY inclusive and the VBF-filter DY) into
  sub-processes, passed as `DY_MATCHED_JETS` (`run_stage2_vbf.py --dy_matched_jets`):
  - `reco_012` (default): by how many of the two selected VBF jets (jet1, jet2; nominal jets, also
    used for every systematic variation) have a matched generator jet in NanoAOD
    (`jet{1,2}_hasMatchedGenJet_nominal`, i.e. `Jet_genJetIdx != -1`): `<sample>_recoMatched0J/1J/2J`,
    so DY with 0, 1 or 2 "real" (non-pileup) VBF jets.
  - `gen_2j`: by whether the event has at least two generator jets isolated (dR > 0.3) from the
    hard-process leptons (`gjj_mass > 0`): `<sample>_matched01J` / `<sample>_matched2J`. This looks at
    gen jets only, not at the two selected reco jets, so it is not `reco_012` with 0J + 1J merged.

  The two schemes write different file names and refuse to share a stage-2 directory: switching
  needs a new `save_postfix`. Stage-3 detects the scheme from the histogram names.
- `dy_scheme` -- how `stage3` groups the split DY into datacard processes, passed as `DY_SCHEME`
  (`run_stage3_vbf.py --dy_scheme`). Each process gets a free normalisation
  (`XSecAndNorm<year><tag> rateParam [0.2,5]`) and its own `LHERen`/`LHEFac`/PDF nuisances:
  - `matched` (default): one process per stage-2 category (`reco_012`: `DY_recoMatched0J/1J/2J`;
    `gen_2j`: `DY_matched01J/2J`). Cards in `stage3_datacards_<save_postfix>`.
  - `merge01` (`reco_012` only): `DY_recoMatched01J` (0J + 1J summed) and `DY_recoMatched2J`. Cards in
    `stage3_datacards_<save_postfix>_DY01`.
  - `separate`: DY and DYVBF as processes instead of the matched-jet split. Cards in
    `stage3_datacards_<save_postfix>_DYsep`.

  Only `stage3` and later depend on it, so a second run with another `dy_scheme` reuses the stage-2
  histograms. `stage3_validate` and the stats rules read the suffixed directory automatically; when
  running `run_stats_pipeline_VBF.sh` by hand, pass the suffixed postfix as `-o` (e.g. `-o <postfix>_DY01`).

Plotting (`plots` rule):

- `plot_vbf_filter_study` -- pass `--vbf_filter_study` to the plotter.
- `plot_categories` -- subset of `nocat` / `vbf` / `ggh`.
- `plot_njets_plots` -- per non-vbf category, which of `inclusive` / `0` / `1` / `2` jet bins to plot.
- `plot_jj_eta_regions`, `plot_single_jet_eta_regions` -- dijet / single-jet eta-region splits.
- `plot_zpt_modes` -- `withzpt` and/or `nozpt`.
- `plot_var_sets` -- `minset` and/or `fullset`.
- `plot_extra_variables` -- extra variable groups from `configs/variables/variable_lists.py`.
- `plot_output_suffix` -- suffix on the plot output directory, so a rerun with different settings does
  not overwrite earlier plots.

Z pT:

- `zpt.*`

## Common commands

### Run the full workflow

```bash
snakemake -s workflow/Snakefile \
  -j 1 \
  --resources gateway=1 \
  --rerun-incomplete \
  --restart-times 3 \
  --latency-wait 60
```

### Run with an explicit config file

```bash
snakemake -s workflow/Snakefile \
  --configfile workflow/config.yaml \
  -j 1 \
  --resources gateway=1 \
  --rerun-incomplete \
  --restart-times 3 \
  --latency-wait 60
```

### Run only plotting targets

```bash
snakemake -s workflow/Snakefile plot_all \
  -j 1 \
  --resources gateway=1 \
  --rerun-incomplete \
  --restart-times 3 \
  --latency-wait 60 \
  --config use_existing_stage1=True
```

To skip the dependency for `plots` alone, use `--config plots_standalone=True` instead; add
`'years=["2023BPix","2024"]'` to `--config` to restrict the years.

Without `use_existing_stage1=True` (or `plots_standalone=True`), `plots` first schedules `stage1`/`stage1Compact` for any year whose
`.done` marker is missing.

### Run only the compaction step

Outside Snakemake, compact an existing stage-1 output directly:

```bash
bash run_analysis_pipeline.sh -c configs/datasets/dataset_nanoAODv12_run3.yaml -v 12 \
    -l <label> -y "2022preEE,2022postEE" -m compact -k
```

`-k` runs on the Dask Gateway cluster; 
`-F` redoes compaction even if a compacted output already exists;
`-D` adds the DNN score during compaction. The per-chunk cutflow shards are merged (`cutflow_merge`) first, so they survive a later `f1_0` cleanup.

### Run only the DNN

```bash
# VBF DNN (dnn_pre -> dnn_hpo -> dnn_train)
snakemake -s workflow/Snakefile vbf_dnn \
  -j 1 --rerun-incomplete --restart-times 3 --latency-wait 60 \
  --config use_existing_stage1=True

# Pileup DNN, one year
snakemake -s workflow/Snakefile state/<run_tag>/pu_dnn_train_2024.done \
  -j 1 --rerun-incomplete --restart-times 3 --latency-wait 60 \
  --config use_existing_stage1=True
```

If `dnn_train.done` already exists, `vbf_dnn` has nothing to do. Add `--forcerun dnn_pre` to rerun the
whole chain, or `--forcerun dnn_train` to retrain only.

### Run only stage-2 and stage-3

```bash
snakemake -s workflow/Snakefile stage23_all \
  -j 4 \
  --resources gateway=1 \
  --rerun-incomplete \
  --restart-times 3 \
  --latency-wait 60 \
  --config stage23_standalone=True
```

This runs `stage2` -> `stage2_plot` and `stage3` -> `stage3_validate` for every year in `years`.
Check the `stage3_validate` outputs (see [What each rule does](#what-each-rule-does)) before running
the significance/limit fits on these templates. For a single year, request
`state/<run_tag>/stage3_<year>.done` instead of `stage23_all`. Years already marked done are skipped;
add `--forcerun stage2` to redo them.

To include systematic variations, add `with_variations=True` to `--config` (or set it in
[workflow/config.yaml](../workflow/config.yaml)). It applies to all three rules at once. Keep it that way:
`stage2_plot` finds the stage-2 output by its `_NoSyst` suffix, so the rules must agree. The `.done`
markers do not record which setting was used, so a year that already ran nominal-only needs
`--forcerun stage2` to rerun with variations.

To restrict the VBF selection to one dijet-eta region, add `jj_eta_region=<region>` (e.g.
`jj_both_central`). All three rules get the same region. It is also added to their state and log names
(`state/<run_tag>/stage3_<year>_<region>.done`), so each region runs and is tracked separately from the
`all` run and from each other. For the two-region stats combination (`run_stats_pipeline_VBF.sh -m 12`),
run this once with `jj_both_central` and once with `jj_non_central`:

```bash
snakemake -s workflow/Snakefile stage23_all \
  -j 4 --resources gateway=1 --rerun-incomplete --restart-times 3 --latency-wait 60 \
  --config stage23_standalone=True jj_eta_region=jj_both_central
```

`stage2_plot` and `stage3` also find the stage-2 output by its `save_postfix`. By default this is fixed
once, at the date the Snakemake command starts, so a single invocation stays consistent even past
midnight. If you resume on a later day, or want to run only `stage2_plot`/`stage3` on an existing stage-2
output, set `save_postfix` to the postfix that stage-2 output was written with (e.g.
`--config save_postfix=Sep28_2026`).

### Stage-2 with a DNN model from a different run tag

By default stage-2 loads the model from

```
dnn/trained_models/<label>/<model years>_h-peak_vbf_<jj_eta_region>/trained_best_optuna_<HPO_LABEL>/fold*/best_torchscript.pt
```

where `<label>` is `Run2_nanoAODv<nano>_<run_tag>` or `Run3_nanoAODv<nano>_<run_tag>` depending on the
year, and `<model years>` is the stage-2 job's own year. To reuse a model trained under another tag, e.g.
the combined-year Aug30 model:

```yaml
# workflow/config.yaml
dnn_model_label: "Run3_nanoAODv12_FilterEvents_Aug30_tightPassLepVeto_OfficialRecomendation_Systematics"
dnn_model_years: ["2022preEE", "2022postEE", "2023", "2023BPix", "2024", "2025", "2026"]
```

Set `dnn_model_years` whenever the model directory only has a combined-year model: stage-2 runs one year
at a time, so without it each job looks for `<year>_h-peak_vbf_<jj_eta_region>` and fails if that is
missing. `<jj_eta_region>` comes from the `jj_eta_region` config field when it is not `all`, otherwise
from `analysis.jj_eta_region` in `dnn_config`. The selection region and the model's training region are
therefore the same whenever `jj_eta_region` is set, and the model directory for that region must exist.
Outside Snakemake, the same override is the `MODEL_LABEL` / `MODEL_YEARS` env vars of
[run_analysis_pipeline.sh](../run_analysis_pipeline.sh).

### Force rerun a rule

```bash
snakemake -s workflow/Snakefile \
  -j 1 \
  --resources gateway=1 \
  --rerun-incomplete \
  --restart-times 3 \
  --latency-wait 60 \
  --forcerun stage1Compact
```

### Rerun plots without reopening the full DAG

```bash
snakemake -s workflow/Snakefile plot_all \
  -j 3 \
  --resources gateway=1 \
  --rerun-incomplete \
  --restart-times 3 \
  --latency-wait 60 \
  --allowed-rules plots \
  -R plots \
  --config use_existing_stage1=True
```

## Inspect workflow state

### Summary table

```bash
snakemake -s workflow/Snakefile --summary
```

```bash
snakemake -s workflow/Snakefile --summary | python workflow/summary_table.py
```

### Live status page (browser)

Every real `snakemake` run starts a self-refreshing status page in the AF session. How to open,
restart and extend it is described in [AF Status Pages](af_status_pages.md).

### Visualize the DAG

```bash
snakemake -s workflow/Snakefile --dag | dot -Tpng > dag.png
snakemake -s workflow/Snakefile --dag | dot -Tpdf > dag.pdf
```

### Visualize the rule graph

```bash
snakemake -s workflow/Snakefile --rulegraph | dot -Tpng > rulegraph.png
snakemake -s workflow/Snakefile --rulegraph | dot -Tpdf > rulegraph.pdf
```

## Notes

- The Snakemake workflow now uses [run_analysis_pipeline.sh](../run_analysis_pipeline.sh) for analysis production.
- `use_existing_stage1` / `stage23_standalone` in [workflow/config.yaml](../workflow/config.yaml) let you run plotting, the DNNs, or stage-2/3 on already produced upstream outputs without regenerating them (see [Configuration](#configuration)).
- Plotting, Z pT, and mass calibration should ideally consume explicit input paths from the workflow configuration or command construction rather than relying on unrelated defaults in external YAML files.

## Known cleanup direction

One workflow-design issue to keep improving is input-path ownership:

- plotting
- Z pT
- mass calibration

These steps should continue to take their effective input locations from Snakemake-controlled paths and configuration, so the workflow remains reproducible and easy to reroute.
