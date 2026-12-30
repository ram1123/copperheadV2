---
title: VBF Statistics Pipeline
---

## VBF stats pipeline

After `stage3` has produced the datacards, run the Combine chain with
[run_stats_pipeline_VBF.sh](../run_stats_pipeline_VBF.sh). It needs the `combine` pixi environment
(different ROOT pin than `default`) and does **not** rebuild stage-2/stage-3; run those first.

```bash
./enter_pixi.sh combine
bash run_stats_pipeline_VBF.sh -m 11 -y Run3 -l label_for_ntuple
```

`-y` takes a single year or a pseudo-year (`Run3`, `Run2`, `Run2Run3`) that combines the already-built
per-year cards. It also accepts a comma-separated list, but then every step runs once per year; pass
one pseudo-year to get a single combined result.

### Modes

| `-m` | Name | What it runs |
| --- | --- | --- |
| `4` | `combine_vbf` | Build the VBF datacard + Combine workspace |
| `5` | `combine_vbf_significance` | Signal and stat-only significance fits |
| `6` | `combine_vbf_summary` | (Re)collect the significance summary CSV only |
| `7` | `combine_vbf_impacts` | Nuisance impacts, Asimov `r=1` and `r=0` |
| `8` | `combine_vbf_lhscan` | 1D likelihood scan (Asimov, `r=1` injected) |
| `9` | `combine_vbf_all` | `4` + `5` + significance summary |
| `10` | `combine_vbf_limit` | Expected 95% CL limit (`AsymptoticLimits --run blind`) + limit summary |
| `11` | `vbf_limit` | `9` + `10`: card, workspace, significance, expected limit, both summaries |
| `12` | `combine_vbf_jjregions` | Combine the `jj_both_central` + `jj_non_central` cards into one, then significance + limit |
| `13` | `combine_vbf_jjregions_impacts` | Same combination as `12`, then impacts |
| `14` | `combine_vbf_jjregions_lhscan` | Same combination as `12`, then the likelihood scan |

`./run_stats_pipeline_VBF.sh -h` prints the full description of every mode.

!!! warning "Blinded analysis"
    No mode fits real data. Impacts run on Asimov datasets with `r=1` (signal injected) and `r=0`
    (background-only) instead of an observed scenario, and limits are expected limits only.

!!! note "jj η-region runs"
    `JJ_ETA_REGION` (default `all`) must match the stage-2/3 run being targeted; a mismatch shows up
    as `Missing VBF SR/SB datacards for <year>`. Modes `12`–`14` need modes `4`/`9`/`11` already run
    under both `JJ_ETA_REGION=jj_both_central` and `JJ_ETA_REGION=jj_non_central`.
    `JJ_COMBINE_REGIONS` overrides the region pair (e.g.
    `jj_both_central,jj_one_fwd25_one_central,jj_both_fwd25`).

## χ²/NDF for a blinded fit

To compute χ²/NDF when fitting only the sideband regions of a blinded analysis, use
`chi2_ndf_manual()` in [docs/demo/blindedChi2NDF/chi2Ndf.py](../docs/demo/blindedChi2NDF/chi2Ndf.py), which also
demonstrates how to call it.

## ggH QCD-scale uncertainty in the VBF cards

ggH gets `LHERen_ggH` and `LHEFac_ggH` (µR and µF, shape and yield, correlated across years) from the scale
weights of its own sample. They replace the inclusive `QCDscale_ggH` lnN (-7/+4%), which is too small for ggH
events with two VBF-like jets: µR alone moves the ggH yield in the 2024 signal region by about -18/+26%. Run 2
used 23-26% (`XSecAndNormHmm`) in the VBF channel of the final combination.

- The scale weights are part of the systematic variations, so cards made with `--no_variations` have no ggH scale uncertainty.
- In a VBF+ggH combination, the ggH scale uncertainty is now uncorrelated between the two channels, as in Run 2.
- This is a stand-in for the LHCHWG ggH STXS scheme (`To-Do.md` section 11).

## Generator-model systematics (parton shower, alternative samples)

Both are off by default. They need extra inputs at every stage, so they are switched on explicitly.

**Parton-shower ISR/FSR weights** (`ps_isr`, `ps_fsr`). **No process gets these nuisances at the moment**, to
keep the Run-2 VBF setup (HIG-19-006): there, only the VBF signal and EWK Zjj have a shower uncertainty,
the full Pythia8/Herwig7 difference (`ps_herwig_VBF` and `ps_pythia_EWK` below). So the cards have a shower
uncertainty only when `--alt_sample_systs` is on.

Stage-1 and stage-2 can still produce the variations; stage-3 ignores them. To turn them on for a study, list
the processes under `ps_isr`/`ps_fsr` in `decorrelation_scheme` (`stage3/make_templates.py`), which gives one
nuisance per process (the matched DY components share `DY`). Don't add EWK (its Herwig7 nominal has no ISR/FSR
weights) or the VBF signal (it would partly count the shower twice). The suggestion to add them for DY, top,
diboson and ggH is in `To-Do.md` section 10.

To produce the variations:

1. The prestage JSON must carry `psSumwRatio`, the whole-sample mean of each PSWeight entry, so the
   weights only change acceptance and shape, not the normalization. `run_prestage.py` (mode `-m 0`)
   and `scripts/split_prestage_by_year_lumi.py` write it for every MC sample, from the same `Runs`
   tree read as `sumGenWgts` (MiNNLO: sign(genWeight)-weighted, from `Events`). It is `None` for
   samples without a 4-entry PSWeight (e.g. the Herwig7 dummy).

    Prestage JSONs made before this change don't have it: rerun the prestage for the year (and the
    lumi split for 2024–2026) to add it.

2. Stage-1 with such a prestage JSON and a switches profile with `do_ps_wgt` on for the year
   (`configs/switches/switches_final.yaml` has it on for Run 3). Stage-1 then writes the ratio columns
   `ps_{isr,fsr}_{up,down}`; samples with a dummy or absent PSWeight (e.g. Herwig7) get unity ratios,
   and a sample with a real PSWeight but no `psSumwRatio` stops stage-1 with an error.
3. Stage-2 with `--ps_weights` (Snakemake `ps_weights=True`, or `STAGE2_PS_WEIGHTS=1`) turns them
   into `wgt_ps_*` variations. A Run-3 MC sample without the four columns stops stage-2 with an error,
   because one such sample would drop its group's PS nuisances.
   Run-2 years only get a warning (`do_ps_wgt` is off for Run 2).

**Alternative-sample two-point systematics** (`run_stage3_vbf.py --alt_sample_systs`):

| Nuisance | Group | Nominal vs alternative | Mode |
| --- | --- | --- | --- |
| `ps_herwig_VBF` | qqH | `vbf_powheg` (2022: `vbf_powheg_dipole`) vs `vbf_powheg_herwig` | shape (Down mirrors Up) |
| `tune_CP5_VBF` | qqH | `vbf_aMCatNLO` vs `vbf_aMCatNLO_TuneCP5Up/Down` | normalization |
| `tune_CP5_ggH` | ggH | `ggh_amcatnlo` vs `ggh_amcatnlo_TuneCP5Up/Down` | normalization |
| `ps_pythia_EWK` | EWK | `ewk_mmjj_mll_105_160` (Herwig7) vs `ewk_mmjj_mll_105_160_mjj120` (Pythia8) | shape (Down mirrors Up) |

Stage-2 must histogram the alternative samples (nominal only) with `--alt_samples <samples>`
(Snakemake `alt_samples=...`, or `STAGE2_ALT_SAMPLES=a,b`); stage-3 needs `--alt_sample_systs`
(Snakemake `alt_sample_systs=True`, or `ALT_SAMPLE_SYSTS=1`). A nuisance whose input histograms are
missing is skipped with a warning. In Snakemake, `ps_weights`, `alt_samples` and `alt_sample_systs` are
rule params: changing them reruns stage-2/stage-3 even for an existing `run_tag` and postfix. Stage-2
only fills missing histograms, so adding `alt_samples` works in place, but changing `ps_weights` stops
with an error if the postfix already has histograms made with the other setting: use a new postfix.

```bash
snakemake -s workflow/Snakefile stage23_all -j 2 --resources gateway=1 --rerun-incomplete --restart-times 3 --latency-wait 60 \
  --config alt_sample_systs=True \
  alt_samples=vbf_powheg_herwig,vbf_aMCatNLO,vbf_aMCatNLO_TuneCP5Up,vbf_aMCatNLO_TuneCP5Down,ggh_amcatnlo,ggh_amcatnlo_TuneCP5Up,ggh_amcatnlo_TuneCP5Down,ewk_mmjj_mll_105_160_mjj120 \
  run_tag=<stage-1 label> 'years=["2024"]'
```

Check the new templates with `scripts/plot_template_systematics.py` before any significance or limit.
