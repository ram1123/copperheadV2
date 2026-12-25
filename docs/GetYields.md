---
title: Get Yields
---

# Get yield

The main script is [get_yields.py](../scripts/get_yields.py). It reads stage-1 parquet files and computes raw event counts and weighted yields after applying the standard category and region selections.

How to run:

```bash
python scripts/get_yields.py \
   --input /work/projects/hmm/yun79/hmm_ntuples/copperheadV1clean/Run2_NanoV12_Apr24_2026_JetHornPuId_JerStrat3_UpdatedBtagWp_wQgl/stage1_output \
   -y 2017
```

The `--input` path should point to the `stage1_output` directory. The script then resolves the per-year input automatically and will prefer `compacted` over `f1_0` when the compacted directory exists.

Without further options it computes the **`vbf` category in the `h-sidebands` region**, cut-based,
for every sample in the sample config, with the Z-pT weight divided out of the MC weights.
Use the [selection grid options](#choosing-regions-categories-and-jet-selections) to get other
categories and regions. Each sample is read once and every selection is applied to it.

It writes two CSV files:

- **per-sample yields** (`--output-csv`, default under `validation/figs/yields/`): one row per
  (year, sample, region, category, `jj_eta_region`, `njets_selection`) with `raw_events`, `yield`,
  and their split by jet multiplicity (`raw_events_0j/1j/2plusj`, `yield_0j/1j/2plusj`).
  For data, `yield` is the raw count.
- **summary** (`--summary-output-csv`): data, signal (ggH, VBF) and background (per group) sums
  for each selection, plus S/sqrt(S+B), S/B, data/MC and the jet-multiplicity fractions.

## Sample list source

The list of samples to process is read from:

- [configs/samples/samples_DY105.yaml](../configs/samples/samples_DY105.yaml) (default of this script)

Its Run-3 DY sample covers only 105 < mll < 160 GeV. For Run-3 `z-peak` or `full` yields use
`--sample-config configs/samples/samples.yaml` (inclusive DY); the script warns otherwise.

A listed sample without parquet files stops the script before anything is read. With
`--allow-missing-samples` it counts as zero and is listed at the end.

Inside [get_yields.py](../scripts/get_yields.py), this is done through:

```py
get_bkg_sig_dicts(
    yaml_path=args.sample_config,
    year=year,
)
```

## Selection source

The event selection is defined in [modules/selection.py](../modules/selection.py).
The script applies it through `applyRegionCatCuts` (cut-based) or `applyRegionCatCutsByScore`
(`--categorizer transformer-score`), one call per selection:

```py
selection.applyRegionCatCuts(
    events,
    category=category,              # nocat, vbf, ggh, bJetVeto
    region_name=region,             # z-peak, h-peak, h-sidebands, signal, full
    process=process,
    variation="nominal",
    jj_eta_region=jj_eta_region,    # "all" = no cut
    njets_selection=njets_selection,  # "inclusive" = no cut
    year=year,
)
```

## How the categories are defined

The categories nest (see `CATEGORIES` and `_select` in [modules/selection.py](../modules/selection.py)):

```
nocat        all events, no cut
└─ bJetVeto  events with no b-tagged jets (b-tagged events belong to VH/ttH)
   ├─ vbf    bJetVeto events that are VBF-tagged
   └─ ggh    bJetVeto events that are not VBF-tagged
```

so `vbf` + `ggh` = `bJetVeto`.

- **VH/ttH veto** (`_other_production_veto`), applied to every category except `nocat`:
  - b-jet veto (always on): an event is removed if it has ≥ 2 loose b-tagged jets, or
    ≥ 1 medium b-tagged jet, in Run 3 at any jet multiplicity (agreed Run-3 veto; until
    2026-12-18 only with ≥ 2 jets), in Run 2 only with ≥ 2 jets (AN-19-124).
  - VH veto (only with `do_VH_veto=True`; `get_yields.py` keeps it off): an event is
    also removed if it has a fat jet (`nfatJets_drmuon > 0`) or `MET_pt ≥ 150` GeV.
- **VBF tag, cut-based** (`_cutbased_vbf_tag`): the `vbf_tag_override` column if the events
  have it, otherwise `jj_mass > 400`, `jj_dEta > 2.5` and `jet1_pt > 35`.
- **VBF tag, transformer** (`_score_vbf_tag`, `--categorizer transformer-score`):
  `transf_vbf_score / (transf_vbf_score + transf_ggh_score)` above `TRANSFORMER_VBF_FRACTION_CUT`.

Mass regions (`_MASS_REGION_WINDOWS`), in GeV: `z-peak` 70–110, `h-peak` 120–130,
`h-sidebands` 110–120 and 130–150, `signal` = h-sidebands + h-peak (110–150),
`full` = z-peak + signal (70–150). Alternative (default until 2026-12-22): `h-peak-115-135` and
`h-sidebands-110-115-135-150`.

## Choosing regions, categories and jet selections

Four options set which selections are computed. Each takes one or more values, or `every`
for all valid values of that option; the script computes every compatible combination.

| Option | Values | Default |
|---|---|---|
| `--regions` | `z-peak`, `h-peak`, `h-sidebands`, `signal`, `full` | `h-sidebands` |
| `--categories` | `nocat`, `vbf`, `ggh`, `bJetVeto` | `vbf` |
| `--jj-eta-regions` | `all` (no cut), the two-jet regions (`jj_both_central`, `jj_non_central`, `jj_one_fwd25_one_central`, …) and the single-jet regions (`single_central`, `single_fwd25`, `single_he`, `single_fwd30`) | `all` |
| `--njets-selections` | `inclusive` (no cut), `0`, `1`, `2` (= ≥ 2 jets) | `inclusive` |

Combinations that the selection rejects or that can only be empty are skipped, for example
a 0-jet selection with a jet-eta region, a two-jet region with `--njets-selections 1`, or
cut-based `vbf` with 0 or 1 jets.

Example: ggH and VBF yields in the signal and sideband regions, split by jet multiplicity:

```bash
python scripts/get_yields.py \
   --input /work/projects/hmm/<user>/hmm_ntuples/copperheadV1clean/<label>/stage1_output \
   -y 2022preEE \
   --regions h-peak h-sidebands \
   --categories vbf ggh \
   --njets-selections inclusive 0 1 2
```

## Other options

| Option | What it does |
|---|---|
| `--categorizer transformer-score` | Use the transformer scores for the VBF tag instead of the cut-based one. |
| `--data-only`, `--data-glob` | Only process data (glob, default `data*`; e.g. `'data_[C-G]'` drops `data_B`). |
| `--samples SAMPLE=DIR ...` | Process these sample directories instead of `--input` + `--sample-config`. Each `DIR` contributes every parquet file under it. Needs a single `-y` year. A directory without parquet files is an error. |
| `--keep-zpt-weight` | Use `wgt_nominal` as stored. By default the Z-pT weight (`separate_wgt_zpt`) is divided out. |
| `--no-summary` | Skip the summary table (it needs the sample groups from `--sample-config`). |
| `--json-output FILE` | Also write the per-sample rows as JSON, the input of `--compare`. |
| `--compare REF NEW` | Only compare two `--json-output` files (see [below](#comparing-two-json-outputs-ci-check)). |

Columns that a sample does not have (e.g. `gjj_mass`, `separate_wgt_zpt`) are skipped when
reading; a column the selection needs still gives an error.

## Counting events in a custom mass window (no category / region cut)

`get_yields.py` only knows the fixed mass regions above (`--regions`; `--categories nocat`
gives them with no category cut). For any other mass window, or just a fast event count
in a window, use:

- [count_dimuon_mass_window.py](../scripts/count_dimuon_mass_window.py)

The compacted stage-1 parquet is **not** mass-window filtered — it holds the full
`dimuon_mass` spectrum after the baseline dimuon selection (two good opposite-charge muons,
trigger, PV, etc.). This script reads only the `dimuon_mass` column (fast, ~10 s for a full
year of data, no Dask) and counts.

```bash
python scripts/count_dimuon_mass_window.py \
   --input /work/projects/hmm/shar1172/hmm_ntuples/copperheadV1clean/Run3_nanoAODv15_FilterEvents_Aug30_tightPassLepVeto_OfficialRecomendation/stage1_output \
   -y 2025 --samples 'data_[C-G]' --mass-min 70 --mass-max 110 --breakdown
```

- `--input` — same as `get_yields.py`: point at `stage1_output`, it resolves the per-year
  path and prefers `compacted/` over `f1_0/`.
- `--samples` — sample-dir glob(s), default `data*`. Bracket classes work, so
  `'data_[C-G]'` drops `data_B`.
- `--mass-min` / `--mass-max` — window edges in GeV (default `70` / `110`).
- `--field` — mass branch (default `dimuon_mass`).
- `--breakdown` — also print a fixed mass-bin distribution table (useful sanity check: the
  `[115,135)` bin equals `get_yields.py`'s "nocat h-peak-115-135", and `[110,115)+[135,150)` equals
  "nocat h-sidebands-110-115-135-150").

Example output (2025 data, eras C–G):

```
rows on disk (no window)  : 83718768
count 70 < dimuon_mass < 110 : 75960754

mass distribution (GeV bins):
  [     0,     60) : 4201627
  [    60,     70) : 1421618
  [    70,     76) : 1359741
  [    76,    106) : 74092153
  [   106,    110) : 508860
  [   110,    115) : 412255
  [   115,    135) : 786345
  [   135,    150) : 271462
  [   150,    200) : 391710
  [   200,    inf) : 272997
```

## Comparing yields

### Comparing two CSV outputs

There is also [compare_yield_csv.py](../scripts/compare_yield_csv.py), which can be used to compare two CSV outputs produced by [get_yields.py](../scripts/get_yields.py). This is useful for checking whether two productions give consistent yields or for spotting regressions.

This will print the summary like:

```bash
====================================================================================================
YEAR: 2022postEE
====================================================================================================
           sample category      region       year  raw_events_A  raw_events_B  raw_events_diff_pct     yield_A     yield_B  yield_diff_pct
            data*      vbf      h-peak 2022postEE          1326          1307            -1.432881 1326.000000 1307.000000       -1.432881
 dyTo2L_M-50_incl      vbf      h-peak 2022postEE         11471         10821            -5.666463 2252.661380 2046.038848       -9.172374
            ewk_*      vbf      h-peak 2022postEE          3835          3799            -0.938722   51.667347   51.237093       -0.832739
     ggh_powhegPS      vbf      h-peak 2022postEE         10953         10278            -6.162695    6.210484    5.763953       -7.189949
         ttjets_*      vbf      h-peak 2022postEE         15632         15207            -2.718782  250.612726  242.916114       -3.071118
vbf_powheg_dipole      vbf      h-peak 2022postEE        326802        321480            -1.628509    6.550290    6.436373       -1.739113
             w*_*      vbf      h-peak 2022postEE          6491          6111            -5.854260   44.101458   41.194833       -6.590770
             zz_*      vbf      h-peak 2022postEE          5232          4892            -6.498471    5.439032    5.075334       -6.686812
            data*      vbf h-sidebands 2022postEE          1139          1120            -1.668130 1139.000000 1120.000000       -1.668130
 dyTo2L_M-50_incl      vbf h-sidebands 2022postEE         10064          9522            -5.385533 1840.600305 1681.217659       -8.659275
            ewk_*      vbf h-sidebands 2022postEE          3278          3244            -1.037218   44.612385   44.102603       -1.142693
     ggh_powhegPS      vbf h-sidebands 2022postEE           182           169            -7.142857    0.107269    0.098133       -8.517135
         ttjets_*      vbf h-sidebands 2022postEE         13901         13532            -2.654485  222.928150  216.068470       -3.077081
vbf_powheg_dipole      vbf h-sidebands 2022postEE          4611          4536            -1.626545    0.094564    0.092808       -1.857152
             w*_*      vbf h-sidebands 2022postEE          5711          5398            -5.480651   38.706532   36.228572       -6.401917
             zz_*      vbf h-sidebands 2022postEE          4533          4248            -6.287227    4.616150    4.339529       -5.992463

====================================================================================================
```

### Comparing two JSON outputs (CI check)

`--compare` checks two `--json-output` files row by row: event counts must match
exactly, yields within `--compare-tolerance` (relative, default `1e-6`). Mismatching rows
are printed and written to `--output-csv` (default `diff_yields.csv`); when everything
agrees that file is removed, so "file absent" means OK.

```bash
python scripts/get_yields.py \
   --compare test/reference/2017_category_yields.json 2017_category_yields.json \
   --output-csv diff_category_yields_2017.csv
```

The stage-1 sync CI (`.github/workflows/sync-stage1.yml`) uses this to check the yields of
the sync samples in every category. It first computes them like this:

```bash
python scripts/get_yields.py -y 2017 --keep-zpt-weight --no-summary \
   --samples data_B=test/output/label_output/stage1_output/2017/f1_0/data_B/0 \
             dy_M-50_aMCatNLO=test/output/label_output/stage1_output/2017/f1_0/dy_M-50_aMCatNLO/0 \
             vbf_powheg_dipole=test/output/label_output/stage1_output/2017/f1_0/vbf_powheg_dipole/0 \
   --regions z-peak h-sidebands h-peak --categories every \
   --jj-eta-regions every --njets-selections every \
   --output-csv 2017_category_yields.csv --json-output 2017_category_yields.json
```

and then compares with `test/reference/<year>_category_yields.json` using
`--compare-tolerance 1e-4` (the references may be made on macOS, where float noise is ~1e-5).
After an intentional change in stage-1 or in `modules/selection.py`, regenerate the
references with `bash scripts/update_sync_references.sh 2017,2022preEE --use-reference-switches`
(see [CVMFS on a local machine](local_cvmfs_setup.md) to run it on a laptop).
