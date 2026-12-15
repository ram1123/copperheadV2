# Reproducing the Sep22 / Oct23 2022preEE stage-1 productions

Two older 2022preEE stage-1 productions are still used as references. Since they were made, CMS POG and
analysis changes (PR #218, #236) changed the selection, the correction payloads and some weights, so the current
code no longer gives the same events. Two switches profiles reproduce them with the current code, for 2022preEE
only. They exist to compare with the old results; they are not a recommendation.

| Profile | Reproduces | Commit | Generated from |
| --- | --- | --- | --- |
| `configs/switches/switches_repro_Sep22_2022preEE.yaml` | `Run3_nanoAODv12_FilterEvents_Sep22_tightPassLepVeto_OfficialRecomendation_Systematics` | `99199e4` | `switches_official_systematics.yaml` |
| `configs/switches/switches_repro_Oct23_2022preEE.yaml` | `Run3_nanoAODv12_FilterEvents_Oct23_tightPassLepVeto_OfficialRecomendation_IPAdditionalLepVeto_Systematics` | `a5cf0cf` | `switches_official_lepton_ip_veto_systematics.yaml` |

Each original was written by more than one stage-1 invocation (`git_info_*.txt` next to the outputs). Sep22: four
at `99199e4` and one at `d41465b`, which only adds the `pdf_excluded_samples` switch (PDF weight columns; nominal
unaffected). Oct23: `a5cf0cf`, and `1fbbfd1` for `dyTo2Mu_M-105To160` (Oct 28), which has no stage-1 code change
relative to `a5cf0cf` (`src`, `modules`, `configs/parameters`, `run_stage1.py`, `data`; its uncommitted changes are
outside stage-1).

Every other year is identical to the source profile. Changed 2022preEE switch values carry a `# REPRO` comment;
parameter overrides (`key: {2022preEE: value}`, merged after `configs/parameters/`) and a "NOT restored" note
sit at the end of each file.

These settings are opt-in and off unless a profile asks for them, so no other profile changes:

- `legacy_electron_veto` (switch, default `false`): Run 3 takes the Run-2 electron-veto branch of
  `src/copperhead_processor.py`, i.e. the veto logic before #236: no iso/IP cuts, or with `do_lepton_ip_veto`
  `pfRelIso03_all < electron_iso_cut` + IP cuts at `electron_pt_cut_lepton_ip_veto`, and the ECAL gap 1.44 < |η| < 1.57
  on electron η (not 1.4442-1.566 on supercluster η; set for a Run-2 year it restores only this gap, i.e. main's
  Run-2 veto). The switch alone keeps the
  current WP80 ID and 10 GeV threshold; the profiles restore WP90 (and Sep22's 20 GeV) with parameter overrides.
- `legacy_muon_veto` (switch, default `false`): Run 3 without the extra-muon veto of the group selection
  (any further muon with pT > 10, Medium ID, FSR-corrected miniIso < 0.4); neither production had it.
- `jer_strat: 5` (`src/corrections/jet.py`, `applyStrat4AllEta`): strategy 4 as it was before 2026-11-13,
  no stochastic smearing for any unmatched jet at all |η|. The current `jer_strat: 4` does that in HE only.

Every restored setting is superseded and must not be used for new results: JEC V3 / JRV1 by V4 / JRV2, no
stochastic smearing at all |η| by the JME HE-only mitigation (`jer_strat: 4`), the leading-muon trigger SF by the
event-level formula with MC efficiencies, and the MUO 2025-08-14 / JME 2025-09-23 payloads by the current ones.

## What the profiles restore

| Item | Current (2022preEE) | Repro setting | Sep22 | Oct23 |
| --- | --- | --- | --- | --- |
| Muon selection on corrected kinematics | on (`muon_id_pt_split: 0` for 2022-23 since the group selection; was 30) | `muon_sel_corrected_kinematics: false`, `muon_id_pt_split: 0` | ✓ | ✓ |
| Trigger-match ΔR | 0.1 | `muon_trigmatch_dr: 0.4` | ✓ | ✓ |
| Muon scale/smearing payload | MUO 2026-06-18 | MUO 2025-08-14 (no `RandomSmearing` table, so the old random generator is used) | ✓ | ✓ |
| Electron veto | WP80, pT > 10, miniIso < 0.4, no IP, gap 1.4442 < \|η_SC\| < 1.566 | `legacy_electron_veto: true`, `electron_id_v12: mvaIso_WP90` | ✓ (no iso/IP, `electron_pt_cut: 20`) | ✓ (pT > 10, `pfRelIso03_all` < 0.25, IP) |
| JER strategy | 4 (HE only) | 5 (all \|η\|) | ✓ | ✓ |
| Extra-muon veto | on (pT > 10, Medium, FSR-corrected miniIso < 0.4) | `legacy_muon_veto: true` | ✓ | ✓ |
| VBF jet ID | Tight | `jet_id: tightPassLepVeto` | ✓ | ✓ |
| FSR recovery and FSR iso/miniIso | ΔR(μ,γ) < 0.4, round-2 iso (NanoAOD-pT sums, ScaRe-pT denominator) | `muon_fsr_max_dr: null`, `muon_fsr_iso_round2: false` | ✓ | ✓ |
| Muon ScaRe lower pT edge | 20 GeV | `muon_scare_pt_min: 26` | ✓ | ✓ |
| Jet veto maps | jet mode (keep event, drop flagged jet) | `do_jet_veto_maps_filterEvents: true`, `do_jet_veto_maps_filterJets: false` (2022preEE) | ✓ | ✓ |
| Jet ID, jet veto map, PU-ID payloads | JME 2026-06-05 | JME 2025-09-23 | ✓ | ✓ |
| Muon ID/iso/trigger SF payload | MUO 2026-06-18 | MUO 2025-08-14 (no `nominal_MCeff`, so the leading-muon trigger SF, as in Sep22) | ✓ | — |
| JEC / JER (MC), JEC (data), JER smearing payload | V4 / JRV2, `jet_jerc` 2026-06-05, `jer_smear` JER-Smearing 2026-09-18 | V3 / JRV1, `jet_jerc` 2025-09-23; data `RunCD_V3` (`Summer22_22Sep2023_V4_DATA: []`, so `getJecDataTag` skips V4); `jer_smear` from jsonpog-integration `POG/JME` (the copy Sep22 used) | ✓ | — |

✓ = restored for that production; — = that production already used the current setting, so no override.

## Not restored

- **fixedWP b-tag SF (Oct23).** Oct23 had `do_btag_wgt: true` with fixedWP L+M SFs; in this code `do_btag_wgt`
  means deepJet shape SFs, so the Oct23 profile keeps it `false`. Compare with the original `wgt_nominal` divided
  by its `separate_wgt_btag`.
- **Muon pT outlier guard** (`MuonScaRe.py`): when the smeared pT is negative, or the ratio of smeared to
  scale-corrected pT is above 2 or below 0.1, the scale-corrected (unsmeared) pT is kept; the same guard acts on the
  resolution variations.
- **JER implementation change of `34ac190` (Sep22).** Gen match, SF and resolution at the JEC-corrected pT with
  ΔR < 0.2, jet mass smeared. No switch.
- **Signal cross sections (Sep22).** Sep22 used ggH 0.0135096 pb and VBF 0.00105742 pb; the current values (PR #218)
  are ×0.820 and ×0.835 of these. Stage-1 reads `cross_section_pb` from the dataset YAML: to compare, multiply the
  Sep22 ggH / VBF weights by 0.820 / 0.835.
- **Systematic columns.** Muon-SF systematics are written as stat/syst (Sep22: combined up/down; nominal
  unaffected); b-tag systematic columns are not comparable; `pdf_excluded_samples` was absent in 4 of the 5 Sep22
  invocations, so PDF columns can differ for the listed samples.

## Closure test

Stage-1 with each profile on the same input files: data_C (1 file), dyTo2L_M-50_incl (2), vbf_powheg_dipole (15),
ttjets_dl (4), wz_3lnu (12), zz_4l (2). Each run was compared event by event, on (run, luminosityBlock, event), with the
original production, keeping only the events of those input files on both sides. The closure ran on 2026-12-10
with these changes applied to commit `5141d67`, whose stage-1 code differs from `main` (`4902eaa`) only in how the
prestage JSON is loaded (`run_stage1.py`, `modules/prestage_json.py`) and in the PS-weight layout check
(`src/corrections/evaluator.py`, used only with `do_ps_wgt`, which neither profile sets). The 2022preEE prestage
JSON on `main` lists the same files for these samples with the same `sumGenWgts` (to 1e-16).

**Selected events are identical in every sample for both profiles** (no event only in the original or only in the
reproduction): Oct23 43219 / 46298 / 215526 / 20941 / 21491 / 23948, Sep22 43558 / 46611 / 216295 / 21146 / 24997 / 29335
(data_C / DY / VBF / ttbar / WZ→3lν / ZZ→4l). This is a stage-1 (dimuon-level) statement: for Sep22 the jet
differences below move some events between stage-2 categories.

| | Oct23 | Sep22 |
| --- | --- | --- |
| Data | identical (all variables, weights) | identical |
| Muons (MC) | identical, except 3 events (below) | identical, except the same kind of events |
| Jets (MC) | jet pT/η, njets, nBtag identical | jet1 pT differs in 3.5–11 % of events (median 3–4 × 10⁻⁴, `34ac190`); njets equal in 99.8–99.9 % |
| Weights | only the b-tag factor differs (by design) | identical, except the VBF cross section (×0.8352) and Z-pT in 0.06 % of DY events (njets changes) |

The 3 Oct23 events with different muons are broken in the original: its smearing gave a muon pT of 7.8 × 10⁸,
1.4 × 10⁴⁵ and 1.4 × 10⁴⁹ GeV. The outlier guard keeps the uncorrected pT, giving m_μμ = 123.2, 124.7 and 91.9 GeV.

## Commands

Run from the repository root. Stage-1 with `--use_gateway` attaches to the user's existing Dask Gateway cluster.

```bash
# Full 2022preEE production with a reproduction profile (TAG = Sep22 or Oct23)
TAG=Oct23
./run_in_pixi.sh default python run_stage1.py -y 2022preEE --NanoAODv 12 --max_file_len 900 \
    --yaml configs/datasets/dataset_nanoAODv12_run3.yaml \
    --switches-yaml configs/switches/switches_repro_${TAG}_2022preEE.yaml --use_gateway \
    --save_path /work/projects/hmm/$USER/hmm_ntuples/copperheadV1clean/Run3_nanoAODv12_Repro_${TAG}_2022preEE
```

Closure on a few files per sample:

```bash
# 1. prestage subset: per sample, the first files up to 300k entries (data_C: 1 file)
./run_in_pixi.sh default python scripts/stage1_repro/make_prestage_subsets.py --src prestage_output/processor_samples_2022preEE_NanoAODv12.json \
    --tag Closure --samples data_C dyTo2L_M-50_incl vbf_powheg_dipole ttjets_dl wz_3lnu zz_4l --max-events 300000
# 2. (run, luminosityBlock, event) of every input event of the subset
./run_in_pixi.sh default python scripts/stage1_repro/closure_input_keys.py \
    --json prestage_output/processor_samples_2022preEE_NanoAODv12_Closure.json \
    --outdir validation/stage1_repro_2022preEE/closure/input_keys
# 3. stage-1 on the subset
TAG=Oct23; NEW=/work/projects/hmm/$USER/hmm_ntuples/copperheadV1clean/Run3_nanoAODv12_ReproClosure_${TAG}_2022preEE
./run_in_pixi.sh default python run_stage1.py -y 2022preEE --NanoAODv 12 --max_file_len 900 \
    --yaml configs/datasets/dataset_nanoAODv12_run3.yaml \
    --switches-yaml configs/switches/switches_repro_${TAG}_2022preEE.yaml \
    --prestage-tag Closure --isCutflow --use_gateway --save_path $NEW
# 4. event-matched comparison (restricted to the subset's events) and per-factor weight split
OLD=/eos/purdue/store/user/rasharma/hmm/reducedNtuples/copperheadV1clean/Run3_nanoAODv12_FilterEvents_Oct23_tightPassLepVeto_OfficialRecomendation_IPAdditionalLepVeto_Systematics
#   Sep22: OLD=.../Run3_nanoAODv12_FilterEvents_Sep22_tightPassLepVeto_OfficialRecomendation_Systematics
./run_in_pixi.sh default python scripts/stage1_repro/compare_repro_vs_original.py \
    --old $OLD/stage1_output/2022preEE --new $NEW/stage1_output/2022preEE \
    --outdir validation/stage1_repro_2022preEE/closure --tag $TAG \
    --restrict-keys validation/stage1_repro_2022preEE/closure/input_keys
./run_in_pixi.sh default python scripts/stage1_repro/weight_factor_breakdown.py \
    --old $OLD/stage1_output/2022preEE --new $NEW/stage1_output/2022preEE \
    --outdir validation/stage1_repro_2022preEE/closure --tag $TAG \
    --samples dyTo2L_M-50_incl,vbf_powheg_dipole,ttjets_dl,wz_3lnu,zz_4l
```

The comparison writes `<tag>_summary.md`, `<tag>_samples.csv` and `<tag>_vars.csv`; the weight split writes
`<tag>_weight_factors.csv`. The originals are read through the `/eos/purdue` mount, which only exists in the AF session;
`OLD` is where they are stored at the time of writing.
