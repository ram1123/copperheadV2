# RECO-level topology of ggH vs VBF (H→μμ)

The same three questions as the [LHE](lhe_topology.md) and [GEN](gen_topology.md) studies, asked with
reconstructed objects: how well do ggH and VBF separate (A) from the two H→μμ muons, (B) from the muons
plus one jet, (C) from the whole final state? Objects are NanoAOD muons and AK4 PUPPI jets with the
stage-1 object selection. Every event also carries its GEN truth (dressed muons, cleaned GenJets, LHE
record), so we can tell whether a change from GEN comes from the detector or from the event selection.

Code: the LHE/GEN driver run with `level: reco` (`scripts/lhe_topology/lhe_topology.py`, `reco_cuts()`,
`reco_columns()`; C++ helpers in `reco_helpers.h`). Outputs: `validation/lhe_topology/reco_<generator>_2022preEE_<presel|selected>/`
(the directory is a symlink to `/work/projects/hmm/shar1172/lhe_topology`).

## 1. How to run

```bash
# one run per generator and phase space (~2.5 min each, 16 threads; Purdue EOS over XRootD, needs voms_proxy.txt)
for g in powheg amcatnlo; do for ps in presel selected; do
  ./run_in_pixi.sh default python scripts/lhe_topology/lhe_topology.py \
      --config scripts/lhe_topology/configs/reco_$g.yaml --phase-space $ps
done; done
# diagnostic: no 2022 HE/HF jet pT cut (section 5)
./run_in_pixi.sh default python scripts/lhe_topology/lhe_topology.py \
    --config scripts/lhe_topology/configs/reco_powheg_noHEHFcut.yaml --phase-space presel
# quick test (1 file per sample, separate output dir)
./run_in_pixi.sh default python scripts/lhe_topology/lhe_topology.py \
    --config scripts/lhe_topology/configs/reco_powheg.yaml --phase-space presel --max-files 1 --output-dir validation/lhe_topology/test_reco
# overview page (LHE / GEN / RECO, plus "LHE vs GEN" and "GEN vs RECO" views); rebuild after any rerun
./run_in_pixi.sh default python scripts/lhe_topology/make_overview_page.py   # -> html_viewers/lhe_topology.html
bash scripts/serve_plot_viewer.sh 8080
# https://cms.geddes.rcac.purdue.edu/user/shar1172/vscode/proxy/8080/html_viewers/lhe_topology.html
```

| file | content |
|---|---|
| `configs/reco_powheg.yaml`, `configs/reco_amcatnlo.yaml` | same samples as the LHE/GEN configs; `level: reco`, `year`, `switches_yaml`, `pu_weight`, `reco:` overrides (mass window, VBF-region cuts) |
| `configs/reco_powheg_noHEHFcut.yaml` | diagnostic: `hehf_pt: 0` |
| `configs/histograms_reco.yaml` | RECO variables (same names as `histograms_gen.yaml` wherever the quantity is the same; GEN `gen_ht` = RECO `ht`), regions, LR sets, GEN→RECO migration maps |
| `reco_helpers.h` | FSR recovery, muon / jet / b-tag / electron selection, jet ID, jet veto map, trigger match, truth matching |

Each output directory has the same layout as the GEN runs. `record_validation.md` holds the cutflow and the
RECO validation, and `config_used.yaml` ends with every resolved cut value.

## 2. Object and event definitions

All cut values are read at run time for `year: 2022preEE` from `configs/parameters/*.yaml` and
`configs/switches/switches_official.yaml` (resolved values in `config_used.yaml`). They match the Oct26
stage-1 production for 2022preEE (`switches_used_20261027_025449.yaml`).

| object / step | definition | source |
|---|---|---|
| muons | `mediumId`, global or tracker, p<sub>T</sub> > 20 GeV and \|η\| < 2.4 before FSR, FSR-corrected pfRelIso04 < 0.25 | `muon.yaml`; `copperhead_processor.py` muon_selection |
| FSR recovery | `Muon_fsrPhotonIdx` photon with relIso03 < 1.8, dR/E<sub>T</sub>² < 0.012, p<sub>T</sub><sup>γ</sup>/p<sub>T</sub><sup>μ</sup> < 0.4, \|η<sup>γ</sup>\| < 2.4 added to the muon; photon removed from the isolation | `fsr_recovery.py` fsr_recoveryV1 |
| dimuon | exactly two selected muons, opposite charge, leading p<sub>T</sub> (before FSR) > 26 GeV, 115 < m<sub>μμ</sub> < 135 GeV | `muon.yaml`; window as GEN fiducial |
| jets | NanoAOD AK4 PUPPI, p<sub>T</sub> > 25 GeV, \|η\| < 4.7, Run-3 tightPassLepVeto (jetId bit 2 + HE/HF fixes, lep-veto for \|η\| ≤ 2.7), ΔR(j, μ) > 0.4 to both muons (pre-FSR directions), **p<sub>T</sub> > 50 GeV for \|η\| > 2.5** | `jet.yaml`; `jet.py` jet_id; `add_pt_cut_for_HE_HF_jets` = 50 |
| **presel** phase space | dimuon above | — |
| trigger + match | HLT_IsoMu24; one muon with p<sub>T</sub> ≥ 26 GeV within ΔR ≤ 0.4 of a muon TrigObj with filter bit 8 | `trigger.yaml`, `muon_trigmatch_dr` |
| electron veto | no electron with p<sub>T</sub> > 20 GeV, \|η\| < 2.5 outside 1.44–1.57, `mvaIso_WP90` | `electron.yaml` |
| MET filters + PV | the 7 2022preEE `event_flags`, PV_npvsGood > 0 | `misc.yaml` |
| jet veto map | event vetoed if a jet with p<sub>T</sub> > 15 GeV, tightLepVeto, EM fraction < 0.9 is in a vetoed cell (`Summer22_23Sep2023_RunCD_V1`) | `jet.yaml`, `do_jet_veto_maps_filterEvents` |
| b-veto | veto if ≥ 2 PNet-loose (0.047) or ≥ 1 PNet-medium (0.245) b-tags with ≥ 2 jets; b-tag jets p<sub>T</sub> > 25 GeV, \|η\| < 2.5, tight ID, muon-cleaned | `category_cuts.py` CustomInvBtagCut, `jet.yaml` |
| **selected** phase space | presel + all of the above | — |
| VBF-like region | leading pair m<sub>jj</sub> > 400 GeV, \|Δη<sub>jj</sub>\| > 2.5, p<sub>T</sub><sup>j1</sup> > 35 GeV | `category_cuts.py` (AN-19-124 l.827) |
| weight | genWeight × σ×B / Σw × pileup weight (`Collisions2022_355100_357900_eraBCD_GoldenJson`, nominal) | `SF_filelist.yaml` pu_file_mc |

**Not applied** (they need corrections that raw NanoAOD does not contain): Rochester/KIT muon scale-smearing,
GeoFit / beam-spot constraint, JEC re-application and JER smearing (`jer_strat` 4; jets keep the production
JEC and no smearing), lepton and b-tag scale factors, Z-p<sub>T</sub> and NNLOPS weights. The PuppiMET ECAL-bad-calibration
recipe and the HEM veto are irrelevant here (MC run = 1; HEM off for 2022).

Study B uses the highest-p<sub>T</sub> or the most forward jet. Study C pairs are *lead*, *mjj* and *truth*
(jets ΔR < 0.4 to the two LHE outgoing quarks; diagnostic only). z*, centrality and R<sub>pT</sub> use the reco
dimuon. Regions binned in p<sub>T</sub><sup>H</sup> / \|y<sub>H</sub>\| use the GEN Higgs, so they are the same regions as at
GEN level. Variables marked "same events" (`mumu_pt_gen`, `n_jets_gen`, `ht_gen`) are GEN truth on the reco-selected
events. "Truth" variables (`j_flavour`, `jet_flavour`, `j_nogen`, `n_nogen_jets`, regions `jets_matched`, `vbf_matched`)
are MC truth, not observables. `j_qvg` / `jet_qvg` is the PNet quark-vs-gluon score (`Jet_btagPNetQvG`): a real tagger.

## 3. Validation (`record_validation.md`)

**Cross-check against stage-1.** The Oct26 stage-1 cutflow for the same 2022preEE POWHEG ggH files gives
127,094 events with two selected OS muons (individual cut). This selection gives 127,084 (0.01 % difference).
Events in 115–135 GeV: 122,293 (stage-1, individual, with Rochester) vs 121,853 here (also requires the leading-muon
cut, no Rochester). VBF: 259,816 vs 259,794 (POWHEG) and 260,468 vs 260,428 (aMC@NLO) events with two
selected OS muons. Stage-1 ntuples for aMC@NLO ggH do not exist, so it has no cross-check.

Cutflow (fraction of Σ genWeight, sequential):

| step | POWHEG ggH | POWHEG VBF | aMC@NLO ggH | aMC@NLO VBF |
|---|---|---|---|---|
| two selected OS muons | 63.5 % | 65.1 % | 64.0 % | 65.0 % |
| + leading p<sub>T</sub>, 115 < m<sub>μμ</sub> < 135 GeV (**presel**) | 60.9 % | 62.6 % | 61.3 % | 62.3 % |
| + trigger, trigger match | 60.3 % | 61.8 % | 60.5 % | 61.6 % |
| + electron veto, MET filters, PV | 60.3 % | 61.8 % | 60.5 % | 61.6 % |
| + jet veto map | 59.1 % | 60.0 % | 59.3 % | 59.7 % |
| + b-veto (**selected**) | 58.4 % | 58.1 % | 58.6 % | 57.9 % |

Preselected events:

| quantity | POWHEG ggH | POWHEG VBF | aMC@NLO ggH | aMC@NLO VBF |
|---|---|---|---|---|
| both reco muons matched to the H→μμ GEN muons | 99.998 % | 99.996 % | 99.997 % | 99.996 % |
| also in the GEN fiducial phase space | 99.3 % | 99.3 % | 99.2 % | 99.2 % |
| events with an FSR photon added | 2.6 % | 3.2 % | 2.9 % | 3.3 % |
| mean m<sub>μμ</sub> GEN dressed / reco no FSR / reco [GeV] | 124.67 / 124.29 / 124.54 | 124.67 / 124.25 / 124.54 | 124.66 / 124.23 / 124.51 | 124.67 / 124.23 / 124.53 |
| RMS m<sub>μμ</sub>(reco)/m<sub>μμ</sub>(GEN) − 1 | 2.0 % | 2.1 % | 2.1 % | 2.1 % |
| mean N jets reco / GenJets (same events) | 0.57 / 0.66 | 1.39 / 1.74 | 0.83 / 0.98 | 1.45 / 1.79 |
| jets without GenJet match, \|η\| < 2.5 / 2.5–3 / > 3 | 2.7 / 8.2 / 11.6 % | 1.4 / 1.2 / 1.1 % | 2.0 / 4.9 / 6.6 % | 1.3 / 1.2 / 1.2 % |
| VBF-like fraction (presel, unweighted) | 1.3 % | 25.9 % | 2.6 % | 26.5 % |
| both LHE quarks matched to distinct reco jets (events with 2 LHE quarks) | — | 34.5 % | 36 % (of 2.5 %) | 33.2 % |
| leading pair = truth pair (both defined) | — | 94.7 % | 88.4 % | 96.3 % |
| mean pileup weight | 0.998 | 0.999 | 0.999 | 1.000 |

The jet veto map costs 1.2–1.9 % and the b-veto 0.7–1.9 % (more for VBF, which has more jets). Only a third of
VBF events have both tagging quarks matched to reco jets (GEN: half), because of the 50 GeV HE/HF threshold.

## 4. Results

AUC<sub>LR</sub> (likelihood-ratio-ordered ROC, ordering learnt on the train half, evaluated on the test half; method
as in the LHE study, §5 there). Full tables: `tables/ranking_*.md` in each output directory, or the overview
page ("RECO" and "GEN vs RECO" views).

### Headline: GEN vs RECO

GEN columns are the GEN fiducial phase space (closest to the dimuon preselection); RECO columns are dimuon
preselection / full selection.

| quantity | POWHEG GEN fid | POWHEG RECO presel / sel | aMC@NLO GEN fid | aMC@NLO RECO presel / sel |
|---|---|---|---|---|
| p<sub>T</sub><sup>μμ</sup> | 0.796 | 0.800 / 0.804 | 0.773 | 0.778 / 0.782 |
| p<sub>T</sub><sup>μμ</sup> GEN truth, same events | — | 0.799 / 0.804 | — | 0.776 / 0.780 |
| LR(p<sub>T</sub><sup>μμ</sup>, \|y<sub>μμ</sub>\|) | 0.793 | 0.796 / 0.800 | 0.773 | 0.775 / 0.780 |
| \|y<sub>μμ</sub>\|, cos θ<sub>CS</sub> | 0.50, 0.52 | 0.50, 0.52 | 0.50, 0.52 | 0.50, 0.52 |
| p<sub>T</sub><sup>μμ</sup> in the VBF-like region | 0.516 | 0.506 / 0.508 | 0.530† | 0.515† / 0.522† |
| B: most-forward jet \|η<sup>j</sup>\| | 0.720 | 0.719 / 0.720 | 0.721 | 0.713 / 0.715 |
| B: LR(p<sub>T</sub><sup>μμ</sup>, \|y\|, \|η<sup>j</sup>\|, \|Δy\|), forward jet | 0.754 | 0.755 / 0.758 | 0.731 | 0.726 / 0.728 |
| B: same, leading jet | 0.715 | 0.737 / 0.740 | 0.687 | 0.702 / 0.705 |
| B: leading-jet PNet q-vs-g | — | 0.724 / 0.726 | — | 0.712 / 0.711 |
| B: leading-jet parton flavour (truth) | 0.818 | 0.831 / 0.832 | 0.858 | 0.864 / 0.864 |
| C: N jets | 0.827 | 0.770 / 0.772 | 0.817 | 0.764 / 0.764 |
| C: N GenJets, same events | — | 0.830 / 0.832 | — | 0.821 / 0.823 |
| C: H<sub>T</sub> | 0.848 | 0.808 / 0.810 | 0.827 | 0.791 / 0.793 |
| C: H<sub>T</sub> of GenJets, same events | — | 0.851 / 0.854 | — | 0.830 / 0.834 |
| C: max \|η\| of jets | 0.720 | 0.719 / 0.720 | 0.721 | 0.713 / 0.715 |
| C: leading-pair m<sub>jj</sub> | 0.825 | 0.818 / 0.824 | 0.823 | 0.816 / 0.826 |
| C: leading-pair \|Δη<sub>jj</sub>\| | 0.805 | 0.804 / 0.808 | 0.821 | 0.814 / 0.819 |
| C: max-m<sub>jj</sub> pair centrality | 0.752 | 0.735 / 0.741 | 0.759 | 0.731 / 0.734 |
| C: leading-pair z* | 0.764 | 0.747 / 0.751 | 0.774 | 0.735 / 0.739 |
| C: leading-pair R<sub>pT</sub> (μμ + jj balance) | 0.719 | 0.658 / 0.659 | 0.704 | 0.650 / 0.648 |

### Lepton-only power by reco jet multiplicity (p<sub>T</sub><sup>μμ</sup>, POWHEG / aMC@NLO)

| region | GEN full | RECO presel |
|---|---|---|
| N<sub>jets</sub> = 0 | 0.694 / 0.695 | 0.782 / 0.781 |
| N<sub>jets</sub> = 1 | 0.653 / 0.608 | 0.687 / 0.634 |
| N<sub>jets</sub> = 2 | 0.574 / 0.545 | 0.578 / 0.539 |
| N<sub>jets</sub><sup>p<sub>T</sub>>30</sup> ≥ 2 | 0.535 / 0.519 | 0.535 / 0.511 |
| VBF-like | 0.520 / 0.537 | 0.506 / 0.515† |

The full selection keeps 1,348 POWHEG (2,905 aMC@NLO) ggH events in the VBF-like region, against 58k VBF;
read AUCs there as "≈ 0.5".

## 5. Why the jet-multiplicity variables lose power: the HE/HF cut (diagnostic)

`reco_powheg_noHEHFcut.yaml` reruns the POWHEG preselection without the 50 GeV cut on jets with \|η\| > 2.5:

| quantity | RECO (50 GeV HE/HF cut) | RECO, no HE/HF cut | GEN fid |
|---|---|---|---|
| N jets | 0.770 | 0.795 | 0.827 |
| H<sub>T</sub> | 0.808 | 0.836 | 0.848 |
| N jets with \|η\| > 2.5 | 0.670 | 0.716 | — |
| most-forward jet \|η<sup>j</sup>\| | 0.719 | **0.668** | 0.720 |
| leading-pair m<sub>jj</sub> | 0.818 | 0.796 | 0.825 |
| leading-pair R<sub>pT</sub> | 0.658 | 0.692 | 0.719 |
| jets without GenJet match, ggH, \|η\| 2.5–3 / > 3 | 8 / 12 % | **42 / 44 %** | — |

The cut removes forward VBF tagging jets, which costs multiplicity and H<sub>T</sub> power. It also removes the HE/HF
pileup and noise jets, which make up 42–44 % of ggH forward jets without it. Those jets look forward and
VBF-like, and would cost 0.05 in forward-jet \|η\| and 0.02 in m<sub>jj</sub>. Even without the cut, N jets stays
0.03 below GEN: jets also lose power through response, resolution and the jet ID.

## 6. Interpretation

1. **The lepton-only result survives reconstruction unchanged.** p<sub>T</sub><sup>μμ</sup> gives 0.80 (POWHEG) / 0.78
   (aMC@NLO), and the GEN truth p<sub>T</sub><sup>μμ</sup> on the same events gives the same AUC within 0.002. Muon
   resolution (2 % on m<sub>μμ</sub>) does not matter for production-mode separation. The +0.004 to +0.008 relative to
   GEN fiducial is an event-selection effect. Rapidity and decay angles still give nothing; cos θ<sub>CS</sub> = 0.52
   is acceptance shaping, as in the GEN fiducial run.
2. **The full event selection changes nothing:** every AUC moves by ≤ 0.01 between presel and selected. Trigger,
   vetoes and the b-veto act almost equally on both processes.
3. **Jet multiplicity and H<sub>T</sub> lose 0.04–0.06** (N jets 0.83 → 0.77, H<sub>T</sub> 0.85 → 0.81). The GenJets of the
   same events keep the GEN values, so the loss comes from jet reconstruction and selection, mainly the 50 GeV
   HE/HF cut (section 5). In the reco N<sub>jets</sub> = 0 bin, the lepton-only AUC rises from 0.69 to 0.78, because VBF
   events whose tagging jets were lost migrate into it with their harder dimuon.
4. **Dijet observables are robust:** leading-pair m<sub>jj</sub> (0.82) and \|Δη<sub>jj</sub>\| (0.80–0.82) agree with GEN
   within 0.01. Centrality and z* lose 0.01–0.04, and the momentum balance R<sub>pT</sub> loses 0.06; balance variables
   are the most sensitive to jet resolution.
5. **Forward-jet power (0.72) is unchanged from GEN**, but only because of the HE/HF cut. Without it, pileup and
   noise jets bring it down to 0.67.
6. **One jet helps more at RECO with the leading jet** (+0.08 over the muons on the same events, GEN +0.07),
   and as much as at GEN with the most forward jet (+0.10).
7. **A real q/g tagger recovers about half of the truth-flavour power.** The leading-jet PNet q-vs-g score gives
   0.71–0.73, against 0.83–0.86 for the truth parton flavour.
8. **Inside the VBF-like region the muons still add nothing** (≈ 0.51–0.52).

## 7. Caveats

- One era (Run3Summer22, 2022preEE), one mass point, nominal samples only; no scale, PDF, tune, JES/JER or
  pileup variations.
- Missing corrections (section 2): Rochester/KIT, JEC re-application, JER smearing (`jer_strat` 4), scale factors. JER smearing
  would degrade MC jet resolution slightly. The balance variables (R<sub>pT</sub>, centrality) are the most exposed. The AUCs here
  are therefore slight upper limits for those variables.
- The cut values are those of the shared `switches_official.yaml` and `configs/parameters` at run time. They match the Oct26 2022preEE
  production; a later change to those files changes a rerun.
- aMC@NLO ggH has 22 % negative-weight events; † marks unreliable entries (mainly the ggH VBF-like region and the truth pair).
- `Jet_genJetIdx` = −1 means that no GenJet (NanoAOD GenJets have p<sub>T</sub> > 10 GeV) is matched. It is a pileup/noise
  proxy, not a pileup ID.
- Low ggH statistics in the VBF-like region (≈ 1.3k / 2.9k events): train–test AUC gaps of 0.05–0.2 there.
