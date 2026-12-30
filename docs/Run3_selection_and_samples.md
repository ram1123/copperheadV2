---
title: Run-3 Selection, Corrections and Samples
---

# Run3 $H \rightarrow \mu\mu$ synchronization Purdue

!!! note "Code version for the inter-group sync round 2 (15 Dec 2026)"
    The 2024 round-2 outputs were produced with tag [`hmm-run3-sync-round2-15Dec2026`](https://github.com/ram1123/copperheadV2/releases/tag/hmm-run3-sync-round2-15Dec2026) (commit `320f09a`,
    branch `dev_groupRun3Selection`). Outputs: stage-1 label `Run3_nanoAODv15_FilterJets_Dec14_UsingBaseline_NoSyst` (ntuples, per-event trees) and the comparison
    histograms in `validation/group_comparison/Run3_nanoAODv15_FilterJets_Dec14_UsingBaseline_NoSyst/2024/`; per-output details in the `CODE_VERSION.md` next to each.


## Object Selection

### Muon Selection & Corrections

| Object                | Selection / Correction Criterion                                                   |
| --------------------- | ---------------------------------------------------------------------------------- |
| **Muon**              | Beam-spot constrained muon $p_T$ *(revert to default if beam-spot $\chi^2 \geq 30$)* |
| -                     | Muon scale & resolution correction (MUO Run-3 correctionlib `muon_scalesmearing`; 2022-2026: VXBS payload for beam-spot-constrained $p_T$, regular payload otherwise), applied to every muon with input (beam-spot-constrained) $20 < p_T < 200$ GeV (`muon_scare_pt_min`; muonscarekit default 26 GeV; the group agreement names the Higgs candidates). Validity below 26 GeV not yet checked: see `docs/known_issues.md` |
| -                     | Trigger: `HLT_IsoMu24` (all Run-3 eras)                                            |
| -                     | At least one of the two leading muons matched ($\Delta R < 0.1$) to the HLT muon object, with $p_T > 26$ GeV |
| -                     | $p_T > 20$ GeV, $\lvert\eta\rvert < 2.4$                                           |
| -                     | Medium ID; 2024-2026 only: Tight ID and tight PF isolation (`pfRelIso04_all` < 0.15) below 30 GeV; global or tracker muon |
| -                     | Loose PF isolation: `pfRelIso04_all` < 0.25, FSR-corrected (group round 2, `muon_fsr_iso_round2`): (`pfRelIso04_all` × NanoAOD $p_T$ − photon $p_T$ if $\Delta R(\mu,\gamma) < 0.4$) / $p_T$(ScaRe muon + photon); without a recovered photon: `pfRelIso04_all` × NanoAOD $p_T$ / ScaRe $p_T$ |
| -                     | Impact parameter (only with `do_lepton_ip_veto`, off by default): $\lvert d_{xy}\rvert < 0.05$ cm and $\lvert d_{z}\rvert < 0.10$ cm |
| -                     | Exactly 2 selected muons, with opposite charge                                     |
| Extra-muon veto       | Reject the event if any muon other than the two selected ones has $p_T > 10$ GeV, $\lvert\eta\rvert < 2.4$ (scale & resolution + FSR corrected), global or tracker, Medium ID, FSR-corrected `miniPFRelIso_all` < 0.4 (round-2 convention as for `pfRelIso04_all`: sums from NanoAOD $p_T$, cone from NanoAOD $p_T$, photon removed from the clipped neutral term only inside the cone, ScaRe(+photon) $p_T$ denominator); no IP cuts. Always on for Run 3 (`legacy_muon_veto: true` turns it off, reproductions only) |
| Loose-muon veto (optional) | With `do_lepton_ip_veto: true` only. Exactly 2 loose muons in the event: loose muon = $p_T > 10$ GeV, $\lvert\eta\rvert < 2.4$, Loose ID, `pfRelIso04_all` < 0.25, same IP cuts as above *(the two selected muons are a subset, so any extra muon vetoes the event)* |
| -                     | Number of good primary vertices > 0                                                |
| -                     | FSR recovery: NanoAOD FSR photon (`relIso03` < 1.8, `dROverEt2` < 0.012, $p_T^\gamma/p_T^\mu$ < 0.4, $\lvert\eta\rvert$ < 2.4) with $\Delta R(\mu,\gamma) < 0.4$ (`muon_fsr_max_dr`; NanoAOD associates within 0.5) |
| Filters/Corrections   | Correction order: Beam-spot → Scale & resolution → FSR                            |
| -                     | Run 3: muon selection, trigger matching, muon vetoes, jet cleaning and muon SFs use the corrected (scale & resolution + FSR) kinematics (`muon_sel_corrected_kinematics`) |

*Muon IP cuts and the loose-muon veto are optional, enabled with `do_lepton_ip_veto: true`
(`configs/switches/switches_official_lepton_ip_veto.yaml`); cut values are in `configs/parameters/muon.yaml`.
No MUO scale factor covers the IP cuts yet.*


### Electron Selection

| Object       | Selection / Correction Criterion                                            |
| ------------ | --------------------------------------------------------------------------- |
| **Electron** | $p_T >$ 10 GeV and $\lvert\eta\rvert < 2.5$                                  |
| -     | Ignore electrons in the ECAL gap, 1.4442 < $\lvert\eta_{SC}\rvert$ < 1.566 ($\eta_{SC} = \eta + \Delta\eta_{SC}$; same for Run 2) |
| -     | Pass WP80 MVA-based ID (`mvaIso_WP80`)                                               |
| -     | Loose isolation: `miniPFRelIso_all` < 0.4 (`do_lepton_iso_veto`: on for Run 3, off for Run 2) |
| -     | No impact-parameter cuts (group selection). With `do_lepton_ip_veto` only (default off): barrel ($\lvert\eta + \Delta\eta_{SC}\rvert < 1.479$) $\lvert d_{xy}\rvert < 0.05$ cm, $\lvert d_{z}\rvert < 0.10$ cm; endcap $\lvert d_{xy}\rvert < 0.10$ cm, $\lvert d_{z}\rvert < 0.20$ cm |
| -     | Veto events with electrons passing this pre-selection                                |

*The electron veto is always applied; `do_lepton_iso_veto` and `do_lepton_ip_veto` switch its isolation and IP cuts.
Cut values are in `configs/parameters/electron.yaml`. Electron $p_T$ is the NanoAOD value: no EGM scale/smearing or FSR
correction is applied yet.*


### Jet Selection & Corrections

Common to all jet selections:

| Object                  | Selection / Correction Criterion                                                                                     |
| ----------------------- | -------------------------------------------------------------------------------------------------------------------- |
| **Jet**                 | AK4 PUPPI jets with $p_T > 25$ GeV and $\lvert\eta\rvert < 4.7$                                                       |
| -                       | Tight jet ID (JME Run-3 recipe; was Tight Lepton Veto before the group selection). No cleaning against electrons     |
| -                       | Clean from selected muons ($\Delta R > 0.4$)                                                                        |
| Corrections             | JEC applied (2024-2026 data: L2L3Residual evaluated at 30 GeV for jets with $2.0 < \lvert\eta\rvert < 2.5$ and MC-truth-corrected $p_T < 30$ GeV); JER hybrid method (scaling for gen-matched jets, stochastic smearing otherwise), except in HE ($2.5 < \lvert\eta\rvert \leq 3.0$) where unmatched jets are not smeared; JER also scales the jet mass *(variant 2b given below: no JER smearing)* |
| B-tag                   | B-tag jets: $p_T > 25$ GeV, $\lvert\eta\rvert < 2.5$, Tight jet ID, cleaned from selected muons                     |
| B-tag                   | B-tag: loose and medium WPs of ParticleNet (2022, 2023; NanoAODv12) or UParT (2024, 2025, 2026; NanoAODv15)                     |
| Filters/Corrections     | Jet veto maps (JVM): only jets with $p_T > 15$ GeV, Tight Lepton Veto ID and EM fraction < 0.9 are checked; event veto or jet veto depending on the variant (below) |

Forward (HE/HF) jet treatment and jet-veto-map (JVM) mode — variants:

| Selection                        | Criterion                                                                                                   |
| -------------------------------- | ----------------------------------------------------------------------------------------------------------- |
| **1) Official (baseline)**       | 2022preEE, 2022postEE, 2023, 2023BPix: jets with $\lvert\eta\rvert > 2.5$ (HE + HF) require $p_T > 50$ GeV |
| -                                | 2024: jets with $2.5 < \lvert\eta\rvert \leq 3.0$ (HE only) require $p_T > 50$ GeV; no extra cut in HF       |
| -                                | 2025, 2026:  HE $p_T > 50$ GeV |
| -                                | JVM: **reject only the jets** in the veto region and keep the event (group selection); PuppiMET $p_T$ and $\Sigma E_T$ are set to 0 in such events, by decision |
| -                                | Config: `configs/switches/switches_official.yaml`                                                           |
| **2) PU DNN** (both variants)    | No extra forward $p_T$ cut; instead reject pileup jets with a DNN in HE ($2.5 \leq \lvert\eta\rvert \leq 3.0$) and HF ($\lvert\eta\rvert > 3.0$), separate models per region and $\eta$ sign |
| -                                | Applied only to jets with $25 \leq p_T < 50$ GeV; working point = 80% hard-scatter jet efficiency          |
| -                                | Models: 2022/2023 eras use the 2022postEE-trained model (no `puIdDisc` input); 2024 uses the 2024-trained model (includes `puIdDisc`); 2025, 2026 reuse the 2024 model (placeholder until dedicated models exist) |
| **2a) PU DNN, JVM event veto**   | JVM: **reject the whole event** (event mode, as on `main`; the group selection uses jet mode); JER as official                            |
| -                                | Config: `configs/switches/switches_JetPt25GeV_PUDNN_EventFilter_JetStrat4.yaml`                             |
| **2b) PU DNN, JVM jet veto**     | JVM: **reject only the jets** in the veto region and keep the event (PuppiMET $p_T$ and $\Sigma E_T$ set to 0 in such events); no JER smearing |
| -                                | Config: `configs/switches/switches_JetPt25GeV_PUDNN.yaml`                                                   |

**JVM event veto (event mode from a jet-mode stage-1).** Jet-mode stage-1 saves `jvm_has_vetoed_jet` (true if any jet of
the event is in a vetoed region). `modules/selection.py` (`jvm_event_veto=True`, off by default) then rejects these events
in every category, which gives the event-mode selection from the same ntuples; no copy is made. For ntuples without the
flag, `PuppiMET_sumEt == 0` is used. Event-mode ntuples cannot be turned back into jet mode.
The scripts check every sample separately and stop if one of at least 1000 events has neither the flag nor such an event.
If a stage-1 label was started before the flag existed and resumed after, compaction fills the flag of the old chunks from
`PuppiMET_sumEt == 0`; the plots, yields and DNN steps should then read the compacted files, not `f1_0`.

| Step | How to turn it on |
| ---- | ----------------- |
| VBF DNN, stage-2, stage-3 (pipeline) | `JVM_EVENT_VETO=1` (or `-J`), for stage-2/3 with `-o <postfix>` containing `JVMEventVeto`; the DNN is trained under `<label>_JVMEventVeto` |
| VBF fits (`run_stats_pipeline_VBF.sh`) | nothing to turn on: the cards of that `-o` already have the veto; `JVM_EVENT_VETO=1` may stay exported |
| VBF chain per dijet-eta region (`scripts/run_jj_region_scan.sh`) | `JVM_EVENT_VETO=1` with `-o` containing `JVMEventVeto`; loads the `<MODEL_LABEL>_JVMEventVeto` models |
| Stage-2 directly | `run_stage2_vbf.py --jvm_event_veto --save_postfix <postfix containing JVMEventVeto>` |
| DNN preprocessing directly | `preprocess_dnn.py --jvm-event-veto --tag <label>_JVMEventVeto` |
| ggH BDT training, stage-2, stage-3, datacards | `JVM_EVENT_VETO=1 bash stage2_sh.sh <step> <year>`: adds `_JVMEventVeto` to the model name, so to every output and score-edge path |
| ggH stage-2 directly | `run_stage2.py --jvm_event_veto` with `JVMEventVeto` in `-save` and `--edge_cfg_path` |
| ggH BDT training directly | `my_trainer_withWeight_gpu.py --jvm-event-veto --name <model>_JVMEventVeto` (submodule `MVA_training/ggH_BDT`) |
| Transformer training | `train.py` / `hpo.py --jvm-event-veto`, or `"jvm_event_veto": true` in the `ray_train.py` plan, with `JVMEventVeto` in the output directory |
| Transformer cutoff scan | `cutoff_scan.py --jvm-event-veto --out <dir containing JVMEventVeto>` |
| Data/MC plots, yields | `--jvm-event-veto` with `JVMEventVeto` in the save path / output name |
| `run_plotter.py`, `run_plotter_run3_combined.py` | `--jvm-event-veto`; plots go to `<save root>_JVMEventVeto` |
| Z-pT weight derivation (`-m zpt_fit*`) | `JVM_EVENT_VETO=1` (or `-J`); output in `validation/zpt_rewgt/<label>_JVMEventVeto/` |
| Mass-resolution calibration (`-m calib`, `calib_closure`) | `JVM_EVENT_VETO=1` (or `-J`); output in `validation/ebeMassResCalibration/<label>_JVMEventVeto/` |
| Snakemake | `--config jvm_event_veto=True`: all steps after compaction, tagged `_JVMEventVeto`, with their own `state/<run_tag>_JVMEventVeto` |
| Not supported | stage-1, compaction, PU-DNN training (they keep all events), and the standalone studies in `src/copperhead/zpt_rewgt/derive/{dctr_zpt_reweighting,fitting_mu1mu2pt}` |

Z-pT weights and calibration factors are applied in stage-1. Using the ones derived with the veto therefore needs a new
stage-1 production, and that production is then only consistent with the veto on.

The scripts stop if the flag and the `JVMEventVeto` tag in the output name do not match.

*Both PU-DNN switches files also turn off the NNLOPS and THU signal weights, which do not change the selection.*


### Correction files

All payloads below are read directly from the listed `/cvmfs` files (no local copies under `data/`). 2025 and 2026 use Summer24 MC.
Source configs: `configs/parameters/{correction_filelist,SF_filelist,jec,jet,lumi}.yaml`.

| Correction | Year | `/cvmfs` path |
| --- | --- | --- |
| Muon scale & resolution | 2022preEE | `/cvmfs/cms-griddata.cern.ch/cat/metadata/MUO/Run3-22CDSep23-Summer22-NanoAODv12/2026-06-18/muon_scalesmearing_VXBS.json.gz` |
| - | 2022postEE | `/cvmfs/cms-griddata.cern.ch/cat/metadata/MUO/Run3-22EFGSep23-Summer22EE-NanoAODv12/2026-06-18/muon_scalesmearing_VXBS.json.gz` |
| - | 2023 | `/cvmfs/cms-griddata.cern.ch/cat/metadata/MUO/Run3-23CSep23-Summer23-NanoAODv12/2026-06-18/muon_scalesmearing_VXBS.json.gz` |
| - | 2023BPix | `/cvmfs/cms-griddata.cern.ch/cat/metadata/MUO/Run3-23DSep23-Summer23BPix-NanoAODv12/2026-06-18/muon_scalesmearing_VXBS.json.gz` |
| - | 2024 | `/cvmfs/cms-griddata.cern.ch/cat/metadata/MUO/Run3-24CDEReprocessingFGHIPrompt-Summer24-NanoAODv15/2026-06-18/muon_scalesmearing_VXBS.json.gz` |
| - | 2025 | `/cvmfs/cms-griddata.cern.ch/cat/metadata/MUO/Run3-25Prompt-Summer24-NanoAODv15/2026-10-27/muon_scalesmearing_VXBS.json.gz` |
| - | 2026 | same as 2025  |
| Muon ID / Iso / Trigger SF (`muon_Z`) | 2022preEE | `/cvmfs/cms-griddata.cern.ch/cat/metadata/MUO/Run3-22CDSep23-Summer22-NanoAODv12/2026-06-18/muon_Z.json.gz` |
| - | 2022postEE | `/cvmfs/cms-griddata.cern.ch/cat/metadata/MUO/Run3-22EFGSep23-Summer22EE-NanoAODv12/2026-06-18/muon_Z.json.gz` |
| - | 2023 | `/cvmfs/cms-griddata.cern.ch/cat/metadata/MUO/Run3-23CSep23-Summer23-NanoAODv12/2026-06-18/muon_Z.json.gz` |
| - | 2023BPix | `/cvmfs/cms-griddata.cern.ch/cat/metadata/MUO/Run3-23DSep23-Summer23BPix-NanoAODv12/2026-06-18/muon_Z.json.gz` |
| - | 2024 | `/cvmfs/cms-griddata.cern.ch/cat/metadata/MUO/Run3-24CDEReprocessingFGHIPrompt-Summer24-NanoAODv15/2026-06-18/muon_Z.json.gz` |
| - | 2025 | `/cvmfs/cms-griddata.cern.ch/cat/metadata/MUO/Run3-25Prompt-Summer24-NanoAODv15/2026-10-27/muon_Z.json.gz` |
| - | 2026 | same as 2025  |
| Pileup weights | 2022preEE | `/cvmfs/cms-griddata.cern.ch/cat/metadata/LUM/Run3-22CDSep23-Summer22-NanoAODv12/2024-01-31/puWeights.json.gz` |
| - | 2022postEE | `/cvmfs/cms-griddata.cern.ch/cat/metadata/LUM/Run3-22EFGSep23-Summer22EE-NanoAODv12/2024-01-31/puWeights.json.gz` |
| - | 2023 | `/cvmfs/cms-griddata.cern.ch/cat/metadata/LUM/Run3-23CSep23-Summer23-NanoAODv12/2024-01-31/puWeights.json.gz` |
| - | 2023BPix | `/cvmfs/cms-griddata.cern.ch/cat/metadata/LUM/Run3-23DSep23-Summer23BPix-NanoAODv12/2024-01-31/puWeights.json.gz` |
| - | 2024 | `/cvmfs/cms-griddata.cern.ch/cat/metadata/LUM/Run3-24CDEReprocessingFGHIPrompt-Summer24-NanoAODv15/2026-04-15/puWeights_BCDEFGHI.json.gz` |
| - | 2025 | `/cvmfs/cms-griddata.cern.ch/cat/metadata/LUM/Run3-25Prompt-Summer24-NanoAODv15/2026-06-05/puWeights_2025pp_Golden_Summer24_25ns_69200ub.json.gz` |
| - | 2026 | same as 2025 *(placeholder: no 2026 LUM payload yet)* |
| JEC / JER (`jet_jerc`) | 2022preEE | `/cvmfs/cms-griddata.cern.ch/cat/metadata/JME/Run3-22CDSep23-Summer22-NanoAODv12/2026-06-05/jet_jerc.json.gz` |
| - | 2022postEE | `/cvmfs/cms-griddata.cern.ch/cat/metadata/JME/Run3-22EFGSep23-Summer22EE-NanoAODv12/2026-06-05/jet_jerc.json.gz` |
| - | 2023 | `/cvmfs/cms-griddata.cern.ch/cat/metadata/JME/Run3-23CSep23-Summer23-NanoAODv12/2026-07-15/jet_jerc.json.gz` |
| - | 2023BPix | `/cvmfs/cms-griddata.cern.ch/cat/metadata/JME/Run3-23DSep23-Summer23BPix-NanoAODv12/2026-07-15/jet_jerc.json.gz` |
| - | 2024 | `/cvmfs/cms-griddata.cern.ch/cat/metadata/JME/Run3-24CDEReprocessingFGHIPrompt-Summer24-NanoAODv15/2026-07-16/jet_jerc.json.gz` |
| - | 2025 | `/cvmfs/cms-griddata.cern.ch/cat/metadata/JME/Run3-25Prompt-Summer24-NanoAODv15/2026-07-16/jet_jerc.json.gz` |
| - | 2026 | `/cvmfs/cms-griddata.cern.ch/cat/metadata/JME/Run3-26Prompt-Summer24-NanoAODv15/2026-07-15/jet_jerc.json.gz` |
| JER smearing formula | all Run-3 | `/cvmfs/cms-griddata.cern.ch/cat/metadata/JME/JER-Smearing/2026-09-18/jer_smear.json.gz` |
| Jet ID | 2022preEE | `/cvmfs/cms-griddata.cern.ch/cat/metadata/JME/Run3-22CDSep23-Summer22-NanoAODv12/2026-06-05/jetid.json.gz` |
| - | 2022postEE | `/cvmfs/cms-griddata.cern.ch/cat/metadata/JME/Run3-22EFGSep23-Summer22EE-NanoAODv12/2026-06-05/jetid.json.gz` |
| - | 2023 | `/cvmfs/cms-griddata.cern.ch/cat/metadata/JME/Run3-23CSep23-Summer23-NanoAODv12/2026-07-15/jetid.json.gz` |
| - | 2023BPix | `/cvmfs/cms-griddata.cern.ch/cat/metadata/JME/Run3-23DSep23-Summer23BPix-NanoAODv12/2026-07-15/jetid.json.gz` |
| - | 2024 | `/cvmfs/cms-griddata.cern.ch/cat/metadata/JME/Run3-24CDEReprocessingFGHIPrompt-Summer24-NanoAODv15/2026-07-16/jetid.json.gz` |
| - | 2025 | `/cvmfs/cms-griddata.cern.ch/cat/metadata/JME/Run3-25Prompt-Summer24-NanoAODv15/2026-07-16/jetid.json.gz` |
| - | 2026 | `/cvmfs/cms-griddata.cern.ch/cat/metadata/JME/Run3-26Prompt-Summer24-NanoAODv15/2026-07-15/jetid.json.gz` |
| Jet veto maps | 2022preEE | `/cvmfs/cms-griddata.cern.ch/cat/metadata/JME/Run3-22CDSep23-Summer22-NanoAODv12/2026-06-05/jetvetomaps.json.gz` (`Summer22_23Sep2023_RunCD_V1`) |
| - | 2022postEE | `/cvmfs/cms-griddata.cern.ch/cat/metadata/JME/Run3-22EFGSep23-Summer22EE-NanoAODv12/2026-06-05/jetvetomaps.json.gz` (`Summer22EE_23Sep2023_RunEFG_V1`) |
| - | 2023 | `/cvmfs/cms-griddata.cern.ch/cat/metadata/JME/Run3-23CSep23-Summer23-NanoAODv12/2026-07-15/jetvetomaps.json.gz` (`Summer23Prompt23_RunC_V1`) |
| - | 2023BPix | `/cvmfs/cms-griddata.cern.ch/cat/metadata/JME/Run3-23DSep23-Summer23BPix-NanoAODv12/2026-07-15/jetvetomaps.json.gz` (`Summer23BPixPrompt23_RunD_V1`) |
| - | 2024 | `/cvmfs/cms-griddata.cern.ch/cat/metadata/JME/Run3-24CDEReprocessingFGHIPrompt-Summer24-NanoAODv15/2026-07-16/jetvetomaps.json.gz` (`Summer24Prompt24_RunBCDEFGHI_V1`) |
| - | 2025 | `/cvmfs/cms-griddata.cern.ch/cat/metadata/JME/Run3-25Prompt-Summer24-NanoAODv15/2026-07-16/jetvetomaps.json.gz` (`Summer24Prompt25_RunCDEFG_V1`) |
| - | 2026 | `/cvmfs/cms-griddata.cern.ch/cat/metadata/JME/Run3-26Prompt-Summer24-NanoAODv15/2026-07-15/jetvetomaps.json.gz` (`Summer24Prompt26_RunBCD_V1`) |
| B-tag SF (fixedWP L+M, MC efficiencies from `data/btag_eff/`) | 2022preEE | `/cvmfs/cms-griddata.cern.ch/cat/metadata/BTV/Run3-22CDSep23-Summer22-NanoAODv12/2025-08-20/btagging.json.gz` |
| - | 2022postEE | `/cvmfs/cms-griddata.cern.ch/cat/metadata/BTV/Run3-22EFGSep23-Summer22EE-NanoAODv12/2025-08-20/btagging.json.gz` |
| - | 2023 | `/cvmfs/cms-griddata.cern.ch/cat/metadata/BTV/Run3-23CSep23-Summer23-NanoAODv12/2025-08-20/btagging.json.gz` |
| - | 2023BPix | `/cvmfs/cms-griddata.cern.ch/cat/metadata/BTV/Run3-23DSep23-Summer23BPix-NanoAODv12/2026-11-05/btagging.json.gz` |
| - | 2024 | `/cvmfs/cms-griddata.cern.ch/cat/metadata/BTV/Run3-24CDEReprocessingFGHIPrompt-Summer24-NanoAODv15/2026-10-20/btagging.json.gz` |
| - | 2025 | `/cvmfs/cms-griddata.cern.ch/cat/metadata/BTV/Run3-25Prompt-Summer24-NanoAODv15/2026-10-14/btagging.json.gz` |
| - | 2026 | same as 2025 *(placeholder: no 2026 BTV payload yet)* |
| Golden JSON | 2022 | `/cvmfs/cms-griddata.cern.ch/cat/metadata/DC/Collisions22/2026-05-28/Cert_Collisions2022_355100_362760_Golden.json` |
| - | 2023 | `/cvmfs/cms-griddata.cern.ch/cat/metadata/DC/Collisions23/2026-05-28/Cert_Collisions2023_366442_370790_Golden.json` |
| - | 2024 | `/cvmfs/cms-griddata.cern.ch/cat/metadata/DC/Collisions24/2026-08-04/Cert_Collisions2024_378981_386951_Golden.json` |
| - | 2025 | `/cvmfs/cms-griddata.cern.ch/cat/metadata/DC/Collisions25/2026-07-30/Cert_Collisions2025_391658_398903_Golden.json` |
| - | 2026 | `/cvmfs/cms-griddata.cern.ch/cat/metadata/DC/Collisions26/2026-08-31/Cert_Collisions2026_401624_403937_golden.json` |

Not on `/cvmfs` (analysis-specific): beam-spot resolution calibration (`data/res_calib/`), Z-$p_T$ reweighting
(`data/zpt_rewgt/`), NNLOPS (`data/NNLOPS_reweight.root`), PU-DNN models (`validation/pu_dnn/`).



## Event Categorization

Applied in stage-2 after the object/event selection above. All cuts use the nominal jets (leading two jets after
the jet selection, including the forward-jet treatment of the chosen variant). Numbers follow AN-19-124 (L827/L830).

### Vetoes common to the categories

| Cut | Criterion |
| --- | --- |
| b-jet veto | Keep the event if $N_{b}^{\text{medium}} = 0$ and $N_{b}^{\text{loose}} < 2$, at any jet multiplicity (inter-group agreement; b-tag jets and WPs as in the jet table). Before 2026-12-18 a medium b-jet vetoed only with $N_{\text{jets}} \geq 2$ (Run-2 AN-19-124), which left 1-jet $t\bar{t}$ in ggH (2024 ggH $t\bar{t}$ ×1.8) |
| VH veto | Not applied (optional: no fat jet away from the muons and $p_T^{\text{miss}} < 150$ GeV) |

### Categories

| Category | Definition |
| --- | --- |
| **VBF** | $m_{jj} > 400$ GeV and $\lvert\Delta\eta_{jj}\rvert > 2.5$ and leading-jet $p_T > 35$ GeV, and pass the b-jet veto |
| **ggH** | Fail the VBF requirement (any jet multiplicity, including 0 and 1 jet), and pass the b-jet veto |

VBF and ggH are exclusive and together equal the b-jet-vetoed sample. Events failing the b-jet veto (VH/ttH-like)
are not used in either category.

### Mass regions

| Region | $m_{\mu\mu}$ [GeV] |
| --- | --- |
| Signal region (h-peak) | $120 \leq m_{\mu\mu} < 130$ (data always blinded) |
| Sidebands (h-sidebands) | $110 \leq m_{\mu\mu} < 120$ or $130 \leq m_{\mu\mu} < 150$ |
| Z-peak (control) | $70 \leq m_{\mu\mu} < 110$ |
| Alternative signal region (h-peak-115-135) | $115 \leq m_{\mu\mu} < 135$ |
| Alternative sidebands (h-sidebands-110-115-135-150) | $110 \leq m_{\mu\mu} < 115$ or $135 \leq m_{\mu\mu} < 150$ |

*Data/MC plots (`plotter/validation_plotter_unified.py`) drop data with $120 \leq m_{\mu\mu} < 130$ GeV in every
region (MC drops the same window wherever data are shown), and show no data at all in h-peak and h-peak-115-135. Until 2026-12-22 the alternative windows were the default h-peak and
h-sidebands, so older DNN trainings, templates and yields use them.*

### Sub-categorization and fit

| Channel | Discriminant and fit |
| --- | --- |
| **ggH** | BDT score in the 110–150 GeV window; events split into BDT-score sub-categories using per-year bin edges (`BDT_edges.yaml` given to `run_stage2.py --edge_cfg_path`); signal extracted from a fit to $m_{\mu\mu}$ in each sub-category |
| **VBF** | DNN score (`dnn_vbf_score_atanh`), trained in the h-peak region; binned per production and dijet-$\eta$ region (`configs/MVA/VBF/dnn_binning.yaml`); template fit to the DNN-score distribution in the signal region and sidebands |

VBF dijet-$\eta$ regions, defined on the two leading jets (central = $\lvert\eta\rvert \leq 2.5$, forward = $\lvert\eta\rvert > 2.5$).
The three regions are mutually exclusive and together cover the full VBF category:

| Region | Code name | Definition |
| --- | --- | --- |
| Both central | `jj_both_central` | Both jets $\lvert\eta\rvert \leq 2.5$ |
| One central, one forward | `jj_one_fwd25_one_central` | One jet $\lvert\eta\rvert \leq 2.5$, the other $\lvert\eta\rvert > 2.5$ |
| Both forward | `jj_both_fwd25` | Both jets $\lvert\eta\rvert > 2.5$ |

A DNN is trained and binned per region, and should only be applied in the region it was trained on. 



## Integrated Luminosity



| Year       | Integrated Luminosity [pb⁻¹] | Source                                                                                                                                                                                                                                     |
| ---------- | ---------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| 2022preEE  | 7980.4                       | —                                                                                                                                                                                                                                          |
| 2022postEE | 26671.70                     | —                                                                                                                                                                                                                                          |
| 2023       | 17794.0                      | https://docs.google.com/presentation/d/1TjPem5jX0fzqvTGl271_nQFoVBabsrdrO0i8Qo1uD5E/edit?slide=id.g289f499aa6b_2_58                                                                                                                         |
| 2023BPix   | 9451.0                       | —                                                                                                                                                                                                                                          |
| 2024       | 108960.0                     | https://docs.google.com/presentation/d/1EHxQcWzw8IxPgCn8hm1prwSP-EktFtiuaEzH8WkQNVY/edit?slide=id.g36971dee1d1_0_0                                                                                                                           |
| 2025       | 110840.0                     | https://twiki.cern.ch/twiki/bin/viewauth/CMS/PdmVRun3Analysis#Year_2025 (eras B–G) |
| 2026       | 25950.0                      | dataset YAML `total_lumi_pb` (eras A, B, D; era C low-pileup run excluded, preliminary) |


The values actually used by the code are `Data.total_lumi_pb` in the dataset YAMLs ([configs/datasets/](../configs/datasets/)); the 2022–2024 rows above are older numbers and differ slightly from it (e.g. 2024 = 109820 pb⁻¹ there).

**2024 and 2025/26 (PC guideline, Aug 2026):** 2025 and 2026 are treated as one year, and the Summer24 MC is shared between 2024 and 2025/26, split by luminosity fraction. See [2024 / 2025-26 Year Grouping and MC Split](Run3_2024_2025_2026_MC_split.md).


## Lumimask

| Year       | Lumimask     | Reference                                                                                       |
|------------|--------------|-------------------------------------------------------------------------------------------------|
| 2022preEE  | Golden JSON  | https://twiki.cern.ch/twiki/bin/view/CMS/PdmVRun3Analysis#DATA_AN4                                                                                               |
| 2022postEE | Golden JSON  | https://twiki.cern.ch/twiki/bin/view/CMS/PdmVRun3Analysis#DATA_AN4                                                                                               |
| 2023       | Golden JSON  | https://twiki.cern.ch/twiki/bin/view/CMS/PdmVRun3Analysis#DATA_AN2                                                                                               |
| 2023BPix   | Golden JSON  | https://twiki.cern.ch/twiki/bin/view/CMS/PdmVRun3Analysis#DATA_AN2                                                                                               |
| 2024       | Golden JSON  | https://twiki.cern.ch/twiki/bin/view/CMS/PdmVRun3Analysis#DATA_AN1                              |
| 2025       | Golden JSON  | https://cms-service-dqmdc.web.cern.ch/CAF/certification/Collisions25/Cert_Collisions2025_391658_398903_Golden.json |
| 2026       | Golden JSON  | https://cms-service-dqmdc.web.cern.ch/CAF/certification/Collisions26/Cert_Collisions2026_401624_403937_golden.json |

## MET/ Noise Filters

[Official recommendations](https://cms-jme-jmar.docs.cern.ch/recommendations/met/noise_filters/#run-3)

Events must pass every listed flag, in data and MC (`configs/parameters/misc.yaml`, `event_flags`).

| Filter (`Flag_*`) | 2022preEE | 2022postEE | 2023 | 2023BPix | 2024 | 2025 | 2026 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `goodVertices` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `globalSuperTightHalo2016Filter` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `EcalDeadCellTriggerPrimitiveFilter` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `BadPFMuonFilter` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `BadPFMuonDzFilter` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `hfNoisyHitsFilter` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `eeBadScFilter` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `ecalBadCalibFilter` | – | – | – | – | ✓ | – | – |
| ECAL bad-calibration recipe (data only, runs 362433–367144) | – | ✓ | ✓ | – | – | – | – |

ECAL bad-calibration recipe: the NanoAOD flag cannot be rerun, so data events in runs 362433–367144 (late 2022, early 2023)
are rejected if PuppiMET $p_T > 100$ GeV and any jet (no jet ID) has $p_T > 50$ GeV, $-0.5 < \eta < -0.1$,
$-2.1 < \phi < -1.8$, neutral or charged EM fraction $> 0.9$ and $\Delta\phi(\text{jet}, \text{MET}) > 2.9$. Not applied to MC.


## Sample Tables

NOTE: We take the cross section (Xsec) from the MC generator and depending on the order of the calculation we either multiply it with a k-factor or just use the Xsec calculated by a dedicated program. If a k-factor is mentioned, please multiply it with the Xsec to obtain the final Xsec:

$Xsec_{final} = kFactor*Xsec$


### 2022preEE
NanoAOD version: v12: [data](https://cms-xpog.docs.cern.ch/autoDoc/NanoAODv12/2022/2023/doc_EGamma_Run2022F-22Sep2023-v1.html), [MC](https://cms-xpog.docs.cern.ch/autoDoc/NanoAODv12/2022/2023/doc_DYJetsToLL_M-50_TuneCP5_13p6TeV-madgraphMLM-pythia8_Run3Summer22NanoAODv12-130X_mcRun3_2022_realistic_v5-v2.html)
#### Data
| ERA | Dataset Paths | Golden JSON Luminosity [fb⁻¹] | Notes / Source |
|-----|----------------|-------------------------------|----------------|
| C   | /Muon/Run2022C-16Dec2023-v1/NANOAOD<br>/SingleMuon/Run2022C-16Dec2023-v1/NANOAOD | 5.0104 | https://twiki.cern.ch/twiki/bin/view/CMS/PdmVRun3Analysis#DATA_AN4 |
| D   | /Muon/Run2022D-16Dec2023-v1/NANOAOD | 2.9700 | https://twiki.cern.ch/twiki/bin/view/CMS/PdmVRun3Analysis#DATA_AN4 |
| **Total** | — | **7.9804** | - |


#### MC

| **Production mode**       | **Cross section [pb]** | **Perturbative Order**    | **k-factor** | **Reference**                   | **Datasets** |
|---------------------------|------------------------|----------------------------|--------------|----------------------------------|--------------|
| ggH                       | 0.0110834              | N3LO QCD + NLO EW | –            | σ × BR: [LHCHXSWG1 R5 v1.1.3](https://gitlab.cern.ch/LHCHIGGSXS/LHCHXSWG1/crosssections) (13.6 TeV, $m_H$=125.38) × YR4 BR($\mu\mu$)=2.1542e-4 | /GluGluHto2Mu_M-125_TuneCP5_13p6TeV_powheg-pythia8/Run3Summer22NanoAODv12-130X_mcRun3_2022_realistic_v5-v3/NANOAODSIM |
| VBF                       | 0.00088319             | N3LO QCD + NLO EW | –            | σ × BR: [LHCHXSWG1 R5 v1.1.3](https://gitlab.cern.ch/LHCHIGGSXS/LHCHXSWG1/crosssections) (13.6 TeV, $m_H$=125.38) × YR4 BR($\mu\mu$)=2.1542e-4 | /VBFHto2Mu_M-125_TuneCP5_withDipoleRecoil_13p6TeV_powheg-pythia8/Run3Summer22NanoAODv12-130X_mcRun3_2022_realistic_v5-v3/NANOAODSIM |
| EWK                       | 1.421                  | LO                         | –            | GenXAnalyzer script              | /EWK_2L2J_TuneCH3_13p6TeV_madgraph-herwig7/Run3Summer22NanoAODv12-130X_mcRun3_2022_realistic_v5-v2/NANOAODSIM |
| DYto2L_incl (M-50)        | 5991.00                | NNLO QCD + NLO EW          | –            | DY Turbo calculation from Filipo  (Pisa)           | /DYto2L-2Jets_MLL-50_TuneCP5_13p6TeV_amcatnloFXFX-pythia8/Run3Summer22NanoAODv12-130X_mcRun3_2022_realistic_v5-v5/NANOAODSIM<br>/DYto2L-2Jets_MLL-50_TuneCP5_13p6TeV_amcatnloFXFX-pythia8/Run3Summer22NanoAODv12-130X_mcRun3_2022_realistic_v5_ext1-v2/NANOAODSIM |
| dyTo2L_M-50_2jets         | 359.05                 | NNLO QCD + NLO EW          | –            | XS from SMP-25-013               | /DYto2L-2Jets_MLL-50_2J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8/Run3Summer22NanoAODv12-130X_mcRun3_2022_realistic_v5-v3/NANOAODSIM |
| dyTo2L_M-50_1jets         | 952.29                 | NNLO QCD + NLO EW          | –            | XS from SMP-25-013               | /DYto2L-2Jets_MLL-50_1J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8/Run3Summer22NanoAODv12-130X_mcRun3_2022_realistic_v5-v3/NANOAODSIM |
| dyTo2L_M-50_0jets         | 5034.65                | NNLO QCD + NLO EW          | –            | XS from SMP-25-013               | /DYto2L-2Jets_MLL-50_0J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8/Run3Summer22NanoAODv12-130X_mcRun3_2022_realistic_v5-v3/NANOAODSIM |


| **Production mode** | **Cross section [pb]** | **Perturbative Order** | **k-factor** | **Reference** | **Datasets** |
|----------------------|------------------------|--------------------------|---------------|----------------|--------------|
| ZZ_4l               | 1.39                   | NLO                      | 1.19          | XS from xsecdb, kfactor from Maxtrix (SMP-25-013) | /ZZto4L_TuneCP5_13p6TeV_powheg-pythia8/Run3Summer22NanoAODv12-130X_mcRun3_2022_realistic_v5-v2/NANOAODSIM<br>/ZZto4L_TuneCP5_13p6TeV_powheg-pythia8/Run3Summer22NanoAODv12-130X_mcRun3_2022_realistic_v5_ext1-v2/NANOAODSIM |
| ZZ_2l2q             | 6.788                  | NLO                      | 1.19          | XS from xsecdb, kfactor from Maxtrix (SMP-25-013) | /ZZto2L2Q_TuneCP5_13p6TeV_powheg-pythia8/Run3Summer22NanoAODv12-130X_mcRun3_2022_realistic_v5-v2/NANOAODSIM<br>/ZZto2L2Q_TuneCP5_13p6TeV_powheg-pythia8/Run3Summer22NanoAODv12-130X_mcRun3_2022_realistic_v5_ext1-v2/NANOAODSIM |
| ZZ_2l2nu            | 1.031                  | NLO                      | 1.16          | XS from xsecdb, kfactor from Maxtrix (SMP-25-013) | /ZZto2L2Nu_TuneCP5_13p6TeV_powheg-pythia8/Run3Summer22NanoAODv12-130X_mcRun3_2022_realistic_v5-v2/NANOAODSIM<br>/ZZto2L2Nu_TuneCP5_13p6TeV_powheg-pythia8/Run3Summer22NanoAODv12-130X_mcRun3_2022_realistic_v5_ext1-v2/NANOAODSIM |
| WZ_1l1nu2q          | 15.87                  | NLO                      | 1.00          | XS from xsecdb | — |
| WZ_2l2q             | 7.568                  | NLO                      | 1.08          | XS from xsecdb, kfactor from Maxtrix (SMP-25-013) | /WZto2L2Q_TuneCP5_13p6TeV_powheg-pythia8/Run3Summer22NanoAODv12-130X_mcRun3_2022_realistic_v5-v2/NANOAODSIM<br>/WZto2L2Q_TuneCP5_13p6TeV_powheg-pythia8/Run3Summer22NanoAODv12-130X_mcRun3_2022_realistic_v5_ext1-v2/NANOAODSIM |
| WZ_3lnu             | 4.924                  | NLO                      | 1.08          | XS from xsecdb, kfactor from Maxtrix (SMP-25-013) | /WZto3LNu_TuneCP5_13p6TeV_powheg-pythia8/Run3Summer22NanoAODv12-130X_mcRun3_2022_realistic_v5-v2/NANOAODSIM<br>/WZto3LNu_TuneCP5_13p6TeV_powheg-pythia8/Run3Summer22NanoAODv12-130X_mcRun3_2022_realistic_v5_ext1-v3/NANOAODSIM |
| WW_2l2nu            | 11.79                  | NLO                      | –             | XS from xsecdb | /WWto2L2Nu_TuneCP5_13p6TeV_powheg-pythia8/Run3Summer22NanoAODv12-130X_mcRun3_2022_realistic_v5-v2/NANOAODSIM<br>/WWto2L2Nu_TuneCP5_13p6TeV_powheg-pythia8/Run3Summer22NanoAODv12-130X_mcRun3_2022_realistic_v5_ext1-v2/NANOAODSIM |
| TTto4Q              | 419.69                 | NNLO + NNLL              | –             | Top++v2.0 program (ATLAS-CMS recommended twiki) | — |
| TTto2L2Nu           | 98.04                  | NNLO + NNLL              | –             | Top++v2.0 program (ATLAS-CMS recommended twiki) | — |
| TTtoLNu2Q           | 405.69                 | NNLO + NNLL              | –             | Top++v2.0 program (ATLAS-CMS recommended twiki) | — |
| TT_inclusive (remove all other TT samples if using this sample)       | 923.6                 | NNLO + NNLL              | 1.0           |  https://twiki.cern.ch/twiki/bin/view/LHCPhysics/TtbarNNLO | /TT_TuneCP5_13p6TeV_powheg-pythia8/Run3Summer22NanoAODv12-130X_mcRun3_2022_realistic_v5-v2/NANOAODSIM<br>/TT_TuneCP5_13p6TeV_powheg-pythia8/Run3Summer22NanoAODv12-130X_mcRun3_2022_realistic_v5_ext1-v2/NANOAODSIM |



### 2022postEE
NanoAOD version: v12: [data](https://cms-xpog.docs.cern.ch/autoDoc/NanoAODv12/2022/2023/doc_EGamma_Run2022F-22Sep2023-v1.html), [MC](https://cms-xpog.docs.cern.ch/autoDoc/NanoAODv12/2022/2023/doc_DYJetsToLL_M-50_TuneCP5_13p6TeV-madgraphMLM-pythia8_Run3Summer22NanoAODv12-130X_mcRun3_2022_realistic_v5-v2.html)
#### Data
| ERA | Dataset Paths | Golden JSON Luminosity [fb⁻¹] | Notes / Source |
|-----|----------------|-------------------------------|----------------|
| E   | /Muon/Run2022E-16Dec2023-v1/NANOAOD | 5.8070 | https://twiki.cern.ch/twiki/bin/view/CMS/PdmVRun3Analysis#DATA_AN4 |
| F   | /Muon/Run2022F-16Dec2023-v1/NANOAOD | 17.7819 | https://twiki.cern.ch/twiki/bin/view/CMS/PdmVRun3Analysis#DATA_AN4 |
| G   | /Muon/Run2022G-16Dec2023-v1/NANOAOD | 3.0828 | https://twiki.cern.ch/twiki/bin/view/CMS/PdmVRun3Analysis#DATA_AN4 |
| **Total** | — | **26.6717** | - |


#### MC

| **Production mode**       | **Cross section [pb]** | **Perturbative Order**    | **k-factor** | **Reference**                   | **Datasets** |
|---------------------------|------------------------|----------------------------|--------------|----------------------------------|--------------|
| ggH                       | 0.0110834              | N3LO QCD + NLO EW | –            | σ × BR: [LHCHXSWG1 R5 v1.1.3](https://gitlab.cern.ch/LHCHIGGSXS/LHCHXSWG1/crosssections) (13.6 TeV, $m_H$=125.38) × YR4 BR($\mu\mu$)=2.1542e-4 | /GluGluHto2Mu_M-125_TuneCP5_13p6TeV_powheg-pythia8/Run3Summer22EENanoAODv12-130X_mcRun3_2022_realistic_postEE_v6-v1/NANOAODSIM |
| VBF                       | 0.00088319             | N3LO QCD + NLO EW | –            | σ × BR: [LHCHXSWG1 R5 v1.1.3](https://gitlab.cern.ch/LHCHIGGSXS/LHCHXSWG1/crosssections) (13.6 TeV, $m_H$=125.38) × YR4 BR($\mu\mu$)=2.1542e-4 | /VBFHto2Mu_M-125_TuneCP5_withDipoleRecoil_13p6TeV_powheg-pythia8/Run3Summer22EENanoAODv12-130X_mcRun3_2022_realistic_postEE_v6-v3/NANOAODSIM |
| EWK                       | 1.421                  | LO                         | –            | GenXAnalyzer script              | /EWK_2L2J_TuneCH3_13p6TeV_madgraph-herwig7/Run3Summer22EENanoAODv12-130X_mcRun3_2022_realistic_postEE_v6-v2/NANOAODSIM |
| DYto2L_incl (M-50)        | 5991.00                | NNLO QCD + NLO EW          | –            | DY Turbo calculation from Filipo (Pisa)                    | /DYto2L-2Jets_MLL-50_TuneCP5_13p6TeV_amcatnloFXFX-pythia8/Run3Summer22EENanoAODv12-130X_mcRun3_2022_realistic_postEE_v6-v5/NANOAODSIM<br>/DYto2L-2Jets_MLL-50_TuneCP5_13p6TeV_amcatnloFXFX-pythia8/Run3Summer22EENanoAODv12-130X_mcRun3_2022_realistic_postEE_v6_ext1-v2/NANOAODSIM |
| dyTo2L_M-50_2jets         | 359.05                 | NNLO QCD + NLO EW          | –            | XS from SMP-25-013               | /DYto2L-2Jets_MLL-50_2J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8/Run3Summer22EENanoAODv12-130X_mcRun3_2022_realistic_postEE_v6-v3/NANOAODSIM |
| dyTo2L_M-50_1jets         | 952.29                 | NNLO QCD + NLO EW          | –            | XS from SMP-25-013               | /DYto2L-2Jets_MLL-50_1J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8/Run3Summer22EENanoAODv12-130X_mcRun3_2022_realistic_postEE_v6-v3/NANOAODSIM |
| dyTo2L_M-50_0jets         | 5034.65                | NNLO QCD + NLO EW          | –            | XS from SMP-25-013               | /DYto2L-2Jets_MLL-50_0J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8/Run3Summer22EENanoAODv12-130X_mcRun3_2022_realistic_postEE_v6-v3/NANOAODSIM |


| **Production mode** | **Cross section [pb]** | **Perturbative Order** | **k-factor** | **Reference** | **Datasets** |
|----------------------|------------------------|--------------------------|---------------|----------------|--------------|
| ZZ_4l               | 1.39                   | NLO                      | 1.19          | XS from xsecdb, kfactor from Maxtrix (SMP-25-013) | /ZZto4L_TuneCP5_13p6TeV_powheg-pythia8/Run3Summer22EENanoAODv12-130X_mcRun3_2022_realistic_postEE_v6-v2/NANOAODSIM<br>/ZZto4L_TuneCP5_13p6TeV_powheg-pythia8/Run3Summer22EENanoAODv12-130X_mcRun3_2022_realistic_postEE_v6_ext1-v2/NANOAODSIM |
| ZZ_2l2q             | 6.788                  | NLO                      | 1.19          | XS from xsecdb, kfactor from Maxtrix (SMP-25-013) | /ZZto2L2Q_TuneCP5_13p6TeV_powheg-pythia8/Run3Summer22EENanoAODv12-130X_mcRun3_2022_realistic_postEE_v6-v2/NANOAODSIM<br>/ZZto2L2Q_TuneCP5_13p6TeV_powheg-pythia8/Run3Summer22EENanoAODv12-130X_mcRun3_2022_realistic_postEE_v6_ext1-v2/NANOAODSIM |
| ZZ_2l2nu            | 1.031                  | NLO                      | 1.16          | XS from xsecdb, kfactor from Maxtrix (SMP-25-013) | /ZZto2L2Nu_TuneCP5_13p6TeV_powheg-pythia8/Run3Summer22EENanoAODv12-130X_mcRun3_2022_realistic_postEE_v6-v2/NANOAODSIM<br>/ZZto2L2Nu_TuneCP5_13p6TeV_powheg-pythia8/Run3Summer22EENanoAODv12-130X_mcRun3_2022_realistic_postEE_v6_ext1-v2/NANOAODSIM |
| WZ_1l1nu2q          | 15.87                  | NLO                      | 1.00          | XS from xsecdb | /WZtoLNu2Q_TuneCP5_13p6TeV_powheg-pythia8/Run3Summer22EENanoAODv12-130X_mcRun3_2022_realistic_postEE_v6-v2/NANOAODSIM<br>/WZtoLNu2Q_TuneCP5_13p6TeV_powheg-pythia8/Run3Summer22EENanoAODv12-130X_mcRun3_2022_realistic_postEE_v6_ext1-v2/NANOAODSIM |
| WZ_2l2q             | 7.568                  | NLO                      | 1.08          | XS from xsecdb, kfactor from Maxtrix (SMP-25-013) | /WZto2L2Q_TuneCP5_13p6TeV_powheg-pythia8/Run3Summer22EENanoAODv12-130X_mcRun3_2022_realistic_postEE_v6-v2/NANOAODSIM<br>/WZto2L2Q_TuneCP5_13p6TeV_powheg-pythia8/Run3Summer22EENanoAODv12-130X_mcRun3_2022_realistic_postEE_v6_ext1-v2/NANOAODSIM |
| WZ_3lnu             | 4.924                  | NLO                      | 1.08          | XS from xsecdb, kfactor from Maxtrix (SMP-25-013) | /WZto3LNu_TuneCP5_13p6TeV_powheg-pythia8/Run3Summer22EENanoAODv12-130X_mcRun3_2022_realistic_postEE_v6-v2/NANOAODSIM<br>/WZto3LNu_TuneCP5_13p6TeV_powheg-pythia8/Run3Summer22EENanoAODv12-130X_mcRun3_2022_realistic_postEE_v6_ext1-v2/NANOAODSIM |
| WW_2l2nu            | 11.79                  | NLO                      | –             | XS from xsecdb | /WWto2L2Nu_TuneCP5_13p6TeV_powheg-pythia8/Run3Summer22EENanoAODv12-130X_mcRun3_2022_realistic_postEE_v6-v2/NANOAODSIM<br>/WWto2L2Nu_TuneCP5_13p6TeV_powheg-pythia8/Run3Summer22EENanoAODv12-130X_mcRun3_2022_realistic_postEE_v6_ext1-v2/NANOAODSIM |
| TTto4Q              | 419.69                 | NNLO + NNLL              | –             | Top++v2.0 program (ATLAS-CMS recommended twiki) | /TTto4Q_TuneCP5_13p6TeV_powheg-pythia8/Run3Summer22EENanoAODv12-130X_mcRun3_2022_realistic_postEE_v6-v2/NANOAODSIM<br>/TTto4Q_TuneCP5_13p6TeV_powheg-pythia8/Run3Summer22EENanoAODv12-130X_mcRun3_2022_realistic_postEE_v6_ext1-v2/NANOAODSIM |
| TTto2L2Nu           | 98.04                  | NNLO + NNLL              | –             | Top++v2.0 program (ATLAS-CMS recommended twiki) | /TTto2L2Nu_TuneCP5_13p6TeV_powheg-pythia8/Run3Summer22EENanoAODv12-130X_mcRun3_2022_realistic_postEE_v6-v2/NANOAODSIM<br>/TTto2L2Nu_TuneCP5_13p6TeV_powheg-pythia8/Run3Summer22EENanoAODv12-130X_mcRun3_2022_realistic_postEE_v6_ext1-v2/NANOAODSIM |
| TTtoLNu2Q           | 405.69                 | NNLO + NNLL              | –             | Top++v2.0 program (ATLAS-CMS recommended twiki) | /TTtoLNu2Q_TuneCP5_13p6TeV_powheg-pythia8/Run3Summer22EENanoAODv12-130X_mcRun3_2022_realistic_postEE_v6-v2/NANOAODSIM<br>/TTtoLNu2Q_TuneCP5_13p6TeV_powheg-pythia8/Run3Summer22EENanoAODv12-130X_mcRun3_2022_realistic_postEE_v6_ext1-v2/NANOAODSIM |
| TT_inclusive (remove all other TT samples if using this sample) | 923.6 | NNLO + NNLL | 1.0 | https://twiki.cern.ch/twiki/bin/view/LHCPhysics/TtbarNNLO | — |



### 2023
NanoAOD version: v12: [data](https://cms-xpog.docs.cern.ch/autoDoc/NanoAODv12/2022/2023/doc_EGamma_Run2022F-22Sep2023-v1.html), [MC](https://cms-xpog.docs.cern.ch/autoDoc/NanoAODv12/2022/2023/doc_DYJetsToLL_M-50_TuneCP5_13p6TeV-madgraphMLM-pythia8_Run3Summer22NanoAODv12-130X_mcRun3_2022_realistic_v5-v2.html)
#### Data
| Key       | Dataset Paths | Golden JSON Luminosity [fb⁻¹] | Notes / Source |
|-----------|----------------|-------------------------------|----------------|
| data_C    | /Muon0/Run2023C-22Sep2023_v1-v1/NANOAOD<br>/Muon0/Run2023C-22Sep2023_v2-v1/NANOAOD<br>/Muon0/Run2023C-22Sep2023_v3-v1/NANOAOD<br>/Muon0/Run2023C-22Sep2023_v4-v1/NANOAOD<br>/Muon1/Run2023C-22Sep2023_v1-v1/NANOAOD<br>/Muon1/Run2023C-22Sep2023_v2-v1/NANOAOD<br>/Muon1/Run2023C-22Sep2023_v3-v1/NANOAOD<br>/Muon1/Run2023C-22Sep2023_v4-v2/NANOAOD | 18.063 | https://twiki.cern.ch/twiki/bin/view/CMS/PdmVRun3Analysis#DATA_AN2 |
| **Total** | —             | **18.063**                    | - |


#### MC

| **Production mode**       | **Cross section [pb]** | **Perturbative Order**    | **k-factor** | **Reference**                   | **Datasets** |
|---------------------------|------------------------|----------------------------|--------------|----------------------------------|--------------|
| ggH                       | 0.0110834              | N3LO QCD + NLO EW | –            | σ × BR: [LHCHXSWG1 R5 v1.1.3](https://gitlab.cern.ch/LHCHIGGSXS/LHCHXSWG1/crosssections) (13.6 TeV, $m_H$=125.38) × YR4 BR($\mu\mu$)=2.1542e-4 | /GluGluHto2Mu_M-125_TuneCP5_13p6TeV_powheg-pythia8/Run3Summer23NanoAODv12-130X_mcRun3_2023_realistic_v15-v2/NANOAODSIM |
| VBF                       | 0.00088319             | N3LO QCD + NLO EW | –            | σ × BR: [LHCHXSWG1 R5 v1.1.3](https://gitlab.cern.ch/LHCHIGGSXS/LHCHXSWG1/crosssections) (13.6 TeV, $m_H$=125.38) × YR4 BR($\mu\mu$)=2.1542e-4 | /VBFHto2Mu_M-125_TuneCP5_13p6TeV_powheg-pythia8/Run3Summer23NanoAODv12-130X_mcRun3_2023_realistic_v15-v2/NANOAODSIM |
| EWK                       | 1.421                  | LO                         | –            | GenXAnalyzer script              | /EWK_2L2J_TuneCH3_13p6TeV_madgraph-herwig7/Run3Summer23NanoAODv12-130X_mcRun3_2023_realistic_v15-v2/NANOAODSIM |
| DYto2L_incl (M-50)        | 5991.00                | NNLO QCD + NLO EW          | –            | DY Turbo calculation from Filipo (Pisa)                    | /DYto2L-2Jets_MLL-50_TuneCP5_13p6TeV_amcatnloFXFX-pythia8/Run3Summer23NanoAODv12-130X_mcRun3_2023_realistic_v14-v2/NANOAODSIM |
| dyTo2L_M-50_2jets         | 359.05                 | NNLO QCD + NLO EW          | –            | XS from SMP-25-013               | /DYto2L-2Jets_MLL-50_2J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8/Run3Summer23NanoAODv12-130X_mcRun3_2023_realistic_v14-v4/NANOAODSIM |
| dyTo2L_M-50_1jets         | 952.29                 | NNLO QCD + NLO EW          | –            | XS from SMP-25-013               | /DYto2L-2Jets_MLL-50_1J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8/Run3Summer23NanoAODv12-130X_mcRun3_2023_realistic_v14-v4/NANOAODSIM |
| dyTo2L_M-50_0jets         | 5034.65                | NNLO QCD + NLO EW          | –            | XS from SMP-25-013               | /DYto2L-2Jets_MLL-50_0J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8/Run3Summer23NanoAODv12-130X_mcRun3_2023_realistic_v14-v4/NANOAODSIM |


| **Production mode** | **Cross section [pb]** | **Perturbative Order** | **k-factor** | **Reference** | **Datasets** |
|----------------------|------------------------|--------------------------|---------------|----------------|--------------|
| ZZ_4l               | 1.39                   | NLO                      | 1.19          | XS from xsecdb, kfactor from Maxtrix (SMP-25-013) | /ZZto4L_TuneCP5_13p6TeV_powheg-pythia8/Run3Summer23NanoAODv12-130X_mcRun3_2023_realistic_v14-v3/NANOAODSIM |
| ZZ_2l2q             | 6.788                  | NLO                      | 1.19          | XS from xsecdb, kfactor from Maxtrix (SMP-25-013) | /ZZto2L2Q_TuneCP5_13p6TeV_powheg-pythia8/Run3Summer23NanoAODv12-130X_mcRun3_2023_realistic_v14-v3/NANOAODSIM |
| ZZ_2l2nu            | 1.031                  | NLO                      | 1.16          | XS from xsecdb, kfactor from Maxtrix (SMP-25-013) | /ZZto2L2Nu_TuneCP5_13p6TeV_powheg-pythia8/Run3Summer23NanoAODv12-130X_mcRun3_2023_realistic_v14-v3/NANOAODSIM |
| WZ_1l1nu2q          | 15.87                  | NLO                      | 1.00          | XS from xsecdb | /WZtoLNu2Q_TuneCP5_13p6TeV_powheg-pythia8/Run3Summer23NanoAODv12-130X_mcRun3_2023_realistic_v14-v2/NANOAODSIM |
| WZ_2l2q             | 7.568                  | NLO                      | 1.08          | XS from xsecdb, kfactor from Maxtrix (SMP-25-013) | /WZto2L2Q_TuneCP5_13p6TeV_powheg-pythia8/Run3Summer23NanoAODv12-130X_mcRun3_2023_realistic_v14-v3/NANOAODSIM |
| WZ_3lnu             | 4.924                  | NLO                      | 1.08          | XS from xsecdb, kfactor from Maxtrix (SMP-25-013) | /WZto3LNu_TuneCP5_13p6TeV_powheg-pythia8/Run3Summer23NanoAODv12-130X_mcRun3_2023_realistic_v14-v2/NANOAODSIM<br>/WZto3LNu_TuneCP5_13p6TeV_powheg-pythia8/Run3Summer23NanoAODv12-130X_mcRun3_2023_realistic_v15_ext1-v2/NANOAODSIM |
| WW_2l2nu            | 11.79                  | NLO                      | –             | XS from xsecdb | /WWto2L2Nu_TuneCP5_13p6TeV_powheg-pythia8/Run3Summer23NanoAODv12-130X_mcRun3_2023_realistic_v14-v4/NANOAODSIM |
| TTto4Q              | 419.69                 | NNLO + NNLL              | –             | Top++v2.0 program (ATLAS-CMS recommended twiki) | /TTto4Q_TuneCP5_13p6TeV_powheg-pythia8/Run3Summer23NanoAODv12-130X_mcRun3_2023_realistic_v14-v2/NANOAODSIM |
| TTto2L2Nu           | 98.04                  | NNLO + NNLL              | –             | Top++v2.0 program (ATLAS-CMS recommended twiki) | /TTto2L2Nu_TuneCP5_13p6TeV_powheg-pythia8/Run3Summer23NanoAODv12-130X_mcRun3_2023_realistic_v14-v2/NANOAODSIM |
| TTtoLNu2Q           | 405.69                 | NNLO + NNLL              | –             | Top++v2.0 program (ATLAS-CMS recommended twiki) | /TTtoLNu2Q_TuneCP5_13p6TeV_powheg-pythia8/Run3Summer23NanoAODv12-130X_mcRun3_2023_realistic_v14-v2/NANOAODSIM |
| TT_inclusive (remove all other TT samples if using this sample) | 923.6 | NNLO + NNLL | 1.0 | https://twiki.cern.ch/twiki/bin/view/LHCPhysics/TtbarNNLO | — |


### 2023BPix
NanoAOD version: v12: [data](https://cms-xpog.docs.cern.ch/autoDoc/NanoAODv12/2022/2023/doc_EGamma_Run2022F-22Sep2023-v1.html), [MC](https://cms-xpog.docs.cern.ch/autoDoc/NanoAODv12/2022/2023/doc_DYJetsToLL_M-50_TuneCP5_13p6TeV-madgraphMLM-pythia8_Run3Summer22NanoAODv12-130X_mcRun3_2022_realistic_v5-v2.html)
#### Data
| Key     | Dataset Paths | Golden JSON Luminosity [fb⁻¹] | Notes / Source |
|---------|----------------|-------------------------------|----------------|
| data_D  | /Muon0/Run2023D-22Sep2023_v1-v1/NANOAOD<br>/Muon0/Run2023D-22Sep2023_v2-v1/NANOAOD<br>/Muon1/Run2023D-22Sep2023_v1-v1/NANOAOD<br>/Muon1/Run2023D-22Sep2023_v2-v1/NANOAOD | 9.693 | https://twiki.cern.ch/twiki/bin/view/CMS/PdmVRun3Analysis#DATA_AN2 |
| **Total** | —           | **9.693**                     | - |



#### MC
| **Production mode**       | **Cross section [pb]** | **Perturbative Order**    | **k-factor** | **Reference**                   | **Datasets** |
|---------------------------|------------------------|----------------------------|--------------|----------------------------------|--------------|
| ggH                       | 0.0110834              | N3LO QCD + NLO EW | –            | σ × BR: [LHCHXSWG1 R5 v1.1.3](https://gitlab.cern.ch/LHCHIGGSXS/LHCHXSWG1/crosssections) (13.6 TeV, $m_H$=125.38) × YR4 BR($\mu\mu$)=2.1542e-4 | /GluGluHto2Mu_M-125_TuneCP5_13p6TeV_powheg-pythia8/Run3Summer23BPixNanoAODv12-130X_mcRun3_2023_realistic_postBPix_v6-v2/NANOAODSIM |
| VBF                       | 0.00088319             | N3LO QCD + NLO EW | –            | σ × BR: [LHCHXSWG1 R5 v1.1.3](https://gitlab.cern.ch/LHCHIGGSXS/LHCHXSWG1/crosssections) (13.6 TeV, $m_H$=125.38) × YR4 BR($\mu\mu$)=2.1542e-4 | /VBFHto2Mu_M-125_TuneCP5_13p6TeV_powheg-pythia8/Run3Summer23BPixNanoAODv12-130X_mcRun3_2023_realistic_postBPix_v6-v2/NANOAODSIM |
| EWK                       | 1.421                  | LO                         | –            | GenXAnalyzer script              | /EWK_2L2J_TuneCH3_13p6TeV_madgraph-herwig7/Run3Summer23BPixNanoAODv12-130X_mcRun3_2023_realistic_postBPix_v6-v2/NANOAODSIM |
| DYto2L_incl (M-50)        | 5991.00                | NNLO QCD + NLO EW          | –            | DY Turbo calculation from Filipo (Pisa)                    | /DYto2L-2Jets_MLL-50_TuneCP5_13p6TeV_amcatnloFXFX-pythia8/Run3Summer23BPixNanoAODv12-130X_mcRun3_2023_realistic_postBPix_v2-v4/NANOAODSIM |
| dyTo2L_M-50_2jets         | 359.05                 | NNLO QCD + NLO EW          | –            | XS from SMP-25-013               | /DYto2L-2Jets_MLL-50_2J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8/Run3Summer23BPixNanoAODv12-130X_mcRun3_2023_realistic_postBPix_v2-v5/NANOAODSIM |
| dyTo2L_M-50_1jets         | 952.29                 | NNLO QCD + NLO EW          | –            | XS from SMP-25-013               | /DYto2L-2Jets_MLL-50_1J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8/Run3Summer23BPixNanoAODv12-130X_mcRun3_2023_realistic_postBPix_v2-v4/NANOAODSIM |
| dyTo2L_M-50_0jets         | 5034.65                | NNLO QCD + NLO EW          | –            | XS from SMP-25-013               | /DYto2L-2Jets_MLL-50_0J_TuneCP5_13p6TeV_amcatnloFXFX-pythia8/Run3Summer23BPixNanoAODv12-130X_mcRun3_2023_realistic_postBPix_v2-v4/NANOAODSIM |

| **Production mode** | **Cross section [pb]** | **Perturbative Order** | **k-factor** | **Reference** | **Datasets** |
|----------------------|------------------------|--------------------------|---------------|----------------|--------------|
| ZZ_4l               | 1.39                   | NLO                      | 1.19          | XS from xsecdb, kfactor from Maxtrix (SMP-25-013) | /ZZto4L_TuneCP5_13p6TeV_powheg-pythia8/Run3Summer23BPixNanoAODv12-130X_mcRun3_2023_realistic_postBPix_v2-v3/NANOAODSIM |
| ZZ_2l2q             | 6.788                  | NLO                      | 1.19          | XS from xsecdb, kfactor from Maxtrix (SMP-25-013) | /ZZto2L2Q_TuneCP5_13p6TeV_powheg-pythia8/Run3Summer23BPixNanoAODv12-130X_mcRun3_2023_realistic_postBPix_v2-v3/NANOAODSIM |
| ZZ_2l2nu            | 1.031                  | NLO                      | 1.16          | XS from xsecdb, kfactor from Maxtrix (SMP-25-013) | /ZZto2L2Nu_TuneCP5_13p6TeV_powheg-pythia8/Run3Summer23BPixNanoAODv12-130X_mcRun3_2023_realistic_postBPix_v2-v3/NANOAODSIM |
| WZ_1l1nu2q          | 15.87                  | NLO                      | 1.00          | XS from xsecdb | /WZtoLNu2Q_TuneCP5_13p6TeV_powheg-pythia8/Run3Summer23BPixNanoAODv12-130X_mcRun3_2023_realistic_postBPix_v2-v2/NANOAODSIM |
| WZ_2l2q             | 7.568                  | NLO                      | 1.08          | XS from xsecdb, kfactor from Maxtrix (SMP-25-013) | /WZto2L2Q_TuneCP5_13p6TeV_powheg-pythia8/Run3Summer23BPixNanoAODv12-130X_mcRun3_2023_realistic_postBPix_v2-v2/NANOAODSIM |
| WZ_3lnu             | 4.924                  | NLO                      | 1.08          | XS from xsecdb, kfactor from Maxtrix (SMP-25-013) | /WZto3LNu_TuneCP5_13p6TeV_powheg-pythia8/Run3Summer23BPixNanoAODv12-130X_mcRun3_2023_realistic_postBPix_v2-v2/NANOAODSIM<br>/WZto3LNu_TuneCP5_13p6TeV_powheg-pythia8/Run3Summer23BPixNanoAODv12-130X_mcRun3_2023_realistic_postBPix_v6_ext1-v2/NANOAODSIM |
| WW_2l2nu            | 11.79                  | NLO                      | –             | XS from xsecdb | /WWto2L2Nu_TuneCP5_13p6TeV_powheg-pythia8/Run3Summer23BPixNanoAODv12-130X_mcRun3_2023_realistic_postBPix_v2-v3/NANOAODSIM |
| TTto4Q              | 419.69                 | NNLO + NNLL              | –             | Top++v2.0 program (ATLAS-CMS recommended twiki) | /TTto4Q_TuneCP5_13p6TeV_powheg-pythia8/Run3Summer23BPixNanoAODv12-130X_mcRun3_2023_realistic_postBPix_v2-v3/NANOAODSIM |
| TTto2L2Nu           | 98.04                  | NNLO + NNLL              | –             | Top++v2.0 program (ATLAS-CMS recommended twiki) | /TTto2L2Nu_TuneCP5_13p6TeV_powheg-pythia8/Run3Summer23BPixNanoAODv12-130X_mcRun3_2023_realistic_postBPix_v2-v3/NANOAODSIM |
| TTtoLNu2Q           | 405.69                 | NNLO + NNLL              | –             | Top++v2.0 program (ATLAS-CMS recommended twiki) | /TTtoLNu2Q_TuneCP5_13p6TeV_powheg-pythia8/Run3Summer23BPixNanoAODv12-130X_mcRun3_2023_realistic_postBPix_v2-v3/NANOAODSIM |
| TT_inclusive (remove all other TT samples if using this sample) | 923.6 | NNLO + NNLL | 1.0 | https://twiki.cern.ch/twiki/bin/view/LHCPhysics/TtbarNNLO | — |

### 2024
NanoAOD version: v15: [data](https://cms-xpog.docs.cern.ch/autoDoc/NanoAODv15/2024/doc_EGamma1_Run2024F-MINIv6NANOv15-v1.html), [MC](https://cms-xpog.docs.cern.ch/autoDoc/NanoAODv15/2024/doc_TTH-Hto2G_Par-M-125_TuneCP5_13p6TeV_amcatnloFXFX-pythia8_RunIII2024Summer24NanoAODv15-150X_mcRun3_2024_realistic_v2-v2.html)
#### Data

| Key       | Dataset Paths                                                                                  | Luminosity (fb⁻¹) | Notes / Source                                                                                                                                         |
| --------- | ---------------------------------------------------------------------------------------------- | ----------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------ |
| data_C    | `/Muon0/Run2024C-MINIv6NANOv15-v1/NANOAOD`<br>`/Muon1/Run2024C-MINIv6NANOv15-v1/NANOAOD`       | 7.24              | [Source](https://docs.google.com/presentation/d/1EHxQcWzw8IxPgCn8hm1prwSP-EktFtiuaEzH8WkQNVY/edit?slide=id.g36971dee1d1_0_0#slide=id.g36971dee1d1_0_0) |
| data_D    | `/Muon0/Run2024D-MINIv6NANOv15-v1/NANOAOD`<br>`/Muon1/Run2024D-MINIv6NANOv15-v1/NANOAOD`       | 7.96              | [Source](https://docs.google.com/presentation/d/1EHxQcWzw8IxPgCn8hm1prwSP-EktFtiuaEzH8WkQNVY/edit?slide=id.g36971dee1d1_0_0#slide=id.g36971dee1d1_0_0) |
| data_E    | `/Muon0/Run2024E-MINIv6NANOv15-v1/NANOAOD`<br>`/Muon1/Run2024E-MINIv6NANOv15-v1/NANOAOD`       | 11.32             | [Source](https://docs.google.com/presentation/d/1EHxQcWzw8IxPgCn8hm1prwSP-EktFtiuaEzH8WkQNVY/edit?slide=id.g36971dee1d1_0_0#slide=id.g36971dee1d1_0_0) |
| data_F    | `/Muon0/Run2024F-MINIv6NANOv15-v1/NANOAOD`<br>`/Muon1/Run2024F-MINIv6NANOv15-v1/NANOAOD`       | 27.76             | [Source](https://docs.google.com/presentation/d/1EHxQcWzw8IxPgCn8hm1prwSP-EktFtiuaEzH8WkQNVY/edit?slide=id.g36971dee1d1_0_0#slide=id.g36971dee1d1_0_0) |
| data_G    | `/Muon0/Run2024G-MINIv6NANOv15-v1/NANOAOD`<br>`/Muon1/Run2024G-MINIv6NANOv15-v2/NANOAOD`       | 37.77             | [Source](https://docs.google.com/presentation/d/1EHxQcWzw8IxPgCn8hm1prwSP-EktFtiuaEzH8WkQNVY/edit?slide=id.g36971dee1d1_0_0#slide=id.g36971dee1d1_0_0) |
| data_H    | `/Muon0/Run2024H-MINIv6NANOv15-v1/NANOAOD`<br>`/Muon1/Run2024H-MINIv6NANOv15-v2/NANOAOD`       | 5.44              | [Source](https://docs.google.com/presentation/d/1EHxQcWzw8IxPgCn8hm1prwSP-EktFtiuaEzH8WkQNVY/edit?slide=id.g36971dee1d1_0_0#slide=id.g36971dee1d1_0_0) |
| data_I    | `/Muon0/Run2024I-MINIv6NANOv15_v2-v1/NANOAOD`<br>`/Muon1/Run2024I-MINIv6NANOv15_v2-v1/NANOAOD` | 11.47             | [Source](https://docs.google.com/presentation/d/1EHxQcWzw8IxPgCn8hm1prwSP-EktFtiuaEzH8WkQNVY/edit?slide=id.g36971dee1d1_0_0#slide=id.g36971dee1d1_0_0) |
| **Total** | —                                                                                              | **108.96**        | [Source](https://docs.google.com/presentation/d/1EHxQcWzw8IxPgCn8hm1prwSP-EktFtiuaEzH8WkQNVY/edit?slide=id.g36971dee1d1_0_0#slide=id.g36971dee1d1_0_0) |


#### MC



| **Production mode**  | **Cross section [pb]** | **Perturbative Order** | **k-factor** | **Reference**                                                                                                                                                                                                                                       | **Datasets**                                                                                                                                                                                                                                                         |
| -------------------- | ---------------------- | ---------------------- | ------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| ggH                  | 0.0110834              | N3LO QCD + NLO EW | –            | σ × BR: [LHCHXSWG1 R5 v1.1.3](https://gitlab.cern.ch/LHCHIGGSXS/LHCHXSWG1/crosssections) (13.6 TeV, $m_H$=125.38) × YR4 BR($\mu\mu$)=2.1542e-4 | /GluGluH-Hto2Mu_Par-M-125_TuneCP5_13p6TeV_powheg-pythia8/RunIII2024Summer24NanoAODv15-150X_mcRun3_2024_realistic_v2-v2/NANOAODSIM                                                                                                                                    |
| VBF  powheg          | 0.00088319             | N3LO QCD + NLO EW | –            | σ × BR: [LHCHXSWG1 R5 v1.1.3](https://gitlab.cern.ch/LHCHIGGSXS/LHCHXSWG1/crosssections) (13.6 TeV, $m_H$=125.38) × YR4 BR($\mu\mu$)=2.1542e-4 | /VBFH-Hto2Mu_Par-M-125_TuneCP5_13p6TeV_powheg-pythia8/RunIII2024Summer24NanoAODv15-150X_mcRun3_2024_realistic_v2-v2/NANOAODSIM /VBFH-Hto2Mu_Par-M-125_TuneCP5_13p6TeV_powheg-pythia8/RunIII2024Summer24NanoAODv15-150X_mcRun3_2024_realistic_v2_ext1-v2/NANOAODSIM   |
| VBF  aMCatNLO        | 0.00088319             | N3LO QCD + NLO EW | –            | σ × BR: [LHCHXSWG1 R5 v1.1.3](https://gitlab.cern.ch/LHCHIGGSXS/LHCHXSWG1/crosssections) (13.6 TeV, $m_H$=125.38) × YR4 BR($\mu\mu$)=2.1542e-4 | /VBF-Hto2Mu_Par-M-125_TuneCP5_13p6TeV_amcatnlo-pythia8/RunIII2024Summer24NanoAODv15-150X_mcRun3_2024_realistic_v2-v2/NANOAODSIM /VBF-Hto2Mu_Par-M-125_TuneCP5_13p6TeV_amcatnlo-pythia8/RunIII2024Summer24NanoAODv15-150X_mcRun3_2024_realistic_v2_ext1-v2/NANOAODSIM | 
| EWK mmjj mll 105_160 | 0.06445                | LO                     | –            | GenXAnalyzer script                                                                                                                                                                                                                                 | /EWK-2Mu2J_Bin-MLL-105to160_TuneCH3_13p6TeV_madgraph-herwig7/RunIII2024Summer24NanoAODv15-150X_mcRun3_2024_realistic_v2-v2/NANOAODSIM                                                                                                                                |
| DYto2Mu_incl (M-50)  | 1997.0                 | NNLO QCD + NLO EW      | –            | DY Turbo calculation from Filipo (Pisa)                                                                                                                                                                                                             | /DYto2Mu-2Jets_Bin-MLL-50_TuneCP5_13p6TeV_amcatnloFXFX-pythia8/RunIII2024Summer24NanoAODv15-150X_mcRun3_2024_realistic_v2-v6/NANOAODSIM                                                                                                                              |
| dyTo2Mu_M-10To50     | 6744                   | –                      | –            | [XSDB: DYto2Mu_Bin-MLL-10to50_TuneCP5_13p6TeV_powheg-pythia8](https://xsecdb-xsdb-official.app.cern.ch/xsdb/?columns=67108863&currentPage=0&pageSize=10&searchQuery=process_name%20%3D%20DYto2Mu_Bin-MLL-10to50_TuneCP5_13p6TeV_powheg-pythia8)     | /DYto2Mu_Bin-MLL-10to50_TuneCP5_13p6TeV_powheg-pythia8/RunIII2024Summer24NanoAODv15-150X_mcRun3_2024_realistic_v2-v2/NANOAODSIM                                                                                                                                      |
| dyTo2Mu_M-50To120    | 2219                   | –                      | –            | [XSDB: DYto2Mu_Bin-MLL-50to120_TuneCP5_13p6TeV_powheg-pythia8](https://xsecdb-xsdb-official.app.cern.ch/xsdb/?columns=67108863&currentPage=0&pageSize=10&searchQuery=process_name%20%3D%20DYto2Mu_Bin-MLL-50to120_TuneCP5_13p6TeV_powheg-pythia8)   | /DYto2Mu_Bin-MLL-50to120_TuneCP5_13p6TeV_powheg-pythia8/RunIII2024Summer24NanoAODv15-150X_mcRun3_2024_realistic_v2-v2/NANOAODSIM                                                                                                                                     |
| dyTo2Mu_M-120To200   | 21.65                  | –                      | –            | [XSDB: DYto2Mu_Bin-MLL-120to200_TuneCP5_13p6TeV_powheg-pythia8](https://xsecdb-xsdb-official.app.cern.ch/xsdb/?columns=67108863&currentPage=0&pageSize=10&searchQuery=process_name%20%3D%20DYto2Mu_Bin-MLL-120to200_TuneCP5_13p6TeV_powheg-pythia8) | /DYto2Mu_Bin-MLL-120to200_TuneCP5_13p6TeV_powheg-pythia8/RunIII2024Summer24NanoAODv15-150X_mcRun3_2024_realistic_v2-v2/NANOAODSIM                                                                                                                                    |

| **Production mode** | **Cross section [pb]** | **Perturbative Order** | **k-factor** | **Reference** | **Datasets** |
|----------------------|------------------------|--------------------------|---------------|----------------|--------------|
| TTto2L2Nu           | 98.04                  | NNLO + NNLL              | –             | Top++v2.0 program (ATLAS-CMS recommended twiki) | /TTto2L2Nu_TuneCP5_13p6TeV_powheg-pythia8/RunIII2024Summer24NanoAODv15-150X_mcRun3_2024_realistic_v2-v3/NANOAODSIM |
| st_tw_top            | 35.99                 | –                        | –             | [XSDB: TWminusto2L2Nu](https://xsecdb-xsdb-official.app.cern.ch/xsdb/?columns=67108863&currentPage=0&pageSize=10&searchQuery=process_name%20%3D%20TWminusto2L2Nu_TuneCP5_13p6TeV_powheg-pythia8) | /TWminusto2L2Nu_TuneCP5_13p6TeV_powheg-pythia8/RunIII2024Summer24NanoAODv15-150X_mcRun3_2024_realistic_v2-v2/NANOAODSIM |
| st_tw_antitop        | 36.05                 | –                        | –             | [XSDB: TbarWplusto2L2Nu](https://xsecdb-xsdb-official.app.cern.ch/xsdb/?columns=67108863&currentPage=0&pageSize=10&searchQuery=process_name%20%3D%20TbarWplusto2L2Nu_TuneCP5_13p6TeV_powheg-pythia8) | /TbarWplusto2L2Nu_TuneCP5_13p6TeV_powheg-pythia8/RunIII2024Summer24NanoAODv15-150X_mcRun3_2024_realistic_v2-v2/NANOAODSIM |


### 2025
NanoAOD version: v15 (data: PromptReco)
#### Data

| Key | Dataset Paths | Luminosity (fb⁻¹) | Notes / Source |
| --- | --- | --- | --- |
| data_B | `/Muon0/Run2025B-PromptReco-v1/NANOAOD`<br>`/Muon1/Run2025B-PromptReco-v1/NANOAOD` | 0.26 | [Source](https://docs.google.com/presentation/d/1EHxQcWzw8IxPgCn8hm1prwSP-EktFtiuaEzH8WkQNVY/edit?slide=id.g36971dee1d1_0_0#slide=id.g36971dee1d1_0_0) |
| data_C | `/Muon0/Run2025C-PromptReco-v1/NANOAOD`<br>`/Muon1/Run2025C-PromptReco-v1/NANOAOD`<br>`/Muon0/Run2025C-PromptReco-v2/NANOAOD`<br>`/Muon1/Run2025C-PromptReco-v2/NANOAOD` | 21.63 | [Source](https://docs.google.com/presentation/d/1EHxQcWzw8IxPgCn8hm1prwSP-EktFtiuaEzH8WkQNVY/edit?slide=id.g36971dee1d1_0_0#slide=id.g36971dee1d1_0_0) |
| data_D | `/Muon0/Run2025D-PromptReco-v1/NANOAOD`<br>`/Muon1/Run2025D-PromptReco-v1/NANOAOD` | 25.52 | [Source](https://docs.google.com/presentation/d/1EHxQcWzw8IxPgCn8hm1prwSP-EktFtiuaEzH8WkQNVY/edit?slide=id.g36971dee1d1_0_0#slide=id.g36971dee1d1_0_0) |
| data_E | `/Muon0/Run2025E-PromptReco-v1/NANOAOD`<br>`/Muon1/Run2025E-PromptReco-v1/NANOAOD` | 14.15 | [Source](https://docs.google.com/presentation/d/1EHxQcWzw8IxPgCn8hm1prwSP-EktFtiuaEzH8WkQNVY/edit?slide=id.g36971dee1d1_0_0#slide=id.g36971dee1d1_0_0) |
| data_F | `/Muon0/Run2025F-PromptReco-v1/NANOAOD`<br>`/Muon1/Run2025F-PromptReco-v1/NANOAOD`<br>`/Muon0/Run2025F-PromptReco-v2/NANOAOD`<br>`/Muon1/Run2025F-PromptReco-v2/NANOAOD` | 26.89 | [Source](https://docs.google.com/presentation/d/1EHxQcWzw8IxPgCn8hm1prwSP-EktFtiuaEzH8WkQNVY/edit?slide=id.g36971dee1d1_0_0#slide=id.g36971dee1d1_0_0) |
| data_G | `/Muon0/Run2025G-PromptReco-v1/NANOAOD`<br>`/Muon1/Run2025G-PromptReco-v1/NANOAOD` | 22.40 | [Source](https://docs.google.com/presentation/d/1EHxQcWzw8IxPgCn8hm1prwSP-EktFtiuaEzH8WkQNVY/edit?slide=id.g36971dee1d1_0_0#slide=id.g36971dee1d1_0_0) |
| **Total** | — | **110.84** | dataset YAML `total_lumi_pb` |

*Era luminosities sum to 110.85 fb⁻¹, 0.01 fb⁻¹ above the total used for normalization.*


#### MC

Same MC as 2024 (`RunIII2024Summer24NanoAODv15`; same samples, cross sections and k-factors). Each sample's files are split between 2024 and 2025+2026 by relative integrated luminosity (`scripts/split_prestage_by_year_lumi.py`, prestage tag `LumiSplit`), so every MC event is used once.


### 2026
NanoAOD version: v15 (data: PromptReco)
#### Data

| Key | Dataset Paths | Luminosity (fb⁻¹) | Notes / Source |
| --- | --- | --- | --- |
| data_A | `/Muon0/Run2026A-PromptReco-v1/NANOAOD`<br>`/Muon1/Run2026A-PromptReco-v1/NANOAOD`<br>`/Muon2/Run2026A-PromptReco-v1/NANOAOD`<br>`/Muon3/Run2026A-PromptReco-v1/NANOAOD` | 0.64 | [Source](https://docs.google.com/presentation/d/1EHxQcWzw8IxPgCn8hm1prwSP-EktFtiuaEzH8WkQNVY/edit?slide=id.g36971dee1d1_0_0#slide=id.g36971dee1d1_0_0) |
| data_B | `/Muon0/Run2026B-PromptReco-v1/NANOAOD`<br>`/Muon1/Run2026B-PromptReco-v1/NANOAOD`<br>`/Muon2/Run2026B-PromptReco-v1/NANOAOD`<br>`/Muon3/Run2026B-PromptReco-v1/NANOAOD` | 15.28 | [Source](https://docs.google.com/presentation/d/1EHxQcWzw8IxPgCn8hm1prwSP-EktFtiuaEzH8WkQNVY/edit?slide=id.g36971dee1d1_0_0#slide=id.g36971dee1d1_0_0) |
| data_C | `/Muon0/Run2026C-PromptReco-v1/NANOAOD`<br>`/Muon1/Run2026C-PromptReco-v1/NANOAOD`<br>`/Muon2/Run2026C-PromptReco-v1/NANOAOD`<br>`/Muon3/Run2026C-PromptReco-v1/NANOAOD` | 2.11 | [Source](https://docs.google.com/presentation/d/1EHxQcWzw8IxPgCn8hm1prwSP-EktFtiuaEzH8WkQNVY/edit?slide=id.g36971dee1d1_0_0#slide=id.g36971dee1d1_0_0) — **not used** (`skip_sample: True`, low-pileup run) |
| data_D | `/Muon0/Run2026D-PromptReco-v1/NANOAOD`<br>`/Muon1/Run2026D-PromptReco-v1/NANOAOD`<br>`/Muon2/Run2026D-PromptReco-v1/NANOAOD`<br>`/Muon3/Run2026D-PromptReco-v1/NANOAOD` | 10.03 | [Source](https://docs.google.com/presentation/d/1EHxQcWzw8IxPgCn8hm1prwSP-EktFtiuaEzH8WkQNVY/edit?slide=id.g36971dee1d1_0_0#slide=id.g36971dee1d1_0_0) |
| **Total** | — | **25.95** | dataset YAML `total_lumi_pb` |

*2026 luminosity is preliminary.*


#### MC

Same MC as 2024 (`RunIII2024Summer24NanoAODv15`; same samples, cross sections and k-factors). Each sample's files are split between 2024 and 2025+2026 by relative integrated luminosity (`scripts/split_prestage_by_year_lumi.py`, prestage tag `LumiSplit`), so every MC event is used once.
