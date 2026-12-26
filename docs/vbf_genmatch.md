# Gen matching of VBF jets (LHE partons, ΔR / ΔpT)

Which reconstructed jets come from the two VBF quarks? `Jet_genJetIdx >= 0` (stored as `jet{1,2}_hasMatchedGenJet_nominal`)
only says that a jet has *some* GenJet. That GenJet can come from the extra LHE gluon, initial-state radiation or the underlying
event, so it is not a VBF-jet truth. This study matches the **outgoing LHE partons** to the jets by ΔR, by ΔpT, and by their
AND and OR combinations, and stores the result in stage-1.

- Stage-1 switch: `save_vbf_genmatch` (MC, nominal variation only; default off). Code: `src/vbf_genmatch.py`, called from
  `jet_loop` in `src/copperhead_processor.py`.
- Thresholds: `vbf_genmatch` in `configs/parameters/jet.yaml`.
- Study profile: `configs/switches/switches_vbf_genmatch.yaml`.
- Offline: `scripts/vbf_genmatch/lhe_parton_content.py` (NanoAOD) and `scripts/vbf_genmatch/genmatch_study.py` (stage-1).
- Plots and tables: `validation/vbf_genmatch/<label>/`.

## LHE content of the VBF samples

2024 NanoAODv15, 100k events per sample (`lhe_parton_content.py`). Outgoing parton = `LHEPart` with status 1,
|pdgId| ≤ 5 or 21, pT > 0 (pT = 0 rows carry η = ±1e11 placeholders).

| outgoing LHE partons | Powheg+Pythia8 | Powheg+Herwig7 | aMC@NLO+Pythia8 (unweighted / sign-weighted) |
|---|---|---|---|
| 2 quarks | 0.001 | 0.001 | 0.718 / 1.500 |
| 2 quarks + 1 gluon (qq → qqgH) | 0.804 | 0.803 | 0.251 / −0.529 |
| 3 quarks (qg → qqq̄H, incoming gluon) | 0.195 | 0.196 | 0.031 / 0.029 |

- Outgoing quarks are d (30%), u (28%), then the anti-quarks, s and c; b is about 2%. Plots: `out_quark_pdgId`,
  `in_parton_pdgId`, `n_out_*`, `vbfq_category`.
- `LHE_Nuds + LHE_Nc + LHE_Nb`, `LHE_Nglu` and `LHE_Njets` equal the `LHEPart` counts in every event.
- Every outgoing parton has `firstMotherIdx, lastMotherIdx = 0, 1` (the two incoming partons). The LHE record therefore
  cannot say which of the 3 quarks came from the incoming gluon, and the pair can only be chosen by kinematics. In these
  events, the two leading-pT quarks and the largest-m_qq pair agree in only 54%.
- aMC@NLO's real-emission events (2q + g) are net negative. In its 2-quark events (MC@NLO S-type, the majority) the
  LHE partons have Born kinematics and come before the first emission (done by Pythia), so they sit further from the
  jets than Powheg's (median ΔR to the nearest GenJet 0.13 vs 0.06). Its 2q + g (H-type) events contain the real
  emission.

## Definitions

**VBF partons** (`vbfq1`, `vbfq2`, pT-ordered): the outgoing quarks of the event, classified by `vbfq_category`:

| `vbfq_category` | content | VBF pair |
|---|---|---|
| 0 | fewer than 2 outgoing quarks (e.g. ggH) | none |
| 1 | 2 quarks | the two quarks |
| 2 | 2 quarks + gluon(s) | the two quarks (the gluon is radiation) |
| 3 | 3+ quarks | **ambiguous**: pair from `three_quark_rule` (default `maxmqq`; `leadpt`, `maxdeta`) |

Headline numbers use categories 1 and 2 only (`genmatch_study.py --include-ambiguous` adds 3). Any of the three rules
for the 3-quark events would favour one pair-selection method (max-m_jj or leading-pT) in the pair comparison. Every
outgoing parton's matches are stored (`lhe_out<i>_*`), so another rule can be applied offline.

**Matching criteria** for a parton p and a jet j (`dr_max = 0.4`, `dpt_rel_max = 0.5`):

| criterion | passes if | best jet |
|---|---|---|
| `dr` | ΔR(p, j) < dr_max | smallest ΔR |
| `dpt` | \|pT(j) − pT(p)\| / pT(p) < dpt_rel_max | smallest relative ΔpT (no angular requirement) |
| `and` | both | smallest ΔR |
| `or` | either | smallest ΔR (= the `dr` match when there is one) |

**Chains**:

- `reco`: the selected jets, after every stage-1 jet cut and muon cleaning.
- `gen`: the GenJet of each selected jet, via `Jet_genJetIdx`. The index must satisfy 0 ≤ idx < nGenJet; a jet without a
  GenJet never matches. In the test files, 0 of 64.5k indices were out of range.
- `genacc`: the NanoAOD GenJets in the base jet acceptance, applied at generator level (`genjet_acceptance` in
  `src/vbf_genmatch.py`, independent of the reco jets). In the HE/HF it is wider than the reco acceptance:
  - pT > `jet_pt_cut` and |η| < `jet_eta_cut`;
  - ΔR > 0.4 to both selected muons, using the same muon η/φ fields as the reco cleaning (otherwise the H→µµ muons
    count as GenJets);
  - no HE/HF pT cut (analysis choice, since 2026-12-15). `do_jet_horn_ptcut` (HE pT > 50; JME for 2024, 2025–2026
    follow 2024 by analysis choice) and `add_pt_cut_for_HE_HF_jets` (2022–2023: HE+HF pT > 50) are JME forward-region
    mitigations defined on corrected reco-jet pT; the asymmetric HE/HF cut is an analysis option. They also remove
    genuine VBF jets with 25 < pT < 50 GeV, so the `reco` − `genacc` gap now includes this kinematic loss, besides the
    detector, ID and pT-migration effects;
  - not mirrored (no GenJet counterpart): jet ID, PU ID (incl. the Run-2 horn PU ID), nConstituents and rawFactor.
    Jet veto maps in jet mode (`do_jet_veto_maps_filterJets`), the PU DNN (`do_use_pu_dnn_score`) and pySR
    (`do_use_pySR_score`) remove reco jets only. These three are off in `switches_vbf_genmatch.yaml` (veto maps act on
    whole events there, so both chains see the same events); stage-1 logs a warning if the switch runs with them.

  genacc is not a pure fiducial truth: it depends on the reco muon pair (cleaning) and on `jet_pt_cut` /
  `jet_eta_cut`. Its definition no longer depends on the year's HE/HF switches, but the event populations still differ
  by year (event-level jet veto maps, muon selection, samples), and the removal was tested on 2024 only (HE; for
  2022–2023 it also opens the HF). Check one 2022/2023 file before comparing years.

  In the test, `reco` and `gen` agree within 0.004 with `dr`, so the reco jet axis does not change the match (`dpt` and
  `and` use the jet pT and differ by up to 0.06 / 0.08). The gap to `genacc` is which jets pass the cuts. Over all
  2-quark events (no jet selection), genacc matches both quarks more often (0.54 vs 0.44, Powheg): a quark's GenJet
  can pass while its reco jet fails a reco cut (incl. the HE pT cut) or does not exist. The b-veto, njets ≥ 2
  selection counts reco jets, so it favours `reco` by construction (Powheg genacc 0.777 vs 0.782; 0.74 while genacc
  had the HE cut). Corrected reco-jet pT and GenJet pT also differ (response, resolution), so jets cross the 25 GeV
  threshold in both directions. The aMC@NLO gap (0.50 vs 0.57) is not interpretable with signed weights (Validation).
  Splitting the difference by cause (no reco jet, reco pT below 25 or 50 in the HE, jet ID) via `Jet_genJetIdx` is
  not done yet.

**One-to-one**: the two VBF partons cannot share a jet. On a clash, the parton with the better metric keeps it and the
other takes its next-best passing jet. Clashes happen in about 3e-4 of Powheg events. The `lhe_out<i>_*` indices are per
parton, without this rule.

The thresholds are analysis choices, not POG recommendations: 0.4 is the AK4 radius. The ΔpT cut was set from the
distribution of pT(reco jet)/pT(quark) for ΔR < 0.4 in Powheg (16/50/84% = 0.89 / 1.10 / 1.44). Validate them with the
stored `*_mindr` / `*_ptratio` / `*_mindpt` columns, as in the `eff_vs_threshold_*` plots, before quoting numbers.

## Stage-1 columns (`save_vbf_genmatch`)

Jet indices are positions in the selected-jet collection of the jet loop (jet1/jet2 = 0/1, the same positions as
`vbf_<method>_jet{1,2}_idx_nominal`); -1 = no match. `genjetidx` columns index the NanoAOD `GenJet` collection.

| columns | content |
|---|---|
| `lhe_nOutQuarks`, `lhe_nOutGluons`, `lhe_nOutPartons`, `lhe_nInGluons` | LHE parton counts |
| `lhe_out{1,2,3}_{pt,eta,phi,pdgId}` | outgoing partons (pT order, quarks and gluons) |
| `lhe_out{1,2,3}_jetidx_{reco,gen}_{dr,dpt,and,or}_nominal` | per-parton best jet (not one-to-one) |
| `vbfq_category`, `vbfq_mqq`, `vbfq_deta` | VBF pair category and kinematics |
| `vbfq{1,2}_{pt,eta,phi,pdgId}`, `vbfq{1,2}_lheidx` | VBF partons; position in the `lhe_out` list |
| `vbfq{1,2}_jetidx_{reco,gen}_{crit}_nominal` | one-to-one matched selected jet |
| `vbfq{1,2}_genjetidx_{crit}` | one-to-one matched `genacc` GenJet (NanoAOD `GenJet` index) |
| `vbfq{1,2}_{reco,gen}_{mindr,ptratio,mindpt}_nominal`, `vbfq{1,2}_genacc_{mindr,ptratio,mindpt}` | nearest-jet ΔR, its pT ratio, smallest relative ΔpT (threshold scans) |
| `jet{1,2}_vbfq_{reco,gen}_{crit}_nominal` | 1 / 2 = matched to vbfq1 / vbfq2, 0 = not a VBF jet |
| `jj_nvbfq_{reco,gen}_{crit}_nominal` | VBF partons matched by the leading pair (0, 1, 2) |

That is 119 columns. They are written only when the sample has `LHEPart` and `GenJet`; otherwise a log line says so.

Reading them:

- `jet{1,2}_vbfq_*` and `jj_nvbfq_*` are 0 when the jet does not exist, so require `njets_nominal >= 2` (as
  `genmatch_study.py` does), or a missing jet counts as "not a VBF jet".
- `dpt` has no angular requirement. A `dpt` match is a pT coincidence, not a spatial one: use it with `and`, or as a
  cross-check of `dr`, never alone as truth. `or` inherits the same problem when `dr` fails.
- `vbfq{1,2}_lheidx` can be ≥ 3 if an event has more than 3 outgoing partons (not seen at NLO); that parton then has no
  `lhe_out<i>` columns, while its `vbfq` columns are still filled.

`LHEPart` is not in `configs/stage1_preload_columns.yaml`, so it is read lazily. The `save_alt_vbf_pairs` truth columns
(`vbf_lhe<i>_*`, `vbf_genq<i>_*`, ΔR-only) are unchanged. `lhe_out<i>_jetidx_{reco,gen}_dr_nominal` reproduces
`vbf_lhe<i>_jetidx_{reco,gen}` exactly.

## First look (functional test, not a result)

One 2024 file per sample (about 3.5k stage-1 events each), all mass regions, `wgt_nominal` (signed), 2-quark events
(`vbfq_category` 1, 2), `reco` chain unless stated. Run the full samples before drawing conclusions. Tables:
`validation/vbf_genmatch/test_A3/all/`; the `genacc` rows from `test_A5/all/` (no HE/HF cut, the rest identical).
aMC@NLO is shown separately: its LHE truth is mostly pre-emission (see below),
so its numbers are not comparable with the Powheg ones and must not be averaged with them.

| quantity | selection | Powheg+Py8 | Powheg+Hw7 | aMC@NLO |
|---|---|---|---|---|
| both VBF quarks matched to selected jets, `dr` (ceiling for any pair choice) | b-veto, njets ≥ 2 | 0.78 | 0.79 | 0.57 |
| same | + VBF category (leading pair) | 0.87 | 0.88 | 0.59 |
| both VBF quarks matched to the selected jets' GenJets (`gen`), `dr` | b-veto, njets ≥ 2 | 0.78 | 0.79 | 0.57 |
| both VBF quarks matched to `genacc` GenJets, `dr` | b-veto, njets ≥ 2 (reco jets) | 0.78 | 0.78 | 0.50 |
| both VBF quarks matched: `reco` / `gen` / `genacc`, `dr` | all 2-quark events, no jet selection | 0.44 / 0.44 / 0.54 | 0.41 / 0.41 / 0.51 | 0.34 / 0.34 / 0.34 |
| leading pair = both VBF jets, `dr` | b-veto, njets ≥ 2 | 0.73 | 0.73 | 0.52 |
| same | + VBF category | 0.84 | 0.85 | 0.58 |
| leading pair, both jets have a GenJet (`genJetIdx`) | b-veto, njets ≥ 2 | 0.92 | 0.93 | 0.91 |
| same | + VBF category | 0.95 | 0.95 | 0.95 |
| jet2 has a GenJet but is not a VBF jet (`dr`) | b-veto, njets ≥ 2 | 0.14 | 0.15 | 0.29 |
| `dpt` match is not the `dr` jet, when both match (vbfq1) | all 2-quark events, no jet selection | 0.14 | 0.13 | 0.09 |

- The `genJetIdx` definition overstates the VBF-jet purity of the leading pair by about 0.1–0.2 (Powheg). The gap is
  the "real but not VBF" jets.
- `dpt` alone and `or` "match" more aMC quarks than `dr`, but often to a jet away from the quark. Their gain comes from
  pT coincidences, not from better truth. `and` is the strictest, and `dr` is the reference.
- For aMC@NLO the LHE truth is coarse: in its 2-quark (S-type) events, the majority, the partons come before the first
  emission (done by Pythia), so a lower aMC number does not mean worse jets. Compare parton showers with Powheg+Pythia8 vs Powheg+Herwig7, which use the same
  matrix element (that both use the same LHE gridpack is not verified here).

## Results: 2024 signal, full statistics (2026-12-14)

Production `Run3_nanoAODv15_FilterEvents_Dec14_VBFGenMatch_Signal` (`switches_vbf_genmatch.yaml`, 2024 NanoAODv15:
vbf_powheg 6.68M, vbf_powheg_herwig 4.38M, vbf_aMCatNLO 6.60M stage-1 events, plus the aMC TuneCP5 Up/Down).
h-peak, `wgt_nominal` (signed), `reco` chain, `dr`. Tables and plots: `validation/vbf_genmatch/Dec14_2024_signal/h-peak/`
(2-quark events) and `h-peak_amb/` (+ 3-quark events, pair from `maxmqq`). Cells: b-veto, njets ≥ 2 / + VBF category.

| quantity | Powheg+Py8 | Powheg+Hw7 | aMC@NLO |
|---|---|---|---|
| both VBF quarks among the selected jets (ceiling) | 0.78 / 0.87 | 0.77 / 0.87 | 0.55 / 0.60 |
| leading-pT pair = both VBF jets | 0.73 / 0.84 | 0.71 / 0.83 | 0.52 / 0.58 |
| leading pair, both jets have a GenJet (`genJetIdx`) | 0.92 / 0.95 | 0.91 / 0.95 | 0.92 / 0.95 |
| jet2 has a GenJet but is not a VBF jet | 0.15 | 0.15 | 0.31 |
| with 3-quark events: ceiling | 0.74 / 0.85 | 0.73 / 0.84 | 0.55 / 0.59 |
| with 3-quark events: leading-pT pair | 0.68 / 0.81 | 0.67 / 0.81 | 0.51 / 0.58 |

- `genJetIdx` overstates the leading pair's VBF purity by about 0.2 (b-veto, njets ≥ 2) and 0.1 (VBF category).
- Of the 10 `vbf_<method>` pairs, the leading-pT pair has the highest purity in both selections (Powheg: 0.73 / 0.84;
  next `leadpt_maxmjj` 0.72, `maxqvg` 0.70 / 0.83, `maxmjj` 0.70 / 0.77). With the 3-quark events it still leads,
  tied with `leadpt_maxmjj` (0.68), although the `maxmqq` rule favours the max-m_jj methods. In the VBF-category
  column each method uses its own VBF category, so the denominators differ.
- Herwig7 is 0.01–0.02 below Pythia8 everywhere, the same for every method.
- ΔR < 0.4 sits on the plateau for Powheg (flat from about 0.35); pT(jet)/pT(quark) peaks at 1.0. aMC@NLO rises until
  ΔR ≈ 0.8 (pre-emission partons), so its LHE truth is a cross-check only.
- `dpt` picks a different jet than `dr` for 14% (vbfq1) / 21% (vbfq2) of Powheg quarks and "matches" another 4–5%
  that `dr` does not. `and` lowers the ceiling from 0.78 to 0.59, mostly through jets with more than 1.5× the quark pT.
  Use `dr` as the truth and `and` as the stricter variant.
- `reco` 0.780, `gen` 0.779, `genacc` 0.742 (b-veto, njets ≥ 2); with no jet selection `genacc` is higher (0.50 vs
  0.45), as in the test. These `genacc` numbers still have the HE pT cut on GenJets: the production predates its
  removal (2026-12-15), so they need a stage-1 rerun. Only the 14 `genacc` columns change (see Validation); every
  other number in this section stands.

```bash
I=/work/projects/hmm/shar1172/hmm_ntuples/copperheadV1clean/Run3_nanoAODv15_FilterEvents_Dec14_VBFGenMatch_Signal/stage1_output/2024
./run_in_pixi.sh default python scripts/vbf_genmatch/genmatch_study.py --input $I --label Dec14_2024_signal --region h-peak
./run_in_pixi.sh default python scripts/vbf_genmatch/genmatch_study.py --input $I --label Dec14_2024_signal --region h-peak --include-ambiguous
```

Production notes: launched with `logs/plans/snakemake_vbfgenmatch_2024.yaml` (target
`state/FilterEvents_Dec14_VBFGenMatch_Signal/stage1_compact_2024.done`). The first pass left one corrupt vbf_aMCatNLO
parquet file after a lost scheduler connection and a retry, which compaction caught. The sample was moved to
`aside_corrupt_aMC_Dec14/` (next to `stage1_output`), its done markers removed, and the same command rerun.

### Simple pair-truth definitions (2026-12-15)

Same production, h-peak, `wgt_nominal`, reco jets, all events in the selection (not only 2-quark events). A pair
counts as both matched if (1) both jets have a GenJet (`Jet_genJetIdx`), or (2) each jet has an outgoing LHE quark or
gluon within ΔR < 0.4 (as in the Nov 19 report), two different partons. The gluon (or third quark) counts as truth
in (2), so it sits between the GenJet definition and the VBF-quark one. Cells: b-veto, njets ≥ 2 / the pair's own VBF
category.

| both pair jets matched | pair | Powheg+Py8 | Powheg+Hw7 | aMC@NLO |
|---|---|---|---|---|
| (1) `Jet_genJetIdx` | leading pT | 0.92 / 0.95 | 0.91 / 0.95 | 0.92 / 0.95 |
| | max m_jj | 0.89 / 0.91 | 0.88 / 0.90 | 0.89 / 0.90 |
| (2) LHE q or g, ΔR < 0.4 | leading pT | 0.84 / 0.92 | 0.83 / 0.92 | 0.51 / 0.56 |
| | max m_jj | 0.81 / 0.85 | 0.80 / 0.85 | 0.49 / 0.51 |
| VBF quarks only, ΔR < 0.4 (2-quark events) | leading pT | 0.73 / 0.84 | 0.71 / 0.84 | 0.52 / 0.58 |
| | max m_jj | 0.70 / 0.77 | 0.68 / 0.76 | 0.50 / 0.52 |

- The leading-pT pair is ahead in every definition (Powheg, VBF category: +0.045 GenJet, +0.06 LHE q/g, +0.07 VBF quarks).
- The VBF-quark row reproduces the Nov 19 Powheg headline (VBF category 0.839 / 0.768 there, with GenPart quarks).
- The matching is offline, on the stored pair-jet and LHE-parton η/φ. A pair jet counts if a parton lies within ΔR,
  even when that parton is closer to another jet, so it is slightly looser than stage-1 (closest jet, one-to-one):
  0.001–0.004 above `pair_truth.csv`. aMC@NLO's LHE partons come before the first emission (cross-check only).
- With ΔR < 0.5 (first version, kept in `h-peak_pair_simple_dr0p5/`) the LHE rows are 0.01–0.02 higher for Powheg.
- Table and beamer frame: `validation/vbf_genmatch/Dec14_2024_signal/h-peak_pair_simple_dr0p4/`
  (`pair_truth_simple.csv`, `frame_gen_matching_algorithm.tex`, written by the script).

```bash
I=/work/projects/hmm/shar1172/hmm_ntuples/copperheadV1clean/Run3_nanoAODv15_FilterEvents_Dec14_VBFGenMatch_Signal/stage1_output/2024
./run_in_pixi.sh default python scripts/vbf_genmatch/pair_truth_simple.py --input $I --label Dec14_2024_signal --region h-peak --dr 0.4
```

### The same table with GEN-jet pairs (2026-12-15)

`scripts/vbf_genmatch/genjet_pair_truth_simple.py` builds the leading-pT and max-m_jj pairs from GenJets, reading
NanoAOD for all files of the three 2024 VBF samples. It uses the GEN objects of `lhe_topology.gen_columns()`, and the
reco-jet selection and helpers of `genjet_pairs_differ.py`. Truths (both pair GenJets matched):
- **1. GEN-RECO**: a selected reco jet points to the GenJet through `Jet_genJetIdx`. This is the reverse of row 1
  of the reco table.
- **2. GEN-LHE**: an outgoing LHE quark or gluon lies within ΔR < 0.4, and the two GenJets match different partons.
- **VBF quarks**: as in the reco table, the two LHE quarks within ΔR < 0.4, one-to-one, in 2-quark events.

Selection and weights:
- GEN fiducial: dressed muons pT > 26/20 GeV, |η| < 2.4, 115 < m_µµ < 135 GeV. This is the GEN analog of h-peak;
  there is no b-veto.
- Weights are `genWeight`.
- Selections are ≥ 2 GenJets, and the same per-pair VBF cut as the reco table (`genmatch_study.vbf_cut`).

Results:
- Table 1 is all events; table 2 is 2-quark events only. The 2-quark share of the ≥ 2 GenJet events is 82% for
  Powheg+Py8 and Powheg+Hw7, and 98% for aMC@NLO.
- POWHEG+Py8 (≥ 2 GenJets / VBF-like):

| Truth | Leading | Max-m_jj |
|---|---|---|
| GEN-RECO | 0.80 / 0.81 | 0.78 / 0.80 |
| GEN-LHE q or g | 0.92 / 0.96 | 0.91 / 0.94 |
| VBF quarks (2-quark) | 0.79 / 0.88 | 0.78 / 0.83 |

- At GEN level the two pair choices differ by ≤ 0.05; with reco jets (table above) the difference is up to 0.07 for
  the LHE q/g truth. GEN-RECO is ~0.80 for both pairs, so in about one event in five at least one pair GenJet has no
  selected reco jet. Usually a reco jet exists but fails the reco cuts. "When the pairs differ, GEN jets" below splits
  this into the HE cut and the other cuts.
- **Cross-check.** The Powheg VBF-quark row (leading, ≥ 2 GenJets, 2-quark events) is 0.790. The closest-GenJet
  `truthPair` count of `genjet_pairs_differ.py --phase-space fiducial` on the same events gives
  3,109,606 / 3,938,295 = 0.790, with a different matching code.
- Outputs: `validation/vbf_genmatch/Dec14_2024_signal/genjet_pair_simple_fiducial_dr0p4/`
  (`genjet_pair_truth_simple.{csv,md}`, `frame_genjet_match.tex`, `frame_genjet_match_2q.tex`). These are slides 8
  and 9 of the Dec 10 deck (32-page build).

```bash
./run_in_pixi.sh default python scripts/vbf_genmatch/genjet_pair_truth_simple.py --label Dec14_2024_signal --nthreads 32   # ~5 min, 3 samples
```

### When the pairs differ (Nov 19 layout, 2026-12-15)

The Nov 19 "When the Pairs Differ" table, redone on the Dec14 production with the two simple truths. Recipe as
Nov 19 (`compare_pairs_vs_leadpt_truth.py`): vbf_powheg, unweighted, no m_µµ window, b-veto + njets ≥ 2, events where
the leading-pT and max-m_jj pairs differ (407,361, 11.3%; Nov 19: 178,868 from the smaller Nov16 production, 11.3%);
cuts on each pair's own m_jj > 400, |Δη| > 2.5, both (no jet1 pT cut); pass = of all differing events; correct / one /
none = of the passing events (all events for the GenJet and LHE q/g truths, 2-quark events for the quark truths).

| truth | pair | correct, no cut | pass both cuts | correct after both cuts |
|---|---|---|---|---|
| GenJet (`Jet_genJetIdx`) | leading / max m_jj | 88.6% / 63.6% | 37.4% / 78.8% | 93.3% / 60.3% |
| LHE q or g, ΔR < 0.4 | leading / max m_jj | 69.6% / 39.5% | 37.4% / 78.8% | 84.7% / 39.4% |
| LHE VBF quarks (stage-1 `dr`) | leading / max m_jj | 42.9% / 17.2% | 37.4% / 78.8% | 73.3% / 17.2% |
| Nov 19: GenPart quarks via GenJet | leading / max m_jj | 43.1% / 17.6% | 37.4% / 78.8% | 73.3% / 17.5% |

- The Nov 19 truth on the Dec14 production reproduces the Nov 19 table within 0.3 points (43.3 / 17.8 there); the
  new script's `genq` rows equal `compare_pairs_vs_leadpt_truth.py` run on the same files in all 24 numbers.
- In the events where the pairs differ, max-m_jj picks a jet without a GenJet in 36% of them (leading: 11%), and a
  jet with no LHE parton nearby in 60% (leading: 30%).
- Full table (pass / correct / one / none per cut) and beamer frame: `validation/vbf_genmatch/Dec14_2024_signal/
  pairs_differ_vbf_powheg_all_dr0p4/` (`pairs_differ.csv`, `frame_pairs_differ.tex`); Nov 19 script output on the same
  production: `pairs_differ_nov19recipe/`.

```bash
I=/work/projects/hmm/shar1172/hmm_ntuples/copperheadV1clean/Run3_nanoAODv15_FilterEvents_Dec14_VBFGenMatch_Signal/stage1_output/2024
./run_in_pixi.sh default python scripts/vbf_genmatch/pairs_differ_table.py --input $I --label Dec14_2024_signal
# cross-check with the Nov 19 script (lives in copperheadV2_develop, branch dev_MissingSystematic; run from that repo root)
cd /work/users/shar1172/copperheadV2_develop && ./run_in_pixi.sh default python scripts/vbf_jet_selection/compare_pairs_vs_leadpt_truth.py \
  --input "$I/compacted/vbf_powheg/*/*.parquet" --methods maxmjj --no-plots \
  --out /work/users/shar1172/copperhead_vbfGenMatch/validation/vbf_genmatch/Dec14_2024_signal/pairs_differ_nov19recipe
```

**Why these numbers differ from Nov 19** (`compare_nov19_pairs_differ.py`, 2026-12-15).
- **Truth definition.** This is the large effect. Nov 19 counts a pair as "correct" only if both jets are the two VBF
  quark jets (GenPart quarks via GenJet), in 2-quark events. The GenJet and LHE q/g truths above accept any jet with a
  GenJet, or with any LHE quark or gluon nearby, so they are much higher. The like-for-like row is "Nov 19: GenPart
  quarks via GenJet".
  - How the Nov 19 truth picks the two GenJets (`src/copperhead_processor.py` truth block, `vbf_genq<i>_jetidx_gen`):
    the candidates are only the GenJets of the selected reco jets, one per jet through `Jet_genJetIdx`. GenJets that no
    selected reco jet points to are never considered.
  - Each GenPart quark (`fromHardProcess`, `isLastCopy`; the first two quarks in pT order, exactly two in the event)
    independently takes the closest candidate within ΔR < 0.4. It is assigned that GenJet's selected reco jet.
  - If both quarks take the same jet, the jet counts once (`n_true`), so no pair can be "correct".
- **Event count** (178,868 vs 407,361). Nov 19 used the LumiSplit signal production. Its 2024 vbf_powheg has 90 of
  the 190 Summer24 files (prestage `fraction` 0.444, the 2024 luminosity share). Dec14 uses all 190. The ratio is 0.439.
- **Sub-point shifts in the percentages.** The Nov16 → Dec14 code raised `btag_jet_pt_cut` for 2024 from 20 to
  25 GeV. On the 2,966,681 common events:
  - Dec14 has fewer loose b-tags in 106,111 events and fewer medium in 16,678; it never has more.
  - 26,150 events move from failing to passing the b-veto, and none the other way.
  - njets and jet1/jet2 pT are identical. m_jj differs only by float rounding (0.04% of events, symmetric).
  - 579 Nov16 events (0.02%) are not in Dec14, from event-selection changes that were not identified.

| Nov 19 truth, correct (leading / max-m_jj) | Differ | No cut | Both cuts |
|---|---|---|---|
| Nov16 = Nov 19 input (90 files) | 178,868 | 43.3% / 17.8% | 73.5% / 17.6% |
| Dec14 code, same events | 181,363 | 43.2% / 17.8% | 73.4% / 17.6% |
| Dec14, all 190 files | 407,361 | 43.1% / 17.6% | 73.3% / 17.5% |

The step from 90 to 190 files is consistent with statistics. The 100 added files are independent events, so the
shift of the full set from its 90-file subset has a binomial uncertainty of 0.10 points (leading) and 0.08 points
(max-m_jj). The observed shifts, −0.08 and −0.15 points, are within 2σ.

```bash
./run_in_pixi.sh default python scripts/vbf_genmatch/compare_nov19_pairs_differ.py   # ~3 min, reads Nov16 from the EOS archive
```

### When the pairs differ, GEN jets (2026-12-15)

The same table with both pairs built from GenJets, read from the 2024 VBF NanoAOD
(`scripts/vbf_genmatch/genjet_pairs_differ.py`). The objects are those of the GEN topology study (`lhe_topology.gen_columns()`):
- AK4 GenJets with pT > 25 GeV and |η| < 4.7, removed within ΔR 0.4 of the dressed H→µµ muons, pT-sorted.
- There is no HE/HF cut and no b-veto, because there is no b-tagging at GEN.

At GEN level the VBF jets have to be defined from the LHE partons; the reco side is checked by matching the other way:
- **GEN-LHE (LHE q/g)**: a pair GenJet is "true" if an outgoing LHE quark or gluon lies within ΔR < 0.4. The two jets
  must match two different partons. This is truth 2 of the reco slide and applies to all events.
- **GEN-RECO**: a pair GenJet is "true" if a selected reco jet points to it through `Jet_genJetIdx`. This is the
  reverse of truth 1: reco truth 1 asks whether a reco jet has a GenJet, while GEN-RECO asks whether a GenJet has a
  reco jet the analysis keeps. Applies to all events.
  - Reco jets are NanoAOD jets passing the stage-1 jet cuts of the Dec14 production (`switches_vbf_genmatch.yaml`,
    2024): pT > 25 GeV, |η| < 4.7, Tight + TightLeptonVeto ID from the JME `jetid.json` (NanoAOD v15 has no
    `Jet_jetId`), HE (2.5 < |η| ≤ 3) pT > 50 GeV, ΔR > 0.4 from the muons.
  - Two approximations: the NanoAOD `Jet_pt` is used (no stage-1 JEC re-correction or JER smearing), and the jets
    are cleaned against the GEN dressed muons instead of the reco muons.
  - `reco_any` (csv/md only): the same match to any NanoAOD reco jet with no cuts. It separates "no reco jet" from
    "reco jet fails the cuts".
- **VBF quarks**: each of the two LHE quarks takes its closest GenJet within ΔR < 0.4, using the GEN study's
  `gen::truthPair`. "correct" means the pair is exactly those two GenJets. Only 2-quark events are used (70% of the
  differing ones).

As a self-check, the script's VBF-quark "correct" count must equal the count from `truthPair`; it stops otherwise.
They agree exactly (full phase space: 4,431,687 for leading, 4,407,503 for max-m_jj). The reco-jet selection and
the GEN-RECO match were cross-checked against an independent uproot + correctionlib version on one Powheg file
(18,900 events). There were 0 mismatches in the selected reco jets per event and 0 in the matched count for the
leading pair.

Results: Powheg 2024, 190 files, unweighted. The full phase space is ≥ 2 GenJets, 7.0 M events. The pairs differ in
669,847 of them (9.6%); the reco table has 11.3%, with a different selection (reco muons, b-veto, HE/HF cut). Cells give correct (pass); fiducial (muon cuts and
115 < m_µµ < 135 GeV, 9.3% differ) is within about 3 points of full (largest: LHE q/g, no cut, leading 72.7%):

| Truth | Cut (own pair) | GEN leading | GEN max-m_jj | Reco leading | Reco max-m_jj |
|---|---|---|---|---|---|
| LHE q/g | none | 69.6% | 61.7% | 69.6% | 39.5% |
| LHE q/g | both | 83.5% (27.4%) | 64.3% (71.9%) | 84.7% (37.4%) | 39.4% (78.8%) |
| VBF quarks | none | 31.2% | 26.1% | 42.9% | 17.2% |
| VBF quarks | both | 65.9% (27.4%) | 27.3% (71.9%) | 73.3% (37.4%) | 17.2% (78.8%) |

GEN-RECO on the same events (no reco counterpart; correct (pass), full phase space; fiducial within 3 points):

| Match | Cut | Leading | Max-m_jj |
|---|---|---|---|
| selected reco jet | none | 82.7% | 64.5% |
| selected reco jet | both | 84.6% (27.4%) | 65.1% (71.9%) |
| any reco jet (`reco_any`) | none | 97.1% | 91.8% |
| any reco jet (`reco_any`) | both | 97.9% (27.4%) | 92.1% (71.9%) |

- The leading pair is "true" as often at GEN as at reco: 69.6% in both, and 83.5% vs 84.7% after both cuts.
- The max-m_jj pair is far more often a parton jet at GEN than at reco: 64% vs 39% after both cuts.
  This is consistent with the reco max-m_jj pair often picking a jet with no GenJet (36%, truth 1), i.e. pileup or
  detector jets, which do not exist among GenJets.
- Even at GEN, leading-pT beats max-m_jj once the VBF cuts are applied. The gap is 19 points with LHE q/g truth and
  39 points with VBF-quark truth.
- With VBF-quark truth and no cut, both pairs are rarely the two quark jets (31% / 26%), and "one jet" dominates (61% /
  63%). The events where the pairs differ are mostly ones with a third hard jet, from ISR/FSR or gluon emission.
- In the GEN max-m_jj pair, one of the two GenJets has no selected reco jet in 35% of events (leading: 17%). For most
  of them a reco jet exists but fails the reco cuts (any reco jet: 92% vs 65% both matched). Without the HE
  pT > 50 GeV cut, max-m_jj goes from 64.5% to 71.6% and leading from 82.7% to 85.8% (no cut on the pair). So the HE cut
  is about 7 of the 27 points. The remaining ~20 come from the other reco cuts (the 25 GeV threshold for GenJets near
  25 GeV, ID, muon cleaning), which have not been separated. Test output: `validation/vbf_genmatch/test_noHEcut/`,
  made with a scratch copy of `switches_vbf_genmatch.yaml` that has `do_jet_horn_ptcut` 2024 false.
- The reco "VBF quarks" rows use stage-1 `vbfq<i>_jetidx_reco_dr` (reco jet within ΔR 0.4 of the quark). The GEN rows
  match to GenJets, so the two agree in definition but not in object.

Outputs:
- `validation/vbf_genmatch/Dec14_2024_signal/genjet_pairs_differ_powheg_{full,fiducial}_dr0p4/`
  (`genjet_pairs_differ.{csv,md}`, `frame_genjet_pairs_differ.tex`).
- The full run takes about 1 min with 32 threads.
- **2-quark events only** (added 2026-12-15): the same tables over the events with exactly two outgoing LHE quarks,
  with every fraction, pass included, over those events. 467,800 of the 669,847 differing events (70%) qualify.
  - Output: `genjet_pairs_differ_2q.csv` and the `.md`.
  - The script checks that its VBF-quark correct/one/none rows equal the inclusive ones, since they are 2-quark-only
    there too.
  - Full phase space, correct (pass after both cuts), leading / max-m_jj: GEN-RECO 83.4% / 65.1% (27.6% / 71.2%),
    GEN-LHE 83.1% / 63.6%. These are within 2 points of the inclusive table.
- Dec 10 deck slides 11-12 ("When the Pairs Differ based on GEN-jets", 34-page build):
  `frame_genjet_pairs_differ_slide_{inclusive,2q}.tex`, in the reco slide's two-panel layout, GEN-RECO | GEN-LHE.
  `frame_genjet_pairs_differ_inclusive_2q.tex` puts all four tables on one slide, but its font is too small to present.

The frame shows GEN-LHE (left) and GEN-RECO (right); all four truths (`lhe_qg`, `vbfq`, `reco`, `reco_any`) are in
the csv/md. The reco cuts come from `--switches-yaml` (default `configs/switches/switches_vbf_genmatch.yaml`).

```bash
./run_in_pixi.sh default python scripts/vbf_genmatch/genjet_pairs_differ.py --label Dec14_2024_signal --sample powheg --nthreads 32
./run_in_pixi.sh default python scripts/vbf_genmatch/genjet_pairs_differ.py --label Dec14_2024_signal --sample powheg --nthreads 32 --phase-space fiducial
```

## Validation

- **Closure**: one file each of 2024 vbf_powheg, vbf_aMCatNLO, vbf_powheg_herwig and ggh_powhegPS, with
  `switches_vbf_genmatch.yaml` (A) and the same profile with `save_vbf_genmatch` false (B). Same events, all 502 shared
  columns identical, plus 119 new columns in A.
- **Cross-checks** on A:
  - `lhe_nOut*` == `LHE_N*`.
  - `lhe_out<i>` == `vbf_lhe<i>` (kinematics and ΔR indices, both chains).
  - `jj_nvbfq` is consistent with `vbfq<i>_jetidx`.
  - One-to-one holds in every chain and criterion.
  - ggH is always category 0.
- **genacc acceptance fix** (A3 = A with the muon cleaning and HE/HF cuts in `genacc`): all 607 non-`genacc` columns
  identical to A in all four samples; only the 14 `genacc` columns change, and ggH is unchanged. In the 2-quark events,
  every changed `vbfq<n>_genjetidx_dr` is a lost match (650) except 2 reassignments; none is gained. Over all
  categories 749 are lost. Classified by the quark position (a proxy for the GenJet's), 57 (8%) are within ΔR 0.8 of a
  muon and 692 (92%) at 2.1 < |η| < 3.4 (the HE cut); none fall elsewhere. The HE/HF part was reverted in A5.
- **No HE/HF pT cut in `genacc`** (A5, 2026-12-15, vs A4; `compare_closure.py`): all 607 non-`genacc` columns
  identical, ggH unchanged. Every changed `vbfq<n>_genjetidx_dr` is a gained match (Powheg 257, Herwig7 237,
  aMC@NLO 213) except 2 one-to-one reassignments; none is lost, and all have the quark at 2.1 < |η| < 3.4. Both quarks
  genacc-matched (2-quark events, unweighted): 0.488 → 0.538 Powheg, 0.459 → 0.503 Herwig7, 0.411 → 0.454 aMC@NLO.
  With `wgt_nominal` at b-veto, njets ≥ 2 the aMC@NLO fraction falls (0.516 → 0.505) although nothing is lost: the 69
  newly matched events sum to a negative weight, from the 2q + g events (26 of 29 negative); unweighted it rises
  0.629 → 0.666. Signed-weight aMC@NLO fractions are therefore not monotonic in the acceptance.
- **Synthetic edge cases** (`check_vbf_genmatch_synthetic.py`): no partons; 1 quark + gluon; GenJet index out of range;
  3 quarks; two quarks sharing one jet (one-to-one); a muon GenJet and 40 GeV HE and HF GenJets next to the quarks
  (cleaned / kept); all three `three_quark_rule`s; a misspelled config key fails.
- **Raw NanoAOD check** (8k Powheg events, muon-cleaned jets): the jet1 flag agrees with an independent ΔR(jet1, VBF quark)
  < 0.4 in 99.96% of events; the rest are one-to-one reassignments.
- **A4** (after the review fixes) == A3 in all 621 columns of all four samples. The current code is A5.
- **Default output unchanged**: the switch is off in every existing profile. Stage-1 sync test (2017, 2022preEE,
  2026-12-14, commands below): `*_eventKinematics.txt` and cutflows identical to `test/reference/`; the
  `*_category_yields.json` differ only in float last digits (max relative 5.9e-8 in 2017, 4.5e-16 in 2022preEE; CI
  tolerance 1e-4), byte-identical between the runs before and after the genacc fix and after A5 (rerun 2026-12-15,
  evidence `test_stage1/sync_evidence_A5/`). References not regenerated.

## Checks: commands

```bash
# LHE content, 2024 VBF, 100k events per sample (2026-12-14)
B=/eos/purdue/store/mc/RunIII2024Summer24NanoAODv15
./run_in_pixi.sh default python scripts/vbf_genmatch/lhe_parton_content.py \
  --sample "Powheg+Py8=$B/VBFH-Hto2Mu_Par-M-125_TuneCP5_13p6TeV_powheg-pythia8/NANOAODSIM/150X_mcRun3_2024_realistic_v2-v2/100000/*.root" \
  --sample "Powheg+Hw7=$B/VBFH-Hto2Mu_Par-M-125_TuneCH3_13p6TeV_powheg-herwig7/NANOAODSIM/150X_mcRun3_2024_realistic_v2-v2/2810000/*.root" \
  --sample "aMC@NLO+Py8=$B/VBF-Hto2Mu_Par-M-125_TuneCP5_13p6TeV_amcatnlo-pythia8/NANOAODSIM/150X_mcRun3_2024_realistic_v2-v2/110000/*.root" \
  --entries 100000 --out validation/vbf_genmatch/lhe_content_2024_test

# one-file test prestage JSON (untracked): smallest file with > 5000 entries per sample
./run_in_pixi.sh default python -c "
import json
d = json.load(open('prestage_output/processor_samples_2024_NanoAODv15.json'))
out = {}
for k in ('vbf_powheg', 'vbf_aMCatNLO', 'vbf_powheg_herwig', 'ggh_powhegPS'):
    v = dict(d[k]); f = min(v['files'].items(), key=lambda kv: kv[1]['num_entries'] if kv[1]['num_entries'] > 5000 else 1e12)
    v['files'] = dict([f]); out[k] = v
json.dump(out, open('prestage_output/processor_samples_2024_NanoAODv15_GenMatchTest.json', 'w'), indent=1)"

# stage-1 closure test: A = switch on, B = same profile with save_vbf_genmatch false (2026-12-14, ~1 min each, local Dask)
T=/work/projects/hmm/shar1172/vbf_genmatch/test_stage1
sed '/^    save_vbf_genmatch:/,$ s/: true/: false/' configs/switches/switches_vbf_genmatch.yaml > $T/switches_vbf_genmatch_OFF.yaml
./run_in_pixi.sh default python run_stage1.py -y 2024 -aod_v 15 --yaml configs/datasets/dataset_nanoAODv15_run3.yaml \
  --switches-yaml configs/switches/switches_vbf_genmatch.yaml --prestage-tag GenMatchTest --no-use_gateway -save $T/A --log-level INFO
./run_in_pixi.sh default python run_stage1.py -y 2024 -aod_v 15 --yaml configs/datasets/dataset_nanoAODv15_run3.yaml \
  --switches-yaml $T/switches_vbf_genmatch_OFF.yaml --prestage-tag GenMatchTest --no-use_gateway -save $T/B --log-level INFO

# genacc fix (2026-12-14): rerun with the switch on, compare with A (same profile, earlier code)
./run_in_pixi.sh default python run_stage1.py -y 2024 -aod_v 15 --yaml configs/datasets/dataset_nanoAODv15_run3.yaml \
  --switches-yaml configs/switches/switches_vbf_genmatch.yaml --prestage-tag GenMatchTest --no-use_gateway -save $T/A3 --log-level INFO

# stage-1 sync test in the worktree; keep the regenerated yields as evidence, then restore test/reference.
# Needs the CVMFS project's ci env: if run_in_pixi.sh points PIXI_PROJECT at the worktree (no ci env there),
# use a copy with PIXI_PROJECT=/cvmfs/cms-af.opensciencegrid.org/paf/pixi/copperheadV2 (A5 rerun: evidence in sync_evidence_A5/)
./run_in_pixi.sh ci bash scripts/update_sync_references.sh "2017,2022preEE"
git status --short test/reference; git diff --stat test/reference
cp test/reference/*_category_yields.json $T/sync_evidence/; git checkout -- test/reference

# no HE/HF cut in genacc (2026-12-15): rerun with the switch on, compare with A4 (same profile, earlier code)
./run_in_pixi.sh default python run_stage1.py -y 2024 -aod_v 15 --yaml configs/datasets/dataset_nanoAODv15_run3.yaml \
  --switches-yaml configs/switches/switches_vbf_genmatch.yaml --prestage-tag GenMatchTest --no-use_gateway -save $T/A5 --log-level INFO
./run_in_pixi.sh default python scripts/vbf_genmatch/compare_closure.py --ref $T/A4/stage1_output/2024 --new $T/A5/stage1_output/2024
./run_in_pixi.sh default python scripts/vbf_genmatch/genmatch_study.py --input $T/A5/stage1_output/2024 --label test_A5 --region all

# synthetic edge cases (no input files, seconds)
./run_in_pixi.sh default python scripts/vbf_genmatch/check_vbf_genmatch_synthetic.py

# study tables and plots on the test output
./run_in_pixi.sh default python scripts/vbf_genmatch/genmatch_study.py \
  --input $T/A3/stage1_output/2024 --label test_A3 --region all

# LHE-level distributions of the 2024 VBF samples vs POWHEG+Pythia8 (2026-12-15; sample-comparison mode of
# scripts/lhe_topology, output symlinked to /work/projects/hmm/shar1172/lhe_topology/). Test: 2 files/sample, ~2 min.
./run_in_pixi.sh default python scripts/lhe_topology/lhe_topology.py --config scripts/lhe_topology/configs/vbf_samples_2024.yaml \
  --max-files 2 --output-dir validation/lhe_topology/vbf_samples_2024_test
./run_in_pixi.sh default python scripts/lhe_topology/lhe_topology.py --config scripts/lhe_topology/configs/vbf_samples_2024.yaml --nthreads 32
# same at GEN level (dressed muons, AK4 GenJets with 2024 cuts; aMC@NLO S/H events showered), once per phase space
for ps in full fiducial; do
  ./run_in_pixi.sh default python scripts/lhe_topology/lhe_topology.py --config scripts/lhe_topology/configs/gen_vbf_samples_2024.yaml \
    --phase-space $ps --nthreads 56
done
# same LHE quantities after the stage-1 selection (Dec14 production, wgt_nominal; 2026-12-15, ~40 s each). The plots are
# identical; the fraction tables put the stage-1 fractions next to the 2-file test / the full-sample LHE fractions.
I=/work/projects/hmm/shar1172/hmm_ntuples/copperheadV1clean/Run3_nanoAODv15_FilterEvents_Dec14_VBFGenMatch_Signal/stage1_output/2024
O=validation/lhe_topology/vbf_samples_2024_stage1   # symlink -> /work/projects/hmm/shar1172/lhe_topology/
./run_in_pixi.sh default python scripts/vbf_genmatch/lhe_content_stage1.py --input $I --output-dir $O \
  --lhe-histograms validation/lhe_topology/vbf_samples_2024_test/histograms.root --fractions-name fractions_vs_lhe_test
./run_in_pixi.sh default python scripts/vbf_genmatch/lhe_content_stage1.py --input $I --output-dir $O \
  --lhe-histograms validation/lhe_topology/vbf_samples_2024/histograms.root --fractions-name fractions_vs_lhe_full
./run_in_pixi.sh default python scripts/vbf_genmatch/lhe_content_stage1.py --input $I --output-dir $O/hpeak --region h-peak \
  --lhe-histograms validation/lhe_topology/vbf_samples_2024/histograms.root --fractions-name fractions_vs_lhe_full
# GenJet counterpart of the LHE parton-content plots (2026-12-15; all files, no selection, ~3 min). Closure of the shared
# variables vs the full GEN study <= 3.8e-13; output symlinked to /work/projects/hmm/shar1172/lhe_topology/
./run_in_pixi.sh default python scripts/vbf_genmatch/genjet_content.py --nthreads 32 \
  --gen-histograms validation/lhe_topology/gen_vbf_samples_2024_full/histograms.root \
  --output-dir validation/lhe_topology/vbf_samples_2024_genjets
```

## Next steps

- Split the `reco` vs `genacc` difference by cause (no reco jet, reco pT below 25 or 50 in the HE, jet ID) via
  `Jet_genJetIdx` on NanoAOD.
- Rerun the 2024 signal stage-1 for full-statistics `genacc` numbers without the HE pT cut (the Dec14 production
  has it); the `reco` and `gen` results do not change.
- Other Run-3 years, if the method comparison is needed per year.
- Choose the matching definition from the threshold scans and the dR-vs-dpT agreement. Then use it as the truth for the
  pair-method comparison (`pair_truth.csv` covers every `vbf_<method>` pair when `save_alt_vbf_pairs` is on).
