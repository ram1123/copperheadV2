# GEN-level topology of ggH vs VBF (H→μμ)

The same three questions as the [LHE study](lhe_topology.md), asked after the parton shower,
hadronisation and QED radiation: how well do ggH and VBF separate (A) from the two H→μμ muons,
(B) from the muons plus one jet, (C) from the whole final state? Objects are **generator level
only**: GenPart muons and photons, AK4 GenJets, plus the LHE record for migrations and truth matching.
No reconstructed objects are used.

Code: the LHE driver run with `level: gen` (`scripts/lhe_topology/lhe_topology.py`, `gen_columns()`;
C++ helpers in `gen_helpers.h`). Outputs: `validation/lhe_topology/gen_<generator>_2022preEE_<full|fiducial>/`
(the directory is a symlink to `/work/projects/hmm/shar1172/lhe_topology`).

## 1. How to run

```bash
# one run per generator and phase space (~2.5 min each, 16 threads; Purdue EOS over XRootD, needs voms_proxy.txt)
for g in powheg amcatnlo; do for ps in full fiducial; do
  ./run_in_pixi.sh default python scripts/lhe_topology/lhe_topology.py \
      --config scripts/lhe_topology/configs/gen_$g.yaml --phase-space $ps
done; done
# quick test (1 file per sample, separate output dir)
./run_in_pixi.sh default python scripts/lhe_topology/lhe_topology.py \
    --config scripts/lhe_topology/configs/gen_powheg.yaml --phase-space full --max-files 1 --output-dir validation/lhe_topology/test_gen
# redo metrics/plots/tables only
./run_in_pixi.sh default python scripts/lhe_topology/lhe_topology.py \
    --config scripts/lhe_topology/configs/gen_powheg.yaml --phase-space full --replot
# GEN vs LHE AUC per variable is in the overview page ("LHE vs GEN" view); rebuild after any rerun:
./run_in_pixi.sh default python scripts/lhe_topology/make_overview_page.py   # -> html_viewers/lhe_topology.html
bash scripts/serve_plot_viewer.sh 8080
# https://cms.geddes.rcac.purdue.edu/user/shar1172/vscode/proxy/8080/html_viewers/lhe_topology.html
```

| file | content |
|---|---|
| `configs/gen_powheg.yaml`, `configs/gen_amcatnlo.yaml` | same samples as the LHE configs; `level: gen`, `year` (cut source), `gen:` cones, mass window, VBF-region cuts |
| `configs/histograms_gen.yaml` | GEN variables (same names as `histograms.yaml` wherever the quantity is the same), regions, LR sets, migration 2D maps |
| `gen_helpers.h` | Higgs/muon finding, photon dressing, GenJet cleaning, LHE-quark truth matching |

Each output directory has the same layout as the LHE runs (`record_validation.md`, `results.json`,
`tables/ranking_<study>.md`, `plots/`, `histograms.root`). `config_used.yaml` ends with the
resolved cut values.

## 2. Object definitions

| object | definition | source of the numbers |
|---|---|---|
| Higgs | GenPart pdgId 25, last copy (statusFlags bit 13) | — |
| Born muons | the μ⁻/μ⁺ whose mother is the Higgs (before QED FSR) | — |
| bare muons | status-1 muons whose same-flavour mother chain reaches the Higgs | — |
| **dressed muons** (default) | bare muon + all status-1 GenPart photons within ΔR < 0.1 | cone of NanoAOD `GenDressedLepton` |
| GenJets | AK4 `GenJet`, p<sub>T</sub> > 25 GeV, \|η\| < 4.7, ΔR(j, μ) > 0.4 to both dressed muons | `configs/parameters/jet.yaml` (2022preEE); cleaning as AN-19-124 l.465 |
| fiducial | μ<sub>1</sub>/μ<sub>2</sub> p<sub>T</sub> > 26/20 GeV, \|η\| < 2.4, 115 < m<sub>μμ</sub> < 135 GeV (dressed) | `configs/parameters/muon.yaml` (2022preEE); mass window chosen here |
| VBF-like region | leading GenJet pair: m<sub>jj</sub> > 400 GeV, \|Δη<sub>jj</sub>\| > 2.5, p<sub>T</sub><sup>j1</sup> > 35 GeV | `configs/categories/category_cuts.py` (AN-19-124 l.827) |
| truth pair (diagnostic) | the GenJets ΔR < 0.4 closest to the two LHE outgoing quarks (events with exactly two), distinct jets | — |

Why the dressing is done by hand: NanoAOD `GenDressedLepton` only stores leptons with |η| < 2.5 and
p<sub>T</sub> ≳ 15 GeV, so it cannot serve the full phase space. Inside its acceptance the hand-made
dressing agrees with it (table below).

Study B uses the highest-p<sub>T</sub> or the most forward GenJet; Study C pairs are *lead*, *mjj*
(max m<sub>jj</sub>) and *truth*. z*, centrality, "H between jets" and R<sub>pT</sub> use the dressed
dimuon as the Higgs candidate (the LHE study used the LHE Higgs). Parton-flavour variables use
`GenJet_partonFlavour`, which is MC truth, not an observable.

The phase space is a filter on all studies. In the fiducial runs σ×B plots are fiducial cross
sections, and the region-scan region `mu_fiducial` coincides with the inclusive one.

## 3. Event-record validation (`record_validation.md`)

Pass 1 runs on all events (before the fiducial filter). Numbers are from the full runs.

| quantity | POWHEG ggH | POWHEG VBF | aMC@NLO ggH | aMC@NLO VBF |
|---|---|---|---|---|
| events | 200 000 | 399 316 | 212 218 | 400 000 |
| GEN Higgs found | 100 % | 100 % | 100 % | 100 % |
| bare H→μμ pair found | 99.991 % | 99.991 % | 99.982 % | 99.984 % |
| \|p<sub>T</sub>(H) − `HTXS_Higgs_pt`\| > 0.5 GeV | 42 ev (max 1.9 GeV) | 199 ev (max 1.8 GeV) | 137 ev (max 1.8 GeV) | 235 ev (max 1.0 GeV) |
| events with FSR (\|m<sub>bare</sub> − m<sub>Born</sub>\| > 0.1 GeV) | 31.3 % | 31.3 % | 32.0 % | 32.0 % |
| mean m<sub>μμ</sub> Born / bare / dressed [GeV] | 125.00 / 122.14 / 123.31 | 125.00 / 122.15 / 123.39 | 125.00 / 121.97 / 123.24 | 125.00 / 121.98 / 123.29 |
| dressed μ (p<sub>T</sub> > 20, \|η\| < 2.4) matched to `GenDressedLepton` | 99.998 % | 99.998 % | 99.998 % | 99.998 % |
| … own dressing p<sub>T</sub> within 1 % of it | 99.98 % | 99.96 % | 99.97 % | 99.96 % |
| fiducial efficiency (Σw) | 65.4 % | 67.1 % | 66.0 % | 66.8 % |
| mean N GenJets (cleaned) | 0.65 | 1.71 | 0.98 | 1.76 |
| events with exactly 2 LHE quarks, both matched to distinct GenJets | — | 52.8 % | 51 % (of the 2.5 % with two quarks) | 49.2 % |
| max-m<sub>jj</sub> pair = truth pair (both defined) | — | 92.4 % | 81.6 % | 94.2 % |
| leading pair = truth pair (both defined) | — | 93.0 % | 87.9 % | 95.5 % |

The |p<sub>T</sub>(H) − HTXS| differences (≤ 0.06 % of events) are consistent with the reduced float precision of NanoAOD GenPart p<sub>T</sub>. The ~0.01–0.02 % of events without a bare muon pair are counted and dropped; no other muon is
substituted. The muon cleaning removes ≥ 1 GenJet in 97.5–99.5 % of events, because GenJets are clustered
from all stable particles and so contain the muons themselves. Only about half of the VBF events have
both quarks matched to GenJets, because the tagging quarks are often below 25 GeV or beyond |η| = 4.7.

## 4. Results

AUC<sub>LR</sub> (likelihood-ratio-ordered ROC, ordering from the train half, evaluated on the test
half; method as in the LHE study, §5 there). Full tables: `tables/ranking_*.md` in each output
directory, or the overview page.

### Headline: GEN vs LHE (full phase space)

| quantity | POWHEG LHE | POWHEG GEN | aMC@NLO LHE | aMC@NLO GEN |
|---|---|---|---|---|
| p<sub>T</sub><sup>μμ</sup> | 0.818 | 0.793 | 0.822 | 0.771 |
| LR(p<sub>T</sub><sup>μμ</sup>, \|y<sub>μμ</sub>\|) | 0.814 | 0.789 | 0.803 | 0.769 |
| p<sub>T</sub><sup>μμ</sup> before FSR (Born) / bare / dressed | — | 0.795 / 0.791 / 0.793 | — | 0.774 / 0.770 / 0.771 |
| \|y<sub>μμ</sub>\|, cos θ<sub>CS</sub>, m<sub>μμ</sub> | ≈ 0.50–0.51 | 0.50–0.51 | ≈ 0.50–0.52 | 0.50–0.51 |
| B: most-forward parton/jet \|η<sup>j</sup>\| | 0.848 | 0.715 | 0.849 | 0.717 |
| B: LR(p<sub>T</sub><sup>μμ</sup>, \|y<sub>μμ</sub>\|, \|η<sup>j</sup>\|, \|Δy\|), forward | 0.941 | 0.753 | 0.852 | 0.732 |
| B: p<sub>T</sub> of μμ + leading parton/jet (momentum balance) | 1.000 | 0.667 | 0.899 | 0.650 |
| C: N partons / N GenJets (p<sub>T</sub> > 30 GeV) | 0.876 | 0.824 | 0.823 | 0.807 |
| C: H<sub>T</sub> (LHE / GenJets) | 0.929 | 0.845 | 0.858 | 0.824 |
| C: max \|η\| of partons / jets | 0.848 | 0.715 | 0.849 | 0.717 |
| C: leading-pair m<sub>jj</sub> | — (ggH has 1 parton) | 0.820 | 0.789 | 0.817 |
| C: leading-pair \|Δη<sub>jj</sub>\| | — | 0.799 | 0.807 | 0.811 |
| C: max-m<sub>jj</sub> pair centrality | — | 0.752 | 0.751 | 0.759 |
| C: leading-pair R<sub>pT</sub> (μμ + jj balance) | — | 0.713 | 0.507 | 0.708 |

### Fiducial vs full phase space

The fiducial cuts change nothing that matters: every AUC above moves by ≤ 0.02 (e.g. POWHEG
p<sub>T</sub><sup>μμ</sup> 0.793 → 0.796, leading-pair m<sub>jj</sub> 0.820 → 0.825; aMC@NLO
p<sub>T</sub><sup>μμ</sup> 0.771 → 0.773). The exceptions are the angular variables, which pick up a little
acceptance shaping: |Δφ<sub>μμ</sub>| 0.724 → 0.746 (POWHEG) and cos θ<sub>CS</sub> 0.500 → 0.523.

### Lepton-only power by jet multiplicity and in the VBF-like region (p<sub>T</sub><sup>μμ</sup>, full)

| region | POWHEG | aMC@NLO |
|---|---|---|
| inclusive | 0.793 | 0.771 |
| N<sub>jets</sub> = 0 | 0.694 | 0.695 |
| N<sub>jets</sub> = 1 | 0.653 | 0.608 |
| N<sub>jets</sub> = 2 | 0.574 | 0.545 |
| N<sub>jets</sub><sup>p<sub>T</sub>>30</sup> ≥ 2 | 0.535 | 0.519 |
| VBF-like | 0.520 | 0.537 |

The VBF-like region keeps 38 % of VBF and 1.9 % (POWHEG) or 4.1 % (aMC@NLO) of ggH events
(σ×B: 0.34 fb VBF vs 0.21 / 0.24 fb ggH). Its ggH statistics are small (3.7k / 8.7k events), so
train–test gaps there reach 0.1–0.2; read those AUCs as "≈ 0.5", not as precise values.

## 5. Interpretation

1. **The lepton-only conclusion survives the shower:** p<sub>T</sub><sup>μμ</sup> still carries all of
   it, and rapidity, decay angles and m<sub>μμ</sub> still give nothing (AUC 0.50–0.51). The real
   GEN muons confirm the isotropic emulated decay used at LHE level: cos θ<sub>CS</sub> is flat for
   both processes.
2. **The lepton-only AUC drops by 0.025 (POWHEG) and 0.05 (aMC@NLO).** Initial-state radiation
   gives the gluon-initiated ggH more recoil than the LHE record had, which moves ggH towards VBF in
   p<sub>T</sub><sup>μμ</sup>. The aMC@NLO drop is larger because its LHE ggH spectrum had the
   unshowered FxFx spike at p<sub>T</sub> = 0 (about half of the weight). That spike made ggH look
   artificially soft, and the shower fills it in.
3. **FSR barely matters:** p<sub>T</sub><sup>μμ</sup> before radiation, bare and dressed differ by
   ≤ 0.004 in AUC. FSR lowers the mean m<sub>μμ</sub> by ~2.9 GeV (bare), and dressing recovers ~1.2 GeV
   of that, identically for ggH and VBF.
4. **The LHE momentum-balance discriminants were artefacts:** p<sub>T</sub>(μμ + j) drops from 1.000
   (POWHEG) to 0.667. A jet is not the recoiling parton: there are other jets, the jet threshold and
   acceptance cut some away, and hadronisation smears the jet.
5. **Forward-jet power drops from 0.85 to 0.72**, the same in both generators. At GEN level the
   most forward object must be a jet above 25 GeV inside |η| < 4.7, so VBF tagging jets beyond the
   acceptance are lost. ggH also acquires forward ISR jets it did not have at LHE level. The "+0.13 to
   +0.21 from one parton" gain becomes **+0.11 (forward jet) / +0.07 (leading jet)** over the muons on
   the same events (LR_ptY 0.646 → 0.753 / 0.713, POWHEG).
6. **Full topology:** jet multiplicity (0.82), H<sub>T</sub> (0.82–0.85) and the dijet variables
   (m<sub>jj</sub> 0.82, |Δη<sub>jj</sub>| 0.80–0.81, centrality 0.75–0.76) are the strongest single
   handles. They are now **generator-independent**, unlike at LHE level where POWHEG ggH had a single
   parton: the shower gives POWHEG ggH its second and third jets.
7. **The leading pair is as good as or better than the max-m<sub>jj</sub> pair at GEN level** (m<sub>jj</sub>
   0.820 vs 0.813; it matches the LHE-quark pair in 93–96 % of VBF events vs 92–94 %). At LHE level the
   max-m<sub>jj</sub> pair was preferred. Both pairs work; the leading pair is what the analysis uses.
8. **Inside the VBF-like region the muons add nothing** (AUC ≈ 0.52–0.54): once two forward jets are
   required, the dimuon p<sub>T</sub> of ggH and VBF are alike. Lepton-only power is a jet-activity
   proxy, as at LHE level.

## 6. Caveats

- One era (Run3Summer22, 2022preEE), one mass point (125 GeV), and the nominal samples only; no
  scale, PDF or tune variations.
- aMC@NLO ggH has 22 % negative-weight events. Variables with > 5 % of the content in net-negative
  bins are marked † and are unreliable. This mainly affects the ggH truth pair (the `C_truth` study, a
  diagnostic only available for 2.5 % of ggH events).
- GenJets carry no pileup, no detector response and no JEC/JER. The 25 GeV and |η| < 4.7 thresholds
  match the analysis, but the forward-jet results will degrade further at reco level (HF response,
  pileup jets).
- `GenJet_partonFlavour` (Study B/C flavour variables, AUC 0.79–0.86) is truth matching, not something
  the analysis can measure; it shows the size of a perfect quark/gluon tag.
- The fiducial mass window (115–135 GeV) is wider than the analysis signal window; it only removes the
  far FSR tail.
- Small-statistics regions (ggH in VBF-like, ggH with ≥ 2 jets in POWHEG) show train–test AUC gaps of
  0.05–0.2 from the fine N-D binning. The train AUC is in every ranking table.
