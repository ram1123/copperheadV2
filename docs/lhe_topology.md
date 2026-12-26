# LHE-level topology of ggH vs VBF (H→μμ)

How well can gluon fusion (ggH) and vector-boson fusion (VBF) be told apart before any detector or
parton-shower effect: (A) from the two H→μμ muons alone, (B) from the muons plus one outgoing LHE
parton, and (C) from the whole LHE final state. All numbers below are **LHE level only**: no GenPart,
GenJet or reconstructed objects.

Code: `scripts/lhe_topology/` (PyROOT + `ROOT.RDataFrame`; C++ helpers in `lhe_helpers.h`).
Outputs: `validation/lhe_topology/<label>/` (a symlink to `/work/projects/hmm/shar1172/lhe_topology`,
because `/work/users` is over quota).

## 1. How to run

```bash
# full run (~2.5 min per config with 32 threads; reads Purdue EOS over XRootD, needs voms_proxy.txt)
./run_in_pixi.sh default python scripts/lhe_topology/lhe_topology.py \
    --config scripts/lhe_topology/configs/powheg.yaml --nthreads 32
./run_in_pixi.sh default python scripts/lhe_topology/lhe_topology.py \
    --config scripts/lhe_topology/configs/amcatnlo.yaml --nthreads 32
# quick test (2 files per sample, separate output dir)
./run_in_pixi.sh default python scripts/lhe_topology/lhe_topology.py \
    --config scripts/lhe_topology/configs/powheg.yaml --max-files 2 --output-dir validation/lhe_topology/test
# redo metrics/plots/tables only, from the saved histograms.root (no event loop)
./run_in_pixi.sh default python scripts/lhe_topology/lhe_topology.py \
    --config scripts/lhe_topology/configs/powheg.yaml --replot
```

Overview web page (all plots and tables; rebuild after any rerun or `--replot`):

```bash
./run_in_pixi.sh default python scripts/lhe_topology/make_overview_page.py   # -> html_viewers/lhe_topology.html
bash scripts/serve_plot_viewer.sh 8080
# https://cms.geddes.rcac.purdue.edu/user/shar1172/vscode/proxy/8080/html_viewers/lhe_topology.html
```

| file | content |
|---|---|
| `configs/powheg.yaml`, `configs/amcatnlo.yaml` | samples (file globs), σ×B key in `configs/datasets/dataset_nanoAODv12_run3.yaml`, threads, muon source, output dir |
| `configs/histograms.yaml` | every variable (C++ expression, binning, label), 2D pairs, regions, region-scan lists, likelihood-ratio sets |
| `lhe_helpers.h` | object construction, decay emulation, Collins–Soper frame, VBF observables, N-D bin index |
| `lhe_discrimination.py` | separation, KS, ROC/AUC, operating points, all from histogram bin contents |
| `lhe_plotting.py` | overlay plots with a ratio panel, 2D maps and differences, ROC overlays (PDF + PNG) |

Each output directory has `record_validation.md`, `tables/ranking_<study>.md` (ranking plus region
scan), `results.json`, `histograms.root` (train/test halves, fine binning), `plots/<study>/` (with
`regions/` and `2d/`), `plots/roc/`, `config_used.yaml` and `git_state.json`.

## 2. Samples

Run3Summer22 NanoAODv12, M_H = 125 GeV, all files on Purdue EOS:

| config | ggH | VBF |
|---|---|---|
| `powheg_2022preEE` | `GluGluHto2Mu…powheg-pythia8` (200k events, 21 files) | `VBFHto2Mu…withDipoleRecoil…powheg-pythia8` (399k, 25 files) |
| `amcatnlo_2022preEE` | `GluGluHto2Mu…amcatnloFXFX-pythia8` (212k, 16 files) | `VBFH_Hto2Mu…amcatnlo-pythia8` (400k, 25 files) |

Weights: `w = genWeight × σ×B / Σ genEventSumw` (Runs tree), so the weighted ("xsec") plots show
fb per bin. Weights are used only for normalisation and shapes, never as inputs to a discriminant.

## 3. Event-record validation (`record_validation.md`)

| | ggH POWHEG | VBF POWHEG | ggH FxFx | VBF aMC@NLO |
|---|---|---|---|---|
| LHE Higgs (pdgId 25, status 1) | 100% | 100% | 100% | 100% |
| **LHE muons (any)** | **0%** | **0%** | **0%** | **0%** |
| outgoing partons | always 1 | 3 (99.9%), 2 | 0/1/2/3: 35/29/27/9% | 2 (72%), 3 (28%) |
| initial state gg / qg / qq | 79/21/0.1% | 0/19/80% | 79/20/1% (all N) | 0/3/97% |
| negative-weight events | 0.004% | 0.06% | 22% | 35% |
| H with p_T = 0 | 0 | 0 | 34.8% (0-parton events) | 0 |
| Σp_in − Σp_out | < 1 GeV in all checkable events (float precision), all four samples | | | |

**Limitation: no LHE decay muons.** In all four samples the Higgs is a stable status-1 particle at
LHE level; H→μμ is done by Pythia. The LHE-level muons that Study A asks for therefore do not exist.
`decay_muons: auto` (the default) detects this and decays the LHE Higgs isotropically in its rest
frame (`lhe::emulateDecay`; massive muons, deterministic per event from run/lumi/event and a seed).
For a scalar this is the exact decay distribution, apart from FSR, and it uses no GenPart or reco
information. Every Study A/B plot carries "μ from isotropic decay of LHE H". With `decay_muons: lhe`
the code uses only LHE muons (matched to the Higgs within 0.5 GeV) and skips Studies A/B if they are
absent. Because the decay is independent of production, the dimuon four-vector equals the LHE
Higgs, and all lepton-only information beyond (p_T^H, y_H) is decay-angle noise (see §6, Q3).

**NanoAOD gotcha (fixed in the code).** A p_T = 0 particle is stored with η = ±1×10¹¹, so its p_z
is lost. The FxFx 0-parton ggH events have exactly this Higgs. `lhe::higgsP4` recovers p_z from
momentum conservation, using `LHEPart_incomingpz` minus the other outgoing particles. Without this,
FxFx ggH gave unphysical "discrimination" in m_H, y_H and cos θ_CS.

## 4. Object and observable conventions

- **Outgoing parton**: status 1, |pdgId| 1–5 or 21 (top excluded), ordered by p_T. Incoming
  partons have status −1 and are excluded. NanoAOD stores no mother indices.
- **Study B parton j**: (i) the highest-p_T outgoing parton; (ii) the most forward one (max |η|).
  Both samples use the same definition. Only events with ≥ 1 outgoing parton enter. "H" in Study B
  is the dimuon system (identical to the LHE Higgs here).
- **Study C pairs**: `lead` = the two highest-p_T partons; `mjj` = the pair with the largest
  invariant mass; `qq` = events with exactly two outgoing quarks, i.e. the VBF quark lines. qg→qqq̄H
  events (3 outgoing quarks) are ambiguous and left out. `lead` and `mjj` are applied identically to
  both samples; `qq` is the truth-like VBF tag pair and is shown for comparison only.
- **Collins–Soper frame** (dimuon rest frame): ẑ bisects the beam directions (beam₁ − beam₂). Its
  sign follows sign(p_z^μμ), because in pp the quark direction is unknown. x̂ lies in the beam plane
  along the dimuon Q_T, and ŷ = ẑ × x̂. θ and φ are those of the μ⁻. φ_CS is undefined (not filled)
  at Q_T = 0.
- **Helicity angle**: μ⁻ direction in the dimuon rest frame relative to the dimuon lab direction.
  The opening angle in the rest frame is π by construction and is kept only as a validation plot.
- **VBF observables** (rapidities y): z* = (y_H − (y₁+y₂)/2)/|y₁−y₂|;
  C_H = exp[−4 (y_H − ȳ)²/(y₁−y₂)²]; "H between" = min(y₁,y₂) < y_H < max(y₁,y₂);
  opposite hemispheres = η₁η₂ < 0; R_pT = |p⃗_T^H + p⃗_T^1 + p⃗_T^2| / (p_T^H + p_T^1 + p_T^2).
- **Study B combinations**: imbalance = |p⃗_T^μμ + p⃗_T^j|/(p_T^μμ + p_T^j); asymmetry
  = (p_T^μμ − p_T^j)/(p_T^μμ + p_T^j); "recoil angle" = |cos θ*| of the dimuon in the (μμj) rest
  frame relative to the beam axis. Ratios with a zero denominator are not filled.
- Undefined quantities (η of a p_T = 0 system, φ_CS at Q_T = 0) are returned as empty `RVec`s and
  simply not filled. Under/overflow is folded into the edge bins for plots and metrics.

## 5. Discrimination method

- Histograms are filled with a fine binning (4× the plot binning) separately for two independent
  halves of each sample. The split is a hash of (run, lumi, event), so it is uncorrelated with the
  decay-angle random numbers.
- **AUC_LR**: bins are ordered by p_VBF/p_ggH measured on the training half, and the ROC is
  evaluated on the test half. This is the optimal ROC for that (binned) variable, so it also works
  for non-monotonic and angular variables, and it is free of overfitting. The train-half AUC is also
  reported. The train–test gap is ≤ 0.014 for POWHEG. For aMC@NLO it is ≤ 0.03 in Studies A/B and
  up to 0.09 for the weak Study-C pair variables (ggH ≥ 2-parton sample: 77k events with negative
  weights). Only test-half values are quoted.
- **AUC_cut**: best one-sided threshold (x > c or x < c). AUC_cut ≪ AUC_LR means the variable is
  non-monotonic.
- Separation ⟨S²⟩ = ½ Σ (p_s − p_b)²/(p_s + p_b); the KS distance; ggH rejection at 30/50/80% VBF
  efficiency; best one-sided cut by Youden J and by ε_s/√ε_b; AUC error from Hanley–McNeil with
  effective event counts.
- **Multivariable baseline**: a binned N-D likelihood ratio (`lr_sets` in `histograms.yaml`,
  ordering learnt on the train half). It is binning-limited: a coarse N-D LR can score slightly below
  the finely binned best single variable that it contains.
- **Negative weights**: net-negative bins are clipped to 0. If > 5% of a histogram's content was
  clipped, the entry is marked **†** in the tables. At LHE level, FxFx/MC@NLO multiplicity classes
  are not positive-definite: the ggH FxFx 3-parton class has a net-negative cross section. Metrics
  in those classes are not meaningful.

## 6. Results

AUC_LR on the test half; statistical errors are ≤ 0.003 unless stated. "P" = POWHEG pair,
"A" = aMC@NLO pair.

### Study A: lepton-only (all events)

| observable | P | A | comment |
|---|---|---|---|
| p_T^μμ (= p_T^H) | **0.818** | **0.822** | the whole lepton-only discrimination. ggH rejection 0.89/0.85 at 50% VBF eff. |
| LR(p_T^μμ, \|y_μμ\|) | 0.814 | 0.803 | adding \|y\| gains nothing (coarser binning costs ~0.01) |
| LR(p_T^μμ, \|y_μμ\|, \|cos θ_CS\|) | 0.810 | 0.791 | decay angle adds nothing |
| LR(p_T^μ1, p_T^μ2, \|η^μ1\|, \|η^μ2\|) | 0.764 | 0.756 | raw muon kinematics only recover (p_T, y) of the pair, smeared by the decay |
| p_T^μ1 / ΔR_μμ / \|Δφ_μμ\| | 0.75 / 0.74 / 0.74 | 0.76 / 0.75 / 0.79 | proxies for the Higgs boost |
| \|y_μμ\| | 0.51 | 0.50 | VBF and ggH Higgs rapidity spectra are almost identical |
| η_μμ | 0.67 | 0.53 | non-monotonic (one-sided cut 0.50); η–y depends on p_T, so this is p_T information again |
| cos θ_CS, φ_CS, cos θ*_hel | 0.50 | 0.50 | flat for both (scalar); fiducial cuts move cos θ_CS to only 0.52 |
| m_μμ | 0.51 | 0.52 | Breit–Wigner generator setting only (ggH POWHEG m_H 120–126.5 GeV, VBF ±0.12 GeV) |

Region scan, p_T^μμ (and LR_ptY), from `ranking_A.md`:

| region | P | A |
|---|---|---|
| inclusive / μ fiducial (26/20 GeV, \|η\|<2.4) | 0.818 / 0.820 | 0.822 / 0.818 |
| p_T^H < 30 / 30–100 / 100–200 / > 200 GeV | 0.66 / 0.67 / 0.50 / 0.51 | 0.96* / 0.63 / 0.50 / 0.55 |
| N_partons(p_T>30) = 0 / 1 / ≥ 2 | 0.80 / 0.68 / — (no ggH) | 0.99* / 0.68 / **0.51** |
| N_partons = 2 (LHE, any p_T) | — | 0.59 |

The aMC@NLO entries marked * are driven by the 35% of ggH 0-parton events that have p_T^H = 0
exactly at LHE level (a δ-function at zero). This is a fixed-order artefact: the shower gives these
events recoil.

### Study B: muons + one parton (events with ≥ 1 outgoing parton)

| | P, leading | P, forward | A, leading | A, forward |
|---|---|---|---|---|
| lepton-only LR(p_T, \|y\|) on the **same** events | 0.814 | 0.814 | 0.643 | 0.643 |
| parton \|η^j\| alone | 0.593 | **0.848** | 0.634 | **0.849** |
| LR(p_T^μμ, \|y_μμ\|, \|η^j\|, \|Δy(μμ,j)\|), *robust* | 0.832 | **0.941** | 0.699 | **0.852** |
| LR(p_T^μμ, \|y_μμ\|, p_T^j, \|η^j\|) | 0.903 | 0.969 | 0.719 | 0.870† |
| p_T balance (\|p⃗_T^μμ+p⃗_T^j\|/Σp_T, Δφ, p_T ratio), *artefact* | 1.000 | 1.000 | 0.91 | 0.91 |
| parton flavour, *not observable* | 0.865 | 0.757 | 0.884 | 0.889 |
| N_partons(p_T>30) ≥ 2 only: lepton-only → robust LR | — | — | 0.521 → 0.627 | 0.521 → **0.728** |

### Study C: full LHE topology

| observable | P | A |
|---|---|---|
| max \|η\| of the outgoing partons | 0.848 | 0.849 |
| LHE H_T | 0.929 | 0.858 |
| p_T^H / y_H | 0.818 / 0.509 | 0.822 / 0.500 |
| initial state (gg/qg/qq), N outgoing quarks | 0.98, 1.00 | 0.99, 1.00 |
| N partons | 1.000 (1 vs 3 by construction) | 0.927† |
| parton pairs (≥ 2 partons): \|Δη_jj\| lead / max-m_jj | — (ggH POWHEG has no pairs) | 0.807 / 0.824 |
| m_jj lead / max-m_jj | — | 0.789 / 0.800 |
| centrality C_H / Zeppenfeld z* (max-m_jj) | — | 0.751 / 0.749 |
| R_pT (H + jj p_T balance) | — | 0.51 |
| opposite hemispheres: fraction ggH / VBF (max-m_jj) | — / 0.89 | 0.60 / 0.86 |
| H between the partons in y: fraction ggH / VBF (max-m_jj) | — / 0.95 | 0.56 / 0.94 |

The `qq` pair has only 5k ggH events, with net-negative bins (fractions > 1), so it is shown for
VBF only.

## 7. Interpretation

**Q1. What fundamentally differs?** The colour flow and the initial state. VBF is a t-channel
electroweak exchange between two quark lines (100% quark-initiated; qq 80–97%, the rest qg). It produces two energetic,
forward quarks in opposite hemispheres (|Δη_jj| peaks at ~4.5–5), with the Higgs produced centrally
between them (94–95%). The Higgs recoils against the tagging quarks' transverse momentum. ggH is gg
fusion (~80%) with QCD radiation that is softer, more central and gluon-dominated (~80% gg-initiated).

**Q2. Higgs p_T and rapidity.** p_T^H differs strongly (AUC 0.82 in both generators). VBF H has
⟨p_T⟩ ≈ 90 GeV (set by the W/Z-exchange scale), while ggH H has ≈ 35–38 GeV and recoils only
against QCD radiation (means over 0–400 GeV). The Higgs rapidity spectra are almost identical (AUC 0.50–0.51).

**Q3. Lepton-only separation.** For a scalar, the decay is isotropic and independent of production.
Even after any acceptance cut A(μ₁,μ₂) the likelihood ratio factorises:
p(μμ|VBF)/p(μμ|ggH) = p(p_T^H, y_H|VBF)/p(p_T^H, y_H|ggH) × const. So the best possible lepton-only
discriminant at LHE level is a function of (p_T^μμ, y_μμ) alone; azimuthal symmetry removes φ, and
the narrow width removes m. The data confirm this: decay angles have AUC 0.50, adding them to
(p_T, |y|) does not help, and |y| adds nothing on top of p_T. **Maximum lepton-only AUC ≈ 0.82**;
about 89% ggH rejection at 50% VBF efficiency, or ε_VBF/ε_ggH = 0.79/0.28 for p_T^μμ > 42.5 GeV.

**Q4. Best lepton-only observables.** p_T^μμ (equivalently p_T^μμ/m_μμ or |Σp⃗_T|). Next come
p_T^μ1, ΔR_μμ and |Δφ_μμ| (0.74–0.79), which are boost proxies. η-type and angular variables are
useless (0.50–0.53).

**Q5. Does one parton help?** Yes, provided it is chosen as the **most forward** parton. Measured on
the same events, the gain over lepton-only is +0.13 AUC with POWHEG (0.814 → 0.941) and +0.21 with
aMC@NLO (0.643 → 0.852), using variables that are robust against the LHE momentum-balance artefact.
The highest-p_T parton helps much less (+0.02 / +0.06), because the leading VBF quark is often not
the forward one and ggH's leading parton is just the recoil. The apparently perfect separation from
p_T balance (Δφ = π, p_T^j = p_T^H) is not physics. POWHEG ggH has exactly one LHE parton, which
balances the Higgs exactly, and FxFx 1-parton events do the same. After the shower and with real
jets, this becomes a "missing recoil" observable whose power must be re-measured at
particle/reco level.

**Q6. Most VBF-like Higgs–parton correlations.** A forward parton (|η^j| > 2.5: 84–88% of VBF vs
30–31% of ggH), a large rapidity gap |Δy(H,j)|, and a central Higgs relative to the partons. With
two partons: |Δη_jj|, m_jj, centrality/Zeppenfeld, and opposite hemispheres (0.86 vs 0.60).

**Q7. Dependence on parton multiplicity.** The lepton-only power is almost entirely a proxy for
hadronic activity. Conditioning on N_partons(p_T>30 GeV): 0.80 (0 partons) → 0.68 (1 parton) →
**0.51 (≥ 2 partons, aMC@NLO)**. Once both samples have two hard partons, the Higgs p_T spectra
coincide. In the same ≥ 2-parton class, one forward parton still gives 0.73–0.76, so the forward
parton carries information that the muons do not. Inclusive comparisons of LHE multiplicities are
dominated by generator setup: POWHEG ggH always has 1 parton and POWHEG VBF 3; FxFx ggH has a
p_T^H = 0 spike and net-negative 3-parton events. Use thresholded multiplicities or post-shower
jets for any quantitative multiplicity statement.

**Q8. Promising variables with limited visible information.** (a) Leptons only: p_T^μμ is the
complete answer. A future lepton-only categorisation can gain only by modelling p_T^μμ better (at
LHE level |y| and the angles give nothing), and its power vanishes in the ≥ 2-jet region. (b) One
visible jet: the most forward jet's |η| and |Δy(μμ, j)|, combined with p_T^μμ. (c) Two jets: the
max-m_jj pair (better than the two leading jets) with |Δη_jj|, m_jj and z*/C_H. The quark/gluon
nature of the partons (AUC 0.86–0.89) is strong physics but needs q/g tagging to be usable.

**Generator setup vs physics.**
- Robust in both generators (within 0.01): p_T^H, y_H, forward-parton |η|, max |η|, the null result
  for the decay angles, and the Study A region scan above 30 GeV.
- Generator-driven: multiplicity distributions, POWHEG's exact single-parton recoil, the FxFx
  p_T^H = 0 spike and negative weights, and the m_H Breit–Wigner range. The ggH FxFx pair
  observables also start at |Δη_jj| ≈ 0.7, from the generator's jet-separation cut.

## 8. Caveats

- LHE level only: no shower, hadronisation, FSR, underlying event or detector. Partons are not
  jets, and soft or collinear partons count as partons. Use the p_T-thresholded regions for
  jet-like statements.
- The muons are emulated (§3); real LHE muons would change nothing here except FSR-free kinematics.
- Only the Run3Summer22 (2022preEE) samples were used. Other eras use the same generator setups,
  but this has not been checked.
- Binned LR baselines are limited by binning and statistics. aMC@NLO has a larger train–test gap
  (≤ 0.03) because of negative weights.
