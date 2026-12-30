#!/usr/bin/env python3
"""
Quick look at VBF tag-jet pair choice in stage-1 VBF signal (save_alt_vbf_pairs columns): njets / b-veto yields,
leadpt-vs-maxmjj pair overlap, and leadpt vs maxmjj shape comparison for events where the two methods pick DIFFERENT
pairs (b-veto & njets >= 2): lead/sublead tag-jet pT, eta, |eta|, m_jj, |dEta_jj|, |dPhi_jj|, pT_jj, jet indices.
Outputs <out>/nonmatch_<var>.{png,pdf} (unweighted, ratio maxmjj/leadpt).
Fallback for stage-1 files without save_alt_vbf_pairs columns (e.g. Run-2 ntuples): leading pair only, gen check =
reco jet1/jet2 vs the two leading muon-isolated GenJets (gjet1/gjet2, dR < 0.4); outputs <out>/leadpt_<var>_bygen.{png,pdf}.

How to run (repo root, default pixi env):
    ./run_in_pixi.sh default python scripts/vbf_jet_selection/understand_VBF_jets.py [--input "<glob>"] [--out <dir>] [--year <y>] [--leadpt-only]

Example (Nov16 2024 pair-study signal ntuples):
    ./run_in_pixi.sh default python scripts/vbf_jet_selection/understand_VBF_jets.py \
        --out validation/vbf_jet_selection/Nov16_2024_nonmatch
Example (Run-2 2017 stage-1, leading-pair-only fallback):
    ./run_in_pixi.sh default python scripts/vbf_jet_selection/understand_VBF_jets.py --year 2017 \
        --input "/work/projects/hmm/yun79/hmm_ntuples/copperheadV1clean/Run2_NanoV15_BtagZptFix_sept29_2026/stage1_output/2017/compacted/vbf_powheg_dipole/0/part*.parquet" \
        --out validation/vbf_jet_selection/2017_Run2NanoV15_sept29_leadpt
Example (Run-3 2024, force the leading-pair-only tables on pair-study ntuples):
    ./run_in_pixi.sh default python scripts/vbf_jet_selection/understand_VBF_jets.py --year 2024 --leadpt-only \
        --input "/eos/purdue/store/user/rasharma/hmm/reducedNtuples/copperheadV1clean/Run3_nanoAODv15_FilterEvents_Nov16_VBFPairStudy_Signal_LumiSplit/stage1_output/2024/f1_0/vbf_powheg/*/*.parquet" \
        --out validation/vbf_jet_selection/2024_Run3NanoV15_Nov16_leadpt
"""
import argparse
import os
import sys
import glob
import pyarrow.dataset as ds
import ROOT
import numpy as np

# var: (nbins, lo, hi, x-title, logy)
PLOT_VARS = {
    "j1_pt":      (40, 25, 425, "leading tag-jet p_{T} [GeV]", True),
    "j2_pt":      (40, 25, 225, "subleading tag-jet p_{T} [GeV]", True),
    "j1_eta":     (47, -4.7, 4.7, "leading tag-jet #eta", False),
    "j2_eta":     (47, -4.7, 4.7, "subleading tag-jet #eta", False),
    "j1_abseta":  (47, 0, 4.7, "leading tag-jet |#eta|", False),
    "j2_abseta":  (47, 0, 4.7, "subleading tag-jet |#eta|", False),
    "mjj":        (40, 0, 3000, "m_{jj} [GeV]", True),
    "deta":       (36, 0, 9, "|#Delta#eta_{jj}|", False),
    "dphi":       (32, 0, 3.2, "|#Delta#phi_{jj}|", False),
    "ptjj":       (40, 0, 400, "p_{T}^{jj} [GeV]", True),
    "pt_balance": (20, 0, 1, "p_{T}^{j2} / p_{T}^{j1}", False),
    "j1_idx":     (8, -0.5, 7.5, "leading tag-jet index (p_{T} order)", True),
    "j2_idx":     (8, -0.5, 7.5, "subleading tag-jet index (p_{T} order)", True),
}


def fmt_pct(n, d):
    return f"{n:>9d} ({100 * n / d:6.2f}%)" if d else f"{n:>9d}"


# Enable multi-threading for faster processing if available
ROOT.EnableImplicitMT()

DEFAULT_FILE = (
    "/eos/purdue/store/user/rasharma/hmm/reducedNtuples/copperheadV1clean/"
    "Run3_nanoAODv15_FilterEvents_Nov16_VBFPairStudy_Signal_LumiSplit/"
    "stage1_output/2024/f1_0/vbf_powheg/0/"
    "*.parquet"
)

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--input", default=DEFAULT_FILE, help="parquet glob")
ap.add_argument("--out", default="validation/vbf_jet_selection/Nov16_2024_nonmatch", help="plot directory")
ap.add_argument("--year", default="2024", help="year label on plots")
ap.add_argument("--leadpt-only", action="store_true",
                help="leading-pair-only mode (njets / GenJet match / cut tables) even if save_alt_vbf_pairs columns exist")
args = ap.parse_args()
DEFAULT_FILE = args.input
os.makedirs(args.out, exist_ok=True)

# 1. Expand the glob pattern to get the list of parquet files
file_paths = glob.glob(DEFAULT_FILE)
if not file_paths:
    raise ValueError(f"No parquet files found matching: {DEFAULT_FILE}")

print(f"Found {len(file_paths)} parquet files. Reading 'mjj' column...")

# 2. Read only the 'mjj' column using PyArrow Dataset (column pruning for efficiency)
dataset = ds.dataset(file_paths, format="parquet")
variables = dataset.schema.names
# 3. Print all variables sorted alphabetically with total count
print(f"\nTotal variables (columns): {len(variables)}")
print("-" * 50)
# for i, var in enumerate(sorted(variables), 1):
    # print(f"{i:3d}. {var}")
    # if var.startswith("vbf_") and "deta_nominal" in var:
        # print(f"{i:3d}. {var}")

# 3. Get the total number of rows (events) before any selection
# dataset.count_rows() reads the row counts from the parquet metadata efficiently without loading columns into memory
total_events_before = dataset.count_rows()
print(f"Total events == {total_events_before}")

# ==========================================
# Fallback: no alternative-pair columns (stage-1 without save_alt_vbf_pairs, e.g. Run-2 ntuples)
# ==========================================
def run_leadpt_only():
    cols = ["njets_nominal", "nBtagLoose_nominal", "nBtagMedium_nominal", "jj_mass_nominal", "jj_dEta_nominal",
            "jj_dPhi_nominal",
            *[f"jet{j}_{v}_nominal" for j in (1, 2) for v in ("pt", "eta", "phi", "hasMatchedGenJet")],
            *[f"gjet{j}_{v}" for j in (1, 2) for v in ("pt", "eta", "phi")]]
    missing = [c for c in cols if c not in variables]
    if missing:
        raise SystemExit(f"Missing columns even for the leading-pair fallback: {missing}")
    t = dataset.to_table(columns=cols)
    a = {c: t.column(c).to_numpy(zero_copy_only=False).astype(float) for c in cols}
    nj = np.nan_to_num(a["njets_nominal"])
    bveto = ~((a["nBtagLoose_nominal"] >= 2) | (a["nBtagMedium_nominal"] >= 1))
    for lab, m in (("BEFORE B-VETO", np.ones(len(nj), bool)), ("AFTER B-VETO", bveto)):
        k = int(m.sum())
        print(f"\n--- {lab} ({k} events) ---")
        for jl, jm in (("== 0", nj == 0), ("== 1", nj == 1), (">= 2", nj >= 2)):
            print(f"njets_nominal {jl} : {fmt_pct(int((m & jm).sum()), k)}")
        # gen matching = reco jet has a GenJet (Jet_genJetIdx >= 0); leading two jets only
        g1 = np.nan_to_num(a["jet1_hasMatchedGenJet_nominal"]).astype(bool) & (nj >= 1)
        g2 = np.nan_to_num(a["jet2_hasMatchedGenJet_nominal"]).astype(bool) & (nj >= 2)
        e1, e2 = m & (nj == 1), m & (nj >= 2)
        n1, n2 = int(e1.sum()), int(e2.sum())
        print(f"  gen-matched, njets == 1: jet1 matched {fmt_pct(int((e1 & g1).sum()), n1)}, "
              f"not {fmt_pct(int((e1 & ~g1).sum()), n1)}")
        print(f"  gen-matched, njets >= 2: both {fmt_pct(int((e2 & g1 & g2).sum()), n2)}, "
              f"one {fmt_pct(int((e2 & (g1 ^ g2)).sum()), n2)}, none {fmt_pct(int((e2 & ~g1 & ~g2).sum()), n2)}")
        all_matched = (e1 & g1) | (e2 & g1 & g2)
        print(f"  TOTAL events with all leading jets (1 or 2) gen-matched: {fmt_pct(int(all_matched.sum()), k)}"
              f" | gen-matched leading jets: {int((m & g1).sum() + (m & g2).sum())} of {int((m & (nj >= 1)).sum() + n2)}")
    sel = bveto & (nj >= 2)
    a = {c: v[sel] for c, v in a.items()}
    n = int(sel.sum())
    print(f"\nNo save_alt_vbf_pairs columns -> leading-pair-only mode (b-veto & njets>=2: {n} / {total_events_before})")
    for k, lab in ((2, "== 2"), (3, "== 3"), (4, ">= 4")):
        m = (nj[sel] == k) if k < 4 else (nj[sel] >= 4)
        print(f"  njets {lab}: {fmt_pct(int(m.sum()), n)}")

    def dr(e1, p1, e2, p2):
        return np.hypot(e1 - e2, (p1 - p2 + np.pi) % (2 * np.pi) - np.pi)
    # reco jet <-> leading GenJet pair (either order); NaN gjet (fewer than 2 GenJets) never matches
    d = {(r, g): np.nan_to_num(dr(a[f"jet{r}_eta_nominal"], a[f"jet{r}_phi_nominal"], a[f"gjet{g}_eta"], a[f"gjet{g}_phi"]),
                               nan=99) for r in (1, 2) for g in (1, 2)}
    straight = (d[1, 1] < 0.4) & (d[2, 2] < 0.4)
    swapped = (d[1, 2] < 0.4) & (d[2, 1] < 0.4)
    j1m = (d[1, 1] < 0.4) | (d[1, 2] < 0.4)
    j2m = (d[2, 1] < 0.4) | (d[2, 2] < 0.4)
    gcat = np.where(straight | swapped, 2, j1m.astype(int) + j2m.astype(int))
    gcat = np.where((gcat == 2) & ~(straight | swapped), 1, gcat)  # both on the same GenJet = one
    hasgj = sum(np.nan_to_num(a[f"jet{j}_hasMatchedGenJet_nominal"]).astype(int) for j in (1, 2))

    mjj, deta = a["jj_mass_nominal"], np.abs(a["jj_dEta_nominal"])
    cuts = {"none": np.ones(n, bool), "mjj > 400": mjj > 400, "|deta| > 2.5": deta > 2.5,
            "mjj > 400 & |deta| > 2.5": (mjj > 400) & (deta > 2.5)}
    print("\nLeading pair vs the two leading GenJets (gjet1/gjet2, dR<0.4) -- NOT the VBF quarks:")
    print(f"{'cut':28s}{'pass':>20s}{'= leading GenJets':>20s}{'one matched':>20s}{'none':>20s}{'both have GenJet':>20s}{'one has GenJet':>20s}{'none has GenJet':>20s}")
    for name, m in cuts.items():
        k = int(m.sum())
        print(f"{name:28s}{fmt_pct(k, n):>20s}" + "".join(f"{fmt_pct(int((m & (gcat == g)).sum()), k):>20s}" for g in (2, 1, 0))
              + "".join(f"{fmt_pct(int((m & (hasgj == h)).sum()), k):>20s}" for h in (2, 1, 0)))

    ROOT.gROOT.SetBatch(True)
    ROOT.gStyle.SetOptStat(0)
    ROOT.TH1.AddDirectory(False)
    vals = {"j1_pt": a["jet1_pt_nominal"], "j2_pt": a["jet2_pt_nominal"], "j1_eta": a["jet1_eta_nominal"],
            "j2_eta": a["jet2_eta_nominal"], "j1_abseta": np.abs(a["jet1_eta_nominal"]),
            "j2_abseta": np.abs(a["jet2_eta_nominal"]), "mjj": mjj, "deta": deta, "dphi": np.abs(a["jj_dPhi_nominal"]),
            "ptjj": np.hypot(  # from the jets: jj_pt_nominal is not stored in every production (Run-2 V12)
                a["jet1_pt_nominal"] * np.cos(a["jet1_phi_nominal"]) + a["jet2_pt_nominal"] * np.cos(a["jet2_phi_nominal"]),
                a["jet1_pt_nominal"] * np.sin(a["jet1_phi_nominal"]) + a["jet2_pt_nominal"] * np.sin(a["jet2_phi_nominal"])),
            "pt_balance": a["jet2_pt_nominal"] / a["jet1_pt_nominal"]}
    style = {2: (ROOT.kBlue + 1, "pair = leading GenJets"), 1: (ROOT.kOrange + 7, "one jet matched"),
             0: (ROOT.kRed + 1, "no jet matched")}
    keep = []
    for var, (nb, lo, hi, xt, logy) in PLOT_VARS.items():
        if var not in vals:
            continue
        c = ROOT.TCanvas(f"cl_{var}", "", 800, 700)
        c.SetLeftMargin(0.13)
        c.SetLogy(logy)
        leg = ROOT.TLegend(0.50, 0.74, 0.88, 0.88)
        leg.SetBorderSize(0)
        leg.SetFillStyle(0)
        leg.SetTextSize(0.035)
        hs = []
        for g in (2, 1, 0):
            x = vals[var][gcat == g]
            x = np.clip(x[np.isfinite(x)], lo, hi - 1e-6 * (hi - lo))
            h = ROOT.TH1D(f"hl_{var}_{g}", f";{xt};Events", nb, lo, hi)
            if len(x):
                h.FillN(len(x), x.astype("f8"), np.ones(len(x)))
            h.SetLineColor(style[g][0])
            h.SetLineWidth(2)
            hs.append(h)
            leg.AddEntry(h, f"{style[g][1]} ({len(x)})", "l")
        ymax = max(h.GetMaximum() for h in hs)
        hs[0].SetMaximum(ymax * (30 if logy else 1.4))
        hs[0].SetMinimum(0.5 if logy else 0)
        hs[0].Draw("HIST")
        for h in hs[1:]:
            h.Draw("HIST SAME")
        leg.Draw()
        lat = ROOT.TLatex()
        lat.SetNDC()
        lat.SetTextSize(0.035)
        lat.DrawLatex(0.13, 0.92, f"VBF signal {args.year}, b-veto, N_{{jet}} #geq 2, leading pair ({n} evts)")
        for ext in ("png", "pdf"):
            c.SaveAs(os.path.join(args.out, f"leadpt_{var}_bygen.{ext}"))
        keep += [c, leg, *hs]
    print(f"\nSaved leading-pair plots split by GenJet match to {args.out}/leadpt_*_bygen.png|pdf")


if args.leadpt_only or "vbf_leadpt_jet1_idx_nominal" not in variables:
    run_leadpt_only()
    sys.exit(0)

table = dataset.to_table(columns=["njets_nominal", "nBtagLoose_nominal", "nBtagMedium_nominal", 
            "vbf_leadpt_maxmjj_mjj_nominal", "vbf_leadpt_mjj_nominal", "vbf_maxdeta_mjj_nominal", 
            "vbf_maxmjj_bothpt30_mjj_nominal", "vbf_maxmjj_bothpt35_mjj_nominal", "vbf_maxmjj_deta25_mjj_nominal", 
            "vbf_maxmjj_mjj_nominal", "vbf_maxmjj_opphemi_mjj_nominal", "vbf_maxqvg_deta25_mjj_nominal", 
            "vbf_maxqvg_mjj_nominal",
            "vbf_leadpt_deta_nominal", "vbf_leadpt_maxmjj_deta_nominal", "vbf_maxdeta_deta_nominal", 
            "vbf_maxmjj_bothpt30_deta_nominal", "vbf_maxmjj_bothpt35_deta_nominal", "vbf_maxmjj_deta25_deta_nominal", 
            "vbf_maxmjj_deta_nominal", "vbf_maxmjj_opphemi_deta_nominal", "vbf_maxqvg_deta25_deta_nominal", 
            "vbf_maxqvg_deta_nominal",
        
            "vbf_leadpt_jet1_idx_nominal", "vbf_leadpt_jet2_idx_nominal", "vbf_maxmjj_jet1_idx_nominal", "vbf_maxmjj_jet2_idx_nominal",

"vbf_leadpt_jet1_pt_nominal",
"vbf_leadpt_jet1_eta_nominal",
"vbf_leadpt_jet2_pt_nominal",
"vbf_leadpt_jet2_eta_nominal",
"vbf_maxmjj_jet1_pt_nominal",
"vbf_maxmjj_jet1_eta_nominal",
"vbf_maxmjj_jet2_pt_nominal",
"vbf_maxmjj_jet2_eta_nominal",
"vbf_leadpt_jet1_phi_nominal",
"vbf_leadpt_jet2_phi_nominal",
"vbf_maxmjj_jet1_phi_nominal",
"vbf_maxmjj_jet2_phi_nominal",
            "vbf_ngenq_quarks",
            *[f"vbf_genq{i}_{f}" for i in range(1, 5) for f in ("pdgId", "jetidx_gen")],
            *[f"vbf_{m}_jet{j}_hasMatchedGenJet_nominal" for m in ("leadpt", "maxmjj") for j in (1, 2)],
            ])
 

# Convert columns to NumPy arrays for fast vectorized evaluation
njets = table.column("njets_nominal").to_numpy()
n_loose = table.column("nBtagLoose_nominal").to_numpy()
n_med = table.column("nBtagMedium_nominal").to_numpy()


# ==========================================
# 2. BEFORE B-VETO
# ==========================================
print("\n--- BEFORE B-VETO ---")
eq0_before = np.sum(njets == 0)
eq1_before = np.sum(njets == 1)
ge2_before = np.sum(njets >= 2)
total_before = len(njets)

print(f"njets_nominal == 0 : {eq0_before} events ({eq0_before/total_before*100:.2f}%)")
print(f"njets_nominal == 1 : {eq1_before} events ({eq1_before/total_before*100:.2f}%)")
print(f"njets_nominal >= 2 : {ge2_before} events ({ge2_before/total_before*100:.2f}%)")

# ==========================================
# 3. APPLY B-VETO
# ==========================================
# Condition: Keep events WHERE (nBtagLoose_nominal < 2 AND nBtagMedium_nominal < 1)
# Equivalently, dropping events that satisfy: nBtagLoose_nominal >= 2 OR nBtagMedium_nominal >= 1
b_veto_mask = (n_loose >= 2) | (n_med >= 1)
passed_mask = ~b_veto_mask

njets_passed = njets[passed_mask]
total_passed = len(njets_passed)

analysis_mask = passed_mask & (njets >= 2)

# ==========================================
# 4. AFTER B-VETO
# ==========================================
print("\n--- AFTER B-VETO ---")
print(f"Events passing b-veto: {total_passed} / {total_before} ({total_passed/total_before*100:.2f}% retained)")

eq0_after = np.sum(njets_passed == 0)
eq1_after = np.sum(njets_passed == 1)
ge2_after = np.sum(njets_passed >= 2)

print(f"njets_nominal == 0 : {eq0_after} events ({eq0_after/total_passed*100:.2f}% of passed)")
print(f"njets_nominal == 1 : {eq1_after} events ({eq1_after/total_passed*100:.2f}% of passed)")
print(f"njets_nominal >= 2 : {ge2_after} events ({ge2_after/total_passed*100:.2f}% of passed)")


# Convert to NumPy arrays
l_idx1 = table.column("vbf_leadpt_jet1_idx_nominal").to_numpy()
l_idx2 = table.column("vbf_leadpt_jet2_idx_nominal").to_numpy()
m_idx1 = table.column("vbf_maxmjj_jet1_idx_nominal").to_numpy()
m_idx2 = table.column("vbf_maxmjj_jet2_idx_nominal").to_numpy()

total_events = len(l_idx1)
if total_events == 0:
    raise ValueError("The dataset contains 0 events.")

# 3. Count events where vbf_leadpt_jet1_idx_nominal > 3
count_gt3 = np.sum(l_idx1 > 2)

# 4. Print results
print(f"\n--- VBF Leading Jet Index Analysis ---")
print(f"Total events analyzed: {total_events}")
print(f"Events with vbf_leadpt_jet1_idx_nominal > 2: {count_gt3} ({count_gt3 / total_events * 100:.2f}%)")
print(f"Events with vbf_leadpt_jet1_idx_nominal <= 2: {total_events - count_gt3} ({(total_events - count_gt3) / total_events * 100:.2f}%)")

# 2. Find unique values and their counts
unique_vals, counts = np.unique(l_idx1, return_counts=True)
# Sort by frequency descending (or sort by value using np.sort on unique_vals)
sorted_indices = np.argsort(-counts)
print(f"\n--- Unique Values in vbf_leadpt_jet1_idx_nominal ---")
print(f"Total events: {total_events}")
print(f"{'Index Value':<15} {'Event Count':<15} {'Percentage':<10}")
print("-" * 42)

for idx in sorted_indices:
    val = unique_vals[idx]
    cnt = counts[idx]
    pct = (cnt / total_events) * 100
    print(f"{val:<15} {cnt:<15} {pct:.2f}%")

# 2. Check for exact jet pair match
# Note: VBF jet pairs can sometimes be ordered differently (jet1 vs jet2 swapped) 
# depending on selection criteria. We account for both ordered and unordered matches:
exact_ordered_match = (l_idx1 == m_idx1) & (l_idx2 == m_idx2)
exact_unordered_match = ((l_idx1 == m_idx1) & (l_idx2 == m_idx2)) | ((l_idx1 == m_idx2) & (l_idx2 == m_idx1))

count_ordered = np.sum(exact_ordered_match)
count_unordered = np.sum(exact_unordered_match)

# 3. Print results
print(f"\n--- VBF Jet Pair Overlap Analysis ---")
print(f"Total events analyzed: {total_events}")
print(f"Identical (Strict Order - Jet 1 & Jet 2 match): {count_ordered} ({count_ordered / total_events * 100:.2f}%)")
print(f"Identical (Any Order - Same two jets selected):  {count_unordered} ({count_unordered / total_events * 100:.2f}%)")

# =-============-============-============-============-============-===========
# Convert to NumPy arrays
# Extract and filter arrays
lp1_pt  = table.column("vbf_leadpt_jet1_pt_nominal").to_numpy()[analysis_mask]
lp1_eta = table.column("vbf_leadpt_jet1_eta_nominal").to_numpy()[analysis_mask]
lp2_pt  = table.column("vbf_leadpt_jet2_pt_nominal").to_numpy()[analysis_mask]
lp2_eta = table.column("vbf_leadpt_jet2_eta_nominal").to_numpy()[analysis_mask]
l_mjj   = table.column("vbf_leadpt_mjj_nominal").to_numpy()[analysis_mask]
l_deta  = table.column("vbf_leadpt_deta_nominal").to_numpy()[analysis_mask]

mp1_pt  = table.column("vbf_maxmjj_jet1_pt_nominal").to_numpy()[analysis_mask]
mp1_eta = table.column("vbf_maxmjj_jet1_eta_nominal").to_numpy()[analysis_mask]
mp2_pt  = table.column("vbf_maxmjj_jet2_pt_nominal").to_numpy()[analysis_mask]
mp2_eta = table.column("vbf_maxmjj_jet2_eta_nominal").to_numpy()[analysis_mask]
m_mjj   = table.column("vbf_maxmjj_mjj_nominal").to_numpy()[analysis_mask]
m_deta  = table.column("vbf_maxmjj_deta_nominal").to_numpy()[analysis_mask]


total_passed = np.sum(analysis_mask)
print(f"\n--- AFTER B-VETO & NJETS >= 2 ---")
print(f"Events passing selections: {total_passed} / {total_before} ({total_passed/total_before*100:.2f}% retained)")



total_events = len(lp1_pt)
if total_events == 0:
    raise ValueError("The dataset contains 0 events.")

# 2. Helper function to check if two jets match within a tight floating-point tolerance
def jets_match(ptA, etaA, ptB, etaB, tol=1e-4):
    return (np.abs(ptA - ptB) < tol) & (np.abs(etaA - etaB) < tol)

# 3. Check both ordered combinations (Jet 1 & Jet 2 can occasionally be swapped between algorithms)
match_straight = jets_match(lp1_pt, lp1_eta, mp1_pt, mp1_eta) & jets_match(lp2_pt, lp2_eta, mp2_pt, mp2_eta)
match_swapped  = jets_match(lp1_pt, lp1_eta, mp2_pt, mp2_eta) & jets_match(lp2_pt, lp2_eta, mp1_pt, mp1_eta)

common_mask = match_straight | match_swapped
count_common = np.sum(common_mask)
non_common_mask = ~common_mask

# ==========================================
# Gen matching of the selected pairs (genq truth, GenJet chain of gen_matching_efficiency.py: 2 GenPart hard-process quarks,
# quark -> GenJet of a selected reco jet, dR < 0.4; jetidx_gen indexes the selected reco jets)
# ==========================================
def acol(name, fill=-1):
    return np.nan_to_num(table.column(name).to_numpy(zero_copy_only=False).astype(float), nan=fill)[analysis_mask]


pdg = np.stack([acol(f"vbf_genq{i}_pdgId", 0) for i in range(1, 5)], axis=1)
qjet_all = np.stack([acol(f"vbf_genq{i}_jetidx_gen") for i in range(1, 5)], axis=1).astype(int)
is_q = np.isin(np.abs(pdg), [1, 2, 3, 4, 5])
two_q = (acol("vbf_ngenq_quarks", 0) == 2) & (is_q.sum(axis=1) == 2)
order = np.argsort(~is_q, axis=1, kind="stable")[:, :2]
qjet = np.take_along_axis(qjet_all, order, axis=1)  # reco-jet index of each VBF quark, -1 if unmatched
matchable = two_q & (qjet >= 0).all(axis=1) & (qjet[:, 0] != qjet[:, 1])


def n_true(tag):
    """Number (0-2) of the pair's jets that are VBF-quark jets."""
    j1 = acol(f"vbf_{tag}_jet1_idx_nominal").astype(int)
    j2 = acol(f"vbf_{tag}_jet2_idx_nominal").astype(int)
    t1 = (j1 >= 0) & (j1[:, None] == qjet).any(axis=1)
    t2 = (j2 >= 0) & (j2[:, None] == qjet).any(axis=1)
    return t1.astype(int) + t2.astype(int)


def n_genjet(tag):
    """Number (0-2) of the pair's jets with any matched GenJet (looser: not necessarily a VBF quark)."""
    return sum(acol(f"vbf_{tag}_jet{j}_hasMatchedGenJet_nominal", 0).astype(int) for j in (1, 2))


ntrue = {t: n_true(t) for t in ("leadpt", "maxmjj")}
ngj = {t: n_genjet(t) for t in ("leadpt", "maxmjj")}



for sel_name, sel in (("pairs differ", non_common_mask), ("pairs identical", common_mask)):
    n_sel = int(sel.sum())
    d = sel & two_q
    nd = int(d.sum())
    print(f"\n--- Gen matching: {sel_name} ({n_sel} events, {nd} with exactly 2 VBF quarks) ---")
    print(f"Both VBF quarks matched to distinct selected jets (ceiling): {fmt_pct(int((d & matchable).sum()), nd)}")
    print(f"{'':28s}{'leadpt':>20s}{'maxmjj':>20s}")
    for k, lab in ((2, "both jets = VBF quarks"), (1, "one jet  = VBF quark"), (0, "no jet   = VBF quark")):
        print(f"{lab:28s}{fmt_pct(int((d & (ntrue['leadpt'] == k)).sum()), nd):>20s}"
              f"{fmt_pct(int((d & (ntrue['maxmjj'] == k)).sum()), nd):>20s}")
    print(f"{'both jets have a GenJet':28s}{fmt_pct(int((sel & (ngj['leadpt'] == 2)).sum()), n_sel):>20s}"
          f"{fmt_pct(int((sel & (ngj['maxmjj'] == 2)).sum()), n_sel):>20s}   (denominator: all {sel_name})")
    if sel is non_common_mask:
        print("Cross table (rows leadpt, cols maxmjj = # true jets; 2-quark events):")
        print(f"{'':12s}" + "".join(f"{'max=' + str(k):>20s}" for k in (2, 1, 0)))
        for a in (2, 1, 0):
            print(f"{'lead=' + str(a):12s}" + "".join(
                f"{fmt_pct(int((d & (ntrue['leadpt'] == a) & (ntrue['maxmjj'] == b)).sum()), nd):>20s}" for b in (2, 1, 0)))

# ==========================================
# Non-matching events: VBF-like cuts on each method's own pair, split by gen matching
# ==========================================
pair_kin = {"leadpt": (l_mjj, np.abs(l_deta)), "maxmjj": (m_mjj, np.abs(m_deta))}
cuts = {
    "mjj > 400": lambda mjj, deta: mjj > 400,
    "|deta| > 2.5": lambda mjj, deta: deta > 2.5,
    "mjj > 400 & |deta| > 2.5": lambda mjj, deta: (mjj > 400) & (deta > 2.5),
}
n_nc_all = int(non_common_mask.sum())
for cut_name, cut in cuts.items():
    passed = {t: non_common_mask & np.nan_to_num(cut(*pair_kin[t]), nan=False).astype(bool) for t in pair_kin}
    print(f"\n--- Pairs differ, cut on each method's own pair: {cut_name} ---")
    print(f"{'':30s}{'leadpt':>20s}{'maxmjj':>20s}")
    print(f"{'pass (of ' + str(n_nc_all) + ')':30s}" + "".join(
        f"{fmt_pct(int(passed[t].sum()), n_nc_all):>20s}" for t in pair_kin))
    print(f"{'pass, exactly 2 VBF quarks':30s}" + "".join(
        f"{int((passed[t] & two_q).sum()):>20d}" for t in pair_kin))
    for k, lab in ((2, "  both jets = VBF quarks"), (1, "  one jet  = VBF quark"), (0, "  no jet   = VBF quark")):
        print(f"{lab:30s}" + "".join(
            f"{fmt_pct(int((passed[t] & two_q & (ntrue[t] == k)).sum()), int((passed[t] & two_q).sum())):>20s}"
            for t in pair_kin))
    both_pass = passed["leadpt"] & passed["maxmjj"]
    only_l = passed["leadpt"] & ~passed["maxmjj"]
    only_m = passed["maxmjj"] & ~passed["leadpt"]
    print(f"Pass both methods: {fmt_pct(int(both_pass.sum()), n_nc_all)} | only leadpt: {fmt_pct(int(only_l.sum()), n_nc_all)}"
          f" | only maxmjj: {fmt_pct(int(only_m.sum()), n_nc_all)}")
    for lab, msk, t in (("only maxmjj passes -> maxmjj pair", only_m, "maxmjj"),
                        ("only leadpt passes -> leadpt pair", only_l, "leadpt"),
                        ("both pass         -> leadpt pair", both_pass, "leadpt"),
                        ("both pass         -> maxmjj pair", both_pass, "maxmjj")):
        dd = msk & two_q
        nd2 = int(dd.sum())
        print(f"  {lab}: correct {fmt_pct(int((dd & (ntrue[t] == 2)).sum()), nd2)}, "
              f"one {fmt_pct(int((dd & (ntrue[t] == 1)).sum()), nd2)}, none {fmt_pct(int((dd & (ntrue[t] == 0)).sum()), nd2)}")

# 4. Print results
print(f"\n--- VBF Jet Kinematic Overlap Analysis ---")
print(f"Total events analyzed: {total_events}")
print(f"Events with identical VBF jet pairs (matching pT & eta): {count_common} ({count_common / total_events * 100:.2f}%)")
print(f"Events with different VBF jet pairs: {total_events - count_common} ({(total_events - count_common) / total_events * 100:.2f}%)")


# Filter arrays to keep ONLY non-common events
nc_lp1_pt  = lp1_pt[non_common_mask]
nc_lp1_eta = lp1_eta[non_common_mask]
nc_lp2_pt  = lp2_pt[non_common_mask]
nc_lp2_eta = lp2_eta[non_common_mask]
nc_l_mjj   = l_mjj[non_common_mask]
nc_l_deta  = l_deta[non_common_mask]

nc_mp1_pt  = mp1_pt[non_common_mask]
nc_mp1_eta = mp1_eta[non_common_mask]
nc_mp2_pt  = mp2_pt[non_common_mask]
nc_mp2_eta = mp2_eta[non_common_mask]
nc_m_mjj   = m_mjj[non_common_mask]
nc_m_deta  = m_deta[non_common_mask]



# ==========================================
# Non-matching events: leadpt vs maxmjj shape comparison
# ==========================================
def col(name):
    return table.column(name).to_numpy(zero_copy_only=False).astype(float)[analysis_mask][non_common_mask]


def pair_vars(tag):
    pt1, eta1, phi1 = col(f"vbf_{tag}_jet1_pt_nominal"), col(f"vbf_{tag}_jet1_eta_nominal"), col(f"vbf_{tag}_jet1_phi_nominal")
    pt2, eta2, phi2 = col(f"vbf_{tag}_jet2_pt_nominal"), col(f"vbf_{tag}_jet2_eta_nominal"), col(f"vbf_{tag}_jet2_phi_nominal")
    dphi = np.abs((phi1 - phi2 + np.pi) % (2 * np.pi) - np.pi)
    ptjj = np.hypot(pt1 * np.cos(phi1) + pt2 * np.cos(phi2), pt1 * np.sin(phi1) + pt2 * np.sin(phi2))
    return {
        "j1_pt": pt1, "j2_pt": pt2, "j1_eta": eta1, "j2_eta": eta2,
        "j1_abseta": np.abs(eta1), "j2_abseta": np.abs(eta2),
        "mjj": col(f"vbf_{tag}_mjj_nominal"), "deta": np.abs(col(f"vbf_{tag}_deta_nominal")),
        "dphi": dphi, "ptjj": ptjj, "pt_balance": pt2 / pt1,
        "j1_idx": col(f"vbf_{tag}_jet1_idx_nominal"), "j2_idx": col(f"vbf_{tag}_jet2_idx_nominal"),
    }



ROOT.gROOT.SetBatch(True)
ROOT.gStyle.SetOptStat(0)
ROOT.TH1.AddDirectory(False)
vals = {"leadpt": pair_vars("leadpt"), "maxmjj": pair_vars("maxmjj")}
style = {"leadpt": (ROOT.kBlue + 1, "leading p_{T} pair"), "maxmjj": (ROOT.kRed + 1, "max m_{jj} pair")}
n_nc = int(np.sum(non_common_mask))
print(f"\nPlotting {n_nc} non-matching events -> {args.out}")

keep = []
for var, (nb, lo, hi, xt, logy) in PLOT_VARS.items():
    hists = {}
    for tag in ("leadpt", "maxmjj"):
        x = np.clip(vals[tag][var], lo, hi - 1e-6 * (hi - lo))  # fold under/overflow into edge bins
        x = x[np.isfinite(x)]
        h = ROOT.TH1D(f"h_{var}_{tag}", f";{xt};Events", nb, lo, hi)
        if len(x):
            h.FillN(len(x), x.astype("f8"), np.ones(len(x)))
        h.SetLineColor(style[tag][0])
        h.SetLineWidth(2)
        hists[tag] = h
        print(f"  {var:11s} {tag:7s} mean = {np.mean(vals[tag][var]):9.3f}")

    c = ROOT.TCanvas(f"c_{var}", "", 800, 800)
    top = ROOT.TPad("top", "", 0, 0.3, 1, 1)
    bot = ROOT.TPad("bot", "", 0, 0, 1, 0.3)
    top.SetBottomMargin(0.02)
    top.SetLeftMargin(0.13)
    bot.SetLeftMargin(0.13)
    bot.SetTopMargin(0.03)
    bot.SetBottomMargin(0.32)
    top.Draw()
    bot.Draw()

    top.cd()
    top.SetLogy(logy)
    ymax = max(h.GetMaximum() for h in hists.values())
    hists["leadpt"].SetMaximum(ymax * (30 if logy else 1.4))
    hists["leadpt"].SetMinimum(0.5 if logy else 0)
    hists["leadpt"].GetXaxis().SetLabelSize(0)
    hists["leadpt"].Draw("HIST")
    hists["maxmjj"].Draw("HIST SAME")
    leg = ROOT.TLegend(0.55, 0.75, 0.88, 0.88)
    leg.SetBorderSize(0)
    leg.SetFillStyle(0)
    leg.SetTextSize(0.04)
    for tag in ("leadpt", "maxmjj"):
        leg.AddEntry(hists[tag], style[tag][1], "l")
    leg.Draw()
    lat = ROOT.TLatex()
    lat.SetNDC()
    lat.SetTextSize(0.035)
    lat.DrawLatex(0.13, 0.92, f"VBF signal {args.year}, b-veto, N_{{jet}} #geq 2, pairs differ ({n_nc} evts)")

    bot.cd()
    r = hists["maxmjj"].Clone(f"r_{var}")
    r.Divide(hists["leadpt"])
    r.SetTitle(f";{xt};max m_{{jj}} / lead p_{{T}}")
    r.SetMinimum(0)
    r.SetMaximum(min(max(2.0, 1.2 * r.GetMaximum()), 10.0))
    for ax, s in ((r.GetXaxis(), 0.12), (r.GetYaxis(), 0.10)):
        ax.SetLabelSize(s)
        ax.SetTitleSize(s)
    r.GetYaxis().SetTitleOffset(0.45)
    r.GetYaxis().SetNdivisions(505)
    r.Draw("HIST")
    line = ROOT.TLine(lo, 1, hi, 1)
    line.SetLineStyle(2)
    line.Draw()

    for ext in ("png", "pdf"):
        c.SaveAs(os.path.join(args.out, f"nonmatch_{var}.{ext}"))
    keep += [c, top, bot, leg, r, line, *hists.values()]

# 2D: which pT-ordered jets each method picks in non-matching events
for tag in ("leadpt", "maxmjj"):
    h2 = ROOT.TH2D(f"h2_idx_{tag}", f"{style[tag][1]} (pairs differ);jet1 index;jet2 index", 8, -0.5, 7.5, 8, -0.5, 7.5)
    i1, i2 = vals[tag]["j1_idx"], vals[tag]["j2_idx"]
    ok = np.isfinite(i1) & np.isfinite(i2)
    h2.FillN(int(ok.sum()), i1[ok].astype("f8"), i2[ok].astype("f8"), np.ones(int(ok.sum())))
    c2 = ROOT.TCanvas(f"c2_{tag}", "", 800, 700)
    c2.SetRightMargin(0.14)
    h2.Draw("COLZ TEXT")
    for ext in ("png", "pdf"):
        c2.SaveAs(os.path.join(args.out, f"nonmatch_idx2d_{tag}.{ext}"))
    keep += [c2, h2]

print(f"\nSaved per-variable plots to {args.out}/nonmatch_*.png|pdf")
