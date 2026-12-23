"""
Scan the VBF DNN-score binning (dnn_vbf_score_atanh) for the highest total Asimov Z, and
compare it with the binning currently in configs/MVA/VBF/dnn_binning.yaml on the same events.

Inputs (one of):
  --stage2-scores <stage2 hist dir>  per-event nominal scores dumped by stage-2 with
        --dump_scores (DUMP_SCORES=1 run_analysis_pipeline.sh -m 2 ...), i.e. exactly the
        selection, weights and per-region DNN used in the fit. Signal = VBF + ggH (what r
        scales), background = every other non-data sample.
  --stage1-path/--compacted-tag      legacy: stage-1 parquet carrying dnn_vbf_score_atanh, Run 2 or
        Run 3 (not mixed). Signal = VBF only. Sample names come from --sample-config.
Outputs go to --output-dir (default validation/dnn_binning_scan/<input name>/): the scan
plots, best_binning_*.txt, binning_comparison.txt (+ .pdf) and dnn_binning_scanned.yaml.
configs/MVA/VBF/dnn_binning.yaml is only overwritten with --write-config.

How to run (repo root, default pixi env):
    ./run_in_pixi.sh default python MVA_training/VBF_run3/scan_bins_for_dnn.py \
        --stage2-scores <.../stage2_histograms/score_<label>_<postfix>_<region>_NoSyst> \
        [--years 2022preEE,...] [--region h-peak] [--output-dir DIR] [--write-config]

Example (jj_both_central, all Run 3 years):
    L=Run3_nanoAODv15_FilterEvents_Sep22_tightPassLepVeto_OfficialRecomendation_Systematics_LumiSplit
    ./run_in_pixi.sh default python MVA_training/VBF_run3/scan_bins_for_dnn.py \
        --stage2-scores /work/projects/hmm/$USER/hmm_ntuples/copperheadV1clean/$L/stage2_histograms/score_${L}_Oct05_2026_ScoreDump_jj_both_central_NoSyst
"""
import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

# from rich import print
# from scipy.special import logit

import logging

logger = logging.getLogger(__name__)
# logger.setLevel(logging.INFO)
logger.setLevel(logging.DEBUG)

# repo_root/MVA_training/VBF_run3/scan_bins_for_dnn.py -> repo_root
REPO_ROOT = Path(__file__).resolve().parents[2]
DNN_BINNING_YAML = REPO_ROOT / "configs" / "MVA" / "VBF" / "dnn_binning.yaml"
# every artefact of a scan (yaml, txt summary, scan plots) lands here
OUTPUT_DIR = DNN_BINNING_YAML.parent
# padding added to the upper-most edge so that events sitting exactly at (or
# slightly above) the observed score maximum still land inside the last bin
LAST_EDGE_OVERHEAD = 0.05


# ------------------------------
# Asimov per-bin Z^2 (additive)
# ------------------------------
def z2_asimov(S, B, eps=1e-9):
    """
    Return Z^2 per bin using the Asimov formula (additive across bins).
    Uses a conservative Poisson limit (Z^2 ≈ 2S) when B ~ 0.
    """
    S = np.asarray(S, dtype=float)
    B = np.asarray(B, dtype=float)
    # guard against tiny negative weights from MC/systematics
    S = np.maximum(S, 0.0)
    B = np.maximum(B, 0.0)

    out = np.zeros_like(S, dtype=float)
    mask = B > eps
    # out[mask] = np.sqrt(2.0 *((S[mask] + B[mask]) * np.log1p(S[mask] / B[mask]) - S[mask]))
    out[mask] = 2.0 * ((S[mask] + B[mask]) * np.log1p(S[mask] / B[mask]) - S[mask])
    out[~mask] = 2.0 * S[~mask]
    return out if out.ndim else out.item()


# ------------------------------------------------------------------
# Per-bin population guards ((S+B) and S thresholds)
# ------------------------------------------------------------------
class BinGuard:
    """
    Evaluate the `min_total_events_per_bin` / `min_signal_per_bin` /
    `min_background_per_bin` thresholds on an arbitrary slice of the fine binning.

    Combined mode (default) keeps a single group holding every event, i.e. the
    thresholds are applied to the years summed together. With
    `enforce_min_per_year=True` the events are split by their `year` value and
    one histogram is kept per data-taking year, so a bin only passes when
    *every* year satisfies all thresholds on its own.

    Parameters:
    - fine_edges: fine bin edges the guards are evaluated on
    - sig_score, sig_w, bkg_score, bkg_w: scores/weights, already cleaned
    - min_total_events_per_bin: minimum raw (unweighted) S+B per bin
    - min_signal_per_bin: minimum weighted S per bin
    - min_background_per_bin: minimum weighted B per bin. The raw-count guard
      above is dominated by the (heavily populated, tiny-weight) signal MC, so
      it happily accepts bins with no background left in them; this one bounds
      the background yield directly. The default of 0.0 also rejects bins whose
      yield is driven negative by negative-weight MC, for which the Asimov Z is
      meaningless.
    - sig_years, bkg_years: per-event year labels, required when
      `enforce_min_per_year` is True
    - enforce_min_per_year: enforce the thresholds per year instead of combined
    """

    def __init__(
        self,
        fine_edges,
        sig_score,
        sig_w,
        bkg_score,
        bkg_w,
        min_total_events_per_bin=0.0,
        min_signal_per_bin=0.0,
        min_background_per_bin=0.0,
        sig_years=None,
        bkg_years=None,
        enforce_min_per_year=False,
    ):
        self.min_total_events_per_bin = min_total_events_per_bin
        self.min_signal_per_bin = min_signal_per_bin
        self.min_background_per_bin = min_background_per_bin
        self.enforce_min_per_year = enforce_min_per_year

        if enforce_min_per_year:
            if sig_years is None or bkg_years is None:
                raise ValueError(
                    "enforce_min_per_year=True requires per-event year labels for "
                    "both signal and background (no 'year' column in the inputs?)."
                )
            sig_years = np.asarray(sig_years, dtype=float)
            bkg_years = np.asarray(bkg_years, dtype=float)
            if sig_years.shape != sig_score.shape or bkg_years.shape != bkg_score.shape:
                raise ValueError("year arrays must match their score arrays in shape")
            self.labels = np.unique(np.concatenate([sig_years, bkg_years]))
            groups = [(sig_years == y, bkg_years == y) for y in self.labels]
        else:
            self.labels = np.array([np.nan])  # single "all years" group
            groups = [
                (
                    np.ones(sig_score.shape, dtype=bool),
                    np.ones(bkg_score.shape, dtype=bool),
                )
            ]

        n_fine = len(fine_edges) - 1
        # weighted signal, weighted background and raw (unweighted) S+B,
        # one row per group
        self.S_wgt = np.zeros((len(groups), n_fine), dtype=float)
        self.B_wgt = np.zeros((len(groups), n_fine), dtype=float)
        self.N_raw = np.zeros((len(groups), n_fine), dtype=float)
        for i, (sig_mask, bkg_mask) in enumerate(groups):
            self.S_wgt[i], _ = np.histogram(
                sig_score[sig_mask], bins=fine_edges, weights=sig_w[sig_mask]
            )
            self.B_wgt[i], _ = np.histogram(
                bkg_score[bkg_mask], bins=fine_edges, weights=bkg_w[bkg_mask]
            )
            S_raw, _ = np.histogram(sig_score[sig_mask], bins=fine_edges)
            B_raw, _ = np.histogram(bkg_score[bkg_mask], bins=fine_edges)
            self.N_raw[i] = S_raw + B_raw

        if enforce_min_per_year:
            logger.info(
                "Enforcing per-bin guards separately for years: %s",
                self.describe_labels(),
            )

    def describe_labels(self):
        """Human-readable group names ('2016.5' is 2016postVFP in stage1 output)."""
        if not self.enforce_min_per_year:
            return "all years combined"
        return ", ".join(f"{label:g}" for label in self.labels)

    def totals(self, a, b):
        """Per-group (weighted S, weighted B, raw S+B) for the slice [a, b)."""
        return (
            self.S_wgt[:, a:b].sum(axis=1),
            self.B_wgt[:, a:b].sum(axis=1),
            self.N_raw[:, a:b].sum(axis=1),
        )

    def ok(self, a, b):
        """True when every group in the fine-bin slice [a, b) clears all thresholds."""
        S, B, N = self.totals(a, b)
        return bool(
            np.all(S >= self.min_signal_per_bin)
            and np.all(B >= self.min_background_per_bin)
            and np.all(N >= self.min_total_events_per_bin)
        )

    def failure_reason(self, a, b):
        """Describe which group/threshold fails on [a, b), for debug logging."""
        S, B, N = self.totals(a, b)
        reasons = []
        for i, label in enumerate(self.labels):
            name = "all years" if not self.enforce_min_per_year else f"{label:g}"
            if N[i] < self.min_total_events_per_bin:
                reasons.append(
                    f"{name}: raw events={N[i]:g} < {self.min_total_events_per_bin}"
                )
            if S[i] < self.min_signal_per_bin:
                reasons.append(
                    f"{name}: weighted signal={S[i]:g} < {self.min_signal_per_bin}"
                )
            if B[i] < self.min_background_per_bin:
                reasons.append(
                    f"{name}: weighted background={B[i]:g} < {self.min_background_per_bin}"
                )
        return "; ".join(reasons) if reasons else "guards satisfied"


# -----------------------------------------------------
# Significance-optimized using uniform binning
# -----------------------------------------------------
def make_significance_binning_uniform(
    sig_score,
    bkg_score,
    sig_w=None,
    bkg_w=None,
    fine_bins=10,
    score_min=None,
    score_max=None,
    min_total_events_per_bin=0.0,  # stability: (S+B) >= this
    min_signal_per_bin=0.3,  # CMS H→μμ-style guard: S >= this
    min_background_per_bin=0.0,  # require weighted B >= this
    clamp_edges=True,  # clamp first/last edges to [0,1]
    sig_years=None,
    bkg_years=None,
    enforce_min_per_year=False,
):
    """
    Create simple uniform binning with fine_bins with the condition min_total_events_per_bin
    and min_signal_per_bin. Then compute the significance for each bin then the combined significance.
    Return the bin edges, per-bin (S, B, Z), and total Z.
    If no valid binning can be found, return (None, None, None, None, None, None).
    Parameters:
    - sig_score, bkg_score: arrays of signal and background scores
    - sig_w, bkg_w: optional arrays of weights (same length as scores)
    - fine_bins: desired number of bins
    - score_min, score_max: optional min/max score values to consider
    - min_total_events_per_bin: minimum (S+B) per bin for stability
    - min_signal_per_bin: minimum S per bin (CMS H→μμ-style guard)
    - min_background_per_bin: minimum weighted B per bin, so bins are not left
      background-free (or negative) at high score
    - clamp_edges: if True, clamp the first/last edges to [0,1
    - sig_years, bkg_years: per-event year labels, needed for enforce_min_per_year
    - enforce_min_per_year: apply the two thresholds above to each data-taking
      year separately instead of to the years summed together
    Returns:
    - edges: array of bin edges (length fine_bins+1)
    - S_bins: array of signal counts per bin (length fine_bins)
    - B_bins: array of background counts per bin (length fine_bins)
    - S_NoWgt_bins: array of unweighted signal counts per bin (length fine_bins)
    - B_NoWgt_bins: array of unweighted background counts per bin (length fine_bins)
    - Z_bins: array of per-bin Asimov Z (length fine_bins)
    - Z_tot: total Asimov Z (scalar)
    """
    sig_score = np.asarray(sig_score, dtype=float)
    bkg_score = np.asarray(bkg_score, dtype=float)
    if sig_w is not None:
        sig_w = np.asarray(sig_w, dtype=float)
        if sig_w.shape != sig_score.shape:
            raise ValueError("sig_w must have the same shape as sig_score")
    else:
        sig_w = np.ones_like(sig_score, dtype=float)
    if bkg_w is not None:
        bkg_w = np.asarray(bkg_w, dtype=float)
        if bkg_w.shape != bkg_score.shape:
            raise ValueError("bkg_w must have the same shape as bkg_score")
    else:
        bkg_w = np.ones_like(bkg_score, dtype=float)

    if score_min is None:
        score_min = float(min(sig_score.min(), bkg_score.min()))
    if score_max is None:
        score_max = float(max(sig_score.max(), bkg_score.max()))
    if score_min >= score_max:
        raise ValueError("score_min must be less than score_max")

    # create fine bins across the requested score range
    fine_edges = np.linspace(score_min, score_max, fine_bins + 1, dtype=float)

    # histogram signal and background in fine bins
    S_NoWgt_hist, _ = np.histogram(sig_score, bins=fine_edges)
    B_NoWgt_hist, _ = np.histogram(bkg_score, bins=fine_edges)
    S_hist, _ = np.histogram(sig_score, bins=fine_edges, weights=sig_w)
    B_hist, _ = np.histogram(bkg_score, bins=fine_edges, weights=bkg_w)

    # print histograms for debugging
    logger.debug(f"S_NoWgt_hist: {S_NoWgt_hist}")
    logger.debug(f"B_NoWgt_hist: {B_NoWgt_hist}")

    guard = BinGuard(
        fine_edges,
        sig_score,
        sig_w,
        bkg_score,
        bkg_w,
        min_total_events_per_bin=min_total_events_per_bin,
        min_signal_per_bin=min_signal_per_bin,
        min_background_per_bin=min_background_per_bin,
        sig_years=sig_years,
        bkg_years=bkg_years,
        enforce_min_per_year=enforce_min_per_year,
    )

    # Compute the significance for each fine bin, then obtain the total significance
    total_Z2 = 0.0
    Z_hist = []
    for bin_i in range(fine_bins):
        S_bin = S_hist[bin_i]
        B_bin = B_hist[bin_i]
        if not guard.ok(bin_i, bin_i + 1):
            logger.debug(
                "Rejecting uniform bin %s: %s",
                bin_i,
                guard.failure_reason(bin_i, bin_i + 1),
            )
            return None, None, None, None, None, None, None
        significance = z2_asimov(S_bin, B_bin)
        Z_hist.append(np.sqrt(significance) if significance > 0.0 else 0.0)
        total_Z2 += significance
    total_Z = np.sqrt(total_Z2) if total_Z2 > 0.0 else 0.0

    if total_Z <= 0.0:
        logger.debug(
            f"No valid binning found for fine_bins={fine_bins} with the given constraints."
        )
        return None, None, None, None, None, None, None

    return (
        fine_edges,
        S_hist,
        B_hist,
        S_NoWgt_hist,
        B_NoWgt_hist,
        Z_hist,
        total_Z,
    )


# -----------------------------------------------------
# Significance-optimized binning via dynamic programming
# -----------------------------------------------------
def make_significance_binning(
    sig_score,
    bkg_score,
    sig_w=None,
    bkg_w=None,
    fine_bins=500,
    score_min=None,
    score_max=None,
    min_total_events_per_bin=0.0,  # require (S+B) >= this
    min_signal_per_bin=0.3,  # require S >= this
    min_background_per_bin=0.0,  # require weighted B >= this
    tol_frac=0.01,  # allow merge if local Z² drop <= 5%
    clamp_edges=True,
    sig_years=None,
    bkg_years=None,
    enforce_min_per_year=False,
):
    """
    Greedy R->L merging with a 5% loss veto:
      - Merge neighboring fine bins from the right as long as merging causes
        at most `tol_frac` fractional loss in local Z².
      - If the accumulator fails the S, B or (S+B) guards, keep merging regardless
        of loss until guards are satisfied. With `enforce_min_per_year=True` those guards
        must hold for every data-taking year separately (year labels come from
        `sig_years`/`bkg_years`), not just for the years summed together.
      - No cap on the final number of bins.
    Returns:
        edges, S_bins, B_bins, S_bins_nw, B_bins_nw, Z_bins, Z_tot
    """
    # -------- clean inputs --------
    sig_score = np.asarray(sig_score, float)
    bkg_score = np.asarray(bkg_score, float)
    sig_w = np.ones_like(sig_score) if sig_w is None else np.asarray(sig_w, float)
    bkg_w = np.ones_like(bkg_score) if bkg_w is None else np.asarray(bkg_w, float)

    def _clean(x, w, y):
        m = np.isfinite(x) & np.isfinite(w)
        return x[m], w[m], (None if y is None else np.asarray(y, float)[m])

    sig_score, sig_w, sig_years = _clean(sig_score, sig_w, sig_years)
    bkg_score, bkg_w, bkg_years = _clean(bkg_score, bkg_w, bkg_years)
    if sig_score.size == 0 or bkg_score.size == 0:
        raise ValueError("Empty signal or background arrays after cleaning.")

    if score_min is None:
        score_min = min(sig_score.min(), bkg_score.min())
    if score_max is None:
        score_max = max(sig_score.max(), bkg_score.max())

    logger.info(f"score_min = {score_min}, score_max = {score_max}")

    if (
        not np.isfinite(score_min)
        or not np.isfinite(score_max)
        or score_max <= score_min
    ):
        raise ValueError("Invalid score range.")
    sig_score = np.clip(sig_score, score_min, score_max)
    bkg_score = np.clip(bkg_score, score_min, score_max)

    # -------- fine prebinning --------
    fine_edges = np.linspace(score_min, score_max, int(fine_bins) + 1)
    print(f"fine_edges: {fine_edges}")
    
    S_hist, _ = np.histogram(sig_score, bins=fine_edges, weights=sig_w)
    B_hist, _ = np.histogram(bkg_score, bins=fine_edges, weights=bkg_w)
    S_hist_nw, _ = np.histogram(sig_score, bins=fine_edges)
    B_hist_nw, _ = np.histogram(bkg_score, bins=fine_edges)
    nF = len(S_hist)

    def SB(a, b):
        return S_hist[a:b].sum(), B_hist[a:b].sum()

    def SBnw(a, b):
        return S_hist_nw[a:b].sum(), B_hist_nw[a:b].sum()

    guard = BinGuard(
        fine_edges,
        sig_score,
        sig_w,
        bkg_score,
        bkg_w,
        min_total_events_per_bin=min_total_events_per_bin,
        min_signal_per_bin=min_signal_per_bin,
        min_background_per_bin=min_background_per_bin,
        sig_years=sig_years,
        bkg_years=bkg_years,
        enforce_min_per_year=enforce_min_per_year,
    )

    # -------- greedy merge from right --------
    bins_idx = []  # list of (i_start, i_end) for final bins
    acc_l = nF - 1
    acc_r = nF  # accumulator is [acc_l, acc_r)
    S_acc, B_acc = SB(acc_l, acc_r)
    S_acc_nw, B_acc_nw = SBnw(acc_l, acc_r)

    i = acc_l - 1
    while True:
        can_merge = i >= 0
        # force-merge if guards not satisfied (per year when requested)
        need_guard_merge = not guard.ok(acc_l, acc_r)

        if can_merge:
            # local separate vs merged Z²
            S_L, B_L = SB(i, i + 1)
            z2_sep = z2_asimov(S_L, B_L) + z2_asimov(S_acc, B_acc)
            S_L_nw, B_L_nw = SBnw(i, i + 1)
            S_m, B_m = (S_L + S_acc, B_L + B_acc)
            S_m_nw, B_m_nw = (S_L_nw + S_acc_nw, B_L_nw + B_acc_nw)
            z2_mrg = z2_asimov(S_m, B_m)

            # fractional drop if we merge (robust to z2_sep ~ 0)
            frac_drop = 0.0 if z2_sep <= 0.0 else max(0.0, (z2_sep - z2_mrg) / z2_sep)

            if need_guard_merge or (frac_drop <= tol_frac):
                # accept merge and continue extending left
                logger.debug(
                    f"Merging bins [{i}, {i+1}) and [{acc_l}, {acc_r}): frac_drop = {frac_drop:.4f}"
                )
                acc_l = i
                S_acc, B_acc = S_m, B_m
                S_acc_nw, B_acc_nw = S_m_nw, B_m_nw
                i -= 1
            else:
                # veto merge -> freeze current accumulator as a bin; start new acc at left bin
                bins_idx.append((acc_l, acc_r))
                acc_r = acc_l
                acc_l = i
                S_acc, B_acc = SB(acc_l, acc_r)
                S_acc_nw, B_acc_nw = SBnw(acc_l, acc_r)
                i -= 1
        else:
            # nothing left to merge: finalize accumulator
            bins_idx.append((acc_l, acc_r))
            break

    # left->right order
    bins_idx = bins_idx[::-1]

    # -------- edges & summaries --------
    edges_idx = [bins_idx[0][0]] + [b for (_, b) in bins_idx]
    edges = fine_edges[edges_idx]
    print(f"edges: {edges}")
    print(f"edges_idx: {edges_idx}")
    print(f"fine_edges: {fine_edges}")
    print(f"fine_bins: {fine_bins}")
    # raise ValueError

    if clamp_edges:
        edges[0] = max(edges[0], score_min)
        edges[-1] = min(edges[-1], score_max)
        for t in range(1, len(edges)):
            if edges[t] <= edges[t - 1]:
                edges[t] = np.nextafter(edges[t - 1], np.inf)

    S_bins, B_bins, S_bins_nw, B_bins_nw, Z_bins = [], [], [], [], []
    for a, b in bins_idx:
        S, B = SB(a, b)
        Sn, Bn = SBnw(a, b)
        S_bins.append(S)
        B_bins.append(B)
        S_bins_nw.append(Sn)
        B_bins_nw.append(Bn)
        Z_bins.append(np.sqrt(z2_asimov(S, B)))
    S_bins = np.array(S_bins)
    B_bins = np.array(B_bins)
    S_bins_nw = np.array(S_bins_nw)
    B_bins_nw = np.array(B_bins_nw)
    Z_bins = np.array(Z_bins)
    Z_tot = np.sqrt(np.sum(z2_asimov(S_bins, B_bins)))

    return edges, S_bins, B_bins, S_bins_nw, B_bins_nw, Z_bins, Z_tot


# ---------------------------------------------------
# Scan nbins and pick the highest total Asimov Z setup
# ---------------------------------------------------
def scan_nbins_for_best_edges(
    sig_score,
    bkg_score,
    sig_w=None,
    bkg_w=None,
    nbins_list=range(2, 14),
    score_min=None,
    score_max=None,
    min_total_events_per_bin=0.0,  # stability: (S+B) >= this
    min_signal_per_bin=0.3,  # CMS H→μμ-style guard: S >= this
    min_background_per_bin=0.0,  # require weighted B >= this
    clamp_edges=True,  # clamp first/last edges to [0,1]
    frac_tol=0.01,  # allow merge if local Z² drop <= 1%
    output_dir=OUTPUT_DIR,  # where the scan plots are written
    sig_years=None,  # per-event year labels, for enforce_min_per_year
    bkg_years=None,
    enforce_min_per_year=False,  # apply the min_* guards per year, not combined
):
    """
    Scan multiple nbins and return the one with the highest total Asimov Z.
    See make_significance_binning() for parameter details.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    best_Z = -np.inf
    best_result = (None, None, None, None, None, None, None)
    nb_list = []
    Z_tot_list = []
    S_NoWgt_bins_list = []
    B_NoWgt_bins_list = []
    logger.info(f"nbins_list: {nbins_list}")
    print(f"nbins_list: {nbins_list}")
    for nb in nbins_list:
        # str (not Path) so the ".pdf" -> ".root"/"_root.pdf" swaps below still work
        outfile = str(
            output_dir
            / f"binning_scan_{nb}_vs_Ztot_{str(frac_tol).replace('.', 'p')}_log.pdf"
        )
        edges, S_bins, B_bins, S_NoWgt_bins, B_NoWgt_bins, Z_bins, Z_tot = (
            # make_significance_binning_uniform(
            make_significance_binning(
                sig_score,
                bkg_score,
                sig_w=sig_w,
                bkg_w=bkg_w,
                fine_bins=nb,
                score_min=score_min,
                score_max=score_max,
                min_total_events_per_bin=min_total_events_per_bin,
                min_signal_per_bin=min_signal_per_bin,
                min_background_per_bin=min_background_per_bin,
                clamp_edges=clamp_edges,
                tol_frac=frac_tol,  # allow merge if local Z² drop <= 1% (only for non-uniform binning)
                sig_years=sig_years,
                bkg_years=bkg_years,
                enforce_min_per_year=enforce_min_per_year,
            )
        )
        produced_bins = len(edges) - 1
        nb_list.append(nb)
        Z_tot_list.append(Z_tot if Z_tot is not None else -np.inf)
        S_NoWgt_bins_list.append(S_NoWgt_bins[-1])
        B_NoWgt_bins_list.append(B_NoWgt_bins[-1])
        print(
            f"nbins={nb:>3}: Z_tot = {Z_tot:<2.2f}, produced bins = {produced_bins}"
        )
        print(f"         S_bins (NoWgt) = {S_NoWgt_bins}")
        print(f"         B_bins (NoWgt) = {B_NoWgt_bins}")
        print(f"         S_bins               = {S_bins}")
        print(f"         B_bins               = {B_bins}")
        print(f"         Edges = {edges}")
        if Z_tot is not None and Z_tot > best_Z:
            best_Z = Z_tot
            best_result = (
                nb,
                edges,
                S_NoWgt_bins,
                S_bins,
                B_NoWgt_bins,
                B_bins,
                Z_bins,
                Z_tot,
            )

    # plot for the nb vs Z_tot scan
    plot_binning_scan(
        nb_list, Z_tot_list, S_NoWgt_bins_list, B_NoWgt_bins_list, outfile
    )
    plot_binning_scan_root(
        nb_list,
        Z_tot_list,
        S_NoWgt_bins_list,
        B_NoWgt_bins_list,
        outfile.replace(".pdf", "_root.pdf"),
    )

    if best_Z < 0.0:
        raise RuntimeError("Failed to find a valid binning configuration.")
    return best_result


# ------------------------------------
# Persist the chosen binning
# ------------------------------------
def format_binning_report(
    nb, edges, S_bins, S_NoWgt_bins, B_bins, B_NoWgt_bins, Z_bins, Ztot
):
    """
    Build the human-readable summary of the best binning as a list of lines.

    Shared by the `.txt` dump and the commented metadata block of the YAML
    config, so both always describe the same scan.
    """
    lines = [f"# Best binning with {nb} bins, total Asimov Z = {Ztot:.3f}"]
    lines.append("edges = np.array([")
    lines.extend(f"  {e:.6f}," for e in edges)
    lines.append("])")
    lines.append("# Per-bin (S, B, Z):")
    for i, (S_norm, S, B_norm, B, Z) in enumerate(
        zip(S_bins, S_NoWgt_bins, B_bins, B_NoWgt_bins, Z_bins)
    ):
        lines.append(
            f"#   bin {i:2}: "
            f"({edges[i]:6.3f},{edges[i+1]:6.3f})  "
            f"S={S_norm:8.3f} ({S:9.0f})  "
            f"B={B_norm:10.3f} ({B:9.0f})  "
            f"Z={Z:5.3f}"
        )
    return lines


def save_edges_to_yaml(
    edges,
    output_path=DNN_BINNING_YAML,
    last_edge_overhead=LAST_EDGE_OVERHEAD,
    ndigits=6,
    metadata=None,
    report_lines=None,
):
    """
    Write the scanned DNN bin edges to a YAML config.

    The last edge is padded by `last_edge_overhead` so that events at (or just
    beyond) the score maximum seen during the scan still fall inside the final
    bin. The unpadded value is kept under `metadata` for bookkeeping.

    Parameters:
    - edges: sequence of bin edges (length nbins+1)
    - output_path: destination YAML file (parent dirs are created if missing)
    - last_edge_overhead: value added to the last edge
    - ndigits: rounding applied to the stored edges
    - metadata: optional mapping of extra provenance info to store
    - report_lines: optional lines (e.g. from format_binning_report()) appended
      as commented-out YAML, mirroring the `.txt` dump
    Returns:
    - output_path: the Path that was written
    """
    edges = np.asarray(edges, dtype=float)
    if edges.ndim != 1 or edges.size < 2:
        raise ValueError("edges must be a 1D sequence with at least two entries")

    raw_last_edge = float(edges[-1])
    padded_edges = edges.copy()
    padded_edges[-1] = raw_last_edge + last_edge_overhead
    edge_list = [round(float(e), ndigits) for e in padded_edges]

    payload = {
        "n_bins": len(edge_list) - 1,
        "edges": edge_list,
        "metadata": {
            "generated_by": str(Path(__file__).resolve().relative_to(REPO_ROOT)),
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "score": "dnn_vbf_score_atanh",
            "last_edge_overhead": last_edge_overhead,
            "last_edge_before_overhead": round(raw_last_edge, ndigits),
            **(metadata or {}),
        },
    }

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        f.write("# Auto-generated by scan_bins_for_dnn.py -- do not edit by hand.\n")
        f.write(
            f"# The last edge includes an extra +{last_edge_overhead} of overhead.\n"
        )
        yaml.safe_dump(payload, f, sort_keys=False, default_flow_style=False)

        if report_lines:
            f.write("\n# --- scan report (same content as best_binning_*.txt) ---\n")
            f.write("# NOTE: edges below are the raw scan output, i.e. WITHOUT the\n")
            f.write(f"#       +{last_edge_overhead} overhead applied to `edges` above.\n")
            for line in report_lines:
                line = line.rstrip("\n")
                f.write(f"{line}\n" if line.startswith("#") else f"# {line}\n")

    logger.info(f"Saved DNN binning to {output_path}")
    return output_path


# ------------------------------------
# Plotting
# ------------------------------------
def plot_binning_scan(
    nb_list, Z_tot_list, S_NoWgt_bins_list, B_NoWgt_bins_list, outfile
):
    try:
        import matplotlib.pyplot as plt

        fig, ax1 = plt.subplots(figsize=(8, 5))
        color1 = "tab:blue"
        color2 = "tab:green"
        color3 = "tab:red"
        ax1.set_xlabel("Number of bins")
        ax1.set_ylabel("Total Asimov Z", color=color1)
        (l1,) = ax1.plot(
            nb_list, Z_tot_list, marker="o", color=color1, label="Total Asimov Z"
        )
        ax1.tick_params(axis="y", labelcolor=color1)
        ax1.set_xticks(nb_list)
        ax1.grid(True)

        # Second y-axis for S_NoWgt_bins_list (log scale)
        # ax2 = ax1.twinx()
        # ax2.set_ylabel("S_NoWgt (last bin)", color=color2)
        # (l2,) = ax2.plot(
        #     nb_list,
        #     S_NoWgt_bins_list,
        #     marker="s",
        #     color=color2,
        #     label="S_NoWgt (last bin)",
        # )
        # ax2.tick_params(axis="y", labelcolor=color2)
        # ax2.set_yscale('log')

        # Third y-axis for B_NoWgt_bins_list (log scale)
        # ax3 = ax1.twinx()
        # # Offset the third axis to the right
        # ax3.spines["right"].set_position(("axes", 1.2))
        # ax3.set_frame_on(True)
        # ax3.patch.set_visible(False)
        # for sp in ax3.spines.values():
        #     sp.set_visible(True)
        # ax3.set_ylabel("B_NoWgt (last bin)", color=color3)
        # (l3,) = ax3.plot(
        #     nb_list,
        #     B_NoWgt_bins_list,
        #     marker="^",
        #     color=color3,
        #     label="B_NoWgt (last bin)",
        # )
        # ax3.tick_params(axis="y", labelcolor=color3)
        # ax3.set_yscale('log')

        # Set different y-limits for S and B if needed
        # if len(S_NoWgt_bins_list) > 0:
        #     smin, smax = min(S_NoWgt_bins_list), max(S_NoWgt_bins_list)
        #     ax2.set_ylim(smin * 0.9, smax * 1.1)
        # if len(B_NoWgt_bins_list) > 0:
        #     bmin, bmax = min(B_NoWgt_bins_list), max(B_NoWgt_bins_list)
        #     ax3.set_ylim(bmin * 0.9, bmax * 1.1)

        # Add legends
        # lines = [l1, l2, l3]
        lines = [l1]
        labels = [l.get_label() for l in lines]
        ax1.legend(lines, labels, loc="upper left")

        plt.title("Scan of binning configurations")
        fig.tight_layout()
        plt.savefig(f"{outfile}")
        plt.close(fig)
        logger.info(f"Saved binning scan plot to {outfile}")
    except ImportError:
        logger.info("matplotlib not available")
        pass  # matplotlib not available


# plotting with ROOT
def plot_binning_scan_root(
    nb_list, Z_tot_list, S_NoWgt_bins_list, B_NoWgt_bins_list, outfile
):
    import ROOT
    from ROOT import gStyle

    gStyle.SetOptStat(0)
    c = ROOT.TCanvas("c", "Binning Scan", 800, 600)
    c.SetGrid()

    n = len(nb_list)
    if n == 0:
        print("No data to plot.")
        return
    x = np.array(nb_list, dtype=float)
    y1 = np.array(Z_tot_list, dtype=float)
    y2 = np.array(S_NoWgt_bins_list, dtype=float)
    y3 = np.array(B_NoWgt_bins_list, dtype=float)

    # Make separate plots for each y-axis
    mg = ROOT.TMultiGraph()
    mg.Add(ROOT.TGraph(n, x, y1), "AP")
    # mg.Add(ROOT.TGraph(n, x, y2), "AP")
    # mg.Add(ROOT.TGraph(n, x, y3), "AP")
    # mg.Draw("A")
    mg.SetTitle("Number of bins")
    mg.GetYaxis().SetTitle("Total Asimov Z")
    # mg.GetYaxis().SetTitle("Total Asimov Z / S_NoWgt / B_NoWgt")
    # mg.GetXaxis().SetLimits(min(x) - 1, max(x) + 1)
    # mg.GetYaxis().SetRangeUser(0, max(max(y1), max(y2), max(y3)) * 1.2)
    # mg.GetXaxis().SetNdivisions(n, False)
    # mg.GetYaxis().SetNdivisions(510, False)
    # mg.GetYaxis().SetTitleOffset(1.2)
    # mg.GetYaxis().SetTitleSize(0.05)
    # mg.GetXaxis().SetTitleSize(0.05)
    # mg.GetXaxis().SetLabelSize(0.04)

    # increase the size of the markers
    for i in range(mg.GetListOfGraphs().GetEntries()):
        gr = mg.GetListOfGraphs().At(i)
        gr.SetMarkerStyle(20 + i)  # different marker style for each graph
        gr.SetMarkerSize(1.5)  # increase marker size
        gr.SetLineWidth(2)  # increase line width

    # draw mg with color options
    mg.Draw("AP")

    # Add legend
    legend = ROOT.TLegend(0.6, 0.7, 0.9, 0.9)
    legend.AddEntry(mg.GetListOfGraphs().At(0), "Total Asimov Z", "lp")
    # legend.AddEntry(mg.GetListOfGraphs().At(1), "S_NoWgt (last bin)", "lp")
    # legend.AddEntry(mg.GetListOfGraphs().At(2), "B_NoWgt (last bin)", "lp")
    # legend.Draw()

    c.SaveAs(outfile)
    c.SaveAs(outfile.replace(".pdf", ".root"))
    print(f"Saved binning scan plot to {outfile}")


# ------------------------------------
# Background collection (example usage)
# ------------------------------------
def collect_scores(process_globs, selection, year, category="vbf", region_name="h-peak"):
    """
    Build score, weight and year arrays by concatenating any set of processes.
    - process_globs: mapping or iterable of (process_name, parquet_glob)
    - selection: your modules.selection (needs applyRegionCatCuts)
    - year: any year of the inputs; it only sets Run-2 or Run-3 cuts, so do not mix the two

    Returns (scores, weights, years). `years` is the per-event stage1 `year`
    column (2016.0 = 2016preVFP, 2016.5 = 2016postVFP, 2017.0, 2018.0, ...), or
    None when the inputs carry no such column -- it is only needed by the
    per-year bin guards (see BinGuard / enforce_min_per_year).
    """
    import dask_awkward as dak

    if hasattr(process_globs, "items"):
        items = process_globs.items()
    else:
        try:
            items = dict(process_globs).items()
        except (TypeError, ValueError) as exc:
            raise TypeError(
                "process_globs must be a mapping or iterable of (name, glob) pairs."
            ) from exc

    scores, weights, years = [], [], []
    # do_vbf_filter_study = False
    do_vbf_filter_study = True
    for name, globpath in items:
        print(
            f"Processing {name} from {globpath} (do_vbf_filter_study={do_vbf_filter_study})"
        )
        ev = dak.from_parquet(globpath)
        if "dnn_vbf_score_atanh" not in ev.fields:
            raise KeyError(f"No dnn_vbf_score_atanh in {globpath}: add the DNN score to the compacted "
                           "ntuples, or use --stage2-scores")
        ev = selection.applyRegionCatCuts(
            ev,
            category=category,
            region_name=region_name,
            process=name,
            variation="nominal",
            do_vbf_filter_study=do_vbf_filter_study,
            year=year,
        )
        scores.append(ev["dnn_vbf_score_atanh"].compute().to_numpy())
        weights.append(ev["wgt_nominal"].compute().to_numpy())
        if "year" in ev.fields:
            years.append(ev["year"].compute().to_numpy().astype(float))
        else:
            logger.warning(
                f"No 'year' column in {name}; per-year bin guards are unavailable."
            )
            years.append(None)

    year_arr = (
        None
        if any(y is None for y in years)
        else np.concatenate(years)
    )
    return np.concatenate(scores), np.concatenate(weights), year_arr


BKG_GROUPS = ("DY", "DYVBF", "TT", "ST", "VV", "VVV", "EWK")


def stage1_globs(stage1_output, compacted_dir, years, sample_config):
    """
    (signal, background) {<sample>_<year>: glob} for stage-1 output, with the per-year sample
    names of sample_config (same format as stage-2). A sample not on disk is skipped with a warning;
    a group with no sample at all in a year is an error.
    """
    from modules.sample_config import get_bkg_sig_dicts

    out = ({}, {})
    for year in years:
        bkg, sig, _ = get_bkg_sig_dicts(sample_config, year, bkg_groups=BKG_GROUPS, sig_groups=["VBF"])
        for globs, groups in zip(out, (sig, bkg)):
            for group, samples in groups.items():
                found = 0
                for sample in samples:
                    sample_dir = Path(stage1_output) / year / compacted_dir / sample
                    if next(sample_dir.glob("**/*.parquet"), None) is None:
                        logger.warning(f"{year}: no parquet files for {sample} in {sample_dir}, skipping it")
                        continue
                    # the selection only looks at the start of the name (dy*, dy_VBF_filter*), so the year is safe
                    globs[f"{sample}_{year}"] = f"{sample_dir}/**/*.parquet"
                    found += 1
                if not found:
                    raise FileNotFoundError(f"{year}: no {group} sample ({samples}) under {compacted_dir}")
    return out


# ------------------------------------
# Stage-2 per-event score dumps
# ------------------------------------
SIGNAL_SAMPLE_PREFIXES = ("vbf", "ggh")


def collect_stage2_scores(hist_dir, years=None, region="h-peak", signal_prefixes=SIGNAL_SAMPLE_PREFIXES):
    """
    Read <hist_dir>/<year>/scores/<sample>_scores.parquet written by run_stage2_vbf.py
    --dump_scores. Returns ((sig_score, sig_w, sig_year), (bkg_score, bkg_w, bkg_year),
    years_used); the year arrays hold the index of the year in years_used, for BinGuard.
    Data samples are skipped; samples starting with signal_prefixes are signal.
    """
    import pandas as pd

    hist_dir = Path(hist_dir)
    if not years:
        years = sorted(p.parent.name for p in hist_dir.glob("*/scores"))
    years_used = [y for y in years if (hist_dir / y / "scores").is_dir()]
    if not years_used:
        raise FileNotFoundError(f"No <year>/scores dumps under {hist_dir} for years {years}")
    parts = {"sig": ([], [], []), "bkg": ([], [], [])}
    for iy, year in enumerate(years_used):
        for path in sorted((hist_dir / year / "scores").glob("*_scores.parquet")):
            sample = path.name[: -len("_scores.parquet")]
            if sample.startswith("data"):
                continue
            df = pd.read_parquet(path)
            df = df[df["region"] == region]
            kind = "sig" if sample.lower().startswith(tuple(signal_prefixes)) else "bkg"
            logger.info(f"{year} {sample}: {len(df)} events in {region} -> {kind}")
            parts[kind][0].append(df["score"].to_numpy(float))
            parts[kind][1].append(df["weight"].to_numpy(float))
            parts[kind][2].append(np.full(len(df), float(iy)))
    out = []
    for kind in ("sig", "bkg"):
        if not parts[kind][0]:
            raise ValueError(f"No {kind} events found in {hist_dir} for {region}")
        out.append(tuple(np.concatenate(a) for a in parts[kind]))
    return out[0], out[1], years_used


# ------------------------------------
# Compare two binnings on the same events
# ------------------------------------
def evaluate_binning(edges, sig_score, sig_w, bkg_score, bkg_w):
    """Per-bin S, B, raw counts, Asimov Z and background MC relative stat error."""
    edges = np.asarray(edges, float)
    lo, hi = edges[0], np.nextafter(edges[-1], -np.inf)
    s, b = np.clip(sig_score, lo, hi), np.clip(bkg_score, lo, hi)
    S, _ = np.histogram(s, bins=edges, weights=sig_w)
    B, _ = np.histogram(b, bins=edges, weights=bkg_w)
    B_w2, _ = np.histogram(b, bins=edges, weights=bkg_w ** 2)
    S_n, _ = np.histogram(s, bins=edges)
    B_n, _ = np.histogram(b, bins=edges)
    z2 = z2_asimov(S, B)
    with np.errstate(divide="ignore", invalid="ignore"):
        b_rel = np.where(B > 0, np.sqrt(B_w2) / B, np.inf)
    return {
        "edges": edges, "S": S, "B": B, "S_n": S_n, "B_n": B_n,
        "Z": np.sqrt(np.maximum(z2, 0.0)), "Z_tot": float(np.sqrt(np.sum(z2))),
        "B_rel_stat": b_rel,
    }


def binning_table(name, res):
    lines = [f"## {name}: {len(res['edges']) - 1} bins, total Asimov Z = {res['Z_tot']:.4f}",
             f"#   {'bin':>3} {'low':>8} {'high':>8} {'S':>9} {'B':>11} {'S_raw':>8} {'B_raw':>8} {'B_relstat':>9} {'Z':>6}"]
    for i in range(len(res["S"])):
        lines.append(
            f"#   {i:3d} {res['edges'][i]:8.4f} {res['edges'][i + 1]:8.4f} {res['S'][i]:9.4f} "
            f"{res['B'][i]:11.4f} {res['S_n'][i]:8d} {res['B_n'][i]:8d} {res['B_rel_stat'][i]:9.3f} {res['Z'][i]:6.4f}"
        )
    return lines


def plot_binning_comparison(results, sig_score, sig_w, bkg_score, bkg_w, outfile):
    """Signal/background score shapes with each binning's edges, and per-bin Z per binning."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 8), sharex=True,
                                   gridspec_kw={"height_ratios": [2, 1]})
    fine = np.linspace(min(r["edges"][0] for r in results.values()),
                       max(r["edges"][-1] for r in results.values()), 150)
    ax1.hist(bkg_score, bins=fine, weights=bkg_w, histtype="step", color="tab:gray", label="background")
    ax1.hist(sig_score, bins=fine, weights=sig_w * 1000, histtype="step", color="tab:red", label="signal x1000")
    ax1.set_yscale("log")
    ax1.set_ylabel("weighted events / fine bin")
    styles = {0: ("tab:blue", "--"), 1: ("tab:green", ":")}
    for k, (name, res) in enumerate(results.items()):
        color, ls = styles.get(k, ("k", "-"))
        for e in res["edges"]:
            ax1.axvline(e, color=color, ls=ls, lw=0.8)
        centers = 0.5 * (res["edges"][1:] + res["edges"][:-1])
        ax2.step(res["edges"], np.append(res["Z"], res["Z"][-1]), where="post", color=color, ls=ls,
                 label=f"{name}: {len(res['S'])} bins, Z_tot={res['Z_tot']:.3f}")
        ax2.plot(centers, res["Z"], "o", color=color, ms=3)
    ax1.legend(loc="upper right")
    ax2.set_ylabel("per-bin Asimov Z")
    ax2.set_xlabel("dnn_vbf_score_atanh")
    ax2.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(outfile)
    fig.savefig(str(outfile).replace(".pdf", ".png"))
    plt.close(fig)
    logger.info(f"Saved binning comparison plot to {outfile}")


def load_current_edges(path):
    """Edges of a binning YAML: a single entry (stage-2 copy, old flat file) or the config's default."""
    with open(path) as f:
        cfg = yaml.safe_load(f)
    entry = cfg if "edges" in cfg else cfg["default"]
    return np.asarray(entry["edges"], float)


def stage2_binning_copy(hist_dir, years):
    """The dnn_binning.yaml stage-2 wrote next to the histograms of the first year found, or None."""
    for year in years:
        path = Path(hist_dir) / year / "dnn_binning.yaml"
        if path.is_file():
            return path
    return None


def update_config_entry(edges, model_label, jj_region, metadata,
                        config_path=DNN_BINNING_YAML, last_edge_overhead=LAST_EDGE_OVERHEAD, ndigits=6):
    """
    Set models[model_label][jj_region] in the binning config, leaving every other entry
    untouched. Serialised with a lock file and written via a temporary file + rename, so
    concurrent scans or a crash cannot leave a half-written or clobbered config.
    """
    import fcntl
    import os

    edges = np.asarray(edges, dtype=float).copy()
    raw_last_edge = float(edges[-1])
    edges[-1] = raw_last_edge + last_edge_overhead
    entry = {
        "n_bins": len(edges) - 1,
        "edges": [round(float(e), ndigits) for e in edges],
        "metadata": {
            "generated_by": str(Path(__file__).resolve().relative_to(REPO_ROOT)),
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "score": "dnn_vbf_score_atanh",
            "last_edge_overhead": last_edge_overhead,
            "last_edge_before_overhead": round(raw_last_edge, ndigits),
            **(metadata or {}),
        },
    }
    config_path = Path(config_path)
    import hashlib
    import tempfile
    # lock outside the repo, so it never shows up next to the config; stable name across processes
    config_id = hashlib.md5(str(config_path.resolve()).encode()).hexdigest()[:12]
    lock_path = Path(tempfile.gettempdir()) / f"dnn_binning_{config_id}.lock"
    with open(lock_path, "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with open(config_path) as f:
            cfg = yaml.safe_load(f) or {}
        if "edges" in cfg:  # pre-model-keyed format: the whole file was the default entry
            cfg = {"default": cfg}
        cfg.setdefault("models", {}).setdefault(model_label, {})[jj_region] = entry
        tmp = config_path.with_suffix(".yaml.tmp")
        with open(tmp, "w") as f:
            f.write(
                "# VBF DNN-score (dnn_vbf_score_atanh) bin edges, read by modules/selection.py.\n"
                "# models.<DNN model label>.<jj region> (jj region 'all' included): the binning stage-2 uses,\n"
                "# written by MVA_training/VBF_run3/scan_bins_for_dnn.py --write-config. default: only used with\n"
                "# --allow_default_dnn_binning and as selection.binning for legacy Run 2 scripts.\n"
                "# Each last edge includes the overhead in its metadata. Scan reports are under\n"
                "# validation/dnn_binning_scan/ (see each entry's metadata.report).\n"
            )
            yaml.safe_dump(cfg, f, sort_keys=False, default_flow_style=None, width=120)
        os.replace(tmp, config_path)
    logger.info(f"Updated {config_path}: models/{model_label}/{jj_region} ({entry['n_bins']} bins)")
    return config_path


# -----------------------
# Command line interface
# -----------------------
# Previously used inputs, kept for reference -- pass any of them with
# --stage1-path / --compacted-tag instead of editing this file:
#   stage1_path: .../Run2_NanoV12_forVBFChannel_Apr29_2026_jetUnc
#   compacted_tag: May08_2026_FixDimuonMass
DEFAULT_STAGE1_PATH = "/work/projects/hmm/yun79/hmm_ntuples/copperheadV1clean/Run2_NanoV15_forVBFChannel_July06_2026_jetUncRedo"
DEFAULT_COMPACTED_TAG = "Jul24_2026_dnnCompact_test_FixDimuonMass"
DEFAULT_YEAR = "*"


def parse_args(argv=None):
    """Parse the inputs that select which events the scan runs over."""
    parser = argparse.ArgumentParser(
        description="Scan DNN score binnings for the best total Asimov Z and compare with the current binning.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--stage2-scores", default=None,
                        help="stage-2 histogram dir holding <year>/scores/*_scores.parquet (from --dump_scores)")
    parser.add_argument("--years", default="", help="comma-separated years for --stage2-scores (default: all found)")
    parser.add_argument("--region", default="h-peak", help="mass region the scan uses")
    parser.add_argument("--signal", default="vbf,ggh",
                        help="comma-separated sample-name prefixes counted as signal (--stage2-scores)")
    parser.add_argument("--stage1-path", default=DEFAULT_STAGE1_PATH,
                        help="legacy input: base stage1 ntuple directory (holds stage1_output/<year>/...).")
    parser.add_argument("--compacted-tag", default=DEFAULT_COMPACTED_TAG,
                        help="legacy input: tag of the compacted_<tag> directory with the DNN scores; '' = compacted/.")
    parser.add_argument("--sample-config", default=str(REPO_ROOT / "configs" / "samples" / "samples_DY105.yaml"),
                        help="legacy input: per-year sample names (Run 2 and Run 3), same format as stage-2")
    parser.add_argument("--year", default=DEFAULT_YEAR, help="legacy input: year subdirectory to glob; '*' = all.")
    parser.add_argument("--output-dir", default=None,
                        help="where scan plots/reports go (default validation/dnn_binning_scan/<input name>)")
    parser.add_argument("--compare-binning", default=None,
                        help="binning YAML to compare with (default: the dnn_binning.yaml stage-2 wrote "
                             f"next to the scanned histograms, else the default entry of {DNN_BINNING_YAML})")
    parser.add_argument("--write-config", default=False, action=argparse.BooleanOptionalAction,
                        help=f"store the scanned binning as models.<model label>.<jj region> in {DNN_BINNING_YAML}")
    parser.add_argument("--model-label", default=None,
                        help="DNN model label for --write-config (default: from the stage-2 binning copy)")
    parser.add_argument("--jj-region", default=None,
                        help="jj region for --write-config (default: from the stage-2 binning copy)")
    parser.add_argument("--max-nbins", type=int, default=70, help="largest fine-bin count scanned")
    parser.add_argument("--frac-tol", type=float, default=0.01, help="allowed local Z^2 loss per merge")
    parser.add_argument("--min-total-events-per-bin", type=float, default=15,
                        help="minimum raw (unweighted) S+B per bin")
    parser.add_argument("--min-signal-per-bin", type=float, default=0.05, help="minimum weighted S per bin")
    parser.add_argument(
        "--enforce-min-per-year",
        dest="enforce_min_per_year",
        default=False,
        action=argparse.BooleanOptionalAction,
        help=(
            "Require the per-bin minima to be met by every data-taking year "
            "separately instead of by the years summed together."
        ),
    )
    parser.add_argument(
        "--min-background-per-bin",
        dest="min_background_per_bin",
        type=float,
        default=0.05,
        help=(
            "Minimum weighted background yield per bin. The raw-count guard is "
            "dominated by signal MC, so without this the high-score bins can end "
            "up with (nearly) no background; 0.0 still rejects negative yields."
        ),
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()

    if args.stage2_scores:
        input_name = Path(args.stage2_scores.rstrip("/")).name
        years = [y for y in args.years.split(",") if y]
        (sig_score, sig_w, sig_years), (bkg_score, bkg_w, bkg_years), years_used = collect_stage2_scores(
            args.stage2_scores, years, region=args.region,
            signal_prefixes=tuple(x.lower() for x in args.signal.split(",") if x),
        )
        input_desc = {"stage2_scores": args.stage2_scores, "years": years_used, "region": args.region,
                      "signal": args.signal}
    else:
        from modules import selection
        from modules.classify_year import is_run2
        from distributed import Client

        stage1_path, compacted_tag, year = args.stage1_path, args.compacted_tag, args.year
        # Run 2 and Run 3 both work, but not mixed (--year may be a glob): their b-jet veto and DY cut differ
        found_years = sorted(p.name for p in Path(stage1_path, "stage1_output").glob(year) if p.is_dir())
        runs = {"Run 2" if is_run2(y) else "Run 3" for y in found_years}
        if len(runs) != 1:
            raise ValueError(f"--year {year!r} must match years of one run (Run 2 or Run 3), found: {found_years}")
        logger.info(f"Applying {runs.pop()} selection to years {found_years}")
        cut_year = found_years[0]
        compacted_dir = f"compacted_{compacted_tag}" if compacted_tag else "compacted"
        input_name = f"stage1_{Path(stage1_path).name}_{compacted_tag or 'compacted'}"
        client = Client(n_workers=64, threads_per_worker=1, processes=True, memory_limit="2 GiB")
        print("Local scale Client created")
        sig_globs, bkg_globs = stage1_globs(
            f"{stage1_path}/stage1_output", compacted_dir, found_years, args.sample_config)
        sig_score, sig_w, sig_years = collect_scores(sig_globs, selection, cut_year)
        bkg_score, bkg_w, bkg_years = collect_scores(bkg_globs, selection, cut_year)
        input_desc = {"stage1_path": stage1_path, "compacted_tag": compacted_tag,
                      "sample_config": args.sample_config}

    output_dir = Path(args.output_dir) if args.output_dir else REPO_ROOT / "validation" / "dnn_binning_scan" / input_name
    output_dir.mkdir(parents=True, exist_ok=True)

    enforce_min_per_year = args.enforce_min_per_year
    if enforce_min_per_year and (sig_years is None or bkg_years is None):
        raise ValueError("--enforce-min-per-year needs per-event years in the inputs.")

    score_min = float(min(sig_score.min(), bkg_score.min()))
    score_upper = float(max(sig_score.max(), bkg_score.max()))
    print(f"Signal events: {len(sig_score)} (sum w = {sig_w.sum():.4f}); "
          f"background events: {len(bkg_score)} (sum w = {bkg_w.sum():.2f})")
    print(f"Derived dnn_vbf_score_atanh range: [{score_min:.6f}, {score_upper:.6f}]")

    frac_tol = args.frac_tol
    max_nbins = args.max_nbins
    min_total_events_per_bin = args.min_total_events_per_bin
    min_signal_per_bin = args.min_signal_per_bin
    min_background_per_bin = args.min_background_per_bin

    nb, edges, S_NoWgt_bins, S_bins, B_NoWgt_bins, B_bins, Z_bins, Ztot = (
        scan_nbins_for_best_edges(
            sig_score,
            bkg_score,
            sig_w,
            bkg_w,
            nbins_list=range(3, max_nbins + 1),
            score_min=score_min,
            score_max=score_upper,
            min_total_events_per_bin=min_total_events_per_bin,
            min_signal_per_bin=min_signal_per_bin,
            min_background_per_bin=min_background_per_bin,
            clamp_edges=True,
            frac_tol=frac_tol,
            output_dir=output_dir,
            sig_years=sig_years,
            bkg_years=bkg_years,
            enforce_min_per_year=enforce_min_per_year,
        )
    )
    print(f"Best nbins = {nb}, total Asimov Z = {Ztot:.3f}")

    report_lines = format_binning_report(
        nb, edges, S_bins, S_NoWgt_bins, B_bins, B_NoWgt_bins, Z_bins, Ztot
    )
    txt_path = output_dir / f"best_binning_{max_nbins}bins_{str(frac_tol).replace('.', 'p')}.txt"
    with open(txt_path, "w") as f:
        f.write("\n".join(report_lines) + "\n")
    logger.info(f"Saved best binning to {txt_path}")

    metadata = {
        "best_nbins_from_scan": int(nb),
        "max_nbins_scanned": max_nbins,
        "total_asimov_Z": round(float(Ztot), 4),
        "frac_tol": frac_tol,
        "min_total_events_per_bin": min_total_events_per_bin,
        "min_signal_per_bin": min_signal_per_bin,
        "min_background_per_bin": min_background_per_bin,
        "enforce_min_per_year": enforce_min_per_year,
        "score_min": round(score_min, 6),
        "score_max": round(score_upper, 6),
        **input_desc,
    }
    # scanned binning in the downstream format, for review before adopting it
    save_edges_to_yaml(edges, output_path=output_dir / "dnn_binning_scanned.yaml",
                       metadata=metadata, report_lines=report_lines)

    # ---- compare with the binning currently in use, on the same events ----
    copy_path = stage2_binning_copy(args.stage2_scores, years_used) if args.stage2_scores else None
    compare_path = args.compare_binning or copy_path or DNN_BINNING_YAML
    current_edges = load_current_edges(compare_path)
    scanned_padded = np.asarray(edges, float).copy()
    scanned_padded[-1] += LAST_EDGE_OVERHEAD
    results = {
        "current": evaluate_binning(current_edges, sig_score, sig_w, bkg_score, bkg_w),
        "scanned": evaluate_binning(scanned_padded, sig_score, sig_w, bkg_score, bkg_w),
    }
    cur, new = results["current"], results["scanned"]
    gain = 100.0 * (new["Z_tot"] / cur["Z_tot"] - 1.0) if cur["Z_tot"] > 0 else float("nan")
    summary = [
        f"# DNN binning comparison on {input_name}, region {args.region}",
        f"# current: {compare_path}",
        f"# signal events {len(sig_score)} (sum w {sig_w.sum():.4f}), background events {len(bkg_score)} (sum w {bkg_w.sum():.2f})",
        f"# total Asimov Z: current {cur['Z_tot']:.4f} ({len(cur['S'])} bins) -> scanned {new['Z_tot']:.4f} ({len(new['S'])} bins), {gain:+.1f}%",
        "# Asimov Z here has no systematics and no MC-stat uncertainty; check B_relstat in the",
        "# highest-score bins, where background MC statistics limit the actual fit.",
        "",
    ] + binning_table("current", cur) + [""] + binning_table("scanned", new)
    cmp_path = output_dir / "binning_comparison.txt"
    with open(cmp_path, "w") as f:
        f.write("\n".join(summary) + "\n")
    print("\n".join(summary[:4]))
    print(f"Comparison written to {cmp_path}")
    plot_binning_comparison(results, sig_score, sig_w, bkg_score, bkg_w, output_dir / "binning_comparison.pdf")

    if args.write_config:
        copy_info = {}
        if copy_path:
            with open(copy_path) as f:
                copy_info = yaml.safe_load(f) or {}
        model_label = args.model_label or copy_info.get("model_label")
        jj_region = args.jj_region or copy_info.get("jj_eta_region")
        if not model_label or not jj_region:
            raise SystemExit("--write-config needs --model-label and --jj-region (not found in the stage-2 binning copy)")
        for name, given, seen in (("model label", args.model_label, copy_info.get("model_label")),
                                  ("jj region", args.jj_region, copy_info.get("jj_eta_region"))):
            if given and seen and given != seen:
                raise SystemExit(f"--{name.replace(' ', '-')} {given} disagrees with the stage-2 run ({seen})")
        update_config_entry(edges, model_label, jj_region,
                            {**metadata, "report": str(cmp_path.relative_to(REPO_ROOT))})
