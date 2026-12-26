"""Binned discrimination metrics for the LHE ggH/VBF topology study (used by lhe_topology.py).

Everything works on histogram bin contents (never on per-event arrays):
  - shape separation <S^2> = 1/2 sum (p_s - p_b)^2 / (p_s + p_b) and the KS distance;
  - one-sided threshold ROC (x > c or x < c, the better direction is reported);
  - likelihood-ratio-ordered ROC: bins ordered by p_s/p_b measured on the TRAIN half, efficiencies
    evaluated on the independent TEST half (optimal for non-monotonic variables, unbiased);
  - operating points: ggH rejection at fixed VBF efficiency, best one-sided cut (Youden J and
    eps_s/sqrt(eps_b)), AUC uncertainty (Hanley-McNeil with effective event counts);
  - sample-comparison mode (`reference:` in the config): shape chi2/ndf, p-value and KS vs the reference.
Negative-weight bins (aMC@NLO) are clipped to zero after summing (not in the comparison chi2).
"""

import numpy as np


def neg_fraction(h):
    """Net-negative bin content / net-positive bin content (flow folded): size of the clipping below."""
    n = h.GetNbinsX()
    c = np.array([h.GetBinContent(i) for i in range(n + 2)])
    c[1] += c[0]
    c[n] += c[n + 1]
    c = c[1 : n + 1]
    pos = c[c > 0].sum()
    return float(-c[c < 0].sum() / pos) if pos > 0 else 1.0


def hist_arrays(h):
    """(contents, sumw2) of a TH1 with under/overflow folded into the edge bins, negatives clipped."""
    n = h.GetNbinsX()
    c = np.array([h.GetBinContent(i) for i in range(n + 2)])
    e2 = np.array([h.GetBinError(i) ** 2 for i in range(n + 2)])
    c[1] += c[0]
    c[n] += c[n + 1]
    e2[1] += e2[0]
    e2[n] += e2[n + 1]
    return np.clip(c[1 : n + 1], 0.0, None), e2[1 : n + 1]


def n_eff(c, e2):
    s2 = e2.sum()
    return c.sum() ** 2 / s2 if s2 > 0 else 0.0


def _norm(c):
    t = c.sum()
    return c / t if t > 0 else c


def separation(s, b):
    ps, pb = _norm(s), _norm(b)
    d = ps + pb
    m = d > 0
    return 0.5 * float(np.sum((ps[m] - pb[m]) ** 2 / d[m]))


def ks_distance(s, b):
    return float(np.max(np.abs(np.cumsum(_norm(s)) - np.cumsum(_norm(b)))))


def roc_from_order(s, b, order):
    """Efficiencies when accepting bins in `order` (most signal-like first); starts at (0, 0)."""
    es = np.concatenate([[0.0], np.cumsum(_norm(s)[order])])
    eb = np.concatenate([[0.0], np.cumsum(_norm(b)[order])])
    return es, eb


def auc(es, eb):
    """P(score_VBF > score_ggH): area under eps_s(eps_b), linear within a bin (= random tie-break)."""
    return float(np.trapz(es, eb))


def auc_error(a, n_s, n_b):
    if n_s <= 1 or n_b <= 1:
        return float("nan")
    q1, q2 = a / (2 - a), 2 * a * a / (1 + a)
    v = (a * (1 - a) + (n_s - 1) * (q1 - a * a) + (n_b - 1) * (q2 - a * a)) / (n_s * n_b)
    return float(np.sqrt(max(v, 0.0)))


def lr_order(s_train, b_train):
    """Bin order by decreasing signal/background density ratio measured on the training half."""
    ps, pb = _norm(s_train), _norm(b_train)
    eps = 1e-12
    r = (ps + eps) / (pb + eps)
    r[(ps == 0) & (pb == 0)] = 1.0  # empty in training: neutral
    return np.argsort(-r, kind="stable")


def rejection_at(es, eb, target):
    """ggH rejection 1 - eps_b at VBF efficiency `target` (linear interpolation on the ROC)."""
    if es[-1] < target:
        return float("nan")
    return float(1.0 - np.interp(target, es, eb))


def threshold_scan(s, b, edges):
    """Best one-sided cut. Returns dict with direction, cut value, J, eps_s/sqrt(eps_b) optimum, AUC."""
    ps, pb = _norm(s), _norm(b)
    out = {}
    for direction, order in (("x>c", np.arange(len(s))[::-1]), ("x<c", np.arange(len(s)))):
        es, eb = roc_from_order(ps, pb, order)
        a = auc(es, eb)
        # cut position after accepting k bins
        cuts = edges[::-1] if direction == "x>c" else edges
        j = es - eb
        k = int(np.argmax(j))
        with np.errstate(divide="ignore", invalid="ignore"):
            z = np.where(eb > 0, es / np.sqrt(eb), 0.0)
        kz = int(np.argmax(np.where(es >= 0.05, z, 0.0)))
        out[direction] = dict(auc=a, J=float(j[k]), cut_J=float(cuts[k]), eff_s_J=float(es[k]), eff_b_J=float(eb[k]),
                              z=float(z[kz]), cut_z=float(cuts[kz]), eff_s_z=float(es[kz]), eff_b_z=float(eb[kz]))
    best = max(out, key=lambda d: out[d]["auc"])
    res = dict(out[best])
    res["direction"] = best
    return res


def evaluate(h_s_tr, h_b_tr, h_s_te, h_b_te, edges=None):
    """All metrics for one variable from TRAIN/TEST signal/background histograms (same binning)."""
    s_tr, s_tr_e2 = hist_arrays(h_s_tr)
    b_tr, b_tr_e2 = hist_arrays(h_b_tr)
    s_te, s_te_e2 = hist_arrays(h_s_te)
    b_te, b_te_e2 = hist_arrays(h_b_te)
    if min(s_tr.sum(), b_tr.sum(), s_te.sum(), b_te.sum()) <= 0:
        return None
    s_all, b_all = s_tr + s_te, b_tr + b_te
    order = lr_order(s_tr, b_tr)
    es, eb = roc_from_order(s_te, b_te, order)
    es_tr, eb_tr = roc_from_order(s_tr, b_tr, order)
    a = auc(es, eb)
    n_s, n_b = n_eff(s_te, s_te_e2), n_eff(b_te, b_te_e2)
    res = dict(
        separation=separation(s_all, b_all),
        ks=ks_distance(s_all, b_all),
        auc_lr=a,
        auc_lr_err=auc_error(a, n_s, n_b),
        auc_lr_train=auc(es_tr, eb_tr),
        rej_at_eff30=rejection_at(es, eb, 0.3),
        rej_at_eff50=rejection_at(es, eb, 0.5),
        rej_at_eff80=rejection_at(es, eb, 0.8),
        n_eff_sig_test=n_s,
        n_eff_bkg_test=n_b,
        neg_clip_frac=max(neg_fraction(h) for h in (h_s_tr, h_b_tr, h_s_te, h_b_te)),
        roc=(es, eb),
    )
    if edges is not None:
        res["cut"] = threshold_scan(s_all, b_all, edges)
        res["auc_cut"] = res["cut"]["auc"]
    return res


def shape_compare(h, h_ref):
    """Unit-area shape agreement of h with h_ref (same binning, flow folded): chi2 over bins with
    sigma from sum w^2 (normalisation uncertainty neglected), its p-value, KS distance (negatives clipped)."""
    from scipy.stats import chi2 as chi2_dist

    def folded(x):
        n = x.GetNbinsX()
        c = np.array([x.GetBinContent(i) for i in range(n + 2)])
        e2 = np.array([x.GetBinError(i) ** 2 for i in range(n + 2)])
        c[1] += c[0]
        c[n] += c[n + 1]
        e2[1] += e2[0]
        e2[n] += e2[n + 1]
        return c[1 : n + 1], e2[1 : n + 1]

    c, e2 = folded(h)
    r, r2 = folded(h_ref)
    if c.sum() <= 0 or r.sum() <= 0:
        return None
    p, pr = c / c.sum(), r / r.sum()
    v = e2 / c.sum() ** 2 + r2 / r.sum() ** 2
    m = v > 0
    chi2 = float(np.sum((p[m] - pr[m]) ** 2 / v[m]))
    ndf = int(m.sum()) - 1
    return dict(chi2=chi2, ndf=ndf, chi2_ndf=chi2 / ndf if ndf > 0 else float("nan"),
                p_value=float(chi2_dist.sf(chi2, ndf)) if ndf > 0 else float("nan"),
                ks=ks_distance(hist_arrays(h)[0], hist_arrays(h_ref)[0]),
                neg_clip_frac=max(neg_fraction(h), neg_fraction(h_ref)))
