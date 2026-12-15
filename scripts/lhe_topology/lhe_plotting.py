"""PyROOT plotting for the LHE ggH/VBF topology study (used by lhe_topology.py).

1D: ggH/VBF overlay with stat. errors and a VBF/ggH ratio panel, as unit-area shapes ("norm") and
as sigma x B per bin in fb ("xsec"). 2D: per-sample unit-area maps on a common z range plus the
normalised difference VBF - ggH. ROC overlays per study. PDF + PNG for everything.
Sample-comparison mode (overlay(compare=True)): N samples, ratio panel = each / reference, linear.
"""

import os
import sys

import ROOT

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from modules.root_2dColorProfile import set_gradient_style  # noqa: E402

ROOT.gROOT.SetBatch(True)
ROOT.gStyle.SetOptStat(0)
ROOT.gStyle.SetOptTitle(0)
ROOT.gErrorIgnoreLevel = ROOT.kWarning
set_gradient_style()
ROOT.TGaxis.SetExponentOffset(-0.07, -0.03, "y")  # keep the y-axis "x10^n" clear of the CMS label

RATIO_RANGE = (0.02, 50.0)  # log-scale VBF/ggH ratio panel
LEVEL_TAG = "LHE"  # top-right plot label; lhe_topology.py sets "GEN" for level: gen


def _color(hexstr):
    return ROOT.TColor.GetColor(hexstr)


def fold_flow(h):
    """Copy of h with under/overflow added to the edge bins (so shapes and ROCs see every event)."""
    h = h.Clone(h.GetName() + "_fold")
    h.SetDirectory(0)
    n = h.GetNbinsX()
    for src, dst in ((0, 1), (n + 1, n)):
        c, e = h.GetBinContent(src), h.GetBinError(src)
        h.SetBinContent(dst, h.GetBinContent(dst) + c)
        h.SetBinError(dst, (h.GetBinError(dst) ** 2 + e**2) ** 0.5)
        h.SetBinContent(src, 0)
        h.SetBinError(src, 0)
    return h


def _header(pad, extra_lines, left=0.16, top=0.87):
    # label size scales with the usable pad width so the two top labels never overlap
    width = 1 - left - pad.GetRightMargin()
    lat = ROOT.TLatex()
    lat.SetNDC()
    lat.SetTextFont(42)
    lat.SetTextSize(0.045 * min(1.0, width / 0.79))
    lat.DrawLatex(left, 0.935, "#bf{CMS} #it{Simulation Private Work}")
    lat.SetTextSize(0.036 * min(1.0, width / 0.79))
    lat.SetTextAlign(31)
    lat.DrawLatex(1 - pad.GetRightMargin(), 0.935, f"{LEVEL_TAG}, 13.6 TeV")
    lat.SetTextAlign(11)
    lat.SetTextSize(0.034)
    for i, line in enumerate(extra_lines):
        lat.DrawLatex(left + 0.03, top - 0.045 * i, line)
    return lat


def _apply_bin_labels(h, labels):
    if labels:
        for i, lab in enumerate(labels[: h.GetNbinsX()]):
            h.GetXaxis().SetBinLabel(i + 1, lab)


def _auto_ratio_range(ratios):
    """Linear ratio-panel range from points with < 30% relative error (low-stat tails would set it), within [0, 3]."""
    vals = [r.GetBinContent(i) for r in ratios for i in range(1, r.GetNbinsX() + 1)
            if r.GetBinContent(i) > 0 and r.GetBinError(i) < 0.3 * r.GetBinContent(i)]
    lo, hi = (min(vals + [0.8]), max(vals + [1.2])) if vals else (0.5, 1.5)
    pad = 0.1 * (hi - lo)
    return max(0.0, lo - pad), min(3.0, hi + pad)


def overlay(hists, samples, var, outbase, mode, extra_lines, metrics_line=None, compare=False, ratio_range=None):
    """hists: {sample: TH1 (already folded/rebinned)}; samples: sample config dict (legend, color).
    mode: "norm" (unit area) or "xsec" (fb per bin, as filled).
    compare: first sample is the reference; ratio panel = every other sample / reference, linear
    (ratio_range [lo, hi], or automatic if None). Otherwise: last / first on a log scale (VBF/ggH)."""
    names = list(hists)
    hs = {}
    for n in names:
        h = hists[n].Clone(f"{hists[n].GetName()}_{mode}_draw")
        h.SetDirectory(0)
        integ = h.Integral()
        if mode == "norm" and integ != 0:
            h.Scale(1.0 / integ)
        c = _color(samples[n]["color"])
        h.SetLineColor(c)
        h.SetMarkerColor(c)
        h.SetLineWidth(3)
        if compare and n != names[0]:
            h.SetLineStyle(7)  # dashed, so a sample identical to the reference stays visible
        h.SetMarkerSize(0)
        hs[n] = h

    canv = ROOT.TCanvas("c_" + outbase.replace("/", "_"), "", 800, 850)
    top = ROOT.TPad("top", "", 0, 0.3, 1, 1)
    bot = ROOT.TPad("bot", "", 0, 0, 1, 0.3)
    top.SetBottomMargin(0.02)
    top.SetLeftMargin(0.16)
    top.SetRightMargin(0.05)
    top.SetTopMargin(0.08)
    bot.SetTopMargin(0.03)
    bot.SetBottomMargin(0.36)
    bot.SetLeftMargin(0.16)
    bot.SetRightMargin(0.05)
    top.Draw()
    bot.Draw()

    top.cd()
    logy = var.get("logy", False)
    top.SetLogy(logy)
    vals = [h.GetBinContent(i) for h in hs.values() for i in range(1, h.GetNbinsX() + 1)]
    pos = [v for v in vals if v > 0]
    ymax = max(vals) if vals else 1.0
    if logy and pos:
        ymin = max(min(pos) * 0.5, ymax * 1e-6)
        ymax_draw = ymax * 300
    else:
        ymin = min(0.0, 1.2 * min(vals)) if vals else 0.0  # NLO net-negative bins stay visible
        ymax_draw = ymax * (1.6 if var.get("ymin0") else 1.45)
    first = True
    for n in names:
        h = hs[n]
        h.SetMinimum(ymin)
        h.SetMaximum(ymax_draw if ymax_draw > 0 else 1.0)
        h.GetXaxis().SetLabelSize(0)
        h.GetYaxis().SetTitle("Fraction of events" if mode == "norm" else "#sigma #times B per bin [fb]")
        h.GetYaxis().SetTitleSize(0.055)
        h.GetYaxis().SetTitleOffset(1.25)
        h.GetYaxis().SetLabelSize(0.045)
        _apply_bin_labels(h, var.get("bin_labels"))
        h.Draw("HIST E" if first else "HIST E SAME")
        first = False
    leg = ROOT.TLegend(0.60, 0.88 - 0.06 * max(3, len(names)), 0.93, 0.88)
    leg.SetBorderSize(0)
    leg.SetFillStyle(0)
    leg.SetTextSize(0.038)
    for i, n in enumerate(names):
        leg.AddEntry(hs[n], samples[n]["legend"] + (" (ref.)" if compare and i == 0 else ""), "l")
    leg.Draw()
    lines = list(extra_lines) + ([metrics_line] if metrics_line else [])
    lat = _header(top, lines)

    bot.cd()
    ref = names[0]
    num = names[1:] if compare else [names[-1]]
    ratios = []
    for n in num:
        r = hs[n].Clone(f"ratio_{n}")
        r.SetDirectory(0)
        if hs[ref].Integral() > 0:
            r.Divide(hs[ref])
        col = hs[n].GetLineColor() if compare else ROOT.kBlack
        r.SetLineColor(col)
        r.SetMarkerColor(col)
        r.SetMarkerStyle(20)
        r.SetMarkerSize(0.8)
        r.SetLineWidth(1 if not compare else 2)
        ratios.append(r)
    if compare:
        bot.SetLogy(False)
        rlo, rhi = ratio_range if ratio_range else _auto_ratio_range(ratios)
        ytitle = "Ratio to ref."
    else:
        bot.SetLogy(True)
        rlo, rhi = RATIO_RANGE
        ytitle = f"{names[-1]} / {ref}"
    r = ratios[0]
    r.SetMinimum(rlo)
    r.SetMaximum(rhi)
    r.GetYaxis().SetTitle(ytitle)
    r.GetYaxis().SetNdivisions(505)
    r.GetYaxis().SetTitleSize(0.12)
    r.GetYaxis().SetTitleOffset(0.55)
    r.GetYaxis().SetLabelSize(0.10)
    r.GetXaxis().SetTitle(var["xlabel"])
    r.GetXaxis().SetTitleSize(0.14)
    r.GetXaxis().SetTitleOffset(1.05)
    r.GetXaxis().SetLabelSize(0.11)
    r.GetXaxis().SetLabelOffset(0.02)
    _apply_bin_labels(r, var.get("bin_labels"))
    r.Draw("E1")
    for rr in ratios[1:]:
        rr.Draw("E1 SAME")
    line = ROOT.TLine(r.GetXaxis().GetXmin(), 1.0, r.GetXaxis().GetXmax(), 1.0)
    line.SetLineStyle(2)
    line.Draw()

    os.makedirs(os.path.dirname(outbase), exist_ok=True)
    for ext in ("pdf", "png"):
        canv.SaveAs(f"{outbase}.{ext}")
    del lat
    canv.Close()


def hist2d(hists, samples, xvar, yvar, outbase, extra_lines):
    """Unit-area 2D maps per sample on a common z range, plus VBF - ggH (normalised)."""
    names = list(hists)
    hs = {}
    for n in names:
        h = hists[n].Clone(hists[n].GetName() + "_draw")
        h.SetDirectory(0)
        if h.Integral() > 0:
            h.Scale(1.0 / h.Integral())
        hs[n] = h
    zmax = max(h.GetMaximum() for h in hs.values()) or 1.0
    os.makedirs(os.path.dirname(outbase), exist_ok=True)

    def _frame(h, ztitle):
        h.GetXaxis().SetTitle(xvar["xlabel"])
        h.GetYaxis().SetTitle(yvar["xlabel"])
        h.GetZaxis().SetTitle(ztitle)
        h.GetXaxis().SetTitleSize(0.045)
        h.GetYaxis().SetTitleSize(0.045)
        h.GetYaxis().SetTitleOffset(1.4)
        h.GetZaxis().SetTitleOffset(1.5)

    for n in names:
        canv = ROOT.TCanvas(f"c2_{n}_{outbase.replace('/', '_')}", "", 850, 750)
        canv.SetLeftMargin(0.15)
        canv.SetRightMargin(0.19)
        canv.SetTopMargin(0.08)
        canv.SetLogz(True)
        h = hs[n]
        _frame(h, "Fraction of events")
        h.SetMinimum(zmax * 1e-5)
        h.SetMaximum(zmax)
        h.Draw("COLZ")
        lat = _header(canv, [samples[n]["legend"]] + list(extra_lines), left=0.15)
        for ext in ("pdf", "png"):
            canv.SaveAs(f"{outbase}_{n}.{ext}")
        del lat
        canv.Close()

    if len(names) == 2:
        d = hs[names[1]].Clone("diff")
        d.SetDirectory(0)
        d.Add(hs[names[0]], -1)
        dm = max(abs(d.GetMaximum()), abs(d.GetMinimum())) or 1.0
        canv = ROOT.TCanvas(f"c2d_{outbase.replace('/', '_')}", "", 850, 750)
        canv.SetLeftMargin(0.15)
        canv.SetRightMargin(0.19)
        canv.SetTopMargin(0.08)
        ROOT.gStyle.SetPalette(ROOT.kLightTemperature)  # diverging, for a signed difference only
        _frame(d, f"{names[1]} - {names[0]} (unit area)")
        d.SetMinimum(-dm)
        d.SetMaximum(dm)
        d.Draw("COLZ")
        lat = _header(canv, list(extra_lines), left=0.15)
        for ext in ("pdf", "png"):
            canv.SaveAs(f"{outbase}_diff.{ext}")
        del lat
        canv.Close()
        set_gradient_style()


def roc_overlay(curves, outbase, extra_lines, sig="VBF", bkg="ggH"):
    """curves: list of (label, eff_s array, eff_b array, auc). Plots ggH rejection vs VBF efficiency."""
    palette = ["#e42536", "#5790fc", "#f89c20", "#964a8b", "#9c9ca1", "#7a21dd", "#000000", "#b9ac70", "#3f90da", "#92dadd"]
    # legend and labels live in a right-hand margin so they never cover the curves
    canv = ROOT.TCanvas("croc_" + outbase.replace("/", "_"), "", 1250, 800)
    canv.SetLeftMargin(0.09)
    canv.SetRightMargin(0.40)
    canv.SetTopMargin(0.08)
    frame = canv.DrawFrame(0, 0, 1, 1.05)
    frame.GetXaxis().SetTitle(f"{sig} efficiency")
    frame.GetYaxis().SetTitle(f"{bkg} rejection (1 - efficiency)")
    frame.GetYaxis().SetTitleOffset(0.95)
    diag = ROOT.TLine(0, 1, 1, 0)
    diag.SetLineStyle(3)
    diag.Draw()
    leg = ROOT.TLegend(0.61, 0.10, 0.99, 0.10 + 0.045 * len(curves))
    leg.SetBorderSize(0)
    leg.SetFillStyle(0)
    leg.SetTextSize(0.03)
    keep = []
    for i, (label, es, eb, a) in enumerate(curves):
        g = ROOT.TGraph(len(es))
        for k, (x, y) in enumerate(zip(es, eb)):
            g.SetPoint(k, float(x), float(1 - y))
        g.SetLineColor(_color(palette[i % len(palette)]))
        g.SetLineWidth(3)
        g.SetLineStyle(1 if i < len(palette) else 2)
        g.Draw("L SAME")
        leg.AddEntry(g, f"{label} (AUC {a:.3f})", "l")
        keep.append(g)
    leg.Draw()
    lat = _header(canv, [], left=0.09)
    lat.SetTextSize(0.026)
    for i, line in enumerate(extra_lines):
        lat.DrawLatex(0.615, 0.86 - 0.045 * i, line)
    os.makedirs(os.path.dirname(outbase), exist_ok=True)
    for ext in ("pdf", "png"):
        canv.SaveAs(f"{outbase}.{ext}")
    del lat, keep
    canv.Close()
