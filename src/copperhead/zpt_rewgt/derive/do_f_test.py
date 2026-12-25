import array
import logging
import os
from collections import defaultdict

import ROOT
import poly_utils
from bin_definitions import define_custom_binning, poly_fit_ranges
from cli.common_argparser import build_common_parser
from modules.utils import logger
from modules.GoF_utils import get_fStats_n_pVal
from omegaconf import OmegaConf
from scipy.stats import f

# Argument parsing
parser = build_common_parser()
parser.add_argument("--debug", action="store_true", help="Enable debug mode")
parser.add_argument(
    "--nbins", type=str, default="CustomBins",
    help="Binning key (only 'CustomBins' is handled)"
)
parser.add_argument(
    "--njet", type=int, nargs="+", default=[0, 1, 2],
    help="Jet multiplicities to loop over"
)
args = parser.parse_args()

logger.setLevel(logging.DEBUG if args.debug else logging.INFO)

year = args.year
run_label = args.label
inPath = f"{args.save_path}/zpt_rewgt/{run_label}/{args.dy_sample}/{year}"
save_path = f"{inPath}/fTest_{args.save_postfix}"
os.makedirs(save_path, exist_ok=True)

optimized_orders = {}
save_fit_config = defaultdict(dict)  # For YAML output

def make_confidence_band(hist_SF, fit_result, confidence_level, name):
    band = hist_SF.Clone(name)
    band.Reset("ICESM")
    ROOT.TVirtualFitter.GetFitter().GetConfidenceIntervals(
        band, confidence_level
    )
    return band


def mask_band_outside_range(band, fit_xmin, fit_xmax):
    for ibin in range(1, band.GetNbinsX() + 1):
        x = band.GetBinCenter(ibin)
        if x < fit_xmin or x > fit_xmax:
            band.SetBinContent(ibin, 0.0)
            band.SetBinError(ibin, 0.0)
    return band


def save_histogram(
    hist_SF,
    fit_func_high,
    fit_result_high,
    order_high,
    year,
    njet,
    target_nbins,
    outtext,
    fit_xmin,
    fit_xmax,
):
    # Save the fit plot with the best function
    canvas = ROOT.TCanvas("canvas", f"Fit SF {year} njet{njet}", 800, 600)
    hist_draw = hist_SF.Clone(f"{hist_SF.GetName()}_{year}_{njet}_{outtext}_draw")
    hist_draw.SetDirectory(0)
    hist_draw.GetListOfFunctions().Clear()
    hist_draw.SetLineColor(ROOT.kBlue)
    hist_draw.SetMinimum(0.25)
    hist_draw.SetMaximum(4)
    hist_draw.Draw("E")

    band95 = None
    band68 = None
    if fit_result_high and int(fit_result_high.Status()) == 0:
        band95 = make_confidence_band(
            hist_draw, fit_result_high, 0.95, f"band95_{year}_{njet}_{outtext}"
        )
        band95 = mask_band_outside_range(band95, fit_xmin, fit_xmax)
        band95.SetFillColorAlpha(ROOT.kAzure - 9, 0.35)
        band95.SetLineColor(ROOT.kAzure - 9)
        band95.SetLineWidth(0)
        band95.SetMarkerSize(0)
        band95.Draw("E3 SAME")

        band68 = make_confidence_band(
            hist_draw, fit_result_high, 0.68, f"band68_{year}_{njet}_{outtext}"
        )
        band68 = mask_band_outside_range(band68, fit_xmin, fit_xmax)
        band68.SetFillColorAlpha(ROOT.kOrange - 2, 0.45)
        band68.SetLineColor(ROOT.kOrange - 2)
        band68.SetLineWidth(0)
        band68.SetMarkerSize(0)
        band68.Draw("E3 SAME")

    fit_func_high.SetLineColor(ROOT.kRed)
    fit_func_high.SetRange(fit_xmin, fit_xmax)
    fit_func_high.DrawCopy("SAME")
    hist_draw.Draw("SAME E")

    # Add formula text
    formula_string = f"Polynomial: order {order_high} " #+ polynomial_expr_high
    text_box_formula = ROOT.TPaveText(0.15, 0.78, 0.55, 0.88, "NDC")
    text_box_formula.SetFillColor(0)
    text_box_formula.SetTextAlign(12)
    text_box_formula.SetTextFont(42)
    text_box_formula.SetTextSize(0.03)
    text_box_formula.AddText(formula_string)
    text_box_formula.AddText(f"Fit range: [{fit_xmin:g}, {fit_xmax:g}]")
    text_box_formula.Draw()

    legend = ROOT.TLegend(0.58, 0.70, 0.88, 0.88)
    legend.SetBorderSize(0)
    legend.AddEntry(hist_draw, "Data / DY MC SF", "lep")
    legend.AddEntry(fit_func_high, "Selected fit", "l")
    if band68:
        legend.AddEntry(band68, "68% fit band", "f")
    if band95:
        legend.AddEntry(band95, "95% fit band", "f")
    legend.Draw()

    print(f"{save_path}/fit_best_{year}_njet{njet}_{target_nbins}_order{order_high}_{outtext}.pdf")

    canvas.SaveAs(f"{save_path}/fit_best_{year}_njet{njet}_{target_nbins}_order{order_high}_{outtext}.pdf")
    canvas.SaveAs(f"{save_path}/fit_best_{year}_njet{njet}_{target_nbins}_order{order_high}_{outtext}.png")

def perform_f_test(hist_SF, fit_xmin, fit_xmax, target_nbins, bin_array, outTextFile, outTextFile_keys, year, njet, outtext=""):
    optimized_orders = {}
    print(f"Performing F-test for {year} njet{njet} with {target_nbins} bins; outtext: {outtext}")
    fit_order_start = 1 if outtext == "f0" else 2

    # Cap the searchable order so the higher-order candidate in each F-test
    # comparison always keeps a minimum number of degrees of freedom.
    # Without this, a narrow fit range with few bins lets the F-test chase
    # individual bin fluctuations, since a sufficiently flexible polynomial
    # can bend to match almost any target value - not a real improvement,
    # just overfitting (observed directly: order 7-8 fits on ~9-10-bin
    # ranges producing wild edge oscillation to match one noisy point).
    n_bins_in_range = sum(
        1 for ib in range(1, hist_SF.GetNbinsX() + 1)
        if fit_xmin <= hist_SF.GetBinCenter(ib) <= fit_xmax
    )
    min_ndf = 4
    max_order_high = min(8, n_bins_in_range - 1 - min_ndf)
    order_loop_stop = max(fit_order_start, max_order_high)
    if order_loop_stop < 8:
        logger.debug(
            f"{year} njet{njet} {outtext}: only {n_bins_in_range} bins in "
            f"[{fit_xmin},{fit_xmax}] - capping F-test order search at "
            f"order_high<={order_loop_stop} (min_ndf={min_ndf}) instead of the default 8"
        )

    key = (year, njet, target_nbins)
    selected_order = fit_order_start
    selected_fit_func = None
    selected_fit_result = None
    selected_polynomial_expr = None

    for order in range(fit_order_start, order_loop_stop):
        order_low, order_high = order, order + 1
        print(f"min: {fit_xmin}, max: {fit_xmax}, order: {order}")

        # Proper chi-square fits (against the histogram's own Gaussian, error-
        # propagated bin errors) in a well-conditioned Chebyshev basis - see
        # poly_utils.py. The old "L" (Poisson log-likelihood) option is wrong
        # for an already-computed Data/MC ratio histogram and, combined with
        # the raw high-order monomial basis, is what produced pathological
        # chi2/ndf ~ 1e-5 and huge, meaningless coefficient uncertainties.
        result_low = poly_utils.fit_chebyshev_poly(
            hist_SF, order_low, fit_xmin, fit_xmax, f"poly{order}_{outtext}_low"
        )
        fit_func_low = result_low["tf1"]
        fit_low = result_low["fit_result"]
        chi2_low = fit_func_low.GetChisquare()
        ndf_low = fit_func_low.GetNDF()

        result_high = poly_utils.fit_chebyshev_poly(
            hist_SF, order_high, fit_xmin, fit_xmax, f"poly{order}_{outtext}_high"
        )
        fit_func_high = result_high["tf1"]
        fit_high = result_high["fit_result"]
        chi2_high = fit_func_high.GetChisquare()
        ndf_high = fit_func_high.GetNDF()

        # delta_chi2 = chi2_low - chi2_high
        # delta_dof = -(ndf_high - ndf_low) # Negative sign because the order_high is greater than order_low
        # f_statistic = (delta_chi2 / chi2_high) * (ndf_high / delta_dof) if delta_dof != 0 and chi2_high != 0 else 0
        # p_value = 1 - f.cdf(f_statistic, delta_dof, ndf_high)
        f_statistic, p_value = get_fStats_n_pVal(chi2_low, chi2_high, ndf_low, ndf_high)

        # Log results
        if ndf_low == 0 or ndf_high == 0:
            logger.error("NDF is zero!")
            logger.debug(f"Order {order_low}: χ² = {chi2_low:.2f}, NDF = {ndf_low}")
            logger.debug(f"Order {order_high}: χ² = {chi2_high:.2f}, NDF = {ndf_high}")
        else:
            logger.debug(f"Order {order_low}: χ² = {chi2_low:.2f}, NDF = {ndf_low}, χ²/NDF = {chi2_low/ndf_low:.3f}")
            logger.debug(f"Order {order_high}: χ² = {chi2_high:.2f}, NDF = {ndf_high}, χ²/NDF = {chi2_high/ndf_high:.3f}")
        logger.debug(f"F-statistic: {f_statistic:.3f}, p-value: {p_value:.5f}")

        # save_histogram(hist_SF, fit_func_high, order_high, year, njet, target_nbins, outtext)

        # Decision based on p-value
        if p_value < 0.05:
            logger.info(f"Significant improvement with polynomial order {order_high} over {order_low}.")
            outTextFile.write(f"{year} njet{njet} {target_nbins} bins: Higher-order {order_high} polynomial significantly improves the fit over {order_low}. chi2_low: {chi2_low/ndf_low} vs chi2_high: {chi2_high/ndf_high}\n")
            outTextFile_keys.write(f"{year} {njet} {target_nbins} {order_high} {order_low}\n")
            optimized_orders[key] = order_high
            selected_order = order_high
            # Each candidate order already gets its own uniquely-named TF1
            # above, so we can keep the reference directly - Clone() on a
            # Python-callable TF1 (as used by poly_utils for the numerically
            # stable Chebyshev basis) is not guaranteed to preserve the
            # callable across PyROOT versions.
            selected_fit_func = fit_func_high
            selected_fit_result = fit_high
            selected_polynomial_expr = f"chebyshev(order={order_high})"

    if key not in optimized_orders:
        logger.info(
            f"No significant higher-order improvement found; using base polynomial order {selected_order}."
        )
        base_result = poly_utils.fit_chebyshev_poly(
            hist_SF, selected_order, fit_xmin, fit_xmax,
            f"poly_base_{year}_{njet}_{outtext}",
        )
        selected_fit_func = base_result["tf1"]
        selected_fit_result = base_result["fit_result"]
        selected_polynomial_expr = f"chebyshev(order={selected_order})"
        optimized_orders[key] = selected_order
        outTextFile.write(
            f"{year} njet{njet} {target_nbins} bins: No significant F-test improvement; using base order {selected_order}.\n"
        )
        outTextFile_keys.write(f"{year} {njet} {target_nbins} {selected_order} {selected_order}\n")

    # Ensure the nested structure exists in save_fit_config
    if year not in save_fit_config:
        save_fit_config[year] = {}
    if f"njet{njet}" not in save_fit_config[year]:
        save_fit_config[year][f"njet{njet}"] = {}
    if f"{outtext}" not in save_fit_config[year][f"njet{njet}"]:
        print(f"Creating new entry for {year} njet{njet} {outtext}")
        save_fit_config[year][f"njet{njet}"][f"{outtext}"] = {}
        print(f"===> {save_fit_config}")

    save_fit_config[year][f"njet{njet}"][f"{outtext}"] = {
        "order": selected_order,
        "fit_range": [fit_xmin, fit_xmax],
        "bins": target_nbins,
        "bin_edges": bin_array.tolist(),
        "polynomial_expr": selected_polynomial_expr,
    }

    save_histogram(
        hist_SF,
        selected_fit_func,
        selected_fit_result,
        selected_order,
        year,
        njet,
        target_nbins,
        outtext,
        fit_xmin,
        fit_xmax,
    )

for njet in args.njet:
    input_file = f"{inPath}/{year}_njet{njet}.root"
    logger.info(f"Processing {input_file}")

    if not os.path.exists(input_file):
        logger.error(f"File {input_file} not found!")
        exit()

    file = ROOT.TFile(input_file, "READ")
    workspace = file.Get("zpt_Workspace")
    if not workspace:
        logger.error(f"Workspace not found in {input_file}!")
        exit()

    fit_xmin, fit_xmax = poly_fit_ranges[year][f"njet{njet}"]
    logger.info(f"Fitting range: {fit_xmin} to {fit_xmax}")

    for target_nbins in [args.nbins]:
        hist_data = workspace.obj("hist_data").Clone("hist_data_clone")
        hist_dy = workspace.obj("hist_dy").Clone("hist_dy_clone")

        # Define custom bin edges: adaptive binning with finer bins near zero and coarser bins at higher pt
        edges = define_custom_binning(njet, year=year)

        nbins_new = len(edges) - 1
        xbins = array.array('d', edges)

        print(f"Using custom binning with {nbins_new} bins: {edges}")

        # Rebin to exactly these custom edges
        hist_data = hist_data.Rebin(nbins_new, "hist_data_rebinned", xbins)
        hist_dy   = hist_dy.  Rebin(nbins_new, "hist_dy_rebinned",   xbins)


        # Run F-test
        with open(f"{save_path}/fTest_results_{year}_njet{njet}_nbins{args.nbins}_f0_UpdatedCode.txt", "w") as outTextFile, \
            open(f"{save_path}/fTest_results_{year}_njet{njet}_nbins{args.nbins}_f0_keys.txt", "w") as outTextFile_keys:
            # Compute Scale Factor (SF)
            hist_SF_f0 = hist_data.Clone("hist_SF_f0")
            hist_SF_f0.Divide(hist_dy)
            perform_f_test(hist_SF_f0, 0., fit_xmin, nbins_new, xbins, outTextFile, outTextFile_keys, year, njet, outtext="f0")

        with open(f"{save_path}/fTest_results_{year}_njet{njet}_nbins{args.nbins}_f1_UpdatedCode.txt", "w") as outTextFile, \
            open(f"{save_path}/fTest_results_{year}_njet{njet}_nbins{args.nbins}_f1_keys.txt", "w") as outTextFile_keys:

            # Compute Scale Factor (SF) on rebinned histograms
            hist_SF = hist_data.Clone("hist_SF")
            hist_SF.Divide(hist_dy)
            perform_f_test(hist_SF, fit_xmin, fit_xmax, nbins_new, xbins, outTextFile, outTextFile_keys, year, njet, outtext="f1")
        file.Close()

# Save config to YAML
yaml_path = f"{save_path}/zpt_fit_config.yaml"

# Load existing config if it exists
if os.path.isfile(yaml_path):
    config = OmegaConf.load(yaml_path)
    config = OmegaConf.merge(config, dict(save_fit_config))
else:
    config = OmegaConf.create(dict(save_fit_config))
OmegaConf.save(config=config, f=yaml_path)

logger.info("Saved optimized fit config to zpt_fit_config.yaml")
