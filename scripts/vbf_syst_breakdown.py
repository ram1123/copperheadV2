#!/usr/bin/env python3
"""
Systematic-uncertainty breakdown of a VBF Combine card (blinded: Asimov, r=1 injected).

For each nuisance group (JES, JER, PS ISR/FSR, Herwig/Pythia shower, CP5 tune, QCD scale, PDF, muon, PU,
MC stat, ...) the group is frozen at its pre-fit value and two Asimov fits are repeated:
  - Significance (common_workflow.sh's prefit-significance options, but minimizer strategy 2 with 0 as
    fallback: strategy 0 alone mis-converged on the 2024 jj_both_fwd25 card), giving Z_frozen;
  - MultiDimFit --algo singles on r, giving sigma_frozen(r).
Contribution of the group = sqrt(sigma_full^2 - sigma_frozen^2) per side; dZ = Z_frozen - Z_full.
Groups are assigned from the card's nuisance names by the ordered regexes in GROUPS (first match wins);
autoMCStats parameters form the "MC stat" group (rgx{prop_bin.*}). "Stat only" freezes
allConstrainedNuisances (free DY rateParams stay floating, as in the pipeline's StatOnly fits).
Freezing removes the nuisance and its correlations, so contributions do not add in quadrature exactly.
--float-only: the reverse view. Baseline = stat + MC stat (every card nuisance frozen at 0, i.e. as if absent);
each group in turn (and all generator-model groups together) is the only one left floating; contribution =
sqrt(sigma_group^2 - sigma_baseline^2). Comparable between cards with different nuisance sets.

How to run (repo root; Combine 10.4.2 env; the card's workspace <stem>.root must exist, e.g. from
run_stats_pipeline_VBF.sh -m 11 / -m 12):
    ./run_in_pixi.sh combine python scripts/vbf_syst_breakdown.py --card <card dir>/<stem>.txt \
        --out <output dir> [--label <name>] [-j 8] [--float-only]
Outputs (--float-only: floatonly_<label>.*): <out>/breakdown_<label>.csv, .md and .json, plus Combine logs under <out>/logs_<label>/.

Example:
    ./run_in_pixi.sh combine python scripts/vbf_syst_breakdown.py \
        --card /work/projects/hmm/$USER/hmm_ntuples/copperheadV1clean/<label>/stage3_datacards_<postfix>_jj_both_central/score_<label>/datacard_vbf_2024.txt \
        --out validation/syst_breakdown/<postfix> --label jj_both_central -j 8
"""
import argparse
import csv
import json
import math
import re
import statistics
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# Ordered: first match wins. Names follow stage3/make_templates.py / make_datacards.py.
GROUPS = [
    ("PS ISR (in-sample)", r"^ps_isr_"),
    ("PS FSR (in-sample)", r"^ps_fsr_"),
    ("Shower model Herwig/Pythia", r"^ps_(herwig|pythia)_"),
    ("UE tune CP5", r"^tune_"),
    ("JER", r"^jer"),
    ("JES", r"^(Absolute|BBEC1|EC2|FlavorQCD|HF|RelativeBal|RelativeSample|Total|Regrouped)"),
    ("Pileup reweighting / jet PU ID", r"^(pu|puid|PUID|jet_puid)"),
    ("QGL", r"qgl"),
    ("b-tag", r"btag"),
    ("Muon (ID/iso/trig/scale)", r"^mu"),
    ("L1 prefiring", r"prefir"),
    ("QCD scale (bkg shape/norm)", r"^LHE(Ren|Fac)(?!_ggH)"),
    ("Signal theory (xsec, BR, QCD scale)", r"^(LHE(Ren|Fac)_ggH|QCDscale|BR_|THU|pdf_Higgs|alpha_s_Higgs)"),
    ("PDF + alpha_s", r"(pdf|alpha_s)"),
    ("Z-pT reweighting", r"zpt"),
    ("Luminosity", r"^lumi"),
]
NUIS_TYPES = {"shape", "shapeN", "shape?", "lnN", "lnU", "gmN", "param"}
FIT_OPTS = ["-m", "125", "-t", "-1", "--expectSignal", "1"]
STRATEGIES = (2, 0)  # sigma(r) fits
R_RANGE = 30.0
Z_LINE = re.compile(r"Significance:\s*([-+0-9.eE]+)")


def card_nuisances(card):
    names = []
    for line in Path(card).read_text().splitlines():
        tok = line.split()
        if len(tok) >= 2 and tok[1] in NUIS_TYPES and not tok[0].startswith("#") and tok[0] not in names:
            names.append(tok[0])
    return names


def group_nuisances(names):
    groups = {g: [] for g, _ in GROUPS}
    groups["Other"] = []
    for n in names:
        for g, rx in GROUPS:
            if re.search(rx, n):
                groups[g].append(n)
                break
        else:
            groups["Other"].append(n)
    return {g: v for g, v in groups.items() if v}


def run(cmd, log, cwd):
    with open(log, "w") as fh:
        subprocess.run(cmd, cwd=cwd, stdout=fh, stderr=subprocess.STDOUT, check=False)
    return Path(log).read_text()


def fits(ws, name, freeze, logdir, cwd):
    """(Z, tree path, strategies used) with `freeze` (comma list for --freezeParameters, may be '').

    No single minimizer strategy converges on every 2024 card: strategy 0 gave Z 0.578 vs 0.513/0.526
    (s1/s2) on jj_both_fwd25, strategy 2 gave 1.636 vs 0.977/0.975 (s0/s1) on the combined card with PS
    ISR frozen. Z = median over strategies 0, 1, 2; sigma(r) from strategy 2, falling back to 0.
    """
    fr = ["--freezeParameters", freeze] if freeze else []
    zvals = {}
    for s in (0, 1, 2):
        ztxt = run(["combine", "-M", "Significance", ws, *FIT_OPTS, "--cminDefaultMinimizerStrategy", str(s),
                    "--rMin", "-2", "--rMax", "5", *fr, "-n", f".bd_{name}_s{s}"], f"{logdir}/{name}_significance_s{s}.log", cwd)
        m = Z_LINE.search(ztxt)
        if m:
            zvals[s] = float(m.group(1))
    z = statistics.median(zvals.values()) if zvals else float("nan")
    zs = "/".join(f"{zvals[s]:.4f}" for s in sorted(zvals))
    rs = None
    for s in STRATEGIES:
        # wide r range: 2024 single-region sigma(r) ~ 4, so r=-5,5 clips the +side
        rtxt = run(["combine", "-M", "MultiDimFit", ws, *FIT_OPTS, "--cminDefaultMinimizerStrategy", str(s),
                    "--algo", "singles", "-P", "r", "--setParameterRanges", f"r={-R_RANGE},{R_RANGE}", "--robustFit", "1",
                    *fr, "-n", f".bd_{name}"], f"{logdir}/{name}_singles_s{s}.log", cwd)
        if "MultiDimFit failed" not in rtxt and re.search(r"^\s*r\s*:", rtxt, re.M):
            rs = s
            break
    # the tree is read later in the main thread (PyROOT initialisation is not thread-safe)
    path = f"{cwd}/higgsCombine.bd_{name}.MultiDimFit.mH125.root" if rs is not None else ""
    return z, path, f"Z(s0/s1/s2)={zs} r:s{rs}"


def singles_from_tree(path):
    """(r, -err, +err) from MultiDimFit --algo singles: entries best / low / high of r."""
    import ROOT
    f = ROOT.TFile.Open(path)
    t = f.Get("limit") if f and not f.IsZombie() else None
    if not t or t.GetEntries() < 3:
        return (float("nan"),) * 3
    vals = []
    for i in range(3):
        t.GetEntry(i)
        vals.append(float(t.r))
    f.Close()
    best, lo, hi = vals
    if min(lo, hi) <= -R_RANGE + 1e-3 or max(lo, hi) >= R_RANGE - 1e-3:
        print(f"WARNING {path}: r interval hits the range boundary +-{R_RANGE}")
    return best, best - lo, hi - best


def quad_diff(full, frozen):
    d = full * full - frozen * frozen
    return math.sqrt(d) if d > 0 else 0.0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--card", required=True, help="Combine text card; its workspace <stem>.root must exist next to it")
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default=None)
    ap.add_argument("-j", "--jobs", type=int, default=8)
    ap.add_argument("--float-only", action="store_true",
                    help="baseline stat+MC stat; float one group at a time (see module docstring)")
    args = ap.parse_args()

    card = Path(args.card).resolve()
    ws = card.with_suffix(".root")
    if not ws.exists():
        raise SystemExit(f"workspace {ws} not found (run the stats pipeline for this card first)")
    label = args.label or card.stem
    out = Path(args.out).resolve()
    logdir = out / f"logs_{label}"
    logdir.mkdir(parents=True, exist_ok=True)

    groups = group_nuisances(card_nuisances(card))
    if args.float_only:
        return float_only(card, ws, label, out, logdir, groups, args.jobs)
    has_mcstat = "autoMCStats" in card.read_text()
    variants = {"full": "MH", "stat_only": "MH,allConstrainedNuisances"}
    if has_mcstat:
        variants["MC stat"] = "MH,rgx{prop_bin.*}"
    for g, names in groups.items():
        variants[g] = "MH," + ",".join(names)
    keys = {v: re.sub(r"[^A-Za-z0-9]+", "_", v).strip("_") for v in variants}

    with ThreadPoolExecutor(args.jobs) as pool:
        raw = dict(zip(variants, pool.map(
            lambda v: fits(str(ws), keys[v], variants[v], str(logdir), str(logdir)), variants)))
    res = {v: (z, *(singles_from_tree(path) if path else (float("nan"),) * 3)) for v, (z, path, _) in raw.items()}
    strategies = {v: st for v, (_, _, st) in raw.items()}

    z0, r0, lo0, hi0 = res["full"]
    rows = []
    for v, (z, r, lo, hi) in res.items():
        rows.append({
            "group": v,
            "n_nuisances": len(groups.get(v, [])) if v in groups else "",
            "Z": round(z, 4), "dZ_if_removed": round(z - z0, 4),
            "r": round(r, 4), "sigma_r_down": round(lo, 4), "sigma_r_up": round(hi, 4),
            "contrib_down": round(quad_diff(lo0, lo), 4) if v != "full" else "",
            "contrib_up": round(quad_diff(hi0, hi), 4) if v != "full" else "",
            "strategy": strategies[v],
        })
    # stat-only row: its "contribution" is the total systematic component
    order = ["full", "stat_only"]
    body = sorted((r for r in rows if r["group"] not in order),
                  key=lambda r: -(float(r["contrib_down"] or 0) + float(r["contrib_up"] or 0)))
    rows = [r for o in order for r in rows if r["group"] == o] + body

    with open(out / f"breakdown_{label}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(out / f"breakdown_{label}.json", "w") as fh:
        json.dump({"card": str(card), "groups": groups, "rows": rows}, fh, indent=1)
    lines = [f"# Systematics breakdown: {label}", "", f"Card: `{card}` (Asimov, r=1)", "",
             f"Full: Z = {z0:.3f}, r = {r0:.3f} -{lo0:.3f}/+{hi0:.3f}", "",
             "| group | #NP | Z (group frozen) | dZ | sigma_r -/+ (frozen) | contribution -/+ |",
             "| --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        lines.append(f"| {r['group']} | {r['n_nuisances']} | {r['Z']} | {r['dZ_if_removed']:+} | "
                     f"{r['sigma_r_down']}/{r['sigma_r_up']} | {r['contrib_down']}/{r['contrib_up']} |")
    lines += ["", "Minimizer strategy per row (Z / sigma_r fits) in the csv/json `strategy` column.",
              "dZ < 0 (freezing lowers Z) means a fit did not reach its minimum; treat such rows with care."]
    lines += ["", "stat_only row: contribution = total systematic (incl. MC stat).",
              "Freezing drops correlations, so contributions do not add in quadrature exactly."]
    (out / f"breakdown_{label}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


GENERATOR_GROUPS = ("PS ISR (in-sample)", "PS FSR (in-sample)", "Shower model Herwig/Pythia", "UE tune CP5")


def float_only(card, ws, label, out, logdir, groups, jobs):
    allnames = [n for v in groups.values() for n in v]
    variants = {"stat+MCstat": allnames}
    for g, names in groups.items():
        variants[g] = [n for n in allnames if n not in names]
    gen = [n for g in GENERATOR_GROUPS for n in groups.get(g, [])]
    if gen:
        variants["Generator model (PS+Herwig+CP5)"] = [n for n in allnames if n not in gen]
    keys = {v: "fo_" + re.sub(r"[^A-Za-z0-9]+", "_", v).strip("_") for v in variants}
    with ThreadPoolExecutor(jobs) as pool:
        raw = dict(zip(variants, pool.map(
            lambda v: fits(str(ws), keys[v], ",".join(["MH", *variants[v]]), str(logdir), str(logdir)), variants)))
    res = {v: (z, *(singles_from_tree(path) if path else (float("nan"),) * 3)) for v, (z, path, _) in raw.items()}
    z0, r0, lo0, hi0 = res["stat+MCstat"]
    rows = []
    for v, (z, r, lo, hi) in res.items():
        n = len(allnames) - len(variants[v])
        rows.append({"floating": v, "n_nuisances": n, "Z": round(z, 4), "dZ_vs_statMC": round(z - z0, 4),
                     "sigma_r_down": round(lo, 4), "sigma_r_up": round(hi, 4),
                     "contrib_down": round(quad_diff(lo, lo0), 4), "contrib_up": round(quad_diff(hi, hi0), 4),
                     "strategy": raw[v][2]})
    rows = rows[:1] + sorted(rows[1:], key=lambda r: -(r["contrib_down"] + r["contrib_up"]))
    with open(out / f"floatonly_{label}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(out / f"floatonly_{label}.json", "w") as fh:
        json.dump({"card": str(card), "groups": groups, "rows": rows}, fh, indent=1)
    lines = [f"# Float-one-group breakdown: {label}", "", f"Card: `{card}` (Asimov, r=1)", "",
             f"Baseline stat + MC stat: Z = {z0:.3f}, sigma_r -{lo0:.3f}/+{hi0:.3f}", "",
             "| floating group | #NP | Z | dZ vs stat+MCstat | sigma_r -/+ | contribution -/+ |",
             "| --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        lines.append(f"| {r['floating']} | {r['n_nuisances']} | {r['Z']} | {r['dZ_vs_statMC']:+} | "
                     f"{r['sigma_r_down']}/{r['sigma_r_up']} | {r['contrib_down']}/{r['contrib_up']} |")
    (out / f"floatonly_{label}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
