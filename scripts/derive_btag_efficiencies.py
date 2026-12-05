"""
Derive the MC b-tagging efficiencies (per hadron flavour, pT, |eta|) that the BTV fixedWP
method needs (src/corrections/evaluator.py: btag_fixedwp_weights) for the two working points
the H->mumu b-veto uses (L and M). Writes a correctionlib file with one correction,
"btag_eff"(working_point, flavor, abseta, pt), plus a provenance folder next to it.

Phase space (close to stage-1, no FSR/ScaRe/JEC re-application): >=2 opposite-sign muons with
pT>20, |eta|<2.4, the analysis muon ID and pfRelIso04_all<0.25; jets from the b-veto jet
selection (btag_jet_pt_cut, |eta|<2.5, btag_jet_id), cleaned (dR>0.4) against the two leading
muons. Default --weighting unit pools raw jet counts of all listed MC samples: xsec weighting
(--weighting xsec: genWeight*xsec/sumGenWgts) lets tiny, overlapping samples (e.g. a 10k-event DY
test sample next to the jet-binned DY) dominate single bins. NanoAOD jet pT is used (production JEC).
Empty/low-stat bins fall back to the |eta|-integrated value of the same pT bin.
The tagger is btag_score in configs/parameters/jet.yaml: ParticleNet 2022-23, UParT 2024-26.

How to run (repo root, `default` pixi env, valid VOMS proxy for XRootD; needs the prestage
JSON prestage_output/processor_samples_<year>_NanoAODv<v>.json):
    ./run_in_pixi.sh default python scripts/derive_btag_efficiencies.py --year <year> --nanoaod <12|15>

Examples:
    # 2024 (also used for 2025/2026: same Summer24 MC), 30 files per sample, 16 processes
    ./run_in_pixi.sh default python scripts/derive_btag_efficiencies.py --year 2024 --nanoaod 15 \
        --max-files 30 --workers 16
    # quick local check on the CI test file (no prestage JSON needed)
    ./run_in_pixi.sh default python scripts/derive_btag_efficiencies.py --year 2022preEE --nanoaod 12 \
        --files test/data/eos/purdue/store/mc/Run3Summer22NanoAODv12/DYto2L-2Jets_MLL-50_TuneCP5_13p6TeV_amcatnloFXFX-pythia8/NANOAODSIM/130X_mcRun3_2022_realistic_v5-v2/50000/a181e806-b4fa-4d45-b308-bada1b9754f3.root \
        --output validation/btag_eff/test/btag_eff_2022preEE_test.json.gz
"""
import argparse
import gzip
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import awkward as ak
import correctionlib.schemav2 as cs
import numpy as np
import uproot

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from modules.git_utils import get_git_state  # noqa: E402
from modules.get_sample_info import get_sample_info  # noqa: E402
from src.corrections.evaluator import btag_fixedwp_tagger  # noqa: E402
from src.corrections.jet import jet_id  # noqa: E402
from src.lib.get_parameters import getParametersForYr  # noqa: E402

PT_EDGES = [20.0, 30.0, 50.0, 70.0, 100.0, 140.0, 200.0, 300.0, 600.0, 1000.0]
ABSETA_EDGES = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5]
FLAVOURS = (0, 4, 5)
WPS = ("L", "M")
MC_PREFIXES = ("dy", "tt", "st", "ww", "wz", "zz", "ewk", "vbf", "ggh")
MIN_EFF_ENTRIES = 50  # raw jets per bin below which the |eta|-integrated value is used
JET_BRANCHES = ["pt", "eta", "phi", "mass", "hadronFlavour", "chHEF", "neHEF", "chEmEF",
                "neEmEF", "muEF", "chMultiplicity", "neMultiplicity"]
MUON_BRANCHES = ["pt", "eta", "phi", "charge", "pfRelIso04_all"]


def _delta_r(eta1, phi1, eta2, phi2):
    dphi = (phi1 - phi2 + np.pi) % (2 * np.pi) - np.pi
    return np.sqrt((eta1 - eta2) ** 2 + dphi ** 2)


def fill_file(path, weight_scale, config, year, nanoaod, max_events, signed):
    """Histogram (wp, flavour, |eta|, pT): passing weight, total weight, raw total count."""
    _, score_field, wp_suffix = btag_fixedwp_tagger(config)
    cuts = {"L": config[f"btag_loose_wp_{wp_suffix}"], "M": config[f"btag_medium_wp_{wp_suffix}"]}
    muon_id = config["muon_id"]
    shape = (len(FLAVOURS), len(ABSETA_EDGES) - 1, len(PT_EDGES) - 1)
    num = {wp: np.zeros(shape) for wp in WPS}
    den, raw = np.zeros(shape), np.zeros(shape)

    with uproot.open(path, timeout=300) as f:
        tree = f["Events"]
        keys = set(tree.keys())  # v12 has jetId but no multiplicities; v15 the reverse
        jet_br = [f"Jet_{b}" for b in JET_BRANCHES + [score_field, "jetId"] if f"Jet_{b}" in keys]
        mu_br = [f"Muon_{b}" for b in MUON_BRANCHES + [muon_id]]
        stop = min(tree.num_entries, max_events) if max_events else tree.num_entries
        for arrays in tree.iterate(jet_br + mu_br + ["genWeight"], step_size="200 MB", entry_stop=stop):
            jets = ak.zip({b[4:]: arrays[b] for b in jet_br})
            mus = ak.zip({b[5:]: arrays[b] for b in mu_br})
            mus = mus[(mus.pt > 20) & (abs(mus.eta) < 2.4) & mus[muon_id] & (mus.pfRelIso04_all < 0.25)]
            mus = mus[ak.argsort(mus.pt, ascending=False)][:, :2]
            evt = (ak.num(mus) == 2) & (ak.sum(mus.charge, axis=1) == 0)
            jets, mus = jets[evt], mus[evt]
            w = ak.ones_like(arrays["genWeight"][evt]) * weight_scale
            if signed:  # xsec mode: signed generator weights
                w = np.sign(arrays["genWeight"][evt]) * weight_scale

            pair = ak.cartesian({"j": jets, "m": mus}, nested=True)
            dr = _delta_r(pair.j.eta, pair.j.phi, pair.m.eta, pair.m.phi)
            clean = ak.all(dr > 0.4, axis=-1)
            sel = (
                (jets.pt > config["btag_jet_pt_cut"]) & (abs(jets.eta) < 2.5) & clean
                & jet_id(jets, config, year=year, jet_id_key="btag_jet_id")
            )
            jets = jets[sel]
            wj = ak.flatten(ak.broadcast_arrays(w, jets.pt)[0])
            flav = ak.to_numpy(ak.flatten(abs(jets.hadronFlavour)))
            ieta = np.digitize(ak.to_numpy(ak.flatten(abs(jets.eta))), ABSETA_EDGES) - 1
            ipt = np.clip(np.digitize(ak.to_numpy(ak.flatten(jets.pt)), PT_EDGES) - 1, 0, len(PT_EDGES) - 2)
            score = ak.to_numpy(ak.flatten(getattr(jets, score_field)))
            wj = ak.to_numpy(wj)
            for k, fl in enumerate(FLAVOURS):
                m = flav == fl
                idx = (np.full(m.sum(), k), ieta[m], ipt[m])
                np.add.at(den, idx, wj[m])
                np.add.at(raw, idx, 1.0)
                for wp in WPS:
                    p = m & (score > cuts[wp])
                    np.add.at(num[wp], (np.full(p.sum(), k), ieta[p], ipt[p]), wj[p])
    return num, den, raw


def efficiencies(num, den, raw):
    eff = {}
    for wp in WPS:
        e = np.divide(num[wp], den, out=np.zeros_like(den), where=den > 0)
        # |eta|-integrated fallback for sparse bins
        e_int = np.divide(num[wp].sum(axis=1), den.sum(axis=1), out=np.zeros_like(den.sum(axis=1)),
                          where=den.sum(axis=1) > 0)
        sparse = raw < MIN_EFF_ENTRIES
        e = np.where(sparse, e_int[:, None, :], e)
        eff[wp] = np.clip(e, 0.0, 1.0)
    return eff


def to_correctionlib(eff, description):
    def flav_node(k):
        return cs.MultiBinning(
            nodetype="multibinning", inputs=["abseta", "pt"], edges=[ABSETA_EDGES, PT_EDGES],
            content=[float(x) for x in eff_wp[k].ravel()], flow="clamp",
        )

    wp_items = []
    for wp in WPS:
        eff_wp = eff[wp]
        wp_items.append(cs.CategoryItem(key=wp, value=cs.Category(
            nodetype="category", input="flavor",
            content=[cs.CategoryItem(key=fl, value=flav_node(k)) for k, fl in enumerate(FLAVOURS)],
        )))
    corr = cs.Correction(
        name="btag_eff", version=1, description=description,
        inputs=[
            cs.Variable(name="working_point", type="string", description="L or M"),
            cs.Variable(name="flavor", type="int", description="hadron flavour: 0 udsg, 4 c, 5 b"),
            cs.Variable(name="abseta", type="real", description="|eta| of the jet"),
            cs.Variable(name="pt", type="real", description="jet pT [GeV]"),
        ],
        output=cs.Variable(name="efficiency", type="real", description="MC tagging efficiency"),
        data=cs.Category(nodetype="category", input="working_point", content=wp_items),
    )
    return cs.CorrectionSet(schema_version=2, description=description, corrections=[corr])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--year", required=True)
    ap.add_argument("--nanoaod", type=int, required=True, choices=[12, 15])
    ap.add_argument("--prestage-json", default=None, help="default: prestage_output/processor_samples_<year>_NanoAODv<v>.json")
    ap.add_argument("--dataset-yaml", default=None, help="default: configs/datasets/dataset_nanoAODv<v>_run3.yaml")
    ap.add_argument("--samples", nargs="*", default=None, help=f"MC samples (default: all with prefixes {MC_PREFIXES})")
    ap.add_argument("--max-files", type=int, default=30, help="files per sample (weights are rescaled)")
    ap.add_argument("--max-events", type=int, default=0, help="events per file (0 = all; test only)")
    ap.add_argument("--files", nargs="*", default=None, help="explicit files instead of the prestage JSON (test mode, unit weights)")
    ap.add_argument("--weighting", choices=["unit", "xsec"], default="unit",
                    help="unit: pooled raw jet counts (default); xsec: genWeight*xsec/sumGenWgts per sample")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--switches-yaml", default="configs/switches/switches_official.yaml")
    ap.add_argument("--output", default=None, help="default: data/btag_eff/btag_eff_<year>.json.gz")
    args = ap.parse_args()

    config = getParametersForYr("./configs/parameters/", args.year, switches_path=args.switches_yaml)
    tagger, score_field, wp_suffix = btag_fixedwp_tagger(config)
    output = Path(args.output or f"data/btag_eff/btag_eff_{args.year}.json.gz")
    output.parent.mkdir(parents=True, exist_ok=True)

    jobs = []  # (sample, path, weight_scale)
    if args.files:
        jobs = [("explicit", p, 1.0) for p in args.files]
    else:
        prestage = args.prestage_json or f"prestage_output/processor_samples_{args.year}_NanoAODv{args.nanoaod}.json"
        dataset_yaml = args.dataset_yaml or f"configs/datasets/dataset_nanoAODv{args.nanoaod}_run3.yaml"
        samples = json.load(open(prestage))
        names = args.samples or [s for s in samples if s.startswith(MC_PREFIXES)]
        for s in names:
            meta = samples[s]["metadata"]
            files = sorted(samples[s]["files"])
            used = files[: args.max_files] if args.max_files else files
            if args.weighting == "unit":
                jobs += [(s, p, 1.0) for p in used]
                continue
            try:
                info = get_sample_info(dataset_yaml, s, args.year)
                xsec = info["cross_section_pb"] * (info.get("kfactor_value") or 1.0)
            except Exception as err:
                print(f"[btag-eff] skipping {s}: no cross section in {dataset_yaml} ({err!r})")
                continue
            # per-event weight genWeight*xsec/sumw, scaled up for the unprocessed files
            scale = xsec / meta["sumGenWgts"] * len(files) / len(used)
            jobs += [(s, p, scale) for p in used]
    print(f"[btag-eff] {args.year} tagger={tagger} ({score_field}): {len(jobs)} files")

    shape = (len(FLAVOURS), len(ABSETA_EDGES) - 1, len(PT_EDGES) - 1)
    num = {wp: np.zeros(shape) for wp in WPS}
    den, raw = np.zeros(shape), np.zeros(shape)
    failed = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(fill_file, p, w, config, args.year, args.nanoaod, args.max_events, args.weighting == "xsec"): (s, p) for s, p, w in jobs}
        for i, fut in enumerate(as_completed(futs), 1):
            s, p = futs[fut]
            try:
                n, d, r = fut.result()
            except Exception as err:  # keep going; failed files are listed in the provenance
                failed.append({"sample": s, "file": p, "error": repr(err)})
                print(f"[btag-eff] FAILED {p}: {err!r}")
                continue
            for wp in WPS:
                num[wp] += n[wp]
            den += d
            raw += r
            if i % 20 == 0 or i == len(jobs):
                print(f"[btag-eff] {i}/{len(jobs)} files done")

    if den.sum() <= 0:
        sys.exit(f"[btag-eff] no jets filled ({len(failed)} of {len(jobs)} files failed); not writing {output}")
    eff = efficiencies(num, den, raw)
    desc = (f"MC b-tag efficiencies ({tagger}, WPs L/M) for {args.year}, H->mumu b-veto jets; "
            f"scripts/derive_btag_efficiencies.py")
    cset = to_correctionlib(eff, desc)
    with gzip.open(output, "wt") as fout:
        fout.write(cset.model_dump_json(exclude_unset=True))

    prov_dir = Path(str(output).replace(".json.gz", "_provenance"))
    git_state = get_git_state(prov_dir)
    summary = {
        "year": args.year, "nanoaod": args.nanoaod, "tagger": tagger, "score_field": score_field,
        "wp_cuts": {"L": float(config[f"btag_loose_wp_{wp_suffix}"]), "M": float(config[f"btag_medium_wp_{wp_suffix}"])},
        "n_files": len(jobs), "failed_files": failed, "max_files": args.max_files,
        "max_events": args.max_events, "weighting": args.weighting,
        "samples": sorted({s for s, _, _ in jobs}),
        "raw_jets_per_flavour": {str(fl): float(raw[k].sum()) for k, fl in enumerate(FLAVOURS)},
        "git": git_state, "argv": sys.argv,
    }
    (prov_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    print(f"[btag-eff] wrote {output} (provenance: {prov_dir})")
    for wp in WPS:
        for k, fl in enumerate(FLAVOURS):
            print(f"  {wp} flavour {fl}: eff(|eta|<0.5, pT bins) = {np.round(eff[wp][k, 0], 3).tolist()}")
    if failed:
        print(f"[btag-eff] WARNING: {len(failed)} file(s) failed, see {prov_dir/'summary.json'}")


if __name__ == "__main__":
    main()
