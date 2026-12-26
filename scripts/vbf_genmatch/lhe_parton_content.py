#!/usr/bin/env python3
"""
LHE parton content of signal NanoAOD for the VBF gen-matching study (docs/vbf_genmatch.md): per sample, the
fraction of events per number of outgoing quarks, outgoing gluons, quarks + gluons, incoming gluons and
vbfq_category, and the pdgId of the outgoing quarks and of the incoming partons. Every table is given unweighted
and sign-weighted (genWeight sign: aMC@NLO has ~35% negative weights, and its real-emission LHE events are net
negative). Same parton definition as stage-1 (src/vbf_genmatch.outgoing_lhe_partons): status 1, |pdgId| <= 5 or 21, pT > 0.
Reads NanoAOD directly (no stage-1 needed); writes lhe_content.csv and one plot per quantity.

How to run (repo root, default pixi env; files via the read-only /eos/purdue mount or root:// URLs):
    ./run_in_pixi.sh default python scripts/vbf_genmatch/lhe_parton_content.py \
        --sample <label>=<file or glob> [--sample ...] [--entries N] [--out DIR]

Example (2024 VBF Powheg+Pythia8 / Powheg+Herwig7 / aMC@NLO, 100k events each):
    B=/eos/purdue/store/mc/RunIII2024Summer24NanoAODv15
    ./run_in_pixi.sh default python scripts/vbf_genmatch/lhe_parton_content.py \
        --sample "Powheg+Py8=$B/VBFH-Hto2Mu_Par-M-125_TuneCP5_13p6TeV_powheg-pythia8/NANOAODSIM/*/*/*.root" \
        --sample "Powheg+Hw7=$B/VBFH-Hto2Mu_Par-M-125_TuneCH3_13p6TeV_powheg-herwig7/NANOAODSIM/*/*/*.root" \
        --sample "aMC@NLO+Py8=$B/VBF-Hto2Mu_Par-M-125_TuneCP5_13p6TeV_amcatnlo-pythia8/NANOAODSIM/*/*/*.root" \
        --entries 100000 --out validation/vbf_genmatch/lhe_content_2024
"""
import argparse
import glob
import os

import awkward as ak
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mplhep as hep  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import uproot  # noqa: E402

BRANCHES = ["LHEPart_status", "LHEPart_pdgId", "LHEPart_pt", "genWeight"]
CATEGORY_LABELS = {0: "<2 quarks", 1: "2q", 2: "2q+g", 3: "3q (ambiguous)"}


def read(files, entries):
    """Concatenate BRANCHES from `files` until `entries` events are read."""
    parts, n = [], 0
    for f in files:
        t = uproot.open(f)["Events"]
        a = t.arrays(BRANCHES, entry_stop=min(t.num_entries, entries - n))
        parts.append(a)
        n += len(a)
        if n >= entries:
            break
    return ak.concatenate(parts)


def quantities(a):
    """Per-event (and per-parton) integer quantities, keyed by name."""
    apid = abs(a.LHEPart_pdgId)
    out = (a.LHEPart_status == 1) & ((apid <= 5) | (apid == 21)) & (a.LHEPart_pt > 0)
    isq, isg = out & (apid <= 5), out & (apid == 21)
    nq, ng = ak.sum(isq, axis=1), ak.sum(isg, axis=1)
    cat = ak.where(nq >= 3, 3, ak.where(nq == 2, ak.where(ng > 0, 2, 1), 0))
    sign = np.sign(np.asarray(a.genWeight))
    per_event = {
        "n_out_quarks": nq, "n_out_gluons": ng, "n_out_partons": nq + ng,
        "n_in_gluons": ak.sum((a.LHEPart_status == -1) & (apid == 21), axis=1), "vbfq_category": cat,
    }
    per_event = {k: (np.asarray(v), sign) for k, v in per_event.items()}
    # per-parton: weight of the event repeated for each parton
    for name, mask in (("out_quark_pdgId", isq), ("in_parton_pdgId", a.LHEPart_status == -1)):
        pid = a.LHEPart_pdgId[mask]
        per_event[name] = (np.asarray(ak.flatten(pid)), np.repeat(sign, np.asarray(ak.num(pid))))
    return per_event


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample", action="append", required=True, help="label=file-or-glob (repeat per sample)")
    ap.add_argument("--entries", type=int, default=100000, help="events read per sample (default 100000)")
    ap.add_argument("--out", default="validation/vbf_genmatch/lhe_content", help="output directory")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    rows, data = [], {}
    for spec in args.sample:
        label, pattern = spec.split("=", 1)
        files = sorted(glob.glob(pattern)) or [pattern]
        a = read(files, args.entries)
        print(f"[{label}] {len(a)} events from {len(files)} file(s) matched; negative-weight fraction "
              f"{np.mean(np.asarray(a.genWeight) < 0):.3f}")
        data[label] = quantities(a)
        for q, (vals, sign) in data[label].items():
            for v in np.unique(vals):
                sel = vals == v
                rows.append({"sample": label, "quantity": q, "value": int(v), "frac_unweighted": sel.mean(),
                             "frac_signweighted": sign[sel].sum() / sign.sum()})
    df = pd.DataFrame(rows)
    df.to_csv(f"{args.out}/lhe_content.csv", index=False)
    with pd.option_context("display.max_rows", 500, "display.width", 200):
        for q in ("vbfq_category", "n_out_partons", "n_out_quarks", "n_out_gluons", "n_in_gluons"):
            print(f"\n{q}:\n" + df[df.quantity == q].pivot(index="value", columns="sample",
                                                         values=["frac_unweighted", "frac_signweighted"]).round(3).to_string())

    plt.style.use(hep.style.CMS)
    for q in data[next(iter(data))]:
        values = sorted(set(np.concatenate([d[q][0] for d in data.values()]).tolist()))
        x = np.arange(len(values))
        fig, axes = plt.subplots(1, 2, figsize=(20, 8), sharey=True)
        width = 0.8 / len(data)
        for ax, weighted in zip(axes, (False, True)):
            for k, (label, d) in enumerate(data.items()):
                vals, sign = d[q]
                w = sign if weighted else np.ones_like(sign)
                frac = [w[vals == v].sum() / w.sum() for v in values]
                ax.bar(x + (k - (len(data) - 1) / 2) * width, frac, width, label=label)
            ticks = [CATEGORY_LABELS.get(v, v) for v in values] if q == "vbfq_category" else values
            ax.set_xticks(x, ticks, rotation=45 if len(values) > 6 else 0, fontsize=14 if len(values) > 6 else None)
            ax.axhline(0, color="black", lw=0.8)
            ax.set_xlabel(q)
            ax.set_title("sign-weighted" if weighted else "unweighted", fontsize=18)
        axes[0].set_ylabel("fraction")
        axes[0].legend(fontsize=16)
        hep.cms.label("Preliminary", data=False, com=13.6, ax=axes[0], fontsize=16)
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(f"{args.out}/{q}.{ext}")
        plt.close(fig)
    print(f"\n[out] {args.out}/lhe_content.csv and one plot per quantity")


if __name__ == "__main__":
    main()
