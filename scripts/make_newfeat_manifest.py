#!/usr/bin/env python3
"""
Write the hpo_ray.py --stages manifest unit list for the VBF-DNN new-feature study:
one unit per (config, seed, fold), all reading one superset data dir (subset configs pick their
columns from it; standardisation is per feature, so the superset scalers are exact for subsets).
Models go to <data_dir>/newfeat_fixedhp/<config_name>_seed<seed>/fold<f>/.

How to run (repo root, any python with PyYAML):
    /work/pixi/global/.pixi/envs/default/bin/python scripts/make_newfeat_manifest.py --out <manifest.json> \
        --data-dir <preprocessed dir> --configs name=path,... [--seeds 101,202,303] [--folds 0,1,2,3] [--epochs N]

Example (steps 1-3: baseline, superset, 4 drop-one-group configs, 3 seeds, 4 folds = 72 units):
    D=dnn/trained_models/Run3_nanoAODv15_FilterEvents_Oct26_tightPassLepVeto_OfficialRecomendation_Systematics_LumiSplit_DNN2024NewFeat/2024_h-peak_vbf_all
    /work/pixi/global/.pixi/envs/default/bin/python scripts/make_newfeat_manifest.py \
        --out validation/vbf_dnn_new_features/2024_Oct26_newfeat_v1/ray_step123/manifest.json --data-dir $D \
        --configs baseline=configs/dnn_run3_vbf.yaml,superset=configs/dnn_run3_vbf_newfeat_superset.yaml
"""
import argparse
import json
import os
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--configs", required=True, help="comma list of name=path")
    ap.add_argument("--seeds", default="101,202,303")
    ap.add_argument("--folds", default="0,1,2,3")
    ap.add_argument("--epochs", type=int, default=None, help="override epochs (smoke tests)")
    ap.add_argument("--subdir", default="newfeat_fixedhp")
    args = ap.parse_args()

    data_dir = os.path.realpath(args.data_dir)
    units = []
    for item in args.configs.split(","):
        name, path = item.split("=", 1)
        for seed in [int(s) for s in args.seeds.split(",")]:
            out_dir = f"{data_dir}/{args.subdir}/{name}_seed{seed}"
            for fold in [int(f) for f in args.folds.split(",")]:
                u = {"name": f"{name}_seed{seed}_fold{fold}", "config_name": name,
                     "config": os.path.realpath(path), "data_dir": data_dir, "out_dir": out_dir,
                     "fold": fold, "seed": seed}
                if args.epochs:
                    u["epochs"] = args.epochs
                units.append(u)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(units, indent=1))
    print(f"wrote {len(units)} units to {args.out}")


if __name__ == "__main__":
    main()
