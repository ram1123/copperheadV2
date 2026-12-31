#!/usr/bin/env python3
"""
Is this jj region's VBF DNN already trained, and with the current training config?
Used by the Snakefile rules dnn_preprocess and dnn_region.

The config hash covers the parsed YAML (comments and key order don't count). "OK" lines in
dnn_status.log carry it as cfg=<hash>; lines written before that have none and are accepted.

How to run (repo root):
    python3 workflow/dnn_config_check.py --config <dnn yaml> --status <dnn_status.log> \
        --id "<tag> <region> y=<years> h=<hpo>" [--expect <hash>]
    exit code 0 = trained with this config, 3 = not trained yet, 1 = config mismatch or any error

Example (prints the hash only):
    python3 workflow/dnn_config_check.py --config configs/dnn_run3_vbf.yaml
"""
import argparse
import hashlib
import json
import re
import sys

import yaml

NOT_TRAINED = 3


def config_hash(path) -> str:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:12]


def trained_hash(status_path: str, run_id: str):
    """cfg hash of the last OK line of run_id; "" if that line has none, None if there is no OK line."""
    found = None
    try:
        with open(status_path, errors="replace") as f:
            for ln in f:
                if f"] OK {run_id} " in ln:
                    m = re.search(r" cfg=(\w+)", ln)
                    found = m.group(1) if m else ""
    except FileNotFoundError:
        pass
    return found


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--status")
    p.add_argument("--id")
    p.add_argument("--expect", help="hash when the workflow started; a difference means the YAML was edited since")
    args = p.parse_args()

    now = config_hash(args.config)
    if not args.status:
        print(now)
        return
    if not args.id:
        p.error("--status needs --id")
    if args.expect and now != args.expect:
        sys.exit(f"[ERROR] {args.config} was edited after this workflow started (cfg {args.expect} -> {now}); restart it.")
    old = trained_hash(args.status, args.id)
    if old is None:
        sys.exit(NOT_TRAINED)
    if old == "":
        print(f"already trained, see {args.status} (config not recorded then, so not checked)")
    elif old == now:
        print(f"already trained with this config (cfg={now}), see {args.status}")
    else:
        sys.exit(
            f"[ERROR] {args.id} was trained with another config (cfg={old}, {args.config} is now {now}).\n"
            f"Restore the YAML, or train under a new label. To retrain under this label, move the region's\n"
            f"hpo_optuna/<hpo> and trained_best_optuna_<hpo> aside and delete its OK line from {args.status}."
        )


if __name__ == "__main__":
    main()
