import dask_awkward as dak 
import awkward as ak
import numpy as np
import argparse
from omegaconf import OmegaConf
from pathlib import Path

from modules.selection import filterRegion


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
    "-y",
    "--year",
    dest="year",
    default="2018",
    action="store",
    help="Year to process (2016preVFP, 2016postVFP, 2017 or 2018)",
    )
    parser.add_argument(
    "-load",
    "--load_path",
    dest="load_path",
    default="",
    action="store",
    help="path were stage2 output is saved",
    )
    parser.add_argument(
    "-save",
    "--save_path",
    dest="save_path",
    default=".",
    action="store",
    help="path where the edge validation is saved",
    )    
    parser.add_argument(
    "--edge_cfg_path",
    dest="edge_cfg_path",
    default=None,
    action="store",
    help="directory of the BDT_edges.yaml to update (default: configs/MVA/ggH/)",
    )
    sysargs = parser.parse_args()


    # extract only the signal samples (VBF and ggH)
    full_load_path = f"{sysargs.load_path}/{sysargs.year}/processed_events_sigMC_ggh_*.parquet" # ignore VBF signal sample
    events = dak.from_parquet(full_load_path)
    _, events = filterRegion(events, region="signal")
    
    
    signal_score = ak.to_numpy(events.BDT_score.compute())
    signal_wgt = ak.to_numpy(events.wgt_nominal.compute())
    signal_wgt = signal_wgt /np.sum(signal_wgt) # normalize wgt
    # target_yields = [0.3, 0.35, 0.15, 0.15, 0.05]
    # target_yields = [0.3, 0.35, 0.15625089, 0.13934911, 0.0544]
    # target_yields = [0.30457106, 0.35325641, 0.14842342, 0.13939539, 0.05435372]
    # target_yields = [0.43, 0.28, 0.14, 0.1 , 0.05]
    # target_yields = [0.23, 0.36, 0.26, 0.11, 0.04] # V2_Jan29_JecOn_TrigMatchFixed_2016UlJetIdFix_X_V2_UL_Jan18_2025_Feb15_newBinEdges
    # target_yields = [0.23, 0.36, 0.41]
    yaml_path = f"{sysargs.save_path}/target_yields.yaml"
    print(f"yaml_path: {yaml_path}")
    target_yields = OmegaConf.load(yaml_path)["target_yields"]
    print(f"target_yields: {target_yields}")

    
    print(sum(target_yields))
    if sum(target_yields) > 1.0 + 1e-6:  # tolerance for rounding in the yaml
        raise ValueError(f"target_yields sum to {sum(target_yields)} > 1: the last bin(s) could never be filled")
    target_yields_cum_sum = np.cumsum(np.array(target_yields))
    # sort data
    sorted_indices = np.argsort(signal_score)
    signal_score = signal_score[sorted_indices]
    signal_wgt =signal_wgt[sorted_indices]
    print(f"target_yields_cum_sum: {target_yields_cum_sum}")

    # Compute cumulative weights
    cumulative_weights = np.cumsum(signal_wgt)
    # Find bin edges
    sorted_data = signal_score
    bin_edges = [0.0]  # Start with the minimum value
    current_yield = 0
    target_index = 0
    
    for i, cum_weight in enumerate(cumulative_weights):
        current_yield = cum_weight 
        # print(f"current_yield : {current_yield}")
        # while, not if: one heavy event can cross several targets, each needs its edge
        while target_index < len(target_yields_cum_sum) and current_yield >= target_yields_cum_sum[target_index]:
            bin_edges.append(sorted_data[i])
            target_index += 1
        if target_index >= len(target_yields_cum_sum):
            break
    
    
    if len(bin_edges) < (len(target_yields) +1 ):
        bin_edges.append(1.1) # add the last bin edge to maximum value and a bit
    else:
        bin_edges[-1] = 1.1 # switch the last bin edge to maximum value and a bit
    print("Bin edges:", bin_edges)
    hist, _ = np.histogram(signal_score, bins=bin_edges, weights=signal_wgt)
    # sanity check
    print(f"original target_yields: {target_yields}")
    print(f"binnning histogram distribution: {hist}")
    print(f"np.sum(hist): {np.sum(hist)}")
    signal_subcat_idx = np.digitize(signal_score, bin_edges) -1 # digitize starts at one, not zero
    print(f"signal_subcat_idx: {signal_subcat_idx}")
    print(f"np.max(signal_score): {np.max(signal_score)}")


    # save the new bin edges
    if sysargs.edge_cfg_path is None:
        # Default to a repo-relative config path instead of a user-specific absolute path
        repo_root = Path(__file__).resolve().parents[2]
        config_path = repo_root / "configs" / "MVA" / "ggH" / "BDT_edges.yaml"
    else:
        # Treat edge_cfg_path as a directory containing BDT_edges.yaml
        config_path = Path(sysargs.edge_cfg_path) / "BDT_edges.yaml"
    # Load the config file
    print(f"config_path: {config_path}")
    config = OmegaConf.load(str(config_path))
    print(f"old config: {config}")
    bin_edges = [float(value) for value in bin_edges] # need to convert to 32-bit b4 writing to omegaconf
    config[sysargs.year] = bin_edges 
    print(f"new config: {config}")
    # Overwrite the yaml file
    OmegaConf.save(config, str(config_path))
    