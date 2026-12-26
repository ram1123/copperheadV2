import os
import glob
import pandas as pd
import dask_awkward as dak
from distributed import Client

# Run from the repo root with PYTHONPATH=$PWD (run_in_pixi.sh / enter_pixi.sh set it).
from modules.selection import applyRegionCatCuts


def compute_weighted_yields(samples: dict[str, str], region: str, year: str, weight_field: str = "wgt_nominal") -> pd.DataFrame:
    """
    samples: dict of {sample_name: directory_with_parquet_files}
    weight_field: field to sum for weighted yield
    """
    rows = []

    for sample, d in samples.items():
        parquet_glob = os.path.join(d, "*/*.parquet")
        files = glob.glob(parquet_glob)
        # print(files)
        # if not files:
        #     rows.append({"sample": sample, "path": d, "n_files": 0, "yield_wgt": 0.0, "status": "no_files"})
        #     continue

        # Read Parquet via dask_awkward
        events = dak.from_parquet(files)
        # print(events.fields)
        # _, events = filterRegion(events, region=region) # eventwise cut over region
        events = applyRegionCatCuts(
                    events,
                    "vbf",
                    region,
                    sample,
                    "nominal",
                    False,
                    year=year,
                )

        # Sum weights (lazy) -> then compute to get a scalar
        # if weight_field not in events.fields:
        #     rows.append({"sample": sample, "path": d, "n_files": len(files), "yield_wgt": None, "status": f"missing_field:{weight_field}"})
        #     continue

        # y = dak.sum(events[weight_field]).compute() 
        print(f"weight_field: {weight_field}")
        if "separate_wgt_zpt" in events.fields:
            y = dak.sum(events[weight_field]/events["separate_wgt_zpt"]).compute()
        else:
            y = dak.sum(events[weight_field]).compute() 
            
        raw_num = dak.num(events[weight_field], axis=0).compute() 
        # Ensure plain Python float (sometimes comes back numpy scalar)
        # rows.append({"sample": sample, "path": d, "n_files": len(files), "yield_wgt": float(y), "status": "ok"})
        rows.append({"year": year, "sample": sample, "region": region, "yield": float(y), "raw_num": raw_num})

    df = pd.DataFrame(rows).sort_values("sample").reset_index(drop=True)
    return df

def compare_yields(df_a: pd.DataFrame,
                   df_b: pd.DataFrame,
                   label_a="runA",
                   label_b="runB") -> pd.DataFrame:
    """
    Compare yield_wgt between two yield dataframes.
    Adds absolute and percent differences.
    """
    # keep only needed cols
    cols2keep = ["sample", "yield", "region", "year", "raw_num"]
    cols2compare = ["yield", "raw_num"]
    # a = df_a[cols2keep].rename(columns={"yield": f"yield_{label_a}", "yield": f"raw_num_{label_a}"})
    a = df_a[cols2keep].rename(columns={col : f"{col}_{label_a}" for col in cols2compare})
    b = df_b[cols2keep].rename(columns={col : f"{col}_{label_b}" for col in cols2compare})
    # b = df_b[cols2keep].rename(columns={"yield": f"yield_{label_b}"})

    # merge on sample
    df = pd.merge(a, b, on="sample", how="outer").fillna(0)

    # differences
    diff_col_name = "yield diff"
    df[diff_col_name] = df[f"yield_{label_b}"] - df[f"yield_{label_a}"]
    df[f"percent {diff_col_name}"] = 100 * df[diff_col_name] / df[f"yield_{label_a}"].replace(0, pd.NA)

    return df.sort_values("sample").reset_index(drop=True)


if __name__ == "__main__":
    client = Client(n_workers=30,  threads_per_worker=1, processes=True, memory_limit='10 GiB')
    # --------------------------------------
    # Signal region yield
    # --------------------------------------
    years = [
        # "2024",
        "2023BPix",
        "2023",
        "2022preEE",
        "2022postEE",
    ]
    df_compare_l = []
    for year in years:
        # jet horn 30 GeV cut
        label="Run3_nanoAODv12_02Feb_FilterJetsHorn30GeV"
        
        # base_path = f"/depot/cms/hmm/shar1172/hmm_ntuples/copperheadV1clean/{label}/stage1_output/{year}/compacted"
        base_path = f"/depot/cms/hmm/shar1172/hmm_ntuples/copperheadV1clean/{label}/stage1_output/{year}/f1_0"
    
        samples = {
            "DY":  f"{base_path}/dyTo2L_M-50_incl_aMCatNLO",
            # "TT":  f"{base_path}/ttjets_*",
            "ggH": f"{base_path}/ggh_powhegPS",
            "VBF": f"{base_path}/vbf_powheg*",
        }
        region="signal"
        # region="h-sidebands"
        df_yields30GeVCut = compute_weighted_yields(samples, region, year, weight_field="wgt_nominal")
        print(df_yields30GeVCut)
    
        # no jet horn 30 GeV cut
        label="Run3_nanoAODv12_02Feb_FilterJets"
        
        # base_path = f"/depot/cms/hmm/shar1172/hmm_ntuples/copperheadV1clean/{label}/stage1_output/{year}/compacted"
        base_path = f"/depot/cms/hmm/shar1172/hmm_ntuples/copperheadV1clean/{label}/stage1_output/{year}/f1_0"
    
        if year=="2024":
            samples = {
                "DY":  f"{base_path}/dyTo2Mu_M-50_aMCatNLO",
                # "TT":  f"{base_path}/ttjets_*",
                "ggH": f"{base_path}/ggh_powhegPS",
                "VBF": f"{base_path}/vbf_powheg*",
            }
        # elif "2023" in year:
        #     samples = {
        #         "DY":  f"{base_path}/dyTo2L_M-50_incl_aMCatNLO",
        #         # "TT":  f"{base_path}/ttjets_*",
        #         "ggH": f"{base_path}/ggh_powhegPS",
        #         "VBF": f"{base_path}/vbf_powheg*",
        #     }
        else:
            samples = {
                "DY":  f"{base_path}/dyTo2L_M-50_incl_aMCatNLO",
                # "TT":  f"{base_path}/ttjets_*",
                "ggH": f"{base_path}/ggh_powhegPS",
                "VBF": f"{base_path}/vbf_powheg*",
            }
        df_yields = compute_weighted_yields(samples, region, year, weight_field="wgt_nominal")
        print(df_yields)
    
        df_compare = compare_yields(df_yields, df_yields30GeVCut, "baseline", "30GeVCut")
        df_compare.to_csv(f"df_compare_{year}_reg_{region}.csv")
        print(df_compare)
        df_compare_l.append(df_compare)
    
    # df_total = pd.concat(df_compare_l)
    df_total = pd.concat(df_compare_l, ignore_index=True)
    print(df_total)
    df_total.to_csv(f"df_total_{region}.csv")
    
    # --------------------------------------
    # H-sidebands region yield with data included
    # --------------------------------------
    
    years = [
        # "2024",
        "2023BPix",
        "2023",
        "2022preEE",
        "2022postEE",
    ]
    df_compare_l = []
    for year in years:
        # jet horn 30 GeV cut
        label="Run3_nanoAODv12_02Feb_FilterJetsHorn30GeV"
        
        # base_path = f"/depot/cms/hmm/shar1172/hmm_ntuples/copperheadV1clean/{label}/stage1_output/{year}/compacted"
        base_path = f"/depot/cms/hmm/shar1172/hmm_ntuples/copperheadV1clean/{label}/stage1_output/{year}/f1_0"
    
        samples = {
            "DY":  f"{base_path}/dyTo2L_M-50_incl_aMCatNLO",
            "Data":  f"{base_path}/data*",
            # "TT":  f"{base_path}/ttjets_*",
            "ggH": f"{base_path}/ggh_powhegPS",
            "VBF": f"{base_path}/vbf_powheg*",
        }
        region="h-sidebands"
        df_yields30GeVCut = compute_weighted_yields(samples, region, year, weight_field="wgt_nominal")
        print(df_yields30GeVCut)
    
        # no jet horn 30 GeV cut
        # label="Run3_nanoAODv12_01Feb_JecJer"
        label="Run3_nanoAODv12_02Feb_FilterJets"
        
        # base_path = f"/depot/cms/hmm/shar1172/hmm_ntuples/copperheadV1clean/{label}/stage1_output/{year}/compacted"
        base_path = f"/depot/cms/hmm/shar1172/hmm_ntuples/copperheadV1clean/{label}/stage1_output/{year}/f1_0"
    
        if year=="2024":
            samples = {
                "DY":  f"{base_path}/dyTo2Mu_M-50_aMCatNLO",
                "Data":  f"{base_path}/data*",
                # "TT":  f"{base_path}/ttjets_*",
                "ggH": f"{base_path}/ggh_powhegPS",
                "VBF": f"{base_path}/vbf_powheg*",
            }
        # elif "2023" in year:
        #     samples = {
        #         "DY":  f"{base_path}/dyTo2L_M-50_incl_aMCatNLO",
        #         # "TT":  f"{base_path}/ttjets_*",
        #         "ggH": f"{base_path}/ggh_powhegPS",
        #         "VBF": f"{base_path}/vbf_powheg*",
        #     }
        else:
            samples = {
                "DY":  f"{base_path}/dyTo2L_M-50_incl_aMCatNLO",
                "Data":  f"{base_path}/data*",
                # "TT":  f"{base_path}/ttjets_*",
                "ggH": f"{base_path}/ggh_powhegPS",
                "VBF": f"{base_path}/vbf_powheg*",
            }
        df_yields = compute_weighted_yields(samples, region, year, weight_field="wgt_nominal")
        print(df_yields)
    
        df_compare = compare_yields(df_yields, df_yields30GeVCut, "baseline", "30GeVCut")
        df_compare.to_csv(f"df_compare_{year}_reg_{region}.csv")
        print(df_compare)
        df_compare_l.append(df_compare)
    
    df_total = pd.concat(df_compare_l)
    print(df_total)
    df_total.to_csv(f"df_total_{region}.csv")