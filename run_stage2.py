"""
ggH stage-2: apply the ggH selection (modules/selection.py) to stage-1 f1_0, evaluate the BDT and save the events with
their score and sub-category for the score-edge derivation, stage-3 and the datacards. Usually run by stage2_sh.sh.

Usage, from the repo root (JVM event veto, Run 3: add --jvm_event_veto; JVMEventVeto must be in -save and --edge_cfg_path).
Backgrounds (validation plots and tables only) are the nominal processes of --sample_config:
  python run_stage2.py -load <stage1_output> -save <stage2_output> --samples data ggh vbf dy -cat ggh --fraction 1.0 \
      --year 2024 --model_name <model> --model_trainYear all --mva_base_path . --edge_cfg_path <dir of BDT_edges.yaml>
"""
import numpy as np
import pickle
import awkward as ak
import dask_awkward as dak
from distributed import Client
from omegaconf import OmegaConf

from typing import Tuple, List, Dict
import glob, os

from src.lib.MVA_functions import prepare_features, evaluate_bdt, evaluate_dnn, apply_variation
import argparse
import time
import sys
import json
# from modules.utils import removeForwardJets, fromPdDftoAkZip
from modules.selection import applyRegionCatCuts, check_jvm_label
from modules.sample_config import get_sample_dict
from modules.stage1_checks import check_stage1_dir
import time
from modules.utils import logger


DUMMY_BDT_EDGES = {  # placeholders until calculate_score_edges.py; 2025 and 2026 start from 2024
    "2026": [0.0, 0.453, 0.641, 0.804, 0.888, 1.1],
    "2025": [0.0, 0.453, 0.641, 0.804, 0.888, 1.1],
    "2024": [0.0, 0.453, 0.641, 0.804, 0.888, 1.1],
    "2023BPix": [0.0, 0.384, 0.577, 0.749, 0.852, 1.1],
    "2023": [0.0, 0.387, 0.595, 0.778, 0.870, 1.1],
    "2022postEE": [0.0, 0.371, 0.547, 0.735, 0.841, 1.1],
    "2022preEE": [0.0, 0.376, 0.551, 0.740, 0.842, 1.1],
    "2018": [0.0, 0.369, 0.506, 0.589, 0.721, 1.1],
    "2017": [0.0, 0.394, 0.518, 0.633, 0.786, 1.1],
    "2016postVFP": [0.0, 0.394, 0.521, 0.635, 0.795, 1.1],
    "2016preVFP": [0.0, 0.394, 0.523, 0.637, 0.794, 1.1],
}


def load_or_create_bdt_edges(edge_cfg_path):
    """
    Load BDT edges from YAML.
    If file does not exist, create a default dummy file.
    """

    if not edge_cfg_path:
        raise ValueError(
            "edge_cfg_path is None or empty. Please provide a valid directory via the --edge_cfg_path option."
        )

    BDTedges_load_path = os.path.join(edge_cfg_path, "BDT_edges.yaml")

    if not os.path.exists(BDTedges_load_path):
        print(f"[INFO] BDT edges file not found. Creating dummy file at: {BDTedges_load_path}")

        os.makedirs(edge_cfg_path, exist_ok=True)
        OmegaConf.save(config=DUMMY_BDT_EDGES, f=BDTedges_load_path)

    # Load edges
    edges = OmegaConf.load(BDTedges_load_path)
    for year in DUMMY_BDT_EDGES.keys() - set(map(str, edges.keys())):  # file from before a year was added
        logger.warning(f"No BDT edges for {year} in {BDTedges_load_path}: using the placeholder")
        edges[year] = DUMMY_BDT_EDGES[year]
    return edges


def split_into_n_parts(lst, n_parts):
    return [lst[i::n_parts] for i in range(n_parts)]

def prepare_features(events, features, variation="nominal"):
    features_var = []
    for trf in features:
        if "soft" in trf:
            variation_current = "nominal"
        else:
            variation_current = variation
        
        if f"{trf}_{variation_current}" in events.fields:
            features_var.append(f"{trf}_{variation_current}")
        elif trf in events.fields:
            features_var.append(trf)
        else:
            logger.info(f"Variable {trf} not found in training dataframe!")
    return features_var

def process4gghCategory(events: ak.Record, edge_cfg_path:str, year:str, model_trainYear:str, model_name:str, wgt_unc_fields=[], jec_unc_fields=[], do_6p7=False, model_base_path=".", jvm_event_veto=False, process="", dy_stitching=False) -> ak.Record:
    """
    Takes the given stage1 output, runs MVA, and returns a new 
    ak.Record with MVA score + relevant info from stage1 output
    for ggH category

    Params
    ------------------------------------------------------------
    events: ak.Record of stage1 output
    """
    # load and obtain MVA outputs
    # events["dimuon_dEta"] = np.abs(events.mu1_pt - events.mu2_pt)
    # events["dimuon_pt_log"] = np.log(events.dimuon_pt)
    # events["jj_mass_log"] = np.log(events.jj_mass)

    # # recalculate BDT variables that you're not certain is up to date from stage 1
    # min_dEta_filter  = ak.fill_none((events.mmj1_dEta < events.mmj2_dEta), value=True)
    # events["mmj_min_dEta"]  = ak.where(
    #     min_dEta_filter,
    #     events.mmj1_dEta,
    #     events.mmj2_dEta,
    # )
    # min_dPhi_filter = ak.fill_none((events.mmj1_dPhi < events.mmj2_dPhi), value=True)
    # events["mmj_min_dPhi"] = ak.where(
    #     min_dPhi_filter,
    #     events.mmj1_dPhi,
    #     events.mmj2_dPhi,
    # )
    # events["jj_dPhi"] = getDeltaPhi(events.jet1_phi, events.jet2_phi)
    
    extra_variations = wgt_unc_fields + jec_unc_fields

    # merged 2016preVFP and 2016postVFP for BDT training
    if "2016" in year:
        bdt_training_year = "2016"
    else:
        bdt_training_year = model_trainYear

    logger.info(f"bdt_training_year: {bdt_training_year}")
    model_path = f"{model_base_path}/output/bdt_{model_name}_{bdt_training_year}"
    training_feat_path = f"{model_path}/training_features.json"
    logger.info(f"trainig_feat_path: {training_feat_path}")
    with open(training_feat_path, 'r') as file:
        training_features = json.load(file)

    # load training features from the ak.Record
    for training_feature in training_features:
        if training_feature not in events.fields:
            logger.info(f"missing feature: {training_feature}")

    # ----------------------------------
    # do preprocessing
    # ----------------------------------
       
    # load fields to load
    fields2load = ["nBtagLoose_nominal", "nBtagMedium_nominal", "dimuon_mass", "wgt_nominal", 
                   # "mmj2_dEta_nominal", "mmj2_dPhi_nominal", 
                   "event", "jj_mass_nominal", "jj_dEta_nominal", "jet1_pt_nominal", "njets_nominal", "dimuon_ebe_mass_res",
            'jet2_eta_nominal', # this technically is not in BDT, but add just in case 
            'rpt_nominal', # this technically is not in BDT, but add just in case 
        # 'mmj1_dEta_nominal', 
        # 'mmj1_dPhi_nominal',  
                   
      ]

    # bdt_inputs = [ # FIXME. overwrite for testing
    #         # 'dimuon_cos_theta_cs', 
    #         # 'dimuon_phi_cs', 
    #         # 'dimuon_rapidity', 
    #         # 'dimuon_pt', 
    #         # 'jet1_eta_nominal', 
    #         # 'jet2_eta_nominal', # this technically is not in BDT, but add just in case 
    #         # 'jet1_pt_nominal', 
    #         # 'jet2_pt_nominal', 
    #         # 'jj_dEta_nominal', 
    #         # 'jj_dPhi_nominal', 
    #         # 'jj_mass_nominal', 
    #         # # 'mmj1_dEta', 
    #         # # 'mmj1_dPhi',  
    #         # 'mmj_min_dEta_nominal', 
    #         # 'mmj_min_dPhi_nominal', 
    #         # 'mu1_eta', 
    #         # 'mu1_pt_over_mass', 
    #         # 'mu2_eta', 
    #         # 'mu2_pt_over_mass', 
    #         # 'zeppenfeld_nominal',
    #         # 'njets_nominal',
    #         # 'rpt_nominal', # this technically is not in BDT, but add just in case 
    #         # # 'dimuon_ebe_mass_res_rel',
    #     ]
    # fields2load += bdt_inputs
    fields2load += training_features # add BDT inputs

    
    for variation in jec_unc_fields: # add jec unc variations
        fields2load4variation = apply_variation(fields2load, variation)
        training_feature4variation = apply_variation(training_features, variation)
        fields2load = fields2load + fields2load4variation + training_feature4variation
    fields2load = list(set(fields2load + wgt_unc_fields)) # remove redundant fields

    logger.info(f"fields2load: {fields2load}")
    # logger.info(f"training_features: {training_features}")
    # raise ValueError

    # turns out this code was unneccsary but keeping just in case ----------------------------
    # # FIXME: if there's any missing up and down variations, just plug it with the nominal value:
    # for field in fields2load:
    #     if field not in events.fields:
    #         logger.info(f"{field} not avialable in events.fields! Replacing with the nominal verion!")
    #         field2copy = None
    #         for bdt_input in bdt_inputs:
    #             bdt_input_cut = bdt_input.replace("_nominal", "")
    #             if bdt_input_cut in field:
    #                 field2copy = bdt_input
    #         logger.info(f"field2copy: {field2copy}")
    #         events[field] = events[field2copy]
    # turns out this code was unneccsary but keeping just in case ----------------------------

    # raise ValueError
    # load data to memory using compute()
    # # original start -------------------------------
    # events = ak.zip({
    #     field : events[field] for field in fields2load
    # }).compute()
    # # original end -------------------------------
    logger.info(f"fields available: {events.fields}")

    # ggH selection (mass window, b-jet veto, not VBF-tagged): modules/selection.py, the only place it is defined.
    # Always on the nominal jets, also for the JES/JER variations, so every call keeps the same events (mergeAkZips).
    events = applyRegionCatCuts(
        events,
        category="ggh",
        region_name="signal",
        process=process,  # only used by the DY VBF-filter cut
        do_vbf_filter_study=dy_stitching,
        variation="nominal",
        year=year,
        jvm_event_veto=jvm_event_veto,
    )

    logger.info(f"fields to load: {fields2load}")
    logger.info(f"fields available: {events.fields}")

    # original start -------------------------------
    events = ak.zip({
        field : events[field] for field in fields2load
    }).compute()
    # original end -------------------------------
    
    # if not do_6p7:
        # make sure to replace nans with zeros,  unless it's delta phis, in which case it's -1, as specified in line 1117 of the AN
    for field in events.fields:
        if "dPhi" in field:
            none_val = -999.0
            # none_val = -1.0 # AN's method # V2_Aug16_2025Reprod_IssueNum2
        else:
            none_val = -999.0
            # none_val = 0.0 # AN's method # V2_Aug16_2025Reprod_IssueNum2
        events[field] = ak.fill_none(events[field], value=none_val)
    
    logger.info(f"process4gghCategory year: {year}")
    parameters = {
        "models_path" : f"{model_base_path}/output/bdt_{model_name}_{bdt_training_year}",
        "year" : bdt_training_year,
    }
    logger.info(f"parameters models path: {parameters['models_path']}")
    variatons2loop = ["nominal"] + jec_unc_fields
    logger.info(f"variatons2loop: {variatons2loop}")

    # -----------------------------------------------
    # df = ak.to_dataframe(events).reset_index(drop=True)
    # # logger.info(df["jet1_eta_nominal"][:30])
    # df = removeForwardJets(df)
    # # logger.info(df["jet1_eta_nominal"][:30])
    # events = fromPdDftoAkZip(df)
    # -----------------------------------------------
    
    for variation in variatons2loop:
        # processed_events = evaluate_bdt(events, "nominal", model_name, training_features, parameters) 
        events = evaluate_bdt(events, variation, model_name, training_features, parameters) 
    processed_events = events
    # load BDT score edges for subcategory divison
    edges = load_or_create_bdt_edges(edge_cfg_path)
    edges = np.array(edges[year])
    # edges = 1-edges
    logger.info(f"subCat BDT edges: {edges}")

    for variation in variatons2loop:
        if variation == "nominal":
            score_name = "BDT_score"
            subCat_name = "subCategory_idx"
        else:
            score_name = f"BDT_score_{variation}"
            subCat_name = f"subCategory_idx_{variation}"
        BDT_score = processed_events[score_name]
        subCat_idx = np.digitize(BDT_score, edges) -1 # digitize starts at one, not zero
        processed_events[subCat_name] = subCat_idx

    
    # filter in only the variables you need to do stage3
    fields2save = [
        "dimuon_mass",
        # "BDT_score", # eval fold
        # "subCategory_idx", # eval fold
        "wgt_nominal",
        "event", 
        "dimuon_ebe_mass_res",
        # 'dimuon_ebe_mass_res_rel',
        # misc fields below ------------------
        # "BDT_score_val", # val fold
        # "BDT_score_train", # train fold
        # "subCategory_idx_val", # val fold
    ]

    # add bdt inputs for fig 6.7 ----------------------
    if do_6p7:
        bdt_inputs = [
            'dimuon_cos_theta_cs', 
            'dimuon_phi_cs', 
            'dimuon_rapidity', 
            'dimuon_pt', 
            'jet1_eta_nominal', 
            'jet2_eta_nominal', # this technically is not in BDT, but add just in case 
            'jet1_pt_nominal', 
            'jet2_pt_nominal', 
            'jj_dEta_nominal', 
            'jj_dPhi_nominal', 
            'jj_mass_nominal', 
            # 'mmj1_dEta', 
            # 'mmj1_dPhi',  
            'mmj_min_dEta_nominal', 
            'mmj_min_dPhi_nominal', 
            'mu1_eta', 
            'mu1_pt_over_mass', 
            'mu2_eta', 
            'mu2_pt_over_mass', 
            'zeppenfeld_nominal',
            'njets_nominal',
            'rpt_nominal', # this technically is not in BDT, but add just in case 
            # 'mmj1_dEta_nominal', 
            # 'mmj1_dPhi_nominal',  
        ]
        # fields2save += bdt_inputs
        fields2save += training_features
        
    # add bdt inputs for fig 6.7 ----------------------

    for field in processed_events.fields: # add all fields mentioning bdt score
        if "BDT_score" in field:
            fields2save.append(field)
        elif "subCategory_idx" in field:
            fields2save.append(field)
         
    fields2save = fields2save + wgt_unc_fields
    fields2save = list(set(fields2save)) # remove redundant mentions of fields
    processed_events = ak.zip({
        field : processed_events[field] for field in fields2save
    })

    if (year=="2018") and (len(wgt_unc_fields) > 0): #FIXME , temp hard code to add dummy prefiring wgts for 2018 
        wgt_nominal = processed_events["wgt_nominal"]
        processed_events["wgt_l1prefiring_up"] = ak.ones_like(wgt_nominal)*wgt_nominal # make copy of wgt nominal just ones_like doesn't work
        processed_events["wgt_l1prefiring_down"] = ak.ones_like(wgt_nominal)*wgt_nominal # make copy of wgt nominal just ones_like doesn't work
    return processed_events

# --samples name -> (samples.yaml background group, process-name prefix)
BACKGROUND_GROUPS = {
    "dy": ("DY", ""), "ewk": ("EWK", ""), "tt": ("TT", ""), "st": ("ST", ""),
    "ww": ("VV", "ww"), "wz": ("VV", "wz"), "zz": ("VV", "zz"), "other": ("VVV", ""),
}


def background_files(sample, year, load_path, sample_config):
    """
    {process: files} of the nominal background processes in sample_config, so that no alternative or
    overlapping sample is added. "dy" includes the VBF-filter sample if it is there (overlap: is_stitched_dy).
    """
    sample = sample.lower()
    group, prefix = BACKGROUND_GROUPS[sample]
    groups = get_sample_dict(sample_config, "background", year, ["DY", "DYVBF"] if sample == "dy" else [group])
    found = {}
    for name, processes in groups.items():
        for process in (p for p in processes if p.startswith(prefix)):
            files = sorted(glob.glob(f"{load_path}/{process}/*/*.parquet"))
            if files:
                found[process] = files
            elif name == "DY":  # without it DY would be incomplete, not just less precise
                raise FileNotFoundError(f"No parquet file for {process} in {load_path} ({sample_config})")
            else:
                logger.warning(f"No parquet file for {process} in {load_path}")
    if not found and sample != "other":
        raise FileNotFoundError(f"--samples {sample}: none of its processes is in {load_path} ({sample_config})")
    logger.info(f"[Sample] {sample}: { {p: len(f) for p, f in found.items()} }")
    return found


def remove_old_parts(save_dir, sample):
    """Delete this background's part files of an earlier run: with fewer parts now, the plots would add the rest."""
    for path in glob.glob(f"{save_dir}/processed_events_bkgMC_{sample.lower()}_[0-9]*.parquet"):
        os.remove(path)


def is_stitched_dy(processes):
    """True if DY has the VBF-filter sample: then modules/selection.py cuts the overlap on gjj_mass."""
    return any("dy_vbf_filter" in p.lower() for p in processes)


def applyUpDown(variation_base_l: list):
    """
    helper function that adds _up and _down to the variations
    """
    variation_up_l = [f"{variation}_up" for variation in variation_base_l]
    variation_down_l = [f"{variation}_down" for variation in variation_base_l]
    combined_variation_l = variation_up_l + variation_down_l
    # logger.info(f"combined_variation_l: {combined_variation_l}")
    return combined_variation_l


def mergeAkZips(ak_zips : list):
    """
    helper function that merges fields of zips from 
    ak_zips list.
    we assume that the shapes are identical for each zip
    and that there's no overlaping fields between any two zips
    """
    merged = ak_zips[0]
    for ix in range(1, len(ak_zips)):
        zip2 = ak_zips[ix]
        for key in zip2.fields:
            if key not in merged.fields:
                merged = ak.with_field(merged, zip2[key], key)
    return merged

def split_maxlen(lst, max_len):
    """
    helper function
    Split a list into chunks of at most `max_len` length.
    """
    return [lst[i:i + max_len] for i in range(0, len(lst), max_len)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
    "-save",
    "--save_path",
    dest="save_path",
    default=None,
    action="store",
    help="save path to store stage1 output files",
    )
    parser.add_argument(
    "-load",
    "--load_path",
    dest="load_path",
    default=None,
    action="store",
    help="save path to store stage1 output files",
    )
    parser.add_argument(
    "-y",
    "--year",
    dest="year",
    default="2018",
    action="store",
    help="string value of year we are calculating",
    )
    parser.add_argument(
    "-model",
    "--model_name",
    dest="model_name",
    default="",
    action="store",
    help="MVA model name to load",
    )
    parser.add_argument(
    "-trainYear",
    "--model_trainYear",
    dest="model_trainYear",
    default="",
    action="store",
    help="Year over which MVA model is trained.",
    )
    parser.add_argument(
    "-cat",
    "--category",
    dest="category",
    default="ggH",
    action="store",
    help="string value production category we're working on",
    )
    parser.add_argument(
    "-samp",
    "--samples",
    dest="samples",
    default=[],
    nargs="*",
    type=str,
    action="store",
    help="list of samples to process for stage2. Current valid inputs are data, signal and DY",
    )
    parser.add_argument(
    "-frac",
    "--fraction",
    dest="fraction",
    default=None,
    action="store",
    help="fraction value used in stage1. By default we assume it to be 1.0",
    )
    parser.add_argument(
    "--do_6p7",
    dest="do_6p7",
    default=False,
    action=argparse.BooleanOptionalAction,
    help="If true, remove fill none operation and others for producing 6.7",
    )
    parser.add_argument(
    "--do_jecUnc",
    dest="do_jecUnc",
    default=False,
    action=argparse.BooleanOptionalAction,
    help="If true, add all the fields that JEC variations is applied on",
    )
    parser.add_argument(
    "--mva_base_path",
    dest="mva_base_path",
    default=".",
    action="store",
    help="base path where MVA model is saved",
    )
    parser.add_argument(
    "--edge_cfg_path",
    dest="edge_cfg_path",
    default=None,
    action="store",
    help="path were stage2 output is saved",
    )
    parser.add_argument(
    "--sample_config",
    dest="sample_config",
    default="configs/samples/samples_DY105.yaml",
    help="YAML with the nominal background processes per year (Run-3 DY: M-105To160 + VBF filter)",
    )
    parser.add_argument(
    "--jvm_event_veto",
    dest="jvm_event_veto",
    default=False,
    action="store_true",
    help="Run 3: drop events with a jet in a jet-veto-map region (modules/selection.py). "
         "'JVMEventVeto' must be in --save_path and --edge_cfg_path.",
    )
    start_time = time.time()
    client =  Client(n_workers=30,  threads_per_worker=1, processes=True, memory_limit='30 GiB') 


    # from dask_gateway import Gateway
    # gateway = Gateway(
    #     "http://dask-gateway-k8s.geddes.rcac.purdue.edu/",
    #     proxy_address="traefik-dask-gateway-k8s.cms.geddes.rcac.purdue.edu:8786",
    # )
    # cluster_info = gateway.list_clusters()[0]# get the first cluster by default. There only should be one anyways
    # client = gateway.connect(cluster_info.name).get_client()
    # logger.info(f"client: {client}")
    # logger.info("Gateway Client created")



    
    args = parser.parse_args()
    # check for valid arguments
    check_jvm_label(args.jvm_event_veto, args.save_path)
    if args.edge_cfg_path:  # the score edges are derived from the same selection
        check_jvm_label(args.jvm_event_veto, args.edge_cfg_path)
    if args.load_path == None:
        logger.info("load path to load stage1 output is not specified!")
        raise ValueError
    if args.save_path == None:
        logger.info("save path is not specified!")
        raise ValueError
    if len(args.samples) == 0:
        logger.info("samples list is zero!")
        raise ValueError
    if args.fraction is None: # fraction == 1.0
        load_path = f"{args.load_path}/{args.year}/f1_0"
    else:
        frac_str = args.fraction.replace(".", "_")
        load_path = f"{args.load_path}/{args.year}/f{frac_str}"
        # load_path = f"{args.load_path}/{args.year}/"

    # check if compacted version exists and if yes, use that
    # compacted_load_path = f"{args.load_path}/{args.year}/compacted" 
    # if os.path.isdir(load_path): 
    #     load_path = compacted_load_path
    logger.info(f"load_path: {load_path}")
    check_stage1_dir(load_path, args.jvm_event_veto)
    category = args.category.lower()

    logger.info(f"args.samples: {args.samples}")
    is_signal_MC = False
    mva_base_path = args.mva_base_path
    for sample in args.samples:
        logger.info(f"sample: {sample}")
        is_signal_MC = False  # per sample: backgrounds after a signal must not be processed as signal
        if sample.lower() == "data":
            full_load_path = load_path+f"/data_*/*/*.parquet" # original
            # altering to match copperheadV1's stasge1 output to work with copperheadV2
            full_load_path = glob.glob(full_load_path)
        elif sample.lower() == "ggh":
            full_load_path = load_path+f"/ggh_powhegPS/*/*.parquet"
            is_signal_MC = True
        elif sample.lower() == "ggh_amcps":
            full_load_path = load_path+f"/ggh_amcPS/*/*.parquet"
            is_signal_MC = True
        elif sample.lower() == "vbf":
            # full_load_path = load_path+f"/vbf_powheg_dipole/*/*.parquet"
            # full_load_path = load_path+f"/vbf_*/*/*.parquet"
            # full_load_path = load_path+f"/vbf_*NLO/*/*.parquet"
            # vbf_powheg_herwig (PS-alternative sample) must not be added to the nominal VBF signal
            full_load_path = [f for f in glob.glob(load_path+f"/vbf_powheg*/*/*.parquet") if "/vbf_powheg_herwig/" not in f]
            is_signal_MC = True
        elif sample.lower() in BACKGROUND_GROUPS:
            bkg_files = background_files(sample, args.year, load_path, args.sample_config)
            remove_old_parts(f"{args.save_path}{'ForFig6_7' if args.do_6p7 else ''}/{args.year}", sample)
            if sample.lower() == "other" and not bkg_files:
                continue
            full_load_path = [f for files in bkg_files.values() for f in files]
        else:
            logger.info(f"[Sample] unsupported sample!")
            raise ValueError
            
        # logger.info(f"full_load_path: {full_load_path}")
        # if "data" in full_load_path:
        #     data_filelist.append(full_load_path)
        # elif ("ggh" in full_load_path) or ("vbf" in full_load_path):
        #     sig_MC_filelist.append(full_load_path)
        # else:
        #     bkg_MC_filelist.append(full_load_path)
        # logger.info(f"full_load_path: {full_load_path}")
        if not isinstance(full_load_path, list):
            filelist_big = glob.glob(full_load_path)
        else:
            filelist_big = full_load_path

            
        if sample.lower() == "dy": # high n parts bc DY is very big
            n_part_target = 3
        elif sample.lower() == "data":
            n_part_target = 2
        else:
            n_part_target = 1
        if sample.lower() == "dy":  # one process per part: the overlap cut depends on the process
            dy_stitching = is_stitched_dy(bkg_files)
            parts = [(process, part) for process, files in bkg_files.items()
                     for part in split_into_n_parts(files, n_part_target) if part]
        else:
            dy_stitching = False
            # drop empty parts (fewer files than parts, e.g. a single slim data file): dak.from_parquet([]) fails
            parts = [("", part) for part in split_into_n_parts(filelist_big, n_part_target) if part]
        filelist_l = [part for _, part in parts]
        if not filelist_l:
            raise ValueError(f"[Sample] no parquet files for {sample}: {full_load_path}")
        logger.info(f"[Sample] sample: {sample}")
        logger.info(f"[Sample] len(filelist_l): {len(filelist_l)}")
        # logger.info(f"filelist_l: {filelist_l}")
        n_partitions = len(filelist_l)
        for partition_idx in range(n_partitions):
        # for partition_idx in range(len(filelist_l)):
            process, filelist = parts[partition_idx]
            # events = dak.from_parquet(full_load_path)
            events = dak.from_parquet(filelist)
            # logger.info(f"events.fields: {events.fields}")
            target_chunksize = 150_000
            # events = events.repartition(rows_per_partition=target_chunksize) # FIXME
    
            wgt_unc_fields = []
            for field in events.fields:
                if (("wgt" in field) and not ("separate" in field)) and not ("nominal" in field):
                    wgt_unc_fields.append(field)
            if args.do_6p7:
                logger.info(f"[partition_idx:{partition_idx}] processing for figure 6.7 production, skipping weight uncertainty!")
                wgt_unc_fields = [] 
            
            is_data_sample = sample.lower() == "data"
            if args.do_jecUnc and not is_data_sample:
                from src.corrections.jet import getJecJerUncertainties
                jec_yml_path = "configs/parameters/jec.yaml"
                jec_unc_fields = getJecJerUncertainties(jec_yml_path, year=args.year) # jec_unc_fields = ["Absolute", etc]
                jec_unc_fields = applyUpDown(jec_unc_fields) # jec_unc_fields = ["Absolute_up", "Absolute_down", etc]
            else:
                jec_unc_fields =[] 
            
            # extra_fields = wgt_unc_fields + jec_unc_fields
            logger.info(f"[partition_idx:{partition_idx}] wgt_unc_fields: {wgt_unc_fields}")
            logger.info(f"[partition_idx:{partition_idx}] jec_unc_fields: {jec_unc_fields}")
            logger.info(f"[partition_idx:{partition_idx}] args.do_6p7: {args.do_6p7}")
            logger.info(f"[partition_idx:{partition_idx}] category: {category}")
            logger.info(f"[partition_idx:{partition_idx}] is_signal_MC: {is_signal_MC}")
            logger.info(f"[partition_idx:{partition_idx}] sample: {sample}")
            # logger.info(f"wgt_unc_fields: {len(wgt_unc_fields)}")
            
            logger.info("done loading events!")
            if category == "ggh":
                if is_signal_MC: # add extra fields for uncertainties in datacard
                    # processed_events = process4gghCategory(events, args.year, args.model_name, wgt_unc_fields=wgt_unc_fields, jec_unc_fields=jec_unc_fields, model_base_path=mva_base_path)
                    
                    processed_events_l = []
                    # test on only wgts first
                    logger.info(f"[partition_idx:{partition_idx}] Events field: {events.fields}")
                    logger.warning("This is first call of process4gghCategory")
                    processed_events = process4gghCategory(events, args.edge_cfg_path, args.year, args.model_trainYear, args.model_name, wgt_unc_fields=wgt_unc_fields, do_6p7=args.do_6p7, model_base_path=mva_base_path, jvm_event_veto=args.jvm_event_veto)
                    processed_events_l.append(processed_events)
    
                    smaller_jec_unc_field_l = split_maxlen(jec_unc_fields, 4)
                    for small_jec_unc_fields in smaller_jec_unc_field_l:
                        logger.info(f"[partition_idx:{partition_idx}] small_jec_unc_fields: {small_jec_unc_fields}")
                        
                        logger.info(f"[partition_idx:{partition_idx}] Events field: {events.fields}")
                        logger.warning("This is 2nd call of process4gghCategory")
                        processed_events = process4gghCategory(events, args.edge_cfg_path, args.year, args.model_trainYear, args.model_name, jec_unc_fields=small_jec_unc_fields, model_base_path=mva_base_path, jvm_event_veto=args.jvm_event_veto)
                        processed_events_l.append(processed_events)
    
                    processed_events = mergeAkZips(processed_events_l)
                    del processed_events_l
                else:
                    logger.warning(f"[partition_idx:{partition_idx}] This is 3rd call of process4gghCategory")
                    processed_events = process4gghCategory(events, args.edge_cfg_path, args.year, args.model_trainYear, args.model_name, do_6p7=args.do_6p7, model_base_path=mva_base_path, jvm_event_veto=args.jvm_event_veto,
                                                           process=process, dy_stitching=dy_stitching)
            elif category == "vbf":
                raise ValueError("run_stage2.py is ggH only; use run_stage2_vbf.py for the VBF category")
            else: 
                print ("unsupported category given!")
                raise ValueError
            # define save path and save
            logger.warning(f"[partition_idx:{partition_idx}] passed step-1")
            if args.do_6p7:
                save_path = f"{args.save_path}ForFig6_7/{args.year}"
            else:
                save_path = f"{args.save_path}/{args.year}"
            logger.info(f"[partition_idx:{partition_idx}] save_path: {save_path}")
            if not os.path.exists(save_path):
                os.makedirs(save_path)
                
            if sample.lower() == "data":
                save_filename = f"{save_path}/processed_events_data_{partition_idx}.parquet"  
            elif sample.lower() == "ggh": # signal
                save_filename = f"{save_path}/processed_events_sigMC_ggh_{partition_idx}.parquet" 
            elif sample.lower() == "ggh_amcps": # signal
                save_filename = f"{save_path}/processed_events_sigMC_ggh_amcPS_{partition_idx}.parquet" 
            elif sample.lower() == "vbf": # signal
                save_filename = f"{save_path}/processed_events_sigMC_vbf_{partition_idx}.parquet" 
            elif sample.lower() == "dy":
                save_filename = f"{save_path}/processed_events_bkgMC_dy_{partition_idx}.parquet" 
            elif sample.lower() == "ewk":
                save_filename = f"{save_path}/processed_events_bkgMC_ewk_{partition_idx}.parquet" 
            elif sample.lower() == "tt":
                save_filename = f"{save_path}/processed_events_bkgMC_tt_{partition_idx}.parquet" 
            elif sample.lower() == "st":
                save_filename = f"{save_path}/processed_events_bkgMC_st_{partition_idx}.parquet" 
            elif sample.lower() == "ww":
                save_filename = f"{save_path}/processed_events_bkgMC_ww_{partition_idx}.parquet" 
            elif sample.lower() == "wz":
                save_filename = f"{save_path}/processed_events_bkgMC_wz_{partition_idx}.parquet" 
            elif sample.lower() == "zz":
                save_filename = f"{save_path}/processed_events_bkgMC_zz_{partition_idx}.parquet" 
            elif sample.lower() == "other":
                save_filename = f"{save_path}/processed_events_bkgMC_other_{partition_idx}.parquet" 
            else:
                print ("unsupported sample given!")
                raise ValueError
            logger.info(f"[partition_idx:{partition_idx}] save_filename: {save_filename}")
        
            # delete the file if there's already same save_filename
            try:
                os.remove(save_filename)
            except:
                pass
            
            ak.to_parquet(processed_events, save_filename)
            time.sleep(3) # wait three second for stability
        
        # This is inelegant, but also save the BDT edges that were presumably used.
        # Only relevant for ggH category and when an edge configuration path is provided.
        if getattr(args, "category", None) == "ggh" and args.edge_cfg_path:
            edges = load_or_create_bdt_edges(args.edge_cfg_path)
            OmegaConf.save(config=edges, f=f'{save_path}/BDT_edges.yaml')
    
    client = Client.current()
    client.close()

    end_time = time.time()
    logger.info(f"stage2 done in {end_time-start_time} seconds")
    