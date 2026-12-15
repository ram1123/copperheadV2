import numpy as np
import awkward as ak
from coffea.lookup_tools import txt_converters, rochester_lookup
import pandas as pd
import correctionlib.schemav2 as cs
from src.corrections.MuonScaRe import pt_resol, pt_scale, pt_resol_var, pt_scale_var
import correctionlib
from modules.correctionlib_file_cache import get_corrset, get_corr_input_names

def apply_roccor(events, roccor_file_path: str, is_mc:bool, test_mode=False):
    rochester_data = txt_converters.convert_rochester_file(
        roccor_file_path, loaduncs=True,
    )
    rochester = rochester_lookup.rochester_lookup(rochester_data)
    if is_mc:
        hasgen = ak.is_none(events.Muon.matched_gen.pt, axis=1) == False


        # testing start -----------------------------------------------------------
        resrng = cs.Correction(
            name="resrng",
            description="Deterministic smearing value generator",
            version=1,
            inputs=[
                cs.Variable(name="pt", type="real", description="Unsmeared jet pt"),
                cs.Variable(name="eta", type="real", description="Jet pseudorapdity"),
                cs.Variable(name="phi", type="real", description="Jet phi"),
                cs.Variable(name="charge", type="real", description="Muon charge"),
                # cs.Variable(name="event", type="real", description="Event number"),
            ],
            output=cs.Variable(name="rng", type="real"),
            data=cs.HashPRNG(
                nodetype="hashprng",
                inputs=["pt", "eta", "phi", "charge"],
                distribution="stdflat",
            )
        )
        mc_rand = resrng.to_evaluator().evaluate(
            events.Muon.pt,
            events.Muon.eta,
            events.Muon.phi,
            events.Muon.charge,
            # events.event,
        )
        # print(f"mc_rand: {ak.to_numpy(ak.flatten(mc_rand.compute()))}")
        # mc_rand = ak.unflatten(mc_rand, ak.num(events.Muon.pt, axis=1))

        # testing end --------------------------------------------------------------


        mc_kspread = rochester.kSpreadMC(
            events.Muon.charge,
            events.Muon.pt,
            events.Muon.eta,
            events.Muon.phi,
            events.Muon.matched_gen.pt,
        )

        mc_ksmear = rochester.kSmearMC(
            events.Muon.charge,
            events.Muon.pt,
            events.Muon.eta,
            events.Muon.phi,
            events.Muon.nTrackerLayers,
            mc_rand,
        )
        errspread = rochester.kSpreadMCerror(
            events.Muon.charge,
            events.Muon.pt,
            events.Muon.eta,
            events.Muon.phi,
            events.Muon.matched_gen.pt,
        )
        errsmear = rochester.kSmearMCerror(
            events.Muon.charge,
            events.Muon.pt,
            events.Muon.eta,
            events.Muon.phi,
            events.Muon.nTrackerLayers,
            mc_rand,
        )
        # hasgen_flat = np.array(ak.flatten(hasgen))
        corrections = ak.ones_like(events.Muon.pt)
        corrections = ak.where(hasgen, mc_kspread, corrections)
        corrections = ak.where((~hasgen), mc_ksmear, corrections)
        # corrections[hasgen] = mc_kspread
        # corrections[~hasgen] = mc_ksmear

        errors = ak.ones_like(events.Muon.pt)
        errors = ak.where(hasgen, errspread, errors)
        errors = ak.where((~hasgen), errsmear, errors)
        # errors[hasgen] = np.array(ak.flatten(errspread))
        # errors[~hasgen] = np.array(ak.flatten(errsmear))

        # corrections = ak.unflatten(corrections, ak.num(events.Muon.pt, axis=1))
        # errors = ak.unflatten(errors, ak.num(events.Muon.pt, axis=1))

    else:
        corrections = rochester.kScaleDT(
            events.Muon.charge, events.Muon.pt, events.Muon.eta, events.Muon.phi
        )
        errors = rochester.kScaleDTerror(
            events.Muon.charge, events.Muon.pt, events.Muon.eta, events.Muon.phi
        )
    # print(f"corrections: {ak.to_numpy(ak.flatten(corrections.compute()))}")
    events["Muon", "pt_roch"] = events.Muon.pt * corrections
    events["Muon", "pt_roch_up"] = events.Muon.pt_roch + events.Muon.pt * errors
    events["Muon", "pt_roch_down"] = events.Muon.pt_roch - events.Muon.pt * errors


def apply_KitMuScaleRe_Run3(events, roccor_file_path: str, is_mc:bool, test_mode=False, pt_min=26.0):
    # pt_min: ScaRe leaves pT below it uncorrected (configs/parameters/muon.yaml muon_scare_pt_min)
    cset = get_corrset(roccor_file_path)
    if is_mc: # MC: both scale correction to gen Z peak AND resolution correction to Z width in data

        events["Muon", "ptscalecorr"] = pt_scale(
            0, # 1 for data, 0 for mc
            events.Muon.pt,
            events.Muon.eta,
            events.Muon.phi,
            events.Muon.charge,
            cset,
            nested=True,
            pt_min=pt_min,
        )

        events["Muon", "ptcorr"] = pt_resol( # TODO: find out why pt_scale isn't used for ptcorr for MC, bc for data pt_scale is used
            events.Muon.ptscalecorr,
            events.Muon.eta,
            events.Muon.nTrackerLayers,
            cset,
            events, # for more muon variables
            nested=True,
            pt_min=pt_min,
        )

        # uncertainties
        events["Muon", "ptscalecorr_up"] = pt_scale_var(
            events.Muon.ptcorr,
            events.Muon.eta,
            events.Muon.phi,
            events.Muon.charge,
            "up",
            cset,
            nested=True
        )
        events["Muon", "ptscalecorr_dn"] = pt_scale_var(
            events.Muon.ptcorr,
            events.Muon.eta,
            events.Muon.phi,
            events.Muon.charge,
            "dn",
            cset,
            nested=True
        )

        events["Muon", "ptcorr_resolup"] = pt_resol_var(
            events.Muon.ptscalecorr,
            events.Muon.ptcorr,
            events.Muon.eta,
            "up",
            cset,
            nested=True
        )
        events["Muon", "ptcorr_resoldn"] = pt_resol_var(
            events.Muon.ptscalecorr,
            events.Muon.ptcorr,
            events.Muon.eta,
            "dn",
            cset,
            nested=True
        )
        events["Muon", "pt_roch_scale_up"] = events["Muon", "ptscalecorr_up"]
        events["Muon", "pt_roch_scale_down"] = events["Muon", "ptscalecorr_dn"]
        events["Muon", "pt_roch_resol_up"] = events["Muon", "ptcorr_resolup"]
        events["Muon", "pt_roch_resol_down"] = events["Muon", "ptcorr_resoldn"]
    else: # data
        events["Muon", "ptcorr"] = pt_scale(
            1, # 1 for data, 0 for mc
            events.Muon.pt,
            events.Muon.eta,
            events.Muon.phi,
            events.Muon.charge,
            cset,
            nested=True, # for awkward arrays. Set False for 1d arrays
            pt_min=pt_min,
        )
        events["Muon", "pt_roch_scale_up"] = pt_scale_var(
            events.Muon.ptcorr,
            events.Muon.eta,
            events.Muon.phi,
            events.Muon.charge,
            "up",
            cset,
            nested=True,
        )
        events["Muon", "pt_roch_scale_down"] = pt_scale_var(
            events.Muon.ptcorr,
            events.Muon.eta,
            events.Muon.phi,
            events.Muon.charge,
            "dn",
            cset,
            nested=True,
        )

    # rename the rochester corrected pt to one we use
    events["Muon", "pt_roch"] = events["Muon", "ptcorr"]


# Fields written by apply_KitMuScaleRe_Run3 (MC adds the scale/resolution intermediates)
_SCARE_FIELDS = (
    "ptcorr", "pt_roch", "pt_roch_scale_up", "pt_roch_scale_down",
    "ptscalecorr", "ptscalecorr_up", "ptscalecorr_dn", "ptcorr_resolup", "ptcorr_resoldn",
    "pt_roch_resol_up", "pt_roch_resol_down",
)


def apply_KitMuScaleRe_Run3_bs_split(events, bs_file: str, nonbs_file: str, is_bsc, is_mc: bool, pt_min=26.0):
    """ScaRe per muon: VXBS payload (bs_file) where pT is beam-spot constrained (is_bsc),
    regular payload (nonbs_file) where it is NanoAOD pT. Smearing seeds depend only on the muon,
    so both passes see the same random numbers."""
    apply_KitMuScaleRe_Run3(events, nonbs_file, is_mc, pt_min=pt_min)
    nonbs = {f: events.Muon[f] for f in _SCARE_FIELDS if f in events.Muon.fields}
    apply_KitMuScaleRe_Run3(events, bs_file, is_mc, pt_min=pt_min)
    for f, val in nonbs.items():
        events["Muon", f] = ak.where(is_bsc, events.Muon[f], val)
