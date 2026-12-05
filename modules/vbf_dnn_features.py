"""Derived VBF-DNN input features built from stored stage-1 columns (no stage-1 rerun).

Single source of truth for the "new feature" candidates, called by both
``MVA_training/VBF_run3/preprocess_dnn.py`` (pandas) and ``run_stage2_vbf.py``
(numpy views of awkward columns), so training and application cannot drift apart.

Every feature is returned as ``{name}_{variation}``. A variation is emitted only when it
actually moves an input of that feature (JES/JER for jet-based, mu_scale/mu_resol for
muon-pt-based); otherwise the consumer's usual fallback to ``{name}_nominal`` is exact.
Jets come from the stored per-variation jet1/jet2 columns (eta/phi/mass/taggers are stored
per JES/JER too, because the selected pair can change); muon eta/phi are nominal only.
Missing jets (NaN in stage-1) give the sentinel ``-1`` (counts give 0), non-finite -> -1.
Under mu_scale/mu_resol the dimuon 4-vector uses the shifted pt/eta/mass with the nominal
dimuon_phi (stage-1 stores no shifted phi; a pT scale leaves phi unchanged to first order).

Global-jet features use jet1/jet2 only (stage-1 stores two jets): exact for njets == 2,
an approximation for njets >= 3.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Mapping

import numpy as np
import yaml

_JET_YAML = Path(__file__).resolve().parents[1] / "configs" / "parameters" / "jet.yaml"

MUON_MASS = 0.1056583755
SENTINEL = -1.0

# name -> which variation families move it ("mu", "jet"); empty = nominal only
EXTRA_FEATURES: Dict[str, tuple] = {
    # dimuon
    "mm_pt_over_mass": ("mu",),
    "mm_pt_balance": ("mu",),  # pT(mumu) / (pT1 + pT2)
    "mu_pt_ratio": ("mu",),  # pT2 / pT1
    "mu_pt_sum": ("mu",),  # scalar pT1 + pT2
    "mu_pt_asym": ("mu",),  # (pT1 - pT2) / (pT1 + pT2)
    "mm_alpha_lab": (),  # 3D mu-mu opening angle in the lab
    # muon-jet (j1 = leading jet of the selected pair; j2 for the dphi variants)
    "mmj1_dy_abs": ("mu", "jet"),
    "mmj1_cos_theta_star": ("mu", "jet"),  # |cos| helicity angle of mumu in the (mumu j1) frame
    "mmj1_mass": ("mu", "jet"),
    "mu1j1_dPhi": ("jet",),
    "mu2j1_dPhi": ("jet",),
    "mu1j2_dPhi": ("jet",),
    "mu2j2_dPhi": ("jet",),
    "mu2j1_dR": ("jet",),  # muon eta/phi nominal only
    # global jets (jet1/jet2 only)
    "njets_fwd25": ("jet",),
    "jj_qvg_max": ("jet",),
    "jj_qvg_min": ("jet",),
    "jj_btag_max": ("jet",),
    "jj_btag_min": ("jet",),
    # dijet
    "jj_pt_diff": ("jet",),
    "ht_jj": ("jet",),  # pT(j1) + pT(j2) of the stored jets (= HT only for njets <= 2); 0 for no jet
}
COUNT_FEATURES = {"njets_fwd25"}

# Stored stage-1 "extended jet" columns (copperhead_processor.build_extended_jet_vars, Nov07 ntuples):
# name -> (group, fill for None/NaN). None = empty jet set (e.g. no extra jets, no jet with a valid
# tagger score); counts and pT get 0, everything else the module sentinel.
STORED_EXTRA: Dict[str, tuple] = {
    "jets_max_abs_eta_nominal": ("alljet-geom", SENTINEL),
    "jets_min_abs_eta_nominal": ("alljet-geom", SENTINEL),
    "njets_absEta_gt2p5_nominal": ("alljet-geom", 0.0),
    "jj_mass_maxAllPairs_nominal": ("alljet-geom", SENTINEL),
    "jets_max_btagPNetQvG_nominal": ("alljet-tag", SENTINEL),
    "jets_min_btagPNetQvG_nominal": ("alljet-tag", SENTINEL),
    "jets_max_btagPNetB_nominal": ("alljet-tag", SENTINEL),
    "jets_min_btagPNetB_nominal": ("alljet-tag", SENTINEL),
    "jets_max_btagUParTAK4QvG_nominal": ("alljet-tag", SENTINEL),
    "jets_min_btagUParTAK4QvG_nominal": ("alljet-tag", SENTINEL),
    "jets_max_btagUParTAK4B_nominal": ("alljet-tag", SENTINEL),
    "jets_min_btagUParTAK4B_nominal": ("alljet-tag", SENTINEL),
    "jets_max_puId_nominal": ("alljet-tag", SENTINEL),
    "jets_min_puId_nominal": ("alljet-tag", SENTINEL),
    "mujet_min_dR_nominal": ("alljet-mu", SENTINEL),
    "mujet_min_dPhi_nominal": ("alljet-mu", SENTINEL),
    "mujet_max_dPhi_nominal": ("alljet-mu", SENTINEL),
    "mmjall_min_dEta_nominal": ("alljet-mu", SENTINEL),
    "mmjall_max_dEta_nominal": ("alljet-mu", SENTINEL),
    "mu_max_abs_eta": ("alljet-mu", SENTINEL),
    "jetmet_min_dPhi_nominal": ("met", SENTINEL),
    "extrajets_min_abs_zeppenfeld_nominal": ("extrajet", SENTINEL),
    "nextrajets_between_nominal": ("extrajet", 0.0),
    "extrajets_between_max_pt_nominal": ("extrajet", 0.0),
}


def fill_stored_extra(cols: Mapping[str, np.ndarray], features: Iterable[str]) -> Dict[str, np.ndarray]:
    """``{name: filled array}`` for the requested STORED_EXTRA columns present in ``cols`` (None/NaN/inf -> fill)."""
    fields = set(cols.keys()) if hasattr(cols, "keys") else set(cols.columns)
    out = {}
    for f in features:
        if f in STORED_EXTRA and f in fields:
            x = np.asarray(cols[f], dtype=np.float64)
            out[f] = np.where(np.isfinite(x), x, STORED_EXTRA[f][1])
    return out


def _base(feature: str) -> str:
    """Strip a trailing ``_nominal`` / ``_<variation>`` to the EXTRA_FEATURES key."""
    for name in sorted(EXTRA_FEATURES, key=len, reverse=True):
        if feature == name or feature.startswith(name + "_"):
            return name
    return ""


def is_extra_feature(feature: str) -> bool:
    return bool(_base(feature))


@lru_cache(maxsize=1)
def _btag_score_by_year() -> dict:
    with open(_JET_YAML) as f:
        return {str(k): str(v) for k, v in yaml.safe_load(f)["btag_score"].items()}


def btag_score_for_year(year) -> str:
    """b-score used by jj_btag_*: `btag_score` in configs/parameters/jet.yaml, the same key stage-1
    (copperhead_processor.build_vbf_dnn_derived_vars) reads. Unknown years (e.g. pseudo-year 2025_2026) raise."""
    scores = _btag_score_by_year()
    if str(year) not in scores:
        raise ValueError(f"btag_score_for_year: no btag_score for year {year!r} in {_JET_YAML}")
    return scores[str(year)]


def _btag_years(names: set, years) -> list:
    """Unique years whose b-score is needed; jj_btag_* without a year would silently pick a tagger."""
    if not any(n.startswith("jj_btag") for n in names):
        return []
    if years is None:
        raise ValueError("[vbf_dnn_features] jj_btag_* needs the data-taking year(s) to pick the b-tagger")
    return list(dict.fromkeys(str(y) for y in np.atleast_1d(np.asarray(years, dtype=object))))


def variation_family(variation: str, fields: Iterable[str]) -> str:
    """'nominal', 'jet', 'mu' or '' (a variation that moves none of the inputs)."""
    if variation == "nominal":
        return "nominal"
    fields = set(fields)
    if f"jet1_pt_{variation}" in fields:
        return "jet"
    if f"mu1_pt_{variation}" in fields:
        return "mu"
    return ""


def _resolver(fields: set, variation: str) -> Callable[[str, bool], str]:
    def col(base: str, jet: bool) -> str:
        # jet columns are always suffixed (_nominal); muon/dimuon nominal columns are bare
        cands = [f"{base}_{variation}", f"{base}_nominal", base] if jet else [f"{base}_{variation}", base]
        for c in cands:
            if c in fields:
                return c
        raise KeyError(f"[vbf_dnn_features] no column for {base} (variation={variation})")

    return col


def required_columns(features: Iterable[str], variations: Iterable[str], fields: Iterable[str],
                     years=None) -> List[str]:
    """Stored columns needed to build ``features`` for nominal + ``variations`` (``years``: needed for jj_btag_*)."""
    fields = set(fields)
    names = {_base(f) for f in features} - {""}
    out = []
    for var in ["nominal", *variations]:
        fam = variation_family(var, fields)
        if not fam:
            continue
        col = _resolver(fields, var)
        need = _inputs_for(names, years)
        for base, jet in need:
            try:
                out.append(col(base, jet))
            except KeyError:
                if var == "nominal":
                    raise
    return list(dict.fromkeys(out))


def nominal_input_columns(features: Iterable[str], years=None) -> List[str]:
    """Stored nominal columns needed for ``features`` (muon/dimuon bare, jets ``_nominal``; ``years`` for jj_btag_*)."""
    names = {_base(f) for f in features} - {""}
    if not names:
        return []
    return [f"{b}_nominal" if jet else b for b, jet in _inputs_for(names, years)]


def _inputs_for(names: set, years=None) -> List[tuple]:
    mu = [("mu1_pt", False), ("mu2_pt", False), ("mu1_eta", False), ("mu2_eta", False),
          ("mu1_phi", False), ("mu2_phi", False)]
    mm = [("dimuon_pt", False), ("dimuon_eta", False), ("dimuon_phi", False),
          ("dimuon_mass", False), ("dimuon_rapidity", False)]
    jets = [(f"jet{i}_{v}", True) for i in (1, 2) for v in ("pt", "eta", "phi", "mass")]
    jets += [("jet1_rapidity", True), ("njets", True)]
    taggers = (["btagPNetQvG"] if any(n.startswith("jj_qvg") for n in names) else []) + list(
        dict.fromkeys(btag_score_for_year(y) for y in _btag_years(names, years)))
    tag = [(f"jet{i}_{t}", True) for i in (1, 2) for t in taggers]
    need = list(mu) + list(mm)
    if any("jj_" in n or "j1" in n or "j2" in n or n in ("njets_fwd25", "ht_jj") for n in names):
        need += jets
    if any(n.startswith(("jj_qvg", "jj_btag")) for n in names):
        need += tag
    return need


def _dphi(a, b):
    return np.abs((a - b + np.pi) % (2 * np.pi) - np.pi)


def _p4(pt, eta, phi, mass):
    px, py, pz = pt * np.cos(phi), pt * np.sin(phi), pt * np.sinh(eta)
    e = np.sqrt(px**2 + py**2 + pz**2 + mass**2)
    return e, px, py, pz


def _clean(x, valid):
    x = np.where(valid, x, SENTINEL)
    return np.where(np.isfinite(x), x, SENTINEL)


def compute_extra_features(
    cols: Mapping[str, np.ndarray],
    features: Iterable[str],
    variation: str = "nominal",
    year=None,
) -> Dict[str, np.ndarray]:
    """Return ``{f"{name}_{variation}": array}`` for the requested features.

    ``cols`` maps stored column names to 1-D numpy arrays (a pandas DataFrame works).
    Features not moved by ``variation`` are skipped (consumer falls back to nominal).
    ``year``: one year or a per-row array of years; required for jj_btag_* (picks the b-tagger).
    """
    fields = set(cols.keys()) if hasattr(cols, "keys") else set(cols.columns)
    fam = variation_family(variation, fields)
    names = [n for n in dict.fromkeys(_base(f) for f in features) if n]
    if fam != "nominal":
        names = [n for n in names if fam in EXTRA_FEATURES[n]]
    if not names:
        return {}
    col = _resolver(fields, variation)

    def g(base, jet=False):
        return np.asarray(cols[col(base, jet)], dtype=np.float64)

    out: Dict[str, np.ndarray] = {}
    mu1_pt, mu2_pt = g("mu1_pt"), g("mu2_pt")
    mm_pt, mm_mass = g("dimuon_pt"), g("dimuon_mass")
    ok = np.ones_like(mu1_pt, dtype=bool)

    lazy = {}

    def jets():
        if not lazy:
            njets = g("njets", True)
            lazy.update(
                njets=njets, has1=njets >= 1, has2=njets >= 2,
                **{f"j{i}_{v}": g(f"jet{i}_{v}", True) for i in (1, 2) for v in ("pt", "eta", "phi", "mass")},
            )
        return lazy

    for n in names:
        if n == "mm_pt_over_mass":
            v = _clean(mm_pt / mm_mass, ok)
        elif n == "mm_pt_balance":
            v = _clean(mm_pt / (mu1_pt + mu2_pt), ok)
        elif n == "mu_pt_ratio":
            v = _clean(mu2_pt / mu1_pt, ok)
        elif n == "mu_pt_sum":
            v = _clean(mu1_pt + mu2_pt, ok)
        elif n == "mu_pt_asym":
            v = _clean((mu1_pt - mu2_pt) / (mu1_pt + mu2_pt), ok)
        elif n == "mm_alpha_lab":
            e1, e2 = g("mu1_eta"), g("mu2_eta")
            cos_a = (np.cos(_dphi(g("mu1_phi"), g("mu2_phi"))) + np.sinh(e1) * np.sinh(e2)) / (
                np.cosh(e1) * np.cosh(e2)
            )
            v = _clean(np.arccos(np.clip(cos_a, -1.0, 1.0)), ok)
        elif n == "mmj1_dy_abs":
            j = jets()
            v = _clean(np.abs(g("dimuon_rapidity") - g("jet1_rapidity", True)), j["has1"])
        elif n in ("mmj1_cos_theta_star", "mmj1_mass"):
            j = jets()
            em, pxm, pym, pzm = _p4(mm_pt, g("dimuon_eta"), g("dimuon_phi"), mm_mass)
            ej, pxj, pyj, pzj = _p4(j["j1_pt"], j["j1_eta"], j["j1_phi"], j["j1_mass"])
            E, PX, PY, PZ = em + ej, pxm + pxj, pym + pyj, pzm + pzj
            if n == "mmj1_mass":
                v = _clean(np.sqrt(np.maximum(E**2 - PX**2 - PY**2 - PZ**2, 0.0)), j["has1"])
            else:
                # helicity angle: mumu direction in the (mumu j1) rest frame vs that system's lab flight direction
                P = np.sqrt(PX**2 + PY**2 + PZ**2)
                bx, by, bz = PX / E, PY / E, PZ / E
                b2 = bx**2 + by**2 + bz**2
                gam = 1.0 / np.sqrt(np.maximum(1.0 - b2, 1e-12))
                bp = bx * pxm + by * pym + bz * pzm
                k = (gam - 1.0) * bp / np.where(b2 > 0, b2, 1.0) - gam * em
                sx, sy, sz = pxm + k * bx, pym + k * by, pzm + k * bz
                cos_t = (sx * PX + sy * PY + sz * PZ) / (np.sqrt(sx**2 + sy**2 + sz**2) * P)
                v = _clean(np.abs(cos_t), j["has1"])
        elif n in ("mu1j1_dPhi", "mu2j1_dPhi", "mu1j2_dPhi", "mu2j2_dPhi"):
            j = jets()
            m, ji = n[2], n[4]
            v = _clean(_dphi(g(f"mu{m}_phi"), j[f"j{ji}_phi"]), j[f"has{ji}"])
        elif n == "mu2j1_dR":
            j = jets()
            v = _clean(np.hypot(g("mu2_eta") - j["j1_eta"], _dphi(g("mu2_phi"), j["j1_phi"])), j["has1"])
        elif n == "ht_jj":
            j = jets()
            v = np.where(j["has1"], j["j1_pt"], 0.0) + np.where(j["has2"], j["j2_pt"], 0.0)
            v = np.where(np.isfinite(v), v, 0.0)
        elif n == "njets_fwd25":
            j = jets()
            v = (j["has1"] & (np.abs(j["j1_eta"]) > 2.5)).astype(np.float64) + (
                j["has2"] & (np.abs(j["j2_eta"]) > 2.5)
            ).astype(np.float64)
        elif n.startswith(("jj_qvg", "jj_btag")):
            j = jets()
            if "qvg" in n:
                raw = [g(f"jet{i}_btagPNetQvG", True) for i in (1, 2)]
            else:
                _btag_years({n}, year)  # raises without a year
                yrs = np.asarray(year, dtype=object)
                if yrs.ndim == 0:
                    raw = [g(f"jet{i}_{btag_score_for_year(yrs.item())}", True) for i in (1, 2)]
                else:  # per-row years (multi-year training frames)
                    yrs = yrs.astype(str)
                    raw = [np.full(len(yrs), np.nan) for _ in (1, 2)]
                    for y in np.unique(yrs):
                        m = yrs == y
                        for k, i in enumerate((1, 2)):
                            raw[k][m] = g(f"jet{i}_{btag_score_for_year(y)}", True)[m]
            # tagger scores are -1 where undefined: only valid scores enter max/min
            t1, t2 = (np.where(t >= 0, t, np.nan) for t in raw)
            with np.errstate(invalid="ignore"):
                v = np.fmax(t1, t2) if n.endswith("max") else np.fmin(t1, t2)
            v = _clean(v, j["has2"])  # both invalid -> sentinel
        elif n == "jj_pt_diff":
            j = jets()
            v = _clean(j["j1_pt"] - j["j2_pt"], j["has2"])
        else:  # pragma: no cover - EXTRA_FEATURES and this chain must match
            raise KeyError(n)
        out[f"{n}_{variation}"] = v
    return out
