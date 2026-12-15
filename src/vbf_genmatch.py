"""
VBF gen-matching study columns (stage-1 switch save_vbf_genmatch; MC, nominal only).
Truth = outgoing LHE partons; VBF partons = the two outgoing quarks, matched to jets by dR, dpT, AND, OR.
Definitions, column list and validation: docs/vbf_genmatch.md. Thresholds: configs/parameters/jet.yaml vbf_genmatch.
"""
import awkward as ak
import numpy as np

CRITERIA = ("dr", "dpt", "and", "or")
N_OUT = 3  # outgoing LHE partons stored per event; VBF at NLO has at most 3
# vbfq_category: 0 = fewer than 2 outgoing quarks, 1 = 2 quarks, 2 = 2 quarks + gluon(s), 3 = 3+ quarks (ambiguous pair)
THREE_QUARK_RULES = ("maxmqq", "leadpt", "maxdeta")


def outgoing_lhe_partons(lhe):
    """Outgoing LHE quarks (|pdgId| <= 5) and gluons (pdgID == 21), pT-sorted; pT=0 rows carry eta=+-1e11 placeholders, dropped."""
    apid = np.abs(lhe.pdgId)
    out = lhe[(lhe.status == 1) & ((apid <= 5) | (apid == 21)) & (lhe.pt > 0)]
    return out[ak.argsort(out.pt, axis=1, ascending=False)]


def _dr(eta1, phi1, eta2, phi2):
    dphi = (phi1 - phi2 + np.pi) % (2 * np.pi) - np.pi
    return np.sqrt((eta1 - eta2) ** 2 + dphi**2)


def _inv_mass(a, b):
    def p4(x):
        return x.pt * np.cos(x.phi), x.pt * np.sin(x.phi), x.pt * np.sinh(x.eta), np.sqrt((x.pt * np.cosh(x.eta)) ** 2 + x.mass**2)

    (ax, ay, az, ae), (bx, by, bz, be) = p4(a), p4(b)
    return np.sqrt(np.maximum((ae + be) ** 2 - (ax + bx) ** 2 - (ay + by) ** 2 - (az + bz) ** 2, 0.0))


def _metrics(p, objs):
    """dR and |pT(obj) - pT(p)| / pT(p) of the event-level parton p to every obj: [event][obj], None where obj is None."""
    return _dr(p.eta, p.phi, objs.eta, objs.phi), np.abs(objs.pt - p.pt) / p.pt


def _rank(dr, rel, crit, dr_max, dpt_rel_max):
    """Per-obj ranking metric for `crit` (smaller = better); inf where the obj fails the criterion."""
    pass_dr, pass_dpt = dr < dr_max, rel < dpt_rel_max
    ok, metric = {
        "dr": (pass_dr, dr),
        "dpt": (pass_dpt, rel),
        "and": (pass_dr & pass_dpt, dr),
        "or": (pass_dr | pass_dpt, dr),
    }[crit]
    return ak.fill_none(ak.where(ok, metric, np.inf), np.inf, axis=-1)


def _best_two(r):
    """[(index, metric) of the best obj, (index, metric) of the second best]; index -1 / metric inf if none passes."""
    order = ak.pad_none(ak.argsort(r, axis=1), 2, axis=1)
    val = ak.pad_none(ak.sort(r, axis=1), 2, axis=1)
    out = []
    for k in (0, 1):
        v = ak.fill_none(val[:, k], np.inf)
        i = ak.fill_none(order[:, k], -1)
        out.append((ak.where(v < np.inf, i, -1), v))
    return out


def _one_to_one(r1, r2):
    """Matched obj index of partons 1 and 2; a shared best obj goes to the better metric, the other takes its next."""
    (a1, va1), (a2, _) = _best_two(r1)
    (b1, vb1), (b2, _) = _best_two(r2)
    clash = (a1 >= 0) & (a1 == b1)
    first_keeps = va1 <= vb1
    return ak.where(clash & ~first_keeps, a2, a1), ak.where(clash & first_keeps, b2, b1)


def vbf_parton_pair(partons, rule="maxmqq"):
    """VBF parton pair (q1 = higher pT) from the outgoing quarks, their positions in `partons`, and vbfq_category."""
    if rule not in THREE_QUARK_RULES:
        raise ValueError(f"vbf_genmatch three_quark_rule {rule!r} not in {THREE_QUARK_RULES}")
    pidx = ak.local_index(partons, axis=1)
    isq = np.abs(partons.pdgId) <= 5
    quarks, qidx = partons[isq], pidx[isq]
    nq, ng = ak.sum(isq, axis=1), ak.sum(partons.pdgId == 21, axis=1)
    c = ak.argcombinations(quarks, 2, fields=["i", "k"])  # i < k, so quarks[i] has the higher pT
    qi, qk = quarks[c.i], quarks[c.k]
    # with exactly 2 quarks there is one combination and every rule returns it
    score = {
        "maxmqq": lambda: _inv_mass(qi, qk),
        "leadpt": lambda: ak.values_astype((c.i == 0) & (c.k == 1), np.float64),
        "maxdeta": lambda: np.abs(qi.eta - qk.eta),
    }[rule]()
    best = ak.argmax(score, axis=1, keepdims=True)
    q1, q2 = ak.firsts(qi[best]), ak.firsts(qk[best])
    i1, i2 = ak.firsts(qidx[c.i][best]), ak.firsts(qidx[c.k][best])
    category = ak.where(nq >= 3, 3, ak.where(nq == 2, ak.where(ng > 0, 2, 1), 0))
    return q1, q2, i1, i2, category


def genjet_acceptance(genjets, muons, pt_cut, eta_cut):
    """
    GenJet mask for the genacc chain: the pT and |eta| cuts of copperhead_processor.jet_loop and the cleaning
    dR > 0.4 to the selected muons, else the H->mumu muons are GenJets of their own. muons: [(eta, phi)] per event,
    the fields jet_loop cleans reco jets against (reco muons: their offset from the gen muon is far below 0.4); a
    missing muon removes nothing, as in jet_loop. The HE/HF pT cuts (JME forward mitigation on corrected reco-jet pT) are
    not applied, by analysis choice: the reco-genacc gap includes them. Jet ID, PU ID, rawFactor and nConstituents have
    no GenJet equivalent.
    """
    ok = (genjets.pt > pt_cut) & (np.abs(genjets.eta) < eta_cut)
    for mu_eta, mu_phi in muons:
        mu_eta, mu_phi = ak.fill_none(mu_eta, np.inf), ak.fill_none(mu_phi, 0.0)  # never None after the nmuons cut; strips pad_none's option type
        ok = ok & (_dr(mu_eta, mu_phi, genjets.eta, genjets.phi) > 0.4)
    return ok


def build_vbf_genmatch_vars(events, jets, cfg, genacc_mask, variation="nominal"):
    """
    Stage-1 columns of the VBF gen-matching study (names in docs/vbf_genmatch.md).
    jets: the selected jets of the jet loop (jet1/jet2 = positions 0/1); cfg: the vbf_genmatch parameter block;
    genacc_mask: genjet_acceptance() of events.GenJet.
    """
    # no defaults: a missing or misspelled key must fail, not silently change the truth definition
    dr_max, dpt_rel_max, rule = float(cfg["dr_max"]), float(cfg["dpt_rel_max"]), str(cfg["three_quark_rule"])
    out = {}

    lhe = events.LHEPart
    partons = outgoing_lhe_partons(lhe)
    apid = np.abs(partons.pdgId)
    out["lhe_nOutQuarks"] = ak.sum(apid <= 5, axis=1)
    out["lhe_nOutGluons"] = ak.sum(apid == 21, axis=1)
    out["lhe_nOutPartons"] = ak.num(partons, axis=1)
    out["lhe_nInGluons"] = ak.sum((lhe.status == -1) & (lhe.pdgId == 21), axis=1)

    genjets = events.GenJet
    gidx = jets.genJetIdx
    chains = {
        "reco": jets,
        # selected jets via their own GenJet: same positions as `jets`, None (never matched) without a GenJet
        "gen": genjets[ak.mask(gidx, (gidx >= 0) & (gidx < ak.num(genjets, axis=1)))],
    }
    # truth acceptance with the base jet pT/eta cuts (no HE/HF cut); positions = NanoAOD GenJet indices
    genacc = ak.mask(genjets, genacc_mask)

    def rank_of(p, objs):
        dr, rel = _metrics(p, objs)
        return {crit: _rank(dr, rel, crit, dr_max, dpt_rel_max) for crit in CRITERIA}, dr, rel

    # every outgoing parton (incl. a gluon or 3rd quark), not one-to-one: lets offline code apply another pair rule
    padded = ak.pad_none(partons, N_OUT, axis=1, clip=True)
    for i in range(N_OUT):
        p = padded[:, i]
        for f in ("pt", "eta", "phi", "pdgId"):
            out[f"lhe_out{i + 1}_{f}"] = p[f]
        for chain, objs in chains.items():
            ranks, _, _ = rank_of(p, objs)
            for crit, r in ranks.items():
                out[f"lhe_out{i + 1}_jetidx_{chain}_{crit}_{variation}"] = _best_two(r)[0][0]

    q1, q2, i1, i2, category = vbf_parton_pair(partons, rule)
    out["vbfq_category"] = category
    out["vbfq_mqq"] = _inv_mass(q1, q2)
    out["vbfq_deta"] = np.abs(q1.eta - q2.eta)
    for n, (q, iq) in enumerate(((q1, i1), (q2, i2)), start=1):
        for f in ("pt", "eta", "phi", "pdgId"):
            out[f"vbfq{n}_{f}"] = q[f]
        out[f"vbfq{n}_lheidx"] = ak.fill_none(iq, -1)

    for chain, objs in {**chains, "genacc": genacc}.items():
        sfx = "" if chain == "genacc" else f"_{variation}"  # genacc does not depend on reco jets
        ranks = []
        for n, q in enumerate((q1, q2), start=1):
            rk, dr, rel = rank_of(q, objs)
            ranks.append(rk)
            # nearest obj in dR and its pT ratio, and the smallest relative dpT: for threshold scans offline
            dr_f = ak.fill_none(dr, np.inf, axis=-1)
            imin = ak.argmin(dr_f, axis=1, keepdims=True)
            mindr = ak.firsts(dr_f[imin])
            found = ak.fill_none(mindr < np.inf, False)
            out[f"vbfq{n}_{chain}_mindr{sfx}"] = ak.mask(mindr, found)
            out[f"vbfq{n}_{chain}_ptratio{sfx}"] = ak.mask(ak.firsts((objs.pt / q.pt)[imin]), found)
            mindpt = ak.min(ak.fill_none(rel, np.inf, axis=-1), axis=1)
            out[f"vbfq{n}_{chain}_mindpt{sfx}"] = ak.mask(mindpt, ak.fill_none(mindpt < np.inf, False))
        name = "genjetidx" if chain == "genacc" else f"jetidx_{chain}"
        for crit in CRITERIA:
            m1, m2 = _one_to_one(ranks[0][crit], ranks[1][crit])
            out[f"vbfq1_{name}_{crit}{sfx}"] = m1
            out[f"vbfq2_{name}_{crit}{sfx}"] = m2
            if chain == "genacc":
                continue
            # analysis pair = the two leading selected jets (positions 0, 1)
            for k in (0, 1):
                out[f"jet{k + 1}_vbfq_{chain}_{crit}_{variation}"] = ak.where(m1 == k, 1, ak.where(m2 == k, 2, 0))
            in_pair = [ak.values_astype((m == 0) | (m == 1), np.int32) for m in (m1, m2)]
            out[f"jj_nvbfq_{chain}_{crit}_{variation}"] = in_pair[0] + in_pair[1]
    return out
