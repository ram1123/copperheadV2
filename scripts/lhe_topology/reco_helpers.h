// C++ helpers for the RECO-level ggH/VBF topology study (lhe_topology.py with `level: reco`).
// Builds on lhe_helpers.h / gen_helpers.h. Mirrors the stage-1 object selection (src/copperhead_processor.py)
// as far as raw NanoAOD allows; conventions and omissions are listed in docs/reco_topology.md:
//   muons  = pT > 20 (before FSR), |eta| < 2.4, mediumId, global|tracker, pfRelIso04 (FSR-corrected) < 0.25,
//            FSR photon added as in src/corrections/fsr_recovery.py (fsr_recoveryV1)
//   jets   = AK4 PUPPI, pT > 25, |eta| < 4.7, Run-3 tightPassLepVeto (src/corrections/jet.py jet_id),
//            dR(j, mu) > 0.4 to both muons (pre-FSR directions), pT > 50 GeV for |eta| > 2.5 (2022 HE/HF cut)
#pragma once
#include "gen_helpers.h"

namespace reco {

using lhe::P4;
using lhe::RVecD;
using lhe::RVecI;
using lhe::RVecP4;

// copperhead fsr_recoveryV1 photon acceptance for muon i (-1 = no photon used).
template <typename TI, typename TF>
int fsrPhoton(int i, const ROOT::RVec<TI>& muFsrIdx, const ROOT::RVec<TF>& muPt, const ROOT::RVec<TF>& gPt,
              const ROOT::RVec<TF>& gEta, const ROOT::RVec<TF>& gRelIso, const ROOT::RVec<TF>& gDROverEt2) {
  int g = muFsrIdx[i];
  if (g < 0 || g >= (int)gPt.size()) return -1;
  bool ok = gRelIso[g] < 1.8 && gDROverEt2[g] < 0.012 && gPt[g] / muPt[i] < 0.4 && std::abs(gEta[g]) < 2.4;
  return ok ? g : -1;
}

// Per muon: FSR photon index used (or -1), for all muons in the event.
template <typename TI, typename TF>
RVecI fsrPhotons(const ROOT::RVec<TI>& muFsrIdx, const ROOT::RVec<TF>& muPt, const ROOT::RVec<TF>& gPt,
                 const ROOT::RVec<TF>& gEta, const ROOT::RVec<TF>& gRelIso, const ROOT::RVec<TF>& gDROverEt2) {
  RVecI out(muPt.size(), -1);
  for (int i = 0; i < (int)muPt.size(); ++i) out[i] = fsrPhoton(i, muFsrIdx, muPt, gPt, gEta, gRelIso, gDROverEt2);
  return out;
}

// Muon four-vector after FSR recovery (photon massless, muon with its NanoAOD mass).
template <typename TF>
P4 muonP4(int i, const RVecI& fsr, const ROOT::RVec<TF>& pt, const ROOT::RVec<TF>& eta, const ROOT::RVec<TF>& phi,
          const ROOT::RVec<TF>& m, const ROOT::RVec<TF>& gPt, const ROOT::RVec<TF>& gEta, const ROOT::RVec<TF>& gPhi) {
  if (i < 0) return P4();
  P4 mu = lhe::makeP4(pt[i], eta[i], phi[i], m[i]);
  if (fsr[i] >= 0) mu += lhe::makeP4(gPt[fsr[i]], gEta[fsr[i]], gPhi[fsr[i]], 0.);
  return mu;
}

// pfRelIso04 with the FSR photon removed from the cone, relative to the FSR-corrected pT.
template <typename TF>
RVecD isoFsr(const RVecI& fsr, const ROOT::RVec<TF>& pt, const ROOT::RVec<TF>& eta, const ROOT::RVec<TF>& phi,
             const ROOT::RVec<TF>& m, const ROOT::RVec<TF>& iso, const ROOT::RVec<TF>& gPt, const ROOT::RVec<TF>& gEta,
             const ROOT::RVec<TF>& gPhi) {
  RVecD out(pt.size());
  for (int i = 0; i < (int)pt.size(); ++i) {
    if (fsr[i] < 0) { out[i] = iso[i]; continue; }
    double ptc = muonP4(i, fsr, pt, eta, phi, m, gPt, gEta, gPhi).Pt();
    out[i] = (iso[i] * pt[i] - gPt[fsr[i]]) / ptc;
  }
  return out;
}

// Indices of muons passing the stage-1 selection (kinematics on the pre-FSR muon, iso after FSR).
template <typename TF, typename TB>
RVecI selectMuons(const ROOT::RVec<TF>& pt, const ROOT::RVec<TF>& eta, const ROOT::RVec<TB>& id, const ROOT::RVec<TB>& isGlobal,
                  const ROOT::RVec<TB>& isTracker, const RVecD& iso, double ptmin, double etamax, double isomax) {
  RVecI idx;
  for (int i = 0; i < (int)pt.size(); ++i)
    if (pt[i] > ptmin && std::abs(eta[i]) < etamax && id[i] && (isGlobal[i] || isTracker[i]) && iso[i] < isomax) idx.push_back(i);
  return idx;
}

// Run-3 NanoAODv12 tight / tightLepVeto jet ID (src/corrections/jet.py, jet_id, Run-3 jetId branch).
template <typename TI, typename TF>
bool jetIdPass(int i, const ROOT::RVec<TI>& jetId, const ROOT::RVec<TF>& eta, const ROOT::RVec<TF>& neHEF,
               const ROOT::RVec<TF>& neEmEF, const ROOT::RVec<TF>& chEmEF, const ROOT::RVec<TF>& muEF, bool lepVeto) {
  double a = std::abs(eta[i]);
  bool tight = (jetId[i] & 2) != 0;
  if (a > 2.7 && a <= 3.0) tight = tight && neHEF[i] < 0.99;
  else if (a > 3.0) tight = tight && neEmEF[i] < 0.4;
  if (lepVeto && a <= 2.7) tight = tight && muEF[i] < 0.8 && chEmEF[i] < 0.8;
  return tight;
}

inline bool farFrom(const P4& j, const P4& a, const P4& b, double cone) {
  if (lhe::hasPt(a) && ROOT::Math::VectorUtil::DeltaR(j, a) <= cone) return false;
  if (lhe::hasPt(b) && ROOT::Math::VectorUtil::DeltaR(j, b) <= cone) return false;
  return true;
}

// Indices of analysis jets, sorted by pT (descending). mu1/mu2 are the pre-FSR muon directions.
template <typename TI, typename TF>
RVecI selectJets(const ROOT::RVec<TF>& pt, const ROOT::RVec<TF>& eta, const ROOT::RVec<TF>& phi, const ROOT::RVec<TF>& m,
                 const ROOT::RVec<TI>& jetId, const ROOT::RVec<TF>& neHEF, const ROOT::RVec<TF>& neEmEF,
                 const ROOT::RVec<TF>& chEmEF, const ROOT::RVec<TF>& muEF, const P4& mu1, const P4& mu2,
                 double ptmin, double etamax, double cone, double fwdEta, double fwdPt) {
  RVecI idx;
  for (int i = 0; i < (int)pt.size(); ++i) {
    if (!(pt[i] > ptmin) || std::abs(eta[i]) >= etamax) continue;
    if (std::abs(eta[i]) > fwdEta && !(pt[i] > fwdPt)) continue;
    if (!jetIdPass(i, jetId, eta, neHEF, neEmEF, chEmEF, muEF, true)) continue;
    if (!farFrom(lhe::makeP4(pt[i], eta[i], phi[i], m[i]), mu1, mu2, cone)) continue;
    idx.push_back(i);
  }
  std::sort(idx.begin(), idx.end(), [&](int a, int b) { return pt[a] > pt[b]; });
  return idx;
}

// Number of jets passing pT/|eta|/ID/HE-HF cut that the muon cleaning removed.
template <typename TI, typename TF>
int nCleanedAway(const ROOT::RVec<TF>& pt, const ROOT::RVec<TF>& eta, const ROOT::RVec<TI>& jetId, const ROOT::RVec<TF>& neHEF,
                 const ROOT::RVec<TF>& neEmEF, const ROOT::RVec<TF>& chEmEF, const ROOT::RVec<TF>& muEF,
                 double ptmin, double etamax, double fwdEta, double fwdPt, int nkept) {
  int n = 0;
  for (int i = 0; i < (int)pt.size(); ++i) {
    if (!(pt[i] > ptmin) || std::abs(eta[i]) >= etamax) continue;
    if (std::abs(eta[i]) > fwdEta && !(pt[i] > fwdPt)) continue;
    n += jetIdPass(i, jetId, eta, neHEF, neEmEF, chEmEF, muEF, true);
  }
  return n - nkept;
}

// Stage-2 InvBtagCut inputs: {N loose, N medium} PNet b-tags among pT > ptmin, |eta| < 2.5, tight-ID, muon-cleaned jets.
template <typename TI, typename TF>
RVecI nBtag(const ROOT::RVec<TF>& pt, const ROOT::RVec<TF>& eta, const ROOT::RVec<TF>& phi, const ROOT::RVec<TF>& m,
            const ROOT::RVec<TI>& jetId, const ROOT::RVec<TF>& neHEF, const ROOT::RVec<TF>& neEmEF, const ROOT::RVec<TF>& chEmEF,
            const ROOT::RVec<TF>& muEF, const ROOT::RVec<TF>& btag, const P4& mu1, const P4& mu2, double ptmin, double etamax,
            double cone, double wpL, double wpM) {
  int nl = 0, nm = 0;
  for (int i = 0; i < (int)pt.size(); ++i) {
    if (!(pt[i] > ptmin) || std::abs(eta[i]) >= etamax) continue;
    if (!jetIdPass(i, jetId, eta, neHEF, neEmEF, chEmEF, muEF, false)) continue;
    if (!farFrom(lhe::makeP4(pt[i], eta[i], phi[i], m[i]), mu1, mu2, cone)) continue;
    nl += btag[i] > wpL;
    nm += btag[i] > wpM;
  }
  return {nl, nm};
}

// Jet veto map event filter (copperhead compute_jet_veto_eventfilter): true if any jet with pT > 15,
// tightLepVeto ID and EM fraction < 0.9 lies in a vetoed (eta, phi) cell.
template <typename TI, typename TF>
bool jetVetoed(const correction::Correction::Ref& map, const ROOT::RVec<TF>& pt, const ROOT::RVec<TF>& eta,
               const ROOT::RVec<TF>& phi, const ROOT::RVec<TI>& jetId, const ROOT::RVec<TF>& neHEF,
               const ROOT::RVec<TF>& neEmEF, const ROOT::RVec<TF>& chEmEF, const ROOT::RVec<TF>& muEF) {
  for (int i = 0; i < (int)pt.size(); ++i) {
    if (!(pt[i] > 15.) || !(chEmEF[i] + neEmEF[i] < 0.9)) continue;
    if (!jetIdPass(i, jetId, eta, neHEF, neEmEF, chEmEF, muEF, true)) continue;
    double e = std::max(-5.19, std::min(5.19, double(eta[i])));
    double p = std::max(-3.14159, std::min(3.14159, double(phi[i])));
    if (map->evaluate({std::string("jetvetomap"), e, p}) != 0.) return true;
  }
  return false;
}

// Trigger match (copperhead do_trigger_match): muon within dR <= cone of a muon TrigObj with the
// isolated single-muon filter bit (8), and pre-FSR pT >= ptmin.
template <typename TI, typename TB, typename TF>
bool trigMatched(const P4& mu, const ROOT::RVec<TI>& tid, const ROOT::RVec<TB>& tbits, const ROOT::RVec<TF>& teta,
                 const ROOT::RVec<TF>& tphi, double cone, double ptmin) {
  if (!lhe::hasPt(mu) || mu.Pt() < ptmin) return false;
  for (int i = 0; i < (int)tid.size(); ++i) {
    if (std::abs(tid[i]) != 13 || !(tbits[i] & 8)) continue;
    if (ROOT::Math::VectorUtil::DeltaR(lhe::makeP4(1., teta[i], tphi[i], 0.), mu) <= cone) return true;
  }
  return false;
}

// Selected electrons for the veto (stage-1 electron_selection, official mode).
template <typename TF, typename TB>
int nVetoElectrons(const ROOT::RVec<TF>& pt, const ROOT::RVec<TF>& eta, const ROOT::RVec<TB>& id, double ptmin, double etamax) {
  int n = 0;
  for (int i = 0; i < (int)pt.size(); ++i) {
    double a = std::abs(eta[i]);
    n += pt[i] > ptmin && a < etamax && id[i] && !(a > 1.44 && a < 1.57);
  }
  return n;
}

// 1 if reco muon i is matched (Muon_genPartIdx) to a GEN muon whose same-flavour mother chain reaches the Higgs.
template <typename TG, typename TI, typename TM>
int fromHiggs(int i, const ROOT::RVec<TG>& muGenIdx, const ROOT::RVec<TI>& pdg, const ROOT::RVec<TM>& mother) {
  if (i < 0) return 0;
  int g = muGenIdx[i];
  if (g < 0 || g >= (int)pdg.size() || std::abs(pdg[g]) != 13) return 0;
  int m = mother[g];
  while (m >= 0 && pdg[m] == pdg[g]) m = mother[m];
  return m >= 0 && pdg[m] == 25;
}

// GenJet index matched to each selected jet (Jet_genJetIdx; -1 = no GenJet, i.e. pileup or noise).
template <typename TI>
RVecI genMatch(const RVecI& idx, const ROOT::RVec<TI>& genJetIdx) {
  RVecI out;
  for (int i : idx) out.push_back(genJetIdx[i]);
  return out;
}

// Per selected jet: 1 if it has no GenJet match, for jets in [etaLo, etaHi).
inline RVecD unmatchedIn(const RVecP4& jets, const RVecI& gidx, double etaLo, double etaHi) {
  RVecD out;
  for (int a = 0; a < (int)jets.size(); ++a) {
    double e = std::abs(jets[a].Eta());
    if (e >= etaLo && e < etaHi) out.push_back(gidx[a] < 0);
  }
  return out;
}

}  // namespace reco
