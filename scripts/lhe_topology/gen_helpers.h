// C++ helpers for the GEN-level ggH/VBF topology study (lhe_topology.py with `level: gen`).
// Builds on lhe_helpers.h (P4 types, kinematics). Conventions (also in docs/gen_topology.md):
//   Higgs        = GenPart pdgId 25, last copy (statusFlags bit 13)
//   Born muons   = the two muons whose mother is the Higgs (before FSR)
//   bare muons   = status-1 muons whose same-flavour mother chain reaches the Higgs (after FSR)
//   dressed muon = bare muon + status-1 GenPart photons within dR < cone (GenDressedLepton cone;
//                  done here because GenDressedLepton only covers |eta| < 2.5, pT > 15 GeV)
//   GenJets      = AK4 GenJet, pT/|eta| thresholds from the config, dR(j, mu) > cone to both muons
#pragma once
#include "lhe_helpers.h"

namespace gen {

using lhe::P4;
using lhe::RVecD;
using lhe::RVecI;
using lhe::RVecP4;

template <typename TI, typename TS>
int higgsLast(const ROOT::RVec<TI>& pdg, const ROOT::RVec<TS>& flags) {
  int last = -1;
  for (int i = 0; i < (int)pdg.size(); ++i)
    if (pdg[i] == 25) {
      if ((flags[i] >> 13) & 1) return i;
      last = i;
    }
  return last;
}

// {index of mu-, index of mu+} for the Born (mother = Higgs) or bare (status 1, chain to the
// Higgs) muons; empty unless exactly one of each charge is found.
template <typename TI, typename TM, typename TS>
RVecI higgsMuons(const ROOT::RVec<TI>& pdg, const ROOT::RVec<TM>& mother, const ROOT::RVec<TS>& status, bool born) {
  int im = -1, ip = -1, nm = 0, np = 0;
  for (int i = 0; i < (int)pdg.size(); ++i) {
    if (std::abs(pdg[i]) != 13) continue;
    if (!born && status[i] != 1) continue;
    int m = mother[i];
    if (born) {
      if (m < 0 || pdg[m] != 25) continue;
    } else {
      while (m >= 0 && pdg[m] == pdg[i]) m = mother[m];
      if (m < 0 || pdg[m] != 25) continue;
    }
    if (pdg[i] == 13) { im = i; ++nm; } else { ip = i; ++np; }
  }
  return (nm == 1 && np == 1) ? RVecI{im, ip} : RVecI{};
}

template <typename TF>
P4 partP4(int i, const ROOT::RVec<TF>& pt, const ROOT::RVec<TF>& eta, const ROOT::RVec<TF>& phi, const ROOT::RVec<TF>& m) {
  return i >= 0 ? lhe::makeP4(pt[i], eta[i], phi[i], m[i]) : P4();
}

// Bare muon + all status-1 photons within dR < cone of it.
template <typename TI, typename TF>
P4 dress(const P4& mu, const ROOT::RVec<TI>& pdg, const ROOT::RVec<TI>& status, const ROOT::RVec<TF>& pt,
         const ROOT::RVec<TF>& eta, const ROOT::RVec<TF>& phi, double cone) {
  P4 out = mu;
  if (!lhe::hasPt(mu)) return out;
  for (int i = 0; i < (int)pdg.size(); ++i) {
    if (pdg[i] != 22 || status[i] != 1 || !(pt[i] > 0)) continue;
    P4 g = lhe::makeP4(pt[i], eta[i], phi[i], 0.);
    if (ROOT::Math::VectorUtil::DeltaR(g, mu) < cone) out += g;
  }
  return out;
}

// GenDressedLepton of the same pdgId closest to `mu` within dR < 0.1; pT ratio dressed(own)/dressed(Nano),
// or empty when NanoAOD has no such dressed lepton (outside its acceptance).
template <typename TI, typename TF>
RVecD nanoDressedRatio(const P4& mu, int pdgId, const ROOT::RVec<TI>& dpdg, const ROOT::RVec<TF>& dpt,
                       const ROOT::RVec<TF>& deta, const ROOT::RVec<TF>& dphi) {
  int best = -1;
  double dmin = 0.1;
  for (int i = 0; i < (int)dpdg.size(); ++i) {
    if (dpdg[i] != pdgId) continue;
    double d = ROOT::Math::VectorUtil::DeltaR(lhe::makeP4(dpt[i], deta[i], dphi[i], 0.), mu);
    if (d < dmin) { dmin = d; best = i; }
  }
  return best < 0 ? RVecD{} : RVecD{mu.Pt() / dpt[best]};
}

// Indices of GenJets passing pT/|eta| and dR > cone to both muons, sorted by pT (descending).
template <typename TF>
RVecI cleanJets(const ROOT::RVec<TF>& pt, const ROOT::RVec<TF>& eta, const ROOT::RVec<TF>& phi, const ROOT::RVec<TF>& m,
                const P4& mu1, const P4& mu2, double ptmin, double etamax, double cone) {
  RVecI idx;
  for (int i = 0; i < (int)pt.size(); ++i) {
    if (!(pt[i] > ptmin) || std::abs(eta[i]) >= etamax) continue;
    P4 j = lhe::makeP4(pt[i], eta[i], phi[i], m[i]);
    if (lhe::hasPt(mu1) && ROOT::Math::VectorUtil::DeltaR(j, mu1) <= cone) continue;
    if (lhe::hasPt(mu2) && ROOT::Math::VectorUtil::DeltaR(j, mu2) <= cone) continue;
    idx.push_back(i);
  }
  std::sort(idx.begin(), idx.end(), [&](int a, int b) { return pt[a] > pt[b]; });
  return idx;
}

// Number of GenJets passing pT/|eta| that the muon cleaning removed.
template <typename TF>
int nCleanedAway(const ROOT::RVec<TF>& pt, const ROOT::RVec<TF>& eta, double ptmin, double etamax, int nkept) {
  int n = 0;
  for (int i = 0; i < (int)pt.size(); ++i) n += pt[i] > ptmin && std::abs(eta[i]) < etamax;
  return n - nkept;
}

// Truth-matched VBF pair: positions (in the jet list) of the jets closest (dR < cone) to the two
// LHE outgoing quarks, if both are matched to different jets; ordered by jet pT.
inline RVecI truthPair(const RVecP4& jets, const RVecP4& lheQuarks, double cone) {
  if (lheQuarks.size() != 2) return {};
  RVecI pos;
  for (auto& q : lheQuarks) {
    int best = -1;
    double dmin = cone;
    for (int a = 0; a < (int)jets.size(); ++a) {
      double d = ROOT::Math::VectorUtil::DeltaR(jets[a], q);
      if (d < dmin) { dmin = d; best = a; }
    }
    if (best < 0) return {};
    pos.push_back(best);
  }
  if (pos[0] == pos[1]) return {};
  if (pos[0] > pos[1]) std::swap(pos[0], pos[1]);
  return pos;
}

inline RVecP4 select(const RVecP4& ps, const RVecI& pos) {
  RVecP4 out;
  for (int a : pos) out.push_back(ps[a]);
  return out;
}

// 1 if both pairs are defined and identical, 0 if both defined and different; empty otherwise.
inline RVecD samePair(const RVecI& a, const RVecI& b) {
  if (a.size() != 2 || b.size() != 2) return {};
  return {double(a[0] == b[0] && a[1] == b[1])};
}

template <typename TI>
RVecI flavoursAt(const RVecI& idx, const ROOT::RVec<TI>& flav) {
  RVecI out;
  for (int i : idx) out.push_back(lhe::flavourCat(flav[i]));
  return out;
}

}  // namespace gen
