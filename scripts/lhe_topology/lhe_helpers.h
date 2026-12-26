// C++ helpers for the LHE-level ggH/VBF topology study (scripts/lhe_topology/lhe_topology.py).
// Loaded with ROOT.gInterpreter.Declare; every function is called from RDataFrame Define strings.
// Conventions (also in docs/lhe_topology.md):
//   outgoing parton  = LHEPart status == 1 and |pdgId| in 1..5 or pdgId == 21 (top excluded)
//   incoming parton  = status == -1;  Higgs = pdgId 25 with status != -1
//   "optional" values are returned as a 0- or 1-element RVecD so undefined quantities
//   (eta of a pT = 0 system, phi_CS at Q_T = 0, ...) are simply not filled.
#pragma once
#include <ROOT/RVec.hxx>
#include <Math/Vector3D.h>
#include <Math/Vector4D.h>
#include <Math/VectorUtil.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>

namespace lhe {

using P4 = ROOT::Math::PxPyPzEVector;
using V3 = ROOT::Math::XYZVector;
using RVecD = ROOT::RVecD;
using RVecI = ROOT::RVecI;
using RVecP4 = ROOT::RVec<P4>;

constexpr double kMuMass = 0.1056583755;
constexpr double kTiny = 1e-6;

inline bool isQuark(int pdg) { int a = std::abs(pdg); return a >= 1 && a <= 5; }
inline bool isGluon(int pdg) { return pdg == 21; }
inline bool isParton(int pdg) { return isQuark(pdg) || isGluon(pdg); }

// Flavour category for histograms: 1=d 2=u 3=s 4=c 5=b 6=g, 0=other/none
inline int flavourCat(int pdg) { int a = std::abs(pdg); return isQuark(pdg) ? a : (isGluon(pdg) ? 6 : 0); }

inline P4 makeP4(double pt, double eta, double phi, double m) {
  ROOT::Math::PtEtaPhiMVector v(pt, eta, phi, m);
  return P4(v.Px(), v.Py(), v.Pz(), v.E());
}

inline RVecD opt(bool ok, double v) { return ok ? RVecD{v} : RVecD{}; }

// ---------------------------------------------------------------- record parsing
template <typename TI, typename TF>
RVecI outgoingPartons(const ROOT::RVec<TI>& pdg, const ROOT::RVec<TI>& st, const ROOT::RVec<TF>& pt) {
  RVecI idx;
  for (size_t i = 0; i < pdg.size(); ++i)
    if (st[i] == 1 && isParton(pdg[i])) idx.push_back(i);
  std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return pt[a] > pt[b]; });
  return idx;
}

template <typename TI>
int countIf(const RVecI& idx, const ROOT::RVec<TI>& pdg, bool quarks) {
  int n = 0;
  for (int i : idx) n += quarks ? isQuark(pdg[i]) : isGluon(pdg[i]);
  return n;
}

template <typename TF>
int countAbove(const RVecI& idx, const ROOT::RVec<TF>& pt, double ptmin) {
  int n = 0;
  for (int i : idx) n += pt[i] > ptmin;
  return n;
}

template <typename TI>
int higgsIndex(const ROOT::RVec<TI>& pdg, const ROOT::RVec<TI>& st) {
  for (size_t i = 0; i < pdg.size(); ++i)
    if (pdg[i] == 25 && st[i] != -1) return i;
  return -1;
}

// Incoming partons as massless P4s from LHEPart_incomingpz (their stored pt/eta are 0).
template <typename TI, typename TF>
P4 incomingSum(const ROOT::RVec<TI>& st, const ROOT::RVec<TF>& inpz) {
  P4 s;
  for (size_t i = 0; i < st.size(); ++i)
    if (st[i] == -1) s += P4(0, 0, inpz[i], std::abs(inpz[i]));
  return s;
}

// LHE Higgs four-momentum.  A pT = 0 particle (MC@NLO/FxFx 0-parton events) is stored with
// eta = +-1e11, which loses p_z, so p_z is then taken from momentum conservation
// (incoming - other outgoing) with the stored mass.
template <typename TI, typename TF>
P4 higgsP4(const ROOT::RVec<TI>& pdg, const ROOT::RVec<TI>& st, const ROOT::RVec<TF>& pt, const ROOT::RVec<TF>& eta,
           const ROOT::RVec<TF>& phi, const ROOT::RVec<TF>& m, const ROOT::RVec<TF>& inpz, int iH) {
  if (iH < 0) return P4();
  if (pt[iH] > kTiny && std::abs(eta[iH]) < 1e3) return makeP4(pt[iH], eta[iH], phi[iH], m[iH]);
  P4 s = incomingSum(st, inpz);
  for (size_t i = 0; i < st.size(); ++i)
    if (st[i] == 1 && (int)i != iH) s -= makeP4(pt[i], eta[i], phi[i], m[i]);
  return P4(s.Px(), s.Py(), s.Pz(), std::sqrt(s.Px() * s.Px() + s.Py() * s.Py() + s.Pz() * s.Pz() + m[iH] * m[iH]));
}

// |sum incoming - sum outgoing| (3-momentum, GeV): record-consistency check, skipping pT = 0 entries.
template <typename TI, typename TF>
double momentumResidual(const ROOT::RVec<TI>& st, const ROOT::RVec<TF>& pt, const ROOT::RVec<TF>& eta,
                        const ROOT::RVec<TF>& phi, const ROOT::RVec<TF>& m, const ROOT::RVec<TF>& inpz) {
  P4 s = incomingSum(st, inpz);
  for (size_t i = 0; i < st.size(); ++i) {
    if (st[i] != 1) continue;
    if (!(pt[i] > kTiny) || std::abs(eta[i]) > 1e3) return -1.;  // not checkable
    s -= makeP4(pt[i], eta[i], phi[i], m[i]);
  }
  return s.P();
}

// Initial state: 0 = gg, 1 = qg/gq, 2 = qq, -1 = other
template <typename TI>
int initialState(const ROOT::RVec<TI>& pdg, const ROOT::RVec<TI>& st) {
  int ng = 0, nq = 0;
  for (size_t i = 0; i < pdg.size(); ++i)
    if (st[i] == -1) { ng += isGluon(pdg[i]); nq += isQuark(pdg[i]); }
  if (ng == 2) return 0;
  if (ng == 1 && nq == 1) return 1;
  if (nq == 2) return 2;
  return -1;
}

// LHE H->mu mu decay muons: {i(mu-), i(mu+)} if exactly one status-1 mu- and mu+ exist and
// their invariant mass matches the LHE Higgs within tol (NanoAOD stores no mother index).
template <typename TI, typename TF>
RVecI lheDecayMuons(const ROOT::RVec<TI>& pdg, const ROOT::RVec<TI>& st, const ROOT::RVec<TF>& pt,
                    const ROOT::RVec<TF>& eta, const ROOT::RVec<TF>& phi, const ROOT::RVec<TF>& m,
                    int iH, double tol) {
  int im = -1, ip = -1, nm = 0, np = 0;
  for (size_t i = 0; i < pdg.size(); ++i) {
    if (st[i] != 1) continue;
    if (pdg[i] == 13) { im = i; ++nm; }
    if (pdg[i] == -13) { ip = i; ++np; }
  }
  if (nm != 1 || np != 1) return {};
  if (iH >= 0) {
    double mmm = (makeP4(pt[im], eta[im], phi[im], m[im]) + makeP4(pt[ip], eta[ip], phi[ip], m[ip])).M();
    if (std::abs(mmm - m[iH]) > tol) return {};
  }
  return {im, ip};
}

// ---------------------------------------------------------------- isotropic decay emulation
inline uint64_t splitmix64(uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}
inline double u01(uint64_t x) { return (splitmix64(x) >> 11) * (1.0 / 9007199254740992.0); }
inline uint64_t eventKey(uint64_t run, uint64_t lumi, uint64_t evt, uint64_t seed) {
  return splitmix64(seed ^ splitmix64(run ^ splitmix64(lumi ^ splitmix64(evt))));
}
// Train/test split bit, independent of the decay-angle random numbers.
inline int splitBit(uint64_t run, uint64_t lumi, uint64_t evt) { return eventKey(run, lumi, evt, 0xabcdefULL) & 1ULL; }

// Isotropic two-body decay H -> mu- mu+ in the Higgs rest frame (exact for a scalar, no FSR).
// Deterministic per event (hash of run/lumi/event/seed), so results are thread-count independent.
inline RVecP4 emulateDecay(const P4& H, uint64_t run, uint64_t lumi, uint64_t evt, uint64_t seed) {
  uint64_t key = eventKey(run, lumi, evt, seed);
  double c = 2. * u01(key) - 1., ph = 2. * M_PI * u01(key + 1);
  double mh = H.M(), e = 0.5 * mh, p = std::sqrt(std::max(0., e * e - kMuMass * kMuMass));
  double s = std::sqrt(std::max(0., 1. - c * c));
  P4 a(p * s * std::cos(ph), p * s * std::sin(ph), p * c, e), b(-a.Px(), -a.Py(), -a.Pz(), e);
  V3 beta(H.Px() / H.E(), H.Py() / H.E(), H.Pz() / H.E());
  return {ROOT::Math::VectorUtil::boost(a, beta), ROOT::Math::VectorUtil::boost(b, beta)};
}

// ---------------------------------------------------------------- kinematics
inline bool hasPt(const P4& v) { return v.Pt() > kTiny; }
inline RVecD etaOpt(const P4& v) { return opt(hasPt(v), v.Eta()); }
inline RVecD absEtaOpt(const P4& v) { return opt(hasPt(v), std::abs(v.Eta())); }
inline double dphi(const P4& a, const P4& b) { return ROOT::Math::VectorUtil::DeltaPhi(a, b); }
inline double absDphi(const P4& a, const P4& b) { return std::abs(dphi(a, b)); }
inline RVecD detaOpt(const P4& a, const P4& b) { return opt(hasPt(a) && hasPt(b), a.Eta() - b.Eta()); }
inline RVecD absDetaOpt(const P4& a, const P4& b) { return opt(hasPt(a) && hasPt(b), std::abs(a.Eta() - b.Eta())); }
inline RVecD dROpt(const P4& a, const P4& b) {
  return opt(hasPt(a) && hasPt(b), std::hypot(a.Eta() - b.Eta(), dphi(a, b)));
}
inline double safeDiv(double a, double b, double fallback = -1.) { return std::abs(b) > kTiny ? a / b : fallback; }
inline RVecD ratioOpt(double a, double b) { return opt(std::abs(b) > kTiny, a / b); }

// 3D opening angle in the lab
inline double openingAngle(const P4& a, const P4& b) { return ROOT::Math::VectorUtil::Angle(a.Vect(), b.Vect()); }

inline P4 boostToRest(const P4& v, const P4& frame) {
  V3 beta(-frame.Px() / frame.E(), -frame.Py() / frame.E(), -frame.Pz() / frame.E());
  return ROOT::Math::VectorUtil::boost(v, beta);
}

// Opening angle of the two muons in the dimuon rest frame (pi for any two-body decay; validation).
inline double openingAngleRest(const P4& a, const P4& b) {
  P4 Q = a + b;
  return ROOT::Math::VectorUtil::Angle(boostToRest(a, Q).Vect(), boostToRest(b, Q).Vect());
}

// Collins-Soper frame angles of lepton `l` (mu-) for the pair (l, lbar).  z bisects the beam
// directions in the pair rest frame, oriented along sign(Q_z) (pp: the quark direction is taken
// to follow the pair boost); x lies in the beam plane along the pair Q_T; y = z x x.
// Returns {cos theta_CS, phi_CS}; phi_CS is NaN when Q_T = 0 (x undefined).
inline RVecD csAngles(const P4& l, const P4& lbar, double ebeam) {
  P4 Q = l + lbar;
  V3 A = boostToRest(P4(0, 0, ebeam, ebeam), Q).Vect().Unit();
  V3 B = boostToRest(P4(0, 0, -ebeam, ebeam), Q).Vect().Unit();
  V3 L = boostToRest(l, Q).Vect().Unit();
  V3 z = (A - B).Unit();
  if (Q.Pz() < 0) z = -z;
  V3 s = A + B;
  double cth = L.Dot(z), phi = std::nan("");
  if (s.R() > 1e-9) {
    V3 x = -s.Unit();  // beams in the rest frame move opposite to Q_T
    x = (x - x.Dot(z) * z).Unit();
    V3 y = z.Cross(x);
    phi = std::atan2(L.Dot(y), L.Dot(x));
  }
  return {cth, phi};
}

// Helicity angle: mu- direction in the pair rest frame w.r.t. the pair direction in the lab.
inline RVecD cosHelicityOpt(const P4& l, const P4& lbar) {
  P4 Q = l + lbar;
  if (Q.P() < kTiny) return {};
  return {boostToRest(l, Q).Vect().Unit().Dot(Q.Vect().Unit())};
}

// |cos theta*| of `a` in the (a+b) rest frame w.r.t. the beam axis (production angle).
inline double absCosStar(const P4& a, const P4& b) {
  P4 Q = a + b;
  V3 v = boostToRest(a, Q).Vect();
  return v.R() > 0 ? std::abs(v.Z() / v.R()) : 0.;
}

// ---------------------------------------------------------------- parton collections
template <typename TF>
RVecP4 partonP4s(const RVecI& idx, const ROOT::RVec<TF>& pt, const ROOT::RVec<TF>& eta,
                 const ROOT::RVec<TF>& phi, const ROOT::RVec<TF>& m) {
  RVecP4 out;
  for (int i : idx) out.push_back(makeP4(pt[i], eta[i], phi[i], m[i]));
  return out;
}
template <typename T>
RVecD takeD(const ROOT::RVec<T>& v, const RVecI& idx) {
  RVecD out;
  for (int i : idx) out.push_back(v[i]);
  return out;
}
template <typename TI>
RVecI flavours(const RVecI& idx, const ROOT::RVec<TI>& pdg) {
  RVecI out;
  for (int i : idx) out.push_back(flavourCat(pdg[i]));
  return out;
}
inline RVecD rapidities(const RVecP4& ps) { RVecD o; for (auto& p : ps) o.push_back(p.Rapidity()); return o; }
inline RVecD absDphiTo(const RVecP4& ps, const P4& ref) {
  RVecD o;
  if (!hasPt(ref)) return o;
  for (auto& p : ps) o.push_back(absDphi(p, ref));
  return o;
}
inline int nForward(const RVecP4& ps, double ptmin, double absetamin) {
  int n = 0;
  for (auto& p : ps) n += p.Pt() > ptmin && std::abs(p.Eta()) > absetamin;
  return n;
}
inline double maxAbsEta(const RVecP4& ps) { double m = 0; for (auto& p : ps) m = std::max(m, std::abs(p.Eta())); return m; }
inline double minPt(const RVecP4& ps) { double m = 1e9; for (auto& p : ps) m = std::min(m, p.Pt()); return ps.empty() ? 0. : m; }
inline P4 at(const RVecP4& ps, int pos) { return (pos >= 0 && pos < (int)ps.size()) ? ps[pos] : P4(); }
template <typename TI>
int pdgAt(const RVecI& idx, const ROOT::RVec<TI>& pdg, int pos) { return (pos >= 0 && pos < (int)idx.size()) ? (int)pdg[idx[pos]] : 0; }

// 2D filling with optional axes: both values or neither.
inline RVecD asVec(double v) { return {v}; }
inline RVecD asVec(int v) { return {double(v)}; }
inline RVecD asVec(const RVecD& v) { return v; }
inline RVecD both(const RVecD& x, const RVecD& y, int which) {
  if (x.size() != 1 || y.size() != 1) return {};
  return {which == 0 ? x[0] : y[0]};
}

// ---------------------------------------------------------------- parton selections
// Position (in the pT-sorted parton list) of the parton with the largest |eta|.
inline int mostForward(const RVecP4& ps) {
  int best = -1;
  for (int a = 0; a < (int)ps.size(); ++a)
    if (best < 0 || std::abs(ps[a].Eta()) > std::abs(ps[best].Eta())) best = a;
  return best;
}

// Pair of outgoing partons with the largest invariant mass, as positions {a, b} ordered by pT.
inline RVecI maxMassPair(const RVecP4& p4s) {
  RVecI best;
  double mbest = -1;
  for (size_t a = 0; a < p4s.size(); ++a)
    for (size_t b = a + 1; b < p4s.size(); ++b) {
      double m = (p4s[a] + p4s[b]).M();
      if (m > mbest) { mbest = m; best = {(int)a, (int)b}; }  // positions in idx (already pT-sorted)
    }
  return best;
}

// Positions (in idx) of the outgoing quarks, if there are exactly two of them.  For VBF/VBS-type
// records the two quark lines are the tagging partons; events with 3 outgoing quarks
// (incoming gluon) are left ambiguous.
template <typename TI>
RVecI quarkPair(const RVecI& idx, const ROOT::RVec<TI>& pdg) {
  RVecI q;
  for (size_t a = 0; a < idx.size(); ++a)
    if (isQuark(pdg[idx[a]])) q.push_back(a);
  return q.size() == 2 ? q : RVecI{};
}

// ---------------------------------------------------------------- VBF-topology observables
// Zeppenfeld variable z* = (y_H - (y1+y2)/2) / |y1 - y2|
inline double zeppenfeld(const P4& H, const P4& j1, const P4& j2) {
  return safeDiv(H.Rapidity() - 0.5 * (j1.Rapidity() + j2.Rapidity()), std::abs(j1.Rapidity() - j2.Rapidity()), 99.);
}
// Rapidity centrality C = exp(-4/(y1-y2)^2 * (y_H - (y1+y2)/2)^2), 1 = central, 0 = outside
inline double centrality(const P4& H, const P4& j1, const P4& j2) {
  double dy = j1.Rapidity() - j2.Rapidity();
  if (std::abs(dy) < kTiny) return 0.;
  double d = H.Rapidity() - 0.5 * (j1.Rapidity() + j2.Rapidity());
  return std::exp(-4. / (dy * dy) * d * d);
}
inline int between(const P4& H, const P4& j1, const P4& j2) {
  double lo = std::min(j1.Rapidity(), j2.Rapidity()), hi = std::max(j1.Rapidity(), j2.Rapidity());
  return H.Rapidity() > lo && H.Rapidity() < hi;
}
// R_pT = |pT(H) + pT(j1) + pT(j2)| / (pT(H) + pT(j1) + pT(j2))
inline double ptBalance(const P4& H, const P4& j1, const P4& j2) {
  return safeDiv((H + j1 + j2).Pt(), H.Pt() + j1.Pt() + j2.Pt(), 0.);
}

// ---------------------------------------------------------------- multi-dimensional binning
// Flattened bin index of an N-D uniform grid (out-of-range values clamped to the edge bins).
inline int flatIndex(const RVecD& v, const RVecI& nb, const RVecD& lo, const RVecD& hi) {
  int idx = 0;
  for (size_t i = 0; i < v.size(); ++i) {
    int b = (int)std::floor((v[i] - lo[i]) / (hi[i] - lo[i]) * nb[i]);
    b = std::max(0, std::min(nb[i] - 1, b));
    idx = idx * nb[i] + b;
  }
  return idx;
}

}  // namespace lhe
