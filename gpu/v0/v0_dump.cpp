// V0 harness: print stock BdNMC function values, with their inputs, at full precision (%.17g).
// tests/test_v0.py reads the file and compares the JAX port function by function (gpu-bdnmc-plan.md, V0).
// Inputs are fixed formulas, not random numbers, so the file is the same on every build.
// Build and run: see v0/README.md.
#include "DMscattering.h"
#include "detector.h"
#include "branchingratios.h"
#include "sanfordwang.h"
#include "BMPT_dist.h"
#include "Particle.h"
#include "Proton_Brem_Distribution.h"
#include "constants.h"
#include "Parameter.h"
#include "Integrator.h"
#include "minimization.h"
#include "decay.h"
#include "../BdNMC_LANL/src/DMNscattering.h"
#include "../BdNMC_LANL/src/DMNscattering_Baryonic.h"
#include <functional>
// Scatter.h's, Model.h's and Proton_Brem.h's own includes first, so that only their classes see the defines:
// Pion_Inelastic's kinematics, cross section and tables, Pseudoscalar's cross sections and Proton_Brem's rate are
// private or protected members, read here without changing stock
#include <iostream>
#include <list>
#include <memory>
#include <vector>
#include "Random.h"
#include "DMgenerator.h"
#include "Distribution.h"
#include "Kinematics.h"
#define private public
#define protected public
#include "Scatter.h"
#include "Model.h"
#include "Proton_Brem.h"
#undef protected
#undef private

#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>

// file-scope functions of Scalar_Mediator.cpp and SignalDecay.cpp that no header declares
double sigma_pp(double s);
double decay_probability(double t1, double t2, double lifetime);

static void ray(int k, double scale, double &px, double &py, double &pz) {
    px = scale * 0.01 * std::sin(1.7 * k);
    py = scale * 0.01 * std::cos(0.9 * k) - scale * 0.004;
    pz = scale * (1.0 + 0.1 * std::sin(0.3 * k));
}

int main() {
    const double m = 0.005, mv = 0.1, kap = 1e-3, alD = 0.1;
    // Electron scattering on an (E, Ee) grid.
    for (int i = 0; i < 40; i++) {
        double E = 0.02 * std::pow(1.2, i);
        double emax = EeTMax(E, m), emin = EeTMin(E, m);
        std::printf("EeTMax %.17g %.17g\n", E, emax);
        std::printf("EeTMin %.17g %.17g\n", E, emin);
        std::printf("sigma2 %.17g %.17g %.17g %.17g\n", E, std::min(0.9, emax), std::max(0.035, emin),
                    sigma2(E, m, mv, kap, alD, std::min(0.9, emax), std::max(0.035, emin)));
        for (int j = 0; j <= 10; j++) {
            double Ee = emin + (emax - emin) * j / 10.0;
            std::printf("dsigmadEe %.17g %.17g %.17g\n", Ee, E, dsigmadEe(Ee, E, m, mv, kap, alD));
            if (Ee > MASS_ELECTRON)
                std::printf("ThetaEe %.17g %.17g %.17g\n", Ee, E, ThetaEe(Ee, E, m));
        }
    }
    // Detector path lengths on fixed rays from the origin.
    detector_sphere sph(0.0, -1.9, 491.0, 5.0);
    detector_cuboid cub(0.0, -2.0, 500.0, 3.0, 3.0, 10.0, 0.0, 0.0, 0.0);
    detector_cuboid rot(0.5, -2.0, 500.0, 3.0, 4.0, 10.0, 0.3, 0.05, -0.2);
    // cylinders: along the beam, tilted, and across the beam (the unit tests' three)
    detector_cylinder cyl(0.0, -2.0, 500.0, 10.0, 3.0, 0.0, 0.0);
    detector_cylinder cyt(0.5, -2.0, 500.0, 8.0, 2.5, 0.3, 0.5);
    detector_cylinder cyx(0.0, -1.0, 500.0, 6.0, 2.0, pi / 2, 0.0);
    for (int k = 0; k < 2000; k++) {
        double px, py, pz;
        ray(k, 1.0 + 0.01 * k, px, py, pz);
        Particle dm(m);
        dm.ThreeMomentum(px, py, pz);
        std::printf("Ldet_sphere %.17g %.17g %.17g %.17g\n", px, py, pz, sph.Ldet(dm));
        std::printf("Ldet_cuboid %.17g %.17g %.17g %.17g\n", px, py, pz, cub.Ldet(dm));
        std::printf("Ldet_rotated %.17g %.17g %.17g %.17g\n", px, py, pz, rot.Ldet(dm));
        std::printf("Ldet_cylinder %.17g %.17g %.17g %.17g\n", px, py, pz, cyl.Ldet(dm));
        std::printf("Ldet_cylinder_tilted %.17g %.17g %.17g %.17g\n", px, py, pz, cyt.Ldet(dm));
        std::printf("Ldet_cylinder_across %.17g %.17g %.17g %.17g\n", px, py, pz, cyx.Ldet(dm));
    }
    // Branching ratios (the Vnum normalisation).
    for (double mx : {0.001, 0.005, 0.02, 0.045}) {
        std::printf("brpi0_to_gamma_dm_dm %.17g %.17g\n", mx, brpi0_to_gamma_dm_dm(mv, mx, kap, alD));
        std::printf("brpi0toVgamma %.17g %.17g\n", mx, brpi0toVgamma(mv, mx, kap, alD));
        std::printf("brV_to_dm_dm %.17g %.17g\n", mx, brV_to_dm_dm(mv, mx, kap, alD));
    }
    // Parent densities.
    sanfordwang sw("pi0_sanfordwang");
    BMPT bmpt(120.0, 12, PDG::PI0);
    for (int i = 1; i <= 40; i++) {
        for (int j = 1; j <= 40; j++) {
            double p = 7.89 * i / 40.0, th = (pi / 2) * j / 40.0;
            std::printf("sanfordwang %.17g %.17g %.17g\n", p, th, std::sin(th) * (sw.swpim(p, th) + sw.swpip(p, th)));
            double pb = 110.0 * i / 40.0, tb = 0.2 * std::pow(j / 40.0, 2);
            std::printf("bmpt_ics %.17g %.17g %.17g\n", pb, tb, bmpt.Invariant_Cross_Section(pb, tb));
        }
    }
    // Proton bremsstrahlung: the splitting function, d2N (called with pT in its pT^2 slot, as stock's sampler and
    // rate integral call it) and V_prod_rate for the two generic brem windows. The constructor prints its mode.
    for (int i = 0; i <= 20; i++)
        for (int j = 0; j <= 20; j++)
            for (double mA : {0.02, 0.1, 0.5}) {
                double z = 0.05 + 0.9 * i / 20.0, pt2 = 1.5 * j / 20.0;
                std::printf("wpp %.17g %.17g %.17g %.17g\n", z, pt2, mA, wpp(z, pt2, mA));
            }
    struct Window { double E, zmin, zmax, ptmax; };
    for (Window w : {Window{8.9, 0.3, 0.7, 0.2}, Window{120.0, 0.1, 0.9, 1.0}})
        for (double mA : {0.02, 0.1, 0.3}) {
            std::string mode = "proton_brem";
            Proton_Brem_Distribution pbd(w.E, kap, mA, w.ptmax, w.zmax, w.zmin, alD, mode, 0.0);
            std::printf("V_prod_rate %.17g %.17g %.17g %.17g %.17g %.17g\n", w.E, w.zmin, w.zmax, w.ptmax, mA,
                        pbd.V_prod_rate());
            for (int i = 0; i <= 10; i++)
                for (int j = 0; j <= 10; j++) {
                    double z = w.zmin + (w.zmax - w.zmin) * i / 10.0, pt = w.ptmax * j / 10.0;
                    std::printf("d2N %.17g %.17g %.17g %.17g %.17g\n", w.E, mA, z, pt,
                                pbd.d2N_proton_brem_to_V(z, pt));
                }
        }
    // eta decay: its branching ratios, and the K0 parent laws used for eta (k0_sanfordwang, bpmt_k0), on the grids
    // used for the pi0 laws above.
    for (double mx : {0.001, 0.005, 0.02, 0.045}) {
        std::printf("breta_to_gamma_dm_dm %.17g %.17g\n", mx, breta_to_gamma_dm_dm(mv, mx, kap, alD));
        std::printf("bretatoVgamma %.17g %.17g\n", mx, bretatoVgamma(mv, mx, kap, alD));
    }
    sanfordwang swk("k0_sanfordwang");
    BMPT bmptk(120.0, 12, PDG::K0);
    for (int i = 1; i <= 40; i++) {
        for (int j = 1; j <= 40; j++) {
            double p = 7.89 * i / 40.0, th = (pi / 2) * j / 40.0;
            std::printf("sanfordwang_k0 %.17g %.17g %.17g\n", p, th, std::sin(th) * swk.swK(p, th));
            double pb = 110.0 * i / 40.0, tb = 0.2 * std::pow(j / 40.0, 2);
            std::printf("bmpt_k0_ics %.17g %.17g %.17g\n", pb, tb, bmptk.Invariant_Cross_Section_Kaon(pb, tb));
        }
    }
    // off-shell decays: the off-shell branching ratio and its (s, theta) density, for V above the meson mass, V
    // below 2 m_chi, and (pi0) the V pole inside the window; 20 s x 10 theta points, open at the window's ends.
    struct OffShellPoint { const char* meson; double mv, mx; };
    for (OffShellPoint o : {OffShellPoint{"pi0", 0.2, 0.005}, OffShellPoint{"pi0", 0.05, 0.03},
                            OffShellPoint{"pi0", 0.1, 0.01}, OffShellPoint{"eta", 0.6, 0.02},
                            OffShellPoint{"eta", 0.3, 0.2}}) {
        bool eta = std::string(o.meson) == "eta";
        double mm = eta ? MASS_ETA : MASS_PION_NEUTRAL, lo = 4 * o.mx * o.mx, hi = mm * mm;
        std::printf("br_offshell_%s %.17g %.17g %.17g\n", o.meson, o.mv, o.mx,
                    eta ? breta_to_gamma_dm_dm(o.mv, o.mx, kap, alD) : brpi0_to_gamma_dm_dm(o.mv, o.mx, kap, alD));
        for (int i = 1; i <= 20; i++)
            for (int j = 1; j <= 10; j++) {
                double s = lo + (hi - lo) * i / 21.0, th = pi * j / 11.0;
                std::printf("d2br_offshell_%s %.17g %.17g %.17g %.17g %.17g\n", o.meson, o.mv, o.mx, s, th,
                            eta ? d2breta_to_gamma_dm_dm(o.mv, o.mx, kap, alD, s, th)
                                : d2brpi0_to_gamma_dm_dm(o.mv, o.mx, kap, alD, s, th));
            }
    }
    // vector mesons: br(meson -> V) on an m_V grid across their windows (and outside), at m_chi = m_V / 3 and at
    // m_chi 5 MeV, with br(V -> chi chi) at the same points
    for (int i = 0; i <= 80; i++) {
        double mvv = 0.2 + 1.6 * i / 80.0;
        for (double mxx : {mvv / 3.0, 0.005}) {
            std::printf("br_vector %.17g %.17g %.17g %.17g %.17g %.17g\n", mvv, mxx, brrho_to_V(mvv, mxx, kap, alD),
                        bromega_to_V(mvv, mxx, kap, alD), brphi_to_V(mvv, mxx, kap, alD),
                        brV_to_dm_dm(mvv, mxx, kap, alD));
        }
    }
    // Sanford-Wang with a distribution-parameter map (set_fit_parameters): the pi+/pi- and K0 densities with changed
    // c, d, e and maximum_pi_momentum, on the grids above scaled to the new momentum range (the burned-in bars
    // depend on the random stream and are not printed)
    production_channel pc;
    pc.dist_param_map["c3"] = "1.2";
    pc.dist_param_map["d3"] = "6.0";
    pc.dist_param_map["c6"] = "5.0";
    pc.dist_param_map["e2"] = "1.8";
    pc.dist_param_map["maximum_pi_momentum"] = "7.0";
    sanfordwang swp("pi0_sanfordwang");
    swp.set_fit_parameters(pc);
    for (int i = 1; i <= 40; i++)
        for (int j = 1; j <= 40; j++) {
            double p = 7.0 * i / 40.0, th = (pi / 2) * j / 40.0;
            std::printf("sanfordwang_params %.17g %.17g %.17g %.17g\n", p, th,
                        std::sin(th) * (swp.swpim(p, th) + swp.swpip(p, th)), std::sin(th) * swp.swK(p, th));
        }
    // NCE_nucleon (BdNMC_LANL DMNscattering): form factors on a q^2 grid across the fit's breaks at 6 and 10 GeV^2;
    // dsigma/dE_f on proton and neutron, Efmin and Ef_to_N_Theta on an (E, E_f) grid; and whole table points as
    // Nucleon_Scatter::cross_gen_handler builds them (DoubleExponential_adapt 100, 0.1, 1e-3; mnbrak and golden on
    // lim_func_wrapper), for the kinetic window [0, 1e9] and [0.035, 0.9]
    for (int i = 0; i <= 120; i++) {
        double q2 = 12.0 * i / 120.0;
        std::printf("nucleon_ff %.17g %.17g %.17g %.17g %.17g\n", q2, F1P(q2), F2P(q2), F1N(q2), F2N(q2));
    }
    const double mpn[2] = {MASS_PROTON, MASS_NEUTRON};
    for (double mx : {0.005, 0.02, 0.1})
        for (int i = 0; i <= 30; i++) {
            double E = mx + 0.002 + 10.0 * std::pow(i / 30.0, 2);
            for (int n = 0; n < 2; n++) {
                double lo = Efmin(E, mx, mpn[n]);
                std::printf("nucleon_efmin %d %.17g %.17g %.17g\n", n, mx, E, lo);
                for (int j = 0; j <= 10; j++) {
                    double Ef = lo + (E - lo) * j / 10.0;
                    double ds = n == 0 ? dsigmadEdmP(E, Ef, mx, mv, alD, kap) : dsigmadEdmN(E, Ef, mx, mv, alD, kap);
                    std::printf("nucleon_dsigma %d %.17g %.17g %.17g %.17g %.17g\n", n, mx, E, Ef, ds,
                                Ef_to_N_Theta(E, Ef, mx, mpn[n]));
                }
            }
        }
    struct TWindow { double tmin, tmax; };  // the nucleon's kinetic-energy window
    for (TWindow w : {TWindow{0.0, 1e9}, TWindow{0.035, 0.9}})
        for (double mx : {0.005, 0.02})
            for (int i = 0; i <= 12; i++) {
                double E = mx + 0.05 + 8.0 * i / 12.0;
                for (int n = 0; n < 2; n++) {
                    using namespace std::placeholders;
                    std::function<double(double)> f = std::bind(n == 0 ? dsigmadEdmP : dsigmadEdmN, E, _1, mx, mv, alD,
                                                                kap);
                    double lo = std::max(Efmin(E, mx, mpn[n]), E - w.tmax), hi = std::min(E, E - w.tmin);
                    double tot = DoubleExponential_adapt(f, lo, hi, 100, 0.1, 1e-3), mx_val = 0;
                    if (tot != 0) {
                        std::function<double(double)> flim = std::bind(lim_func_wrapper, _1, 0.0, f, lo, hi);
                        double a = lo, b = hi, c = mnbrak(a, b, flim), xm = 0;
                        mx_val = -1.0 * golden(a, b, c, flim, 1e-10, 1e-20, xm);
                    }
                    std::printf("nucleon_table %d %.17g %.17g %.17g %.17g %.17g %.17g\n", n, w.tmin, w.tmax, mx, E, tot,
                                mx_val);
                }
            }
    // coherent NCE_nucleon: CoherentFormFactor on a q grid for A = 1, 12, 16, 40; dsigmadEdmP_coherent for carbon
    // and hydrogen on an (E, E_f) grid; and table points as generate_coherent_cross_sections builds them, the window
    // from the card's material mass (Carbon 11.2593, Hydrogen 0.945778 in the validation cards)
    for (double A : {1.0, 12.0, 16.0, 40.0})
        for (int i = 0; i <= 60; i++) {
            double q = 0.5 * i / 60.0;
            std::printf("coherent_ff %.17g %.17g %.17g\n", A, q, CoherentFormFactor(q, A));
        }
    struct Nucleus { double A, Z, mass; };
    for (Nucleus nu : {Nucleus{12.0, 6.0, 11.2593}, Nucleus{1.0, 1.0, 0.945778}})
        for (double mx : {0.005, 0.02})
            for (int i = 0; i <= 12; i++) {
                double E = mx + 0.05 + 8.0 * i / 12.0;
                double lo0 = Efmin(E, mx, nu.mass);
                for (int j = 0; j <= 10; j++) {
                    double Ef = lo0 + (E - lo0) * j / 10.0;
                    std::printf("coherent_dsigma %.17g %.17g %.17g %.17g %.17g %.17g\n", nu.A, nu.Z, mx, E, Ef,
                                dsigmadEdmP_coherent(E, Ef, mx, mv, alD, kap, nu.A, nu.Z));
                }
                for (TWindow w : {TWindow{0.0, 1e9}, TWindow{0.0001, 0.05}}) {
                    using namespace std::placeholders;
                    std::function<double(double)> f = std::bind(dsigmadEdmP_coherent, E, _1, mx, mv, alD, kap, nu.A,
                                                                nu.Z);
                    double lo = std::max(Efmin(E, mx, nu.mass), E - w.tmax), hi = std::min(E, E - w.tmin);
                    double tot = DoubleExponential_adapt(f, lo, hi, 100, 0.1, 1e-3), mval = 0;
                    if (tot != 0) {
                        std::function<double(double)> flim = std::bind(lim_func_wrapper, _1, 0.0, f, lo, hi);
                        double a = lo, b = hi, c = mnbrak(a, b, flim), xm = 0;
                        mval = -1.0 * golden(a, b, c, flim, 1e-10, 1e-20, xm);
                    }
                    std::printf("coherent_table %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g\n", nu.A, nu.Z,
                                nu.mass, w.tmin, w.tmax, mx, E, tot);
                    std::printf("coherent_table_max %.17g\n", mval);
                }
            }
    // NCE_nucleon_baryonic (DMNscattering_Baryonic): dsigma/dE_f on proton and neutron and the coherent (A^2) cross
    // section on an (E, E_f) grid, and table points for proton, neutron and carbon (two windows, two masses)
    for (double mx : {0.005, 0.02})
        for (int i = 0; i <= 12; i++) {
            double E = mx + 0.05 + 8.0 * i / 12.0;
            for (int n = 0; n < 3; n++) {
                double mN = n == 0 ? MASS_PROTON : n == 1 ? MASS_NEUTRON : 11.2593;
                double lo0 = Efmin(E, mx, mN);
                using namespace std::placeholders;
                std::function<double(double)> f;
                if (n == 0) f = std::bind(DMNscattering_Baryonic::dsigmadEdmP, E, _1, mx, mv, alD, kap);
                else if (n == 1) f = std::bind(DMNscattering_Baryonic::dsigmadEdmN, E, _1, mx, mv, alD, kap);
                else f = std::bind(DMNscattering_Baryonic::dsigmadEdmP_coherent, E, _1, mx, mv, alD, kap, 12.0, 6.0);
                for (int j = 0; j <= 10; j++) {
                    double Ef = lo0 + (E - lo0) * j / 10.0;
                    std::printf("baryonic_dsigma %d %.17g %.17g %.17g %.17g\n", n, mx, E, Ef, f(Ef));
                }
                for (TWindow w : {TWindow{0.0, 1e9}, TWindow{n == 2 ? 0.0001 : 0.035, n == 2 ? 0.05 : 0.9}}) {
                    double lo = std::max(Efmin(E, mx, mN), E - w.tmax), hi = std::min(E, E - w.tmin);
                    double tot = DoubleExponential_adapt(f, lo, hi, 100, 0.1, 1e-3), mval = 0;
                    if (tot != 0) {
                        std::function<double(double)> flim = std::bind(lim_func_wrapper, _1, 0.0, f, lo, hi);
                        double a = lo, b = hi, c = mnbrak(a, b, flim), xm = 0;
                        mval = -1.0 * golden(a, b, c, flim, 1e-10, 1e-20, xm);
                    }
                    std::printf("baryonic_table %d %.17g %.17g %.17g %.17g %.17g %.17g\n", n, w.tmin, w.tmax, mx, E,
                                tot, mval);
                }
            }
        }
    // Pion_Inelastic (final_state 0: pi0, branching 2/3; 2: pi0 or charged, 1): the Delta's energy limits and angle,
    // G_M, dsigma/dER on proton and neutron, the threshold Edmmin and the tables through Linear_Interpolation
    for (int fs : {0, 2})
        for (double mx : {0.005, 0.02}) {
            // as Kinetic_Mixing: (mdm + EDMRES / 100, max_dm_energy, EDMRES, mdm, mv, alD, kappa, max_scatter_energy,
            // min_scatter_energy, final_state)
            Pion_Inelastic pin(mx + 0.1 / 100.0, 8.9, 0.1, mx, mv, alD, kap, 2.0, 0.0, fs);
            std::printf("pion_emin %d %.17g %.17g\n", fs, mx, pin.Edmmin);
            for (int i = 0; i <= 24; i++) {
                double E = pin.Edmmin - 0.05 + (8.9 - pin.Edmmin + 0.1) * i / 24.0;
                std::printf("pion_table %d %.17g %.17g %.17g %.17g %.17g %.17g\n", fs, mx, E,
                            pin.proton_cross->Interpolate(E), pin.neutron_cross->Interpolate(E),
                            pin.proton_cross_maxima->Interpolate(E), pin.neutron_cross_maxima->Interpolate(E));
            }
            for (int i = 0; i <= 12; i++) {
                double E = pin.Edmmin + 0.01 + 20.0 * std::pow(i / 12.0, 2);
                for (int n = 0; n < 2; n++) {
                    double mN = n == 0 ? MASS_PROTON : MASS_NEUTRON;
                    double lo = pin.Ermin(E, mx, mN), hi = pin.Ermax(E, mx, mN);
                    if (fs == 0) std::printf("pion_er %d %.17g %.17g %.17g %.17g\n", n, mx, E, lo, hi);
                    for (int j = 0; j <= 10; j++) {
                        double ER = lo + (hi - lo) * j / 10.0;
                        if (fs == 0) std::printf("pion_theta %d %.17g %.17g %.17g %.17g\n", n, mx, E, ER,
                                                 pin.Er_to_theta(E, ER, mx, mN));
                        std::printf("pion_dsigma %d %d %.17g %.17g %.17g %.17g\n", fs, n, mx, E, ER,
                                    pin.dsigma_dER_N(E, ER, mx, mv, alD, kap, mN));
                    }
                }
            }
            if (fs == 0 && mx == 0.005)
                for (int i = 0; i <= 40; i++) {
                    double q2 = -0.25 + 31.0 * i / 40.0;
                    std::printf("pion_gm %.17g %.17g\n", q2, pin.GM(q2));
                }
        }
    // Inelastic_Nucleon_Scatter: the scatter_dist_filename table read, scaled to the card's couplings and
    // interpolated, for both channels and the even and log-spaced tables of phase0/make_inelastic_tables.py
    // (directory BDNMC_V0_PARAMS, default ../gpu/phase0/cards/params from the stock source root)
    {
        const char *dir = std::getenv("BDNMC_V0_PARAMS");
        std::string base = dir ? dir : "../gpu/phase0/cards/params";
        int t = 0;
        for (const char *name : {"inelastic_nucleon_even.dat", "inelastic_nucleon_uneven.dat"}) {
            std::string path = base + "/" + name;
            if (!std::ifstream(path).good()) {  // stock throws on a missing file
                std::fprintf(stderr, "v0_dump: %s not found, its inel_xs entries skipped\n", path.c_str());
                t++;
                continue;
            }
            for (int b = 0; b < 2; b++) {
                Inelastic_Nucleon_Scatter ins(0.005, mv, alD, kap,
                                              b ? "Inelastic_Nucleon_Scattering_Baryonic" : "Inelastic_Nucleon_Scattering",
                                              path);
                for (int i = 0; i <= 60; i++) {
                    double E = 0.3 + 152.0 * i / 60.0;
                    std::printf("inel_xs %d %d %.17g %.17g %.17g %.17g %.17g\n", t, b, E,
                                ins.scatter_dist->Interpolate(E), ins.scatter_dist_n->Interpolate(E), ins.E_min,
                                ins.E_max);
                }
            }
            t++;
        }
    }
    // Pseudoscalar_Mediator: the electron cross sections (dsigma_dEf_electron, sigma_Ef_electron, sigma_tot_electron,
    // dsig_max) and the 2->2 kinematics they use, with the model read from a card (BDNMC_V0_PS_CARD, default
    // ../gpu/phase0/cards/smoke/ps_brem.dat) and the card's scatter window set as Model::Prepare_Model does; and
    // Proton_Brem with brem_split_pseudoscalar: the splitting function, d2N and the rate, with sppM set as
    // set_fit_parameters sets it (stock bf45d75 leaves it uninitialized; the reference build has that fix)
    {
        const char *cp = std::getenv("BDNMC_V0_PS_CARD");
        std::string card = cp ? cp : "../gpu/phase0/cards/smoke/ps_brem.dat";
        std::ifstream ifs(card);
        if (!ifs.good()) {
            std::fprintf(stderr, "v0_dump: %s not found, its ps_* entries skipped\n", card.c_str());
        } else {
            std::streambuf *out = std::cout.rdbuf(nullptr);  // Parameter and Model report on stdout
            Parameter par(ifs);
            Pseudoscalar ps(par);
            bool ok = ps.Set_Model_Parameters(par);
            std::cout.rdbuf(out);
            if (!ok) {
                std::fprintf(stderr, "v0_dump: %s lacks the pseudoscalar parameters, ps_* entries skipped\n",
                             card.c_str());
            } else {
                ps.scat_max = par.Max_Scatter_Energy();
                ps.scat_min = par.Min_Scatter_Energy();
                std::printf("ps_model %.17g %.17g %.17g %.17g %.17g %.17g %.17g\n", ps.mchi, ps.ma, ps.gchi, ps.gq,
                            ps.gae, ps.scat_min, ps.scat_max);
                for (int i = 0; i <= 30; i++) {
                    double Ei = ps.mchi * 1.05 + 0.01 * std::pow(1.35, i);
                    std::printf("ps_sigma %.17g %.17g %.17g %.17g %.17g\n", Ei, ps.sigma_tot_electron(Ei),
                                ps.dsig_max(Ei), elastic_scattering::E2fMax(Ei, ps.mchi, MASS_ELECTRON),
                                elastic_scattering::E2fMin(Ei, ps.mchi, MASS_ELECTRON));
                    double lo = elastic_scattering::E2fMin(Ei, ps.mchi, MASS_ELECTRON);
                    double hi = elastic_scattering::E2fMax(Ei, ps.mchi, MASS_ELECTRON);
                    for (int j = 0; j <= 10; j++) {
                        double Ef = lo + (hi - lo) * j / 10.0;
                        std::printf("ps_dsigma %.17g %.17g %.17g %.17g %.17g\n", Ei, Ef, ps.dsigma_dEf_electron(Ei, Ef),
                                    ps.sigma_Ef_electron(Ei, Ef),
                                    elastic_scattering::Theta_from_E2f(Ef, Ei, ps.mchi, MASS_ELECTRON));
                    }
                }
                using namespace std::placeholders;
                Particle med(ps.ma);
                med.name = "Pseudoscalar";
                Particle dm(ps.mchi);
                dm.name = "DM";
                std::shared_ptr<DMGenerator> dec(new Two_Body_Decay_Gen(1.0, ps.ma, "Pseudoscalar", dm, dm));
                std::function<double(double, double)> split = std::bind(brem_split_pseudoscalar, _1, _2, ps.ma,
                                                                         ps.gq * ps.proton_form_factor(ps.ma * ps.ma));
                for (double E : {8.9, 120.0}) {
                    std::string mode = "Proton_Bremsstrahlung_Pseudoscalar";
                    Proton_Brem pb(E, split, med, 1.0, 0.9, 0.1, mode, dec, 0.0);
                    pb.sppM = std::pow(2 * MASS_PROTON + pb.Mpp, 2);
                    pb.calc_V_prod_rate();
                    std::printf("ps_brem_rate %.17g %.17g %.17g %.17g\n", E, ps.ma, ps.gq, pb.V_prod_rate());
                    for (int i = 0; i <= 8; i++)
                        for (int j = 0; j <= 8; j++) {
                            double z = 0.1 + 0.8 * i / 8.0, pt = 1.0 * j / 8.0;
                            std::printf("ps_brem_d2N %.17g %.17g %.17g %.17g %.17g\n", E, z, pt,
                                        brem_split_pseudoscalar(z, pt, ps.ma, ps.gq), pb.d2N_proton_brem_to_out(z, pt));
                        }
                }
            }
        }
    }
    // Dark_Scalar: the widths (namespace Dark_Scalar) on a mass grid, the loop form factor, Scalar_Mediator's sigma_pp
    // fit, its splitting and brem integrand on a (z, pT) grid and S_width, with the model read from a card
    // (BDNMC_V0_SCALAR_CARD, default ../gpu/phase0/cards/smoke/scalar_brem.dat); Generic_Bremsstrahlung's adaptive
    // rate over two windows; SignalDecay's decay_probability
    {
        const char *cp = std::getenv("BDNMC_V0_SCALAR_CARD");
        std::string card = cp ? cp : "../gpu/phase0/cards/smoke/scalar_brem.dat";
        std::ifstream ifs(card);
        if (!ifs.good()) {
            std::fprintf(stderr, "v0_dump: %s not found, its scalar_* entries skipped\n", card.c_str());
        } else {
            std::streambuf *out = std::cout.rdbuf(nullptr);  // Parameter and Model report on stdout
            Parameter par(ifs);
            Scalar_Mediator sm(par);
            bool ok = sm.Set_Model_Parameters(par);
            std::cout.rdbuf(out);
            if (!ok) {
                std::fprintf(stderr, "v0_dump: %s lacks the scalar parameters, scalar_* entries skipped\n",
                             card.c_str());
            } else {
                std::printf("scalar_model %.17g %.17g %.17g %.17g %.17g %.17g %.17g\n", sm.m_S, sm.epsilon_l,
                            sm.epsilon_q, sm.epsilon_W, sm.E_beam, sm.S_width(), sm.S_to_2lepton_width(MASS_ELECTRON));
                const double el = 1e-4, eq = 2e-4, ew = 3e-4;
                for (double ms : {0.0009, 0.0011, 0.01, 0.2, 0.2116, 0.3, 1.0, 3.0, 3.6, 10.0, 200.0}) {
                    std::printf("scalar_width %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g\n", ms, el, eq, ew,
                                Dark_Scalar::S_to_2leptons(el, ms, MASS_ELECTRON),
                                Dark_Scalar::S_to_2leptons(el, ms, MASS_MUON),
                                Dark_Scalar::S_to_2leptons(el, ms, MASS_TAU), Dark_Scalar::S_to_2photon(el, eq, ew, ms));
                }
                for (double x : {1e-6, 0.1, 0.5, 1.0, 1.5, 10.0, 1e4, 1e8}) {
                    std::complex<double> f = Dark_Scalar::form_factor(x);
                    std::printf("scalar_ff %.17g %.17g %.17g\n", x, f.real(), f.imag());
                }
                for (int i = 0; i <= 20; i++) {
                    double s = 1.0 * std::pow(1.5, i);
                    std::printf("scalar_sigma_pp %.17g %.17g\n", s, sigma_pp(s));
                }
                for (int i = 0; i <= 8; i++)
                    for (int j = 0; j <= 8; j++) {
                        double z = 0.1 + 0.8 * i / 8.0, pt = 1.0 * j / 8.0;
                        std::printf("scalar_brem %.17g %.17g %.17g %.17g\n", z, pt,
                                    sm.differential_splitting_probability(z, pt), sm.sigma_brem_differential(z, pt));
                    }
                using namespace std::placeholders;
                std::function<double(double, double)> f = std::bind(&Scalar_Mediator::sigma_brem_differential, &sm,
                                                                     _1, _2);
                Particle S(sm.m_S);
                const double wins[2][4] = {{0.1, 0.9, 0.0, 1.0}, {0.3, 0.7, 0.1, 0.6}};
                for (const auto &w : wins) {
                    std::cout.rdbuf(nullptr);  // the adaptive cubature reports its steps on stdout
                    Generic_Bremsstrahlung gb(S, sm.E_beam, MASS_PROTON, w[2], w[3], w[0], w[1], "Dark_Bremsstrahlung", f);
                    std::cout.rdbuf(out);
                    std::printf("scalar_rate %.17g %.17g %.17g %.17g %.17g %.17g %.17g\n", sm.E_beam, w[0], w[1],
                                w[2], w[3], gb.Prod_Rate(), sigma_pp(2 * MASS_PROTON * (sm.E_beam + 2 * MASS_PROTON)));
                }
                for (double tau : {1e-12, 1e-9, 1e-7, 1e-4, 1.0})
                    for (double t1 : {1e-9, 1.6e-6})
                        for (double dt : {1e-12, 1e-10, 3e-8}) {
                            std::printf("scalar_decay_prob %.17g %.17g %.17g %.17g\n", t1, t1 + dt, tau,
                                        decay_probability(t1, t1 + dt, tau));
                        }
            }
        }
    }
    // Inelastic_Dark_Matter (model read from BDNMC_V0_IDM_CARD, default ../gpu/phase0/cards/smoke/idm_pi0_dm2decay.dat;
    // its masses and couplings set directly, not through Set_Model_Parameters, whose chi_2 widths are Monte Carlo
    // integrals): Gamma(A' -> chi_1 chi_2), Gamma_V_to_visible, RRATIO and brpi0toVgamma on mass grids; the meson and
    // chi_2 -> l l chi_1 amplitudes and d_decay_width_2 on a (m12, cos) grid; the widths as 8 pi^2 x SimpsonCubature
    // (deterministic); Two_to_Two's E4 window, t and theta; the e, nucleon and coherent dsigma in both directions
    {
        const char *cp = std::getenv("BDNMC_V0_IDM_CARD");
        std::string card = cp ? cp : "../gpu/phase0/cards/smoke/idm_pi0_dm2decay.dat";
        std::ifstream ifs(card);
        if (!ifs.good()) {
            std::fprintf(stderr, "v0_dump: %s not found, its idm_* entries skipped\n", card.c_str());
        } else {
            using namespace std::placeholders;
            std::streambuf *out = std::cout.rdbuf(nullptr);
            Parameter par(ifs);
            Inelastic_Dark_Matter im(par);
            std::cout.rdbuf(out);
            im.mass_dp = 0.1, im.mass_dm1 = 0.005, im.mass_dm2 = 0.03, im.epsilon = 1e-3, im.alpha_D = 0.1;
            im.Awidth = Inelastic_DM::Gamma_A_to_dm1_dm2(im.mass_dp, im.mass_dm1, im.mass_dm2, im.alpha_D)
                        + Gamma_V_to_visible(im.mass_dp, im.epsilon);
            std::printf("idm_model %.17g %.17g %.17g %.17g %.17g %.17g\n", im.mass_dp, im.mass_dm1, im.mass_dm2,
                        im.epsilon, im.alpha_D, im.Awidth);
            for (double mA : {0.011, 0.03, 0.1, 0.3, 0.6, 0.77, 0.8, 1.02, 1.5, 3.0})
                for (double m1 : {0.001, 0.005, 0.05})
                    for (double dm : {0.0005, 0.003, 0.03}) {
                        double m2 = m1 + dm;
                        std::printf("idm_gamma %.17g %.17g %.17g %.17g %.17g %.17g\n", mA, m1, m2,
                                    Inelastic_DM::Gamma_A_to_dm1_dm2(mA, m1, m2, 0.1), Gamma_V_to_visible(mA, 1e-3),
                                    brpi0toVgamma(mA, 0, 1e-3, 0.1));
                    }
            for (int i = 0; i <= 60; i++) {
                double mv = 0.2 + 0.05 * i;
                std::printf("idm_rratio %.17g %.17g\n", mv, RRATIO(mv));
            }
            // three-body: (m0, m1, m2, m3) and the amplitude: 0 the pi0 meson amplitude (chi_1 chi_2 gamma), 1 chi_2 ->
            // e e chi_1, 2 chi_2 -> mu mu chi_1 (a heavier chi_2)
            struct TB { int amp; double m0, m1, m2, m3; };
            const TB tbs[] = {{0, MASS_PION_NEUTRAL, im.mass_dm1, im.mass_dm2, 0.0},
                              {1, im.mass_dm2, MASS_ELECTRON, MASS_ELECTRON, im.mass_dm1},
                              {2, 0.4, MASS_MUON, MASS_MUON, im.mass_dm1}};
            for (const TB &tb : tbs) {
                std::function<double(double, double, double, double, double, double)> a6;
                if (tb.amp == 0)
                    a6 = std::bind(&Inelastic_Dark_Matter::meson_decay_amplitude2, &im, _1, _2, _3, _4, _5, _6);
                else
                    a6 = std::bind(&Inelastic_Dark_Matter::Amplitude2_dm2_to_lepton_lepton_dm1, &im, _1, _2, _3, _4,
                                   _5, _6);
                for (int i = 1; i < 24; i++)
                    for (int j = 0; j <= 8; j++) {
                        double m12 = tb.m1 + tb.m2 + (tb.m0 - tb.m3 - tb.m1 - tb.m2) * i / 24.0;
                        double c = -1.0 + 0.25 * j;
                        double m23s = Three_Body_Decay_Space::Cos_Theta_to_m23s(m12 * m12, c, tb.m0, tb.m1, tb.m2, tb.m3);
                        std::printf("idm_threebody %d %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g\n", tb.amp,
                                    tb.m0, tb.m1, tb.m2, tb.m3, m12, c, m23s, a6(m12 * m12, m23s, tb.m0, tb.m1, tb.m2, tb.m3),
                                    Three_Body_Decay_Space::d_decay_width_2(a6, m12, c, tb.m0, tb.m1, tb.m2, tb.m3));
                    }
                std::function<double(double, double)> d2 = [&](double m12, double c) {
                    return Three_Body_Decay_Space::d_decay_width_2(a6, m12, c, tb.m0, tb.m1, tb.m2, tb.m3);
                };
                for (int P : {500, 1000}) {
                    double w = 8 * pi * pi * SimpsonCubature(d2, tb.m1 + tb.m2, tb.m0 - tb.m3, P, -1, 1, 50);
                    std::printf("idm_width %d %d %.17g %.17g %.17g %.17g %.17g\n", tb.amp, P, tb.m0, tb.m1, tb.m2,
                                tb.m3, w);
                }
            }
            // Two_to_Two kinematics and cross sections, chi_1 -> chi_2 (up) and chi_2 -> chi_1 (down)
            const double m1 = im.mass_dm1, m2 = im.mass_dm2;
            // targets: 0 electron, 1 proton, 2 neutron, 3 carbon (coherent, A 12, Z 6, the cards' mass)
            const double tm[] = {MASS_ELECTRON, MASS_PROTON, MASS_NEUTRON, 11.2593};
            for (int k = 0; k < 4; k++)
                for (int dir = 0; dir < 2; dir++) {
                    const double mt = tm[k];
                    double mi = dir ? m2 : m1, mo = dir ? m1 : m2;
                    for (int i = 0; i < 16; i++) {
                        double E1 = mi * (1.0 + 0.5 * std::pow(1.9, i));
                        double lo = two_to_two_scattering::E4min(E1, mi, mt, mo, mt);
                        double hi = two_to_two_scattering::E4max(E1, mi, mt, mo, mt);
                        std::printf("idm_e4 %d %d %.17g %.17g %.17g\n", k, dir, E1, lo, hi);
                        if (!(hi > lo))
                            continue;
                        for (int j = 0; j <= 6; j++) {
                            double E4 = lo + (hi - lo) * (0.02 + 0.96 * j / 6.0);
                            double ds;
                            if (k == 0)
                                ds = im.dsigma_dm_e_to_dm_e(E1, E4, mi, mo, MASS_ELECTRON);
                            else if (k == 3)
                                ds = im.coherent_dsigma_dm_p_to_dm_p(E1, E4, mi, mo, 12.0, 6.0, mt);
                            else
                                ds = im.dsigma_dm_N_to_dm_N(E1, E4, mi, mo, mt, k == 1 ? 0 : 1);
                            std::printf("idm_dsigma %d %d %.17g %.17g %.17g %.17g\n", k, dir, E1, E4, ds,
                                        two_to_two_scattering::Theta_from_E4(E1, E4, mi, mt, mo, mt));
                        }
                    }
                }
        }
    }
    // Axion_Dark_Photon (an object built from the card in BDNMC_V0_ADP_CARD, default
    // ../gpu/phase0/cards/smoke/adp_pi0_eea.dat; its masses and coupling then set directly): A_to_a_gamma_width on a
    // mass grid; the meson (pi0, eta) and A' -> e e a amplitudes and d_decay_width_2 on (m12, cos) grids, and
    // Three_Body_Decay_Gen's branching ratio (its 100 x 100 Riemann sum); Two_to_Two's E4 window, dsigma_a_to_DP and
    // dsigma_DP_to_a (massless and massive axion) and Axion_DP_electron_Amp on an (s, t) grid
    {
        const char *cp = std::getenv("BDNMC_V0_ADP_CARD");
        std::string card = cp ? cp : "../gpu/phase0/cards/smoke/adp_pi0_eea.dat";
        std::ifstream ifs(card);
        if (!ifs.good()) {
            std::fprintf(stderr, "v0_dump: %s not found, its adp_* entries skipped\n", card.c_str());
        } else {
            using namespace std::placeholders;
            std::streambuf *out = std::cout.rdbuf(nullptr);
            Parameter par(ifs);
            Axion_Dark_Photon ad(par);
            std::cout.rdbuf(out);
            ad.epsilon = 1e-3, ad.Gagg = 0, ad.Gagpgp = 0;
            for (double g : {1e-4, 1.5e-5}) {
                ad.Gagpg = g;
                for (double ma : {0.0, 0.001, 0.01, 0.04})
                    for (double mA : {0.0005, 0.005, 0.03, 0.05, 0.1, 0.3})
                        std::printf("adp_gamma %.17g %.17g %.17g %.17g\n", g, ma, mA, ad.A_to_a_gamma_width(ma, mA));
            }
            ad.Gagpg = 1e-4;
            // three-body: 0 pi0 -> gamma a A', 1 the same with a massless axion, 2 eta -> gamma a A' (a heavier A'),
            // 3 A' -> e e a
            struct TB { int amp; double m0, m1, m2, m3; };
            const TB tbs[] = {{0, MASS_PION_NEUTRAL, 0.0, 0.01, 0.05}, {1, MASS_PION_NEUTRAL, 0.0, 0.0, 0.05},
                              {2, MASS_ETA, 0.0, 0.01, 0.3}, {3, 0.05, MASS_ELECTRON, MASS_ELECTRON, 0.01}};
            for (const TB &tb : tbs) {
                std::function<double(double, double, double, double, double, double)> a6;
                if (tb.amp <= 1)
                    a6 = std::bind(&Axion_Dark_Photon::pi0_decay_amplitude2_c, &ad, _1, _2, _3, _4, _5, _6);
                else if (tb.amp == 2)
                    a6 = std::bind(&Axion_Dark_Photon::eta_decay_amplitude2_c, &ad, _1, _2, _3, _4, _5, _6);
                else
                    a6 = std::bind(&Axion_Dark_Photon::A_to_a_elec_pos_amplitude, &ad, _1, _2, _3, _4, _5, _6);
                for (int i = 1; i < 24; i++)
                    for (int j = 0; j <= 8; j++) {
                        double m12 = tb.m1 + tb.m2 + (tb.m0 - tb.m3 - tb.m1 - tb.m2) * i / 24.0;
                        double c = -1.0 + 0.25 * j;
                        double m23s = Three_Body_Decay_Space::Cos_Theta_to_m23s(m12 * m12, c, tb.m0, tb.m1, tb.m2, tb.m3);
                        std::printf("adp_threebody %d %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g\n", tb.amp,
                                    tb.m0, tb.m1, tb.m2, tb.m3, m12, c, m23s, a6(m12 * m12, m23s, tb.m0, tb.m1, tb.m2, tb.m3),
                                    Three_Body_Decay_Space::d_decay_width_2(a6, m12, c, tb.m0, tb.m1, tb.m2, tb.m3));
                    }
                Particle mother(tb.m0), d1(tb.m1), d2(tb.m2), d3(tb.m3);
                mother.width = tb.amp <= 1 ? WIDTH_PION_NEUTRAL : tb.amp == 2 ? WIDTH_ETA : ad.A_width(tb.m3, tb.m0);
                std::streambuf *o2 = std::cout.rdbuf(nullptr);
                Three_Body_Decay_Gen gen(mother, d1, d2, d3, std::string("v0"), 0, a6);
                std::cout.rdbuf(o2);
                std::printf("adp_br %d %.17g %.17g\n", tb.amp, mother.width, gen.BranchingRatio());
            }
            // Two_to_Two: a e -> A' e (dir 0) and A' e -> a e (dir 1), m_A 0.05, m_a 0 and 0.01
            const double mA = 0.05;
            for (double ma : {0.0, 0.01})
                for (int dir = 0; dir < 2; dir++) {
                    double mi = dir ? mA : ma, mo = dir ? ma : mA;
                    for (int i = 0; i < 16; i++) {
                        double E1 = (mi + 0.01) * (1.0 + 0.5 * std::pow(1.9, i));
                        double lo = two_to_two_scattering::E4min(E1, mi, MASS_ELECTRON, mo, MASS_ELECTRON);
                        double hi = two_to_two_scattering::E4max(E1, mi, MASS_ELECTRON, mo, MASS_ELECTRON);
                        std::printf("adp_e4 %.17g %d %.17g %.17g %.17g\n", ma, dir, E1, lo, hi);
                        if (!(hi > lo))
                            continue;
                        for (int j = 0; j <= 6; j++) {
                            double E4 = lo + (hi - lo) * (0.02 + 0.96 * j / 6.0);
                            double ds = dir ? ad.dsigma_DP_to_a(E1, E4, mA, MASS_ELECTRON)
                                            : ad.dsigma_a_to_DP(E1, E4, mA, MASS_ELECTRON);
                            std::printf("adp_dsigma %.17g %d %.17g %.17g %.17g\n", ma, dir, E1, E4, ds);
                        }
                    }
                }
            for (int i = 0; i < 12; i++)
                for (int j = 0; j < 8; j++) {
                    double s = MASS_ELECTRON * MASS_ELECTRON + 2 * MASS_ELECTRON * 0.05 * std::pow(2.0, i);
                    double t = -1e-6 * std::pow(5.0, j);
                    std::printf("adp_amp %.17g %.17g %.17g %.17g\n", s, t, mA, ad.Axion_DP_electron_Amp(s, t, mA,
                                                                                                     MASS_ELECTRON));
                }
        }
    }
    return 0;
}
