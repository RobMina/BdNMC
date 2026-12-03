"""Physical constants, copied verbatim from stock src/constants.h so that every derived number matches."""
import math

pi = math.pi

alphaEM = 1.0 / 137.035999074
G_ELEC = math.sqrt(4 * math.pi * alphaEM)
speed_of_light = 299792458.0  # m/s

convGeV2cm2 = 3.89e-28
convmcm = 100.0  # Electron_Scatter.cpp, DMscattering.cpp

MASS_PROTON = 0.938272
MASS_NEUTRON = 0.939565
MASS_ELECTRON = 0.0005109989461
MASS_MUON = 0.10576583745
MASS_TAU = 1.777
MASS_W = 80.38
MASS_UP, MASS_DOWN, MASS_STRANGE = 2.15e-3, 4.7e-3, 0.094
MASS_CHARM, MASS_BOTTOM, MASS_TOP = 1.28, 4.18, 173.21
hbar = 6.5875 * 10.0 ** -25  # GeV s (constants.h: 6.5875*pow(10,-25))
Vacuum_Expectation_Value = 246.22  # GeV

MASS_PION_NEUTRAL = 0.1349766
MASS_PION_CHARGED = 0.13957018
MASS_ETA = 0.547862
MASS_KAON_CHARGED = 0.493677
momega = 0.78265  # vector mesons (constants.h names)
mrho = 0.77527
mphi = 1.019461

brpi0to2gamma = 0.98823
bretato2gamma = 0.3941

PDG_PI0 = 111
PDG_K0 = 311
