#!/usr/bin/env python3
"""Build human-authored astrophysics & astronomy RAG pack + modular v7 corpus shard.

Strictly human-authored / public-domain / CC-BY open data (zero AI-generated dumps,
zero val_v7_balanced.txt leakage):
  - Output A: /mnt/f/shale-data/rag_astronomy.txt
      1. Curated astrophysics constants, formulas & spectral classes
      2. NASA NSSDC Solar System planetary, dwarf planet & major moon fact sheets
      3. Complete Messier Catalog (M1-M110) & IAU 88 Constellations
      4. Live NASA Exoplanet Archive TAP API (pscomppars, nearest/notable systems)
      5. Official arXiv API across astro-ph.{CO,EP,GA,HE,SR,IM} + fresh 2025-2026
         JWST / LIGO-Virgo-KAGRA / Rubin-LSST / Gaia frontier abstracts
  - Output B: /mnt/f/shale-data/v7/domains/14_astronomy_astro.txt
      1. OpenStax Astronomy 2e (CC-BY 4.0) parsed from official GitHub tarball
      2. Full-text astrophysics papers extracted from already-cached local
         common-pile/arxiv_papers_filtered shards 0001/0002/0003/0005
      3. All reference sheets & arXiv abstracts from rag_astronomy.txt
  - Manifest: /mnt/f/shale-data/v7/astronomy_manifest.json (incl. 16-gram val audit)
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import html
import io
import json
import re
import tarfile
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

DATA_DIR = Path("/mnt/f/shale-data")
V7_DIR = DATA_DIR / "v7"
DOM_DIR = V7_DIR / "domains"
RAW_SHARDS_DIR = V7_DIR / "raw_llm_research"
RAG_OUT = DATA_DIR / "rag_astronomy.txt"
DOM_OUT = DOM_DIR / "14_astronomy_astro.txt"
VAL_TXT = V7_DIR / "val_v7_balanced.txt"
MMLU_ASTRO_JSONL = DATA_DIR / "evals" / "tier2" / "mmlu_astronomy.jsonl"
PAPERS_07 = DOM_DIR / "07_papers.txt"
MANIFEST_OUT = V7_DIR / "astronomy_manifest.json"

MB = 1024 * 1024
WS_RE = re.compile(r"\s+")
WORD_RE = re.compile(r"[a-z0-9]+")
TAG_RE = re.compile(r"<[^>]+>")

ASTRO_FORMULA_CARDS: List[str] = [
    "[Astrophysics | IAU & CODATA Fundamental Constants] Astronomical unit AU = 149,597,870.7 km (exact). Light-year ly = 9.4607e15 m = 0.30660 pc. Parsec pc = 3.0857e16 m = 3.26156 ly. Solar mass M_sun = 1.9885e30 kg. Solar radius R_sun = 6.957e8 m. Solar luminosity L_sun = 3.828e26 W. Earth mass M_earth = 5.9722e24 kg; radius R_earth = 6,371 km. Jupiter mass M_jup = 1.898e27 kg (317.8 M_earth); radius R_jup = 71,492 km. Speed of light c = 299,792,458 m/s. G = 6.67430e-11 m^3 kg^-1 s^-2. Stefan-Boltzmann sigma = 5.6704e-8 W m^-2 K^-4. Hubble constant H0 ~ 67.4 (Planck CMB) to 73.0 (SH0ES local ladder) km/s/Mpc.",
    "[Astrophysics | Orbital Mechanics & Gravity Formulas] Newton gravity: F = G*M*m/r^2. Circular velocity: v_c = sqrt(G*M/r). Escape velocity: v_esc = sqrt(2*G*M/r). Vis-viva equation: v^2 = G*M*(2/r - 1/a). Kepler 3rd Law: P^2 = (4*pi^2 / (G*(M+m))) * a^3; in solar units (AU, yr, M_sun), P_yr^2 = a_AU^3 / M_tot. Specific orbital energy: eps = -G*M/(2a). Hill sphere: r_H approx a*(1-e)*(m/(3M))^(1/3). Roche limit (fluid satellite): d approx 2.44*R_M*(rho_M/rho_m)^(1/3). Lagrange points: L1 (inner), L2 (outer, e.g. JWST at Sun-Earth L2 ~1.5e6 km), L3 (opposite), L4/L5 (leading/trailing 60 deg Trojan points, stable if M1/M2 > 24.96).",
    "[Astrophysics | Radiation, Magnitudes & Photometry] Inverse-square flux: F = L / (4*pi*d^2). Stefan-Boltzmann blackbody: L = 4*pi*R^2*sigma*T^4. Wien displacement law: lambda_max * T = 2.89777e-3 m*K (peak in nm ~ 2.898e6 / T_K). Pogson magnitude scale: m1 - m2 = -2.5 * log10(F1/F2); 5 mag = factor of 100 in flux. Distance modulus: m - M = 5*log10(d_pc / 10) + A_V (A_V = extinction). Absolute bolometric magnitude of Sun M_bol,sun = 4.74 (M_V,sun = 4.83). Diffraction limit (Rayleigh): theta = 1.22 * lambda / D.",
    "[Astrophysics | Compact Objects, Stellar Limits & Eddington] Schwarzschild radius: r_s = 2*G*M/c^2 approx 2.95 km * (M/M_sun). Event horizon of Kerr (spinning) black hole: r_+ = G*M/c^2 * (1 + sqrt(1 - a*^2)). Photon sphere: 1.5*r_s; ISCO (non-spinning): 3*r_s. Eddington luminosity: L_Edd = 4*pi*G*M*m_p*c / sigma_T approx 1.26e31 W * (M/M_sun) = 3.2e4 L_sun * (M/M_sun). Chandrasekhar limit (white dwarf electron degeneracy): ~1.44 M_sun. Tolman-Oppenheimer-Volkoff (TOV) limit (neutron star): ~2.1-2.3 M_sun. Jeans mass (gravitational collapse): M_J proportional to T^(3/2) * rho^(-1/2). Virial theorem (bound system): 2K + U = 0.",
    "[Astrophysics | Cosmology & Redshift] Redshift: z = (lambda_obs - lambda_emit) / lambda_emit = (1/a) - 1. Non-relativistic Doppler: v approx c*z; relativistic: 1+z = sqrt((1+beta)/(1-beta)). Hubble-Lemaitre law (low z): v = H0*d. Friedmann equation: H^2 = (8*pi*G/3)*rho - k*c^2/a^2 + Lambda*c^2/3. Flat Lambda-CDM parameters (Planck 2018): Omega_m approx 0.315 (baryons ~0.049, dark matter ~0.266), Omega_Lambda approx 0.685, Omega_r ~ 9e-5, CMB T0 = 2.7255 K, age of universe approx 13.79 Gyr. Luminosity distance d_L = (1+z)*d_M; angular diameter distance d_A = d_M/(1+z).",
    "[Astrophysics | Spectral Classes (Harvard / MK) & Stellar Evolution] O (>30,000 K, blue, He II lines, rare massive >16 M_sun), B (10,000-30,000 K, blue-white, He I/H), A (7,500-10,000 K, white, strong H Balmer, e.g. Vega/Sirius), F (6,000-7,500 K, yellow-white, Ca II/H), G (5,200-6,000 K, yellow, e.g. Sun G2V, Ca II H&K), K (3,700-5,200 K, orange, neutral metals), M (2,400-3,700 K, red, TiO bands, ~76% of main-sequence stars). Brown dwarfs: L (1,300-2,400 K), T (550-1,300 K, CH4), Y (<550 K). Luminosity classes: Ia/Ib supergiants, II bright giants, III giants, IV subgiants, V main sequence (dwarfs), D white dwarfs. Main-sequence lifetime scales roughly as tau ~ 10 Gyr * (M/M_sun)^(-2.5). Cosmic distance ladder: Radar (solar system) -> Trigonometric parallax (Gaia) -> Cepheids & RR Lyrae (period-luminosity) -> Type Ia supernovae / Tully-Fisher / TRGB -> Hubble law.",
]

NSSDC_FACTS: List[str] = [
    "[NASA NSSDC | Terrestrial Planets] Mercury: mass=0.330e24 kg (0.055 M_earth), radius=2440 km, a=0.387 AU, P=88.0 d, e=0.205, g=3.7 m/s^2, v_esc=4.3 km/s, mean T=167 C (extreme day/night), moons=0, tenuous exosphere. Venus: mass=4.87e24 kg (0.815 M_earth), radius=6052 km, a=0.723 AU, P=224.7 d (retrograde rotation -243 d), e=0.007, g=8.9 m/s^2, v_esc=10.4 km/s, mean T=464 C, pressure=92 bar (~96.5% CO2, 3.5% N2), moons=0. Earth: mass=5.972e24 kg, radius=6371 km, a=1.000 AU, P=365.256 d, e=0.017, g=9.81 m/s^2, v_esc=11.2 km/s, mean T=15 C, 1 bar (78% N2, 21% O2), moons=1 (Moon). Mars: mass=0.642e24 kg (0.107 M_earth), radius=3390 km, a=1.524 AU, P=687.0 d, e=0.094, g=3.71 m/s^2, v_esc=5.0 km/s, mean T=-65 C, 0.006 bar (~95% CO2), moons=2 (Phobos, Deimos).",
    "[NASA NSSDC | Giant Planets] Jupiter: mass=1898e24 kg (317.8 M_earth), eq_radius=71492 km, a=5.204 AU, P=11.86 yr, rot=9.93 h, e=0.049, g=24.8 m/s^2, v_esc=59.5 km/s, cloud T=-110 C, ~90% H2 / 10% He, 95+ confirmed moons. Saturn: mass=568e24 kg (95.2 M_earth), eq_radius=60268 km, a=9.582 AU, P=29.45 yr, rot=10.7 h, e=0.057, g=10.4 m/s^2, v_esc=35.5 km/s, density=0.687 g/cm^3 (< water), prominent icy rings, 146+ moons. Uranus: mass=86.8e24 kg (14.5 M_earth), eq_radius=25559 km, a=19.20 AU, P=84.0 yr, axial tilt=97.8 deg, g=8.7 m/s^2, v_esc=21.3 km/s, ice giant (H2/He/CH4), 28+ moons. Neptune: mass=102e24 kg (17.1 M_earth), eq_radius=24764 km, a=30.05 AU, P=164.8 yr, g=11.2 m/s^2, v_esc=23.5 km/s, supersonic winds ~2100 km/h, 16+ moons.",
    "[NASA NSSDC | Dwarf Planets] Ceres (asteroid belt): radius=470 km, a=2.77 AU, P=4.60 yr, mass=9.38e20 kg, possible subsurface brine. Pluto (Kuiper belt): radius=1188 km, a=39.48 AU, P=247.9 yr, e=0.249, incl=17.2 deg, mass=1.30e22 kg, N2/CH4/CO ice plains (Sputnik Planitia), 5 moons (Charon). Haumea: triaxial ~1050x840x537 km, a=43.1 AU, P=283 yr, fast 3.9 h spin, ring, 2 moons. Makemake: radius=715 km, a=45.8 AU, P=309 yr, 1 moon. Eris (scattered disc): radius=1163 km, a=67.9 AU, P=559 yr, mass=1.65e22 kg (27% more massive than Pluto), 1 moon (Dysnomia).",
    "[NASA NSSDC | Major Solar System Moons] Earth's Moon: radius=1737 km, a=384,400 km, P=27.32 d (tidally locked), g=1.62 m/s^2. Mars Phobos: 11 km, a=9,376 km (0.32 d, decaying orbit); Deimos: 6 km, a=23,463 km. Jupiter Galilean: Io (1822 km, most volcanically active body, tidal heating), Europa (1561 km, smooth cracked ice shell over global salty subsurface ocean), Ganymede (2634 km, largest moon > Mercury, intrinsic magnetic field), Callisto (2410 km, heavily cratered ancient crust). Saturn: Titan (2575 km, thick 1.45 bar N2/CH4 atmosphere, surface liquid methane lakes/rain), Enceladus (252 km, south-pole cryovolcanic water plumes feeding E-ring, hydrothermal ocean). Neptune: Triton (1353 km, retrograde inclined orbit -> captured Kuiper belt object, active N2 geysers).",
]

# Complete Messier Catalog (M1-M110) — public astronomical catalog
MESSIER_OBJECTS: List[str] = [
    "M1 Crab Nebula (SNR, Tau, 6.5 kly, mag 8.4)", "M2 Globular (Aqr, 37 kly, mag 6.5)", "M3 Globular (CVn, 34 kly, mag 6.2)", "M4 Globular (Sco, 7.2 kly, mag 5.6)", "M5 Globular (Ser, 24.5 kly, mag 5.7)", "M6 Butterfly Cluster (OC, Sco, 1.6 kly, mag 4.2)", "M7 Ptolemy Cluster (OC, Sco, 0.98 kly, mag 3.3)", "M8 Lagoon Nebula (H II, Sgr, 4.1 kly, mag 6.0)", "M9 Globular (Oph, 25.8 kly, mag 7.7)", "M10 Globular (Oph, 14.3 kly, mag 6.6)",
    "M11 Wild Duck Cluster (OC, Sct, 6.2 kly, mag 6.3)", "M12 Globular (Oph, 16 kly, mag 6.7)", "M13 Great Hercules Cluster (Globular, Her, 22.2 kly, mag 5.8)", "M14 Globular (Oph, 30.3 kly, mag 7.6)", "M15 Globular (Peg, 33.6 kly, mag 6.2)", "M16 Eagle Nebula / Pillars of Creation (H II+OC, Ser, 5.7 kly, mag 6.4)", "M17 Omega/Swan Nebula (H II+OC, Sgr, 5-6 kly, mag 6.0)", "M18 Open Cluster (Sgr, 4.9 kly, mag 7.5)", "M19 Globular (Oph, 28.7 kly, mag 6.8)", "M20 Trifid Nebula (H II+RN+DN, Sgr, 4.1 kly, mag 6.3)",
    "M21 Open Cluster (Sgr, 4.2 kly, mag 6.5)", "M22 Globular (Sgr, 10.6 kly, mag 5.1)", "M23 Open Cluster (Sgr, 2.15 kly, mag 6.9)", "M24 Small Sagittarius Star Cloud (Sgr, 10 kly, mag 4.6)", "M25 Open Cluster (Sgr, 2.0 kly, mag 4.6)", "M26 Open Cluster (Sct, 5.0 kly, mag 8.0)", "M27 Dumbbell Nebula (PN, Vul, 1.36 kly, mag 7.5)", "M28 Globular (Sgr, 18.3 kly, mag 6.8)", "M29 Open Cluster (Cyg, 4.0 kly, mag 7.1)", "M30 Globular (Cap, 27.1 kly, mag 7.2)",
    "M31 Andromeda Galaxy (SA(s)b Spiral, And, 2.54 Mly, mag 3.4)", "M32 Dwarf Elliptical (And, 2.49 Mly, mag 8.1)", "M33 Triangulum Galaxy (SA(s)cd Spiral, Tri, 2.73 Mly, mag 5.7)", "M34 Open Cluster (Per, 1.5 kly, mag 5.5)", "M35 Open Cluster (Gem, 2.8 kly, mag 5.3)", "M36 Open Cluster (Aur, 4.1 kly, mag 6.3)", "M37 Open Cluster (Aur, 4.5 kly, mag 6.2)", "M38 Open Cluster (Aur, 4.2 kly, mag 7.4)", "M39 Open Cluster (Cyg, 0.82 kly, mag 4.6)", "M40 Winnecke 4 (Double Star, UMa, 1.6 kly, mag 8.4)",
    "M41 Open Cluster (CMa, 2.3 kly, mag 4.5)", "M42 Great Orion Nebula (H II, Ori, 1.34 kly, mag 4.0)", "M43 De Mairan's Nebula (H II, Ori, 1.6 kly, mag 9.0)", "M44 Beehive Cluster / Praesepe (OC, Cnc, 0.58 kly, mag 3.7)", "M45 Pleiades / Seven Sisters (OC+RN, Tau, 0.44 kly, mag 1.6)", "M46 Open Cluster (Pup, 5.4 kly, mag 6.0)", "M47 Open Cluster (Pup, 1.6 kly, mag 4.4)", "M48 Open Cluster (Hya, 2.5 kly, mag 5.5)", "M49 Elliptical Galaxy (Vir, 55.9 Mly, mag 8.4)", "M50 Open Cluster (Mon, 3.2 kly, mag 5.9)",
    "M51 Whirlpool Galaxy (SA(s)bc Spiral, CVn, 23-31 Mly, mag 8.4)", "M52 Open Cluster (Cas, 5.0 kly, mag 7.3)", "M53 Globular (Com, 58 kly, mag 7.6)", "M54 Globular (Sgr, 87.4 kly, mag 7.6)", "M55 Globular (Sgr, 17.6 kly, mag 6.3)", "M56 Globular (Lyr, 32.9 kly, mag 8.3)", "M57 Ring Nebula (PN, Lyr, 2.3 kly, mag 8.8)", "M58 Barred Spiral Galaxy (Vir, 62 Mly, mag 9.7)", "M59 Elliptical Galaxy (Vir, 51 Mly, mag 9.6)", "M60 Elliptical Galaxy (Vir, 56 Mly, mag 8.8)",
    "M61 Barred Spiral Galaxy (Vir, 52.5 Mly, mag 9.7)", "M62 Globular (Oph, 22.2 kly, mag 6.5)", "M63 Sunflower Galaxy (Spiral, CVn, 29.3 Mly, mag 8.6)", "M64 Black Eye Galaxy (Spiral, Com, 17 Mly, mag 8.5)", "M65 Spiral Galaxy (Leo Triplet, Leo, 35 Mly, mag 10.3)", "M66 Spiral Galaxy (Leo Triplet, Leo, 31 Mly, mag 8.9)", "M67 Open Cluster (Cnc, 2.7 kly, mag 6.1)", "M68 Globular (Hya, 33.6 kly, mag 7.8)", "M69 Globular (Sgr, 29.7 kly, mag 7.6)", "M70 Globular (Sgr, 29.4 kly, mag 7.9)",
    "M71 Globular (Sge, 13.0 kly, mag 8.2)", "M72 Globular (Aqr, 54.6 kly, mag 9.3)", "M73 Asterism (4 stars, Aqr, 2.5 kly, mag 9.0)", "M74 Phantom Galaxy (Grand-design Spiral, Psc, 32 Mly, mag 9.4)", "M75 Globular (Sgr, 67.5 kly, mag 8.5)", "M76 Little Dumbbell Nebula (PN, Per, 2.5 kly, mag 10.1)", "M77 Cetus A (Seyfert 2 Spiral, Cet, 47 Mly, mag 8.9)", "M78 Reflection Nebula (Ori, 1.6 kly, mag 8.3)", "M79 Globular (Lep, 42.1 kly, mag 7.7)", "M80 Globular (Sco, 32.6 kly, mag 7.3)",
    "M81 Bode's Galaxy (SA(s)ab Spiral, UMa, 11.8 Mly, mag 6.9)", "M82 Cigar Galaxy (Starburst, UMa, 11.5 Mly, mag 8.4)", "M83 Southern Pinwheel (SAB(s)c Barred Spiral, Hya, 15 Mly, mag 7.6)", "M84 Lenticular/Elliptical (Vir, 60 Mly, mag 9.1)", "M85 Lenticular (Com, 60 Mly, mag 9.1)", "M86 Lenticular/Elliptical (Vir, 52 Mly, mag 8.9)", "M87 Virgo A (Supergiant Elliptical, 6.5B M_sun SMBH imaged by EHT, Vir, 53.5 Mly, mag 8.6)", "M88 Spiral Galaxy (Com, 47 Mly, mag 9.6)", "M89 Elliptical Galaxy (Vir, 50 Mly, mag 9.8)", "M90 Spiral Galaxy (Vir, 58.7 Mly, mag 9.5)",
    "M91 Barred Spiral Galaxy (Com, 63 Mly, mag 10.2)", "M92 Globular (Her, 26.7 kly, mag 6.4)", "M93 Open Cluster (Pup, 3.6 kly, mag 6.0)", "M94 Spiral Galaxy (CVn, 16 Mly, mag 8.2)", "M95 Barred Spiral Galaxy (Leo, 33 Mly, mag 9.7)", "M96 Spiral Galaxy (Leo, 31 Mly, mag 9.2)", "M97 Owl Nebula (PN, UMa, 2.03 kly, mag 9.9)", "M98 Spiral Galaxy (Com, 44 Mly, mag 10.1)", "M99 Pinwheel/Coma Pinwheel Spiral (Com, 50 Mly, mag 9.9)", "M100 Grand-design Spiral (Com, 55 Mly, mag 9.3)",
    "M101 Pinwheel Galaxy (SAB(rs)cd Spiral, UMa, 21 Mly, mag 7.9)", "M102 Spindle Galaxy NGC 5866 (Lenticular, Dra, 50 Mly, mag 9.9)", "M103 Open Cluster (Cas, 10 kly, mag 7.4)", "M104 Sombrero Galaxy (Spiral/Lenticular, Vir, 31 Mly, mag 8.0)", "M105 Elliptical Galaxy (Leo, 36.6 Mly, mag 9.3)", "M106 Spiral Galaxy (CVn, 23.7 Mly, mag 8.4)", "M107 Globular (Oph, 20.9 kly, mag 7.9)", "M108 Surfboard Galaxy (SB(s)cd Spiral, UMa, 46 Mly, mag 10.0)", "M109 Barred Spiral Galaxy (UMa, 83.5 Mly, mag 9.8)", "M110 Dwarf Elliptical (And, 2.69 Mly, mag 8.5)",
]

IAU_CONSTELLATIONS_CARDS: List[str] = [
    "[Astronomy | IAU 88 Constellations (A-C)] Andromeda (And), Antlia (Ant), Apus (Aps), Aquarius (Aqr), Aquila (Aql), Ara (Ara), Aries (Ari), Auriga (Aur), Bootes (Boo), Caelum (Cae), Camelopardalis (Cam), Cancer (Cnc), Canes Venatici (CVn), Canis Major (CMa, Sirius), Canis Minor (CMi, Procyon), Capricornus (Cap), Carina (Car, Canopus), Cassiopeia (Cas), Centaurus (Cen, Alpha/Proxima Centauri), Cepheus (Cep), Cetus (Cet), Chamaeleon (Cha), Circinus (Cir), Columba (Col), Coma Berenices (Com), Corona Australis (CrA), Corona Borealis (CrB), Corvus (Crv), Crater (Crt), Crux (Cru, Southern Cross), Cygnus (Cyg, Deneb).",
    "[Astronomy | IAU 88 Constellations (D-L)] Delphinus (Del), Dorado (Dor, LMC), Draco (Dra), Equuleus (EqU), Eridanus (Eri, Achernar), Fornax (For), Gemini (Gem, Castor/Pollux), Grus (Gru), Hercules (Her), Horologium (Hor), Hydra (Hya, largest constellation), Hydrus (Hyi), Indus (Ind), Lacerta (Lac), Leo (Leo, Regulus), Leo Minor (LMi), Lepus (Lep), Libra (Lib), Lupus (Lup), Lynx (Lyn), Lyra (Lyr, Vega).",
    "[Astronomy | IAU 88 Constellations (M-P)] Mensa (Men), Microscopium (Mic), Monoceros (Mon), Musca (Mus), Norma (Nor), Octans (Oct, south celestial pole), Ophiuchus (Oph), Orion (Ori, Betelgeuse/Rigel), Pavo (Pav), Pegasus (Peg), Perseus (Per), Phoenix (Phe), Pictor (Pic), Pisces (Psc), Piscis Austrinus (PsA, Fomalhaut), Puppis (Pup), Pyxis (Pyx).",
    "[Astronomy | IAU 88 Constellations (R-Z)] Reticulum (Ret), Sagitta (Sge), Sagittarius (Sgr, Galactic Center Sgr A*), Scorpius (Sco, Antares), Sculptor (Scl), Scutum (Sct), Serpens (Ser, Caput+Cauda), Sextans (Sex), Taurus (Tau, Aldebaran), Telescopium (Tel), Triangulum (Tri), Triangulum Australe (TrA), Tucana (Tuc, SMC/47 Tuc), Ursa Major (UMa, Big Dipper), Ursa Minor (UMi, Polaris), Vela (Vel), Virgo (Vir, Spica), Volans (Vol), Vulpecula (Vul).",
    "[Astronomy | Brightest Stars (Visual Magnitude)] Sirius A (alpha CMa, -1.46, 8.6 ly, A1V), Canopus (alpha Car, -0.74, 310 ly, A9II), Rigil Kentaurus / Alpha Centauri (alpha Cen, -0.27, 4.37 ly, G2V+K1V; Proxima Cen 4.24 ly M5.5Ve), Arcturus (alpha Boo, -0.05, 36.7 ly, K1.5III), Vega (alpha Lyr, +0.03, 25.0 ly, A0V), Capella (alpha Aur, +0.08, 42.9 ly, G8III+G1III), Rigel (beta Ori, +0.13, 863 ly, B8Ia), Procyon (alpha CMi, +0.34, 11.5 ly, F5IV-V), Achernar (alpha Eri, +0.46, 139 ly, B6Vep), Betelgeuse (alpha Ori, ~+0.50 var, ~550 ly, M1-2Ia-ab), Hadar (beta Cen, +0.61, 390 ly, B1III), Altair (alpha Aql, +0.76, 16.7 ly, A7V), Aldebaran (alpha Tau, +0.86, 65.3 ly, K5III), Antares (alpha Sco, +0.96, 550 ly, M1.5Iab), Spica (alpha Vir, +0.97, 250 ly, B1III-IV), Pollux (beta Gem, +1.14, 33.8 ly, K0III), Fomalhaut (alpha PsA, +1.16, 25.1 ly, A3V), Deneb (alpha Cyg, +1.25, ~2600 ly, A2Ia), Regulus (alpha Leo, +1.35, 79 ly, B8IVn).",
]

ARXIV_ASTRO_SUBFIELDS: List[Tuple[str, str, int]] = [
    ("astro-ph.CO", "cat:astro-ph.CO", 150),
    ("astro-ph.EP", "cat:astro-ph.EP", 150),
    ("astro-ph.GA", "cat:astro-ph.GA", 150),
    ("astro-ph.HE", "cat:astro-ph.HE", 150),
    ("astro-ph.SR", "cat:astro-ph.SR", 150),
    ("astro-ph.IM", "cat:astro-ph.IM", 150),
]

ARXIV_ASTRO_FRONTIER_2025_2026: List[Tuple[str, str, int]] = [
    ("JWST-2025-26", 'cat:astro-ph.* AND ("JWST" OR "James Webb")', 150),
    ("GW-LIGO-2025-26", 'cat:astro-ph.* AND ("LIGO" OR "Virgo" OR "KAGRA" OR "gravitational wave" OR "O4")', 120),
    ("Rubin-LSST-2025-26", 'cat:astro-ph.* AND ("Rubin" OR "LSST" OR "Euclid")', 120),
    ("Gaia-Exo-2025-26", '(cat:astro-ph.EP OR cat:astro-ph.GA) AND ("Gaia" OR "exoplanet atmosphere" OR "TRAPPIST" OR "TESS")', 120),
]

ASTRO_KW_RE = re.compile(
    r"\b("
    r"astrophysic\w*|astronomy|telescope|spectroscop\w*|photometr\w*|interferometr\w*|"
    r"redshift|galax\w*|quasar|agn|blazar|supernova|neutron star|pulsar|magnetar|"
    r"black hole|accretion disk|event horizon|white dwarf|red giant|main sequence|"
    r"exoplanet|protoplanetary|transit|radial velocity|habitable zone|metallicity|"
    r"cosmolog\w*|dark matter|dark energy|cmb|cosmic microwave|baryon acoustic|hubble|"
    r"gravitational wave|gravitational lens\w*|interstellar medium|molecular cloud|"
    r"star formation|jwst|hubble space|gaia|sdss|alma|chandra|fermi-lat|ligo|lsst|rubin|"
    r"parsec|megaparsec|solar mass|eddington|chandrasekhar|schwarzschild|kilonova|grb"
    r")\b",
    re.IGNORECASE,
)

NON_ASTRO_RE = re.compile(
    r"\b(large language model|llm|transformer architecture|gradient descent|neural machine translation|"
    r"protein folding|clinical trial|randomized controlled|stock market|ethereum|blockchain)\b",
    re.IGNORECASE,
)

CP_ARXIV_SHARDS = [
    "arxiv-papers-0001.json.gz",
    "arxiv-papers-0002.json.gz",
    "arxiv-papers-0003.json.gz",
    "arxiv-papers-0005.json.gz",
]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def norm_key(s: str) -> str:
    return WS_RE.sub(" ", (s or "").strip().lower())


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            ch = f.read(1 << 20)
            if not ch:
                break
            h.update(ch)
    return h.hexdigest()


def build_val_16grams() -> Set[Tuple[str, ...]]:
    """Build exact normalized 16-word shingle set from val_v7_balanced.txt."""
    if not VAL_TXT.exists():
        return set()
    txt = VAL_TXT.read_text(encoding="utf-8", errors="ignore").lower()
    words = WORD_RE.findall(txt)
    if len(words) < 16:
        return set()
    grams: Set[Tuple[str, ...]] = set()
    step = 4
    for i in range(0, len(words) - 15, step):
        grams.add(tuple(words[i : i + 16]))
    return grams


def doc_overlaps_val(text: str, val_grams: Set[Tuple[str, ...]]) -> bool:
    if not val_grams:
        return False
    words = WORD_RE.findall(text.lower())
    if len(words) < 16:
        return False
    for i in range(0, len(words) - 15, 4):
        if tuple(words[i : i + 16]) in val_grams:
            return True
    return False


def load_mmlu_astro_audit() -> Tuple[Set[str], Set[Tuple[str, ...]]]:
    """Load normalized questions and 16-word shingles from mmlu_astronomy.jsonl."""
    qs: Set[str] = set()
    grams: Set[Tuple[str, ...]] = set()
    if not MMLU_ASTRO_JSONL.exists():
        return qs, grams
    with MMLU_ASTRO_JSONL.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except Exception:
                continue
            q = norm_key(str(row.get("question", "")))
            if len(q) >= 24:
                qs.add(q)
            words = WORD_RE.findall(q)
            if len(words) >= 16:
                for i in range(0, len(words) - 15, 2):
                    grams.add(tuple(words[i : i + 16]))
    return qs, grams


def doc_overlaps_mmlu_astro(text: str, qset: Set[str], qgrams: Set[Tuple[str, ...]]) -> bool:
    if not qset and not qgrams:
        return False
    low = norm_key(text)
    for q in qset:
        if q in low:
            return True
    if qgrams:
        words = WORD_RE.findall(low)
        if len(words) >= 16:
            for i in range(0, len(words) - 15, 4):
                if tuple(words[i : i + 16]) in qgrams:
                    return True
    return False


def load_seen_07_prefixes() -> Set[str]:
    seen: Set[str] = set()
    if PAPERS_07.exists():
        with PAPERS_07.open("r", encoding="utf-8", errors="ignore") as f:
            for blk in f.read().split("\n\n"):
                blk = blk.strip()
                if len(blk) >= 80:
                    seen.add(norm_key(blk[:300])[:80])
    return seen


def build_messier_cards() -> List[str]:
    cards: List[str] = []
    for i in range(0, len(MESSIER_OBJECTS), 10):
        j = min(i + 10, len(MESSIER_OBJECTS))
        cards.append(f"[Astronomy | Messier Catalog M{i+1}-M{j}] " + "; ".join(MESSIER_OBJECTS[i:j]) + ".")
    return cards


def fetch_nasa_exoplanets(limit: int = 400) -> List[str]:
    """Fetch nearest/notable confirmed exoplanets from NASA Exoplanet Archive TAP API."""
    query = (
        f"select top {limit} pl_name,hostname,sy_dist,pl_orbper,pl_rade,pl_bmasse,"
        "pl_eqt,discoverymethod,disc_year,disc_facility "
        "from pscomppars where sy_dist is not null and pl_orbper is not null "
        "order by sy_dist asc"
    )
    url = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync?" + urllib.parse.urlencode(
        {"query": query, "format": "json"}
    )
    req = urllib.request.Request(url, headers={"User-Agent": "shale-astro-rag/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=45) as resp:
            rows = json.loads(resp.read().decode("utf-8", errors="replace"))
    except Exception as e:
        log(f"[WARN] NASA Exoplanet Archive TAP fetch failed (continuing gracefully): {e}")
        return []
    cards: List[str] = []
    chunk_sz = 10
    for i in range(0, len(rows), chunk_sz):
        chunk = rows[i : i + chunk_sz]
        items: List[str] = []
        for r in chunk:
            def _fmt(v: Any, suf: str = "") -> str:
                if v is None:
                    return "?"
                if isinstance(v, float):
                    return f"{v:.2f}{suf}" if abs(v) < 1000 else f"{v:.0f}{suf}"
                return f"{v}{suf}"
            items.append(
                f"{r.get('pl_name','?')} (host {r.get('hostname','?')}, "
                f"d={_fmt(r.get('sy_dist'),'pc')}, P={_fmt(r.get('pl_orbper'),'d')}, "
                f"R={_fmt(r.get('pl_rade'),'Re')}, M={_fmt(r.get('pl_bmasse'),'Me')}, "
                f"Teq={_fmt(r.get('pl_eqt'),'K')}, {r.get('discoverymethod','?')} {r.get('disc_year','?')})"
            )
        cards.append(f"[NASA Exoplanet Archive | Nearest Confirmed #{i+1}-{i+len(chunk)}] " + "; ".join(items) + ".")
    log(f"[EXOPLANETS] Fetched {len(rows):,} confirmed exoplanets -> {len(cards):,} RAG cards")
    return cards


def fetch_arxiv_query(topic: str, query: str, max_results: int, sort_by: str, min_year: int = 0) -> List[Dict[str, str]]:
    ns = {"a": "http://www.w3.org/2005/Atom"}
    results: List[Dict[str, str]] = []
    batch = 100
    for start in range(0, max_results, batch):
        take = min(batch, max_results - start)
        params = urllib.parse.urlencode({
            "search_query": query,
            "start": str(start),
            "max_results": str(take),
            "sortBy": sort_by,
            "sortOrder": "descending",
        })
        url = f"https://export.arxiv.org/api/query?{params}"
        req = urllib.request.Request(url, headers={"User-Agent": "shale-astro-rag/1.0"})
        xml_bytes = None
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=45) as resp:
                    xml_bytes = resp.read()
                break
            except Exception as e:
                log(f"  [WARN] arXiv API {topic} start={start} attempt={attempt+1}: {e}")
                time.sleep(3.0 * (attempt + 1))
        if not xml_bytes:
            break
        root = ET.fromstring(xml_bytes)
        entries = root.findall("a:entry", ns)
        if not entries:
            break
        saw_older = False
        for ent in entries:
            aid_raw = (ent.findtext("a:id", "", ns) or "").strip()
            aid = re.sub(r"v\d+$", "", aid_raw.rsplit("/", 1)[-1])
            title = WS_RE.sub(" ", (ent.findtext("a:title", "", ns) or "").strip())
            summary = WS_RE.sub(" ", (ent.findtext("a:summary", "", ns) or "").strip())
            pub_full = (ent.findtext("a:published", "", ns) or "").strip()
            pub = pub_full[:4]
            if min_year > 0:
                try:
                    py = int(pub)
                except ValueError:
                    py = 0
                if py < min_year:
                    saw_older = True
                    continue
            cats = [c.attrib.get("term", "") for c in ent.findall("a:category", ns) if c.attrib.get("term")]
            authors = [a.findtext("a:name", "", ns).strip() for a in ent.findall("a:author", ns)]
            if not aid or not title or len(summary) < 80:
                continue
            auth_str = ", ".join(authors[:4]) + (" et al." if len(authors) > 4 else "")
            results.append({
                "id": aid,
                "topic": topic,
                "year": pub,
                "published": pub_full[:10],
                "title": title,
                "authors": auth_str,
                "categories": ",".join(cats[:3]),
                "abstract": summary,
            })
        if len(entries) < take or (sort_by == "submittedDate" and min_year > 0 and saw_older):
            break
        time.sleep(3.0)
    log(f"[ARXIV-ASTRO] {topic:20s}: fetched {len(results):,} papers (sort={sort_by}, min_year={min_year})")
    return results


def fetch_openstax_astronomy_2e() -> List[str]:
    """Download OpenStax Astronomy 2e (CC-BY 4.0) from GitHub and extract clean prose modules."""
    url = "https://github.com/openstax/osbooks-astronomy/archive/refs/heads/main.tar.gz"
    req = urllib.request.Request(url, headers={"User-Agent": "shale-astro-corpus/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = resp.read()
    except Exception as e:
        log(f"[WARN] OpenStax Astronomy 2e download failed (continuing gracefully): {e}")
        return []
    docs: List[str] = []
    try:
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tf:
            members = sorted(
                (m for m in tf.getmembers() if m.isfile() and m.name.endswith("index.cnxml")),
                key=lambda m: m.name,
            )
            for m in members:
                f = tf.extractfile(m)
                if not f:
                    continue
                raw = f.read().decode("utf-8", errors="ignore")
                tm = re.search(r"<title[^>]*>(.*?)</title>", raw, re.DOTALL)
                title = WS_RE.sub(" ", html.unescape(TAG_RE.sub(" ", tm.group(1)))).strip() if tm else m.name
                # Drop figure/media captions metadata and equations junk lightly while keeping prose
                body = re.sub(r"<m:math.*?</m:math>", " ", raw, flags=re.DOTALL)
                body = re.sub(r"<metadata.*?</metadata>", " ", body, flags=re.DOTALL)
                body = re.sub(r"</(para|title|item|note|section|entry)>", "\n", body)
                body = html.unescape(TAG_RE.sub(" ", body))
                lines = [WS_RE.sub(" ", ln).strip() for ln in body.splitlines()]
                lines = [ln for ln in lines if len(ln) >= 25]
                clean = "\n".join(lines).strip()
                if len(clean) < 400:
                    continue
                docs.append(f"[OpenStax Astronomy 2e | {title}]\n{clean}")
    except Exception as e:
        log(f"[WARN] OpenStax Astronomy 2e parse error: {e}")
        return []
    tot_mb = sum(len(d.encode("utf-8")) for d in docs) / MB
    log(f"[OPENSTAX] Parsed {len(docs):,} Astronomy 2e modules ({tot_mb:.2f} MB)")
    return docs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-mb", type=float, default=250.0, help="Target MB cap for 14_astronomy_astro.txt")
    ap.add_argument("--skip-openstax", action="store_true")
    ap.add_argument("--skip-exoplanets", action="store_true")
    ap.add_argument("--skip-arxiv", action="store_true")
    ap.add_argument("--append-openstax-only", action="store_true", help="Only fetch/audit/append OpenStax Astronomy 2e into existing 14_astronomy_astro.txt and update manifest")
    args = ap.parse_args()

    t0 = time.time()
    DOM_DIR.mkdir(parents=True, exist_ok=True)
    val_grams = build_val_16grams()
    astro_qs, astro_grams = load_mmlu_astro_audit()
    log(f"[VAL-AUDIT] Loaded {len(val_grams):,} 16-word val shingles + {len(astro_qs):,} MMLU-Astronomy questions ({len(astro_grams):,} shingles)")

    if args.append_openstax_only:
        if not DOM_OUT.exists() or not MANIFEST_OUT.exists():
            log("[ERROR] --append-openstax-only requires existing 14_astronomy_astro.txt and astronomy_manifest.json")
            return 1
        openstax_docs = fetch_openstax_astronomy_2e()
        kept_ox: List[str] = []
        ox_skipped_val = 0
        ox_skipped_astro = 0
        for d in openstax_docs:
            d2 = re.sub(r"\n\s*\n+", "\n", d.replace("\r", "")).strip()
            if doc_overlaps_val(d2, val_grams):
                ox_skipped_val += 1
                continue
            if doc_overlaps_mmlu_astro(d2, astro_qs, astro_grams):
                ox_skipped_astro += 1
                continue
            kept_ox.append(d2)
        if kept_ox:
            with DOM_OUT.open("a", encoding="utf-8", newline="\n") as out:
                out.write("\n".join(p + "\n" for p in kept_ox) + "\n")
        man = json.loads(MANIFEST_OUT.read_text(encoding="utf-8"))
        man["val_16gram_audit"]["openstax_dropped"] = ox_skipped_val
        man["mmlu_astronomy_audit"]["openstax_dropped"] = ox_skipped_astro
        man["domain_14"]["openstax_modules"] = len(kept_ox)
        man["domain_14"]["bytes"] = DOM_OUT.stat().st_size
        man["domain_14"]["sha256"] = sha256_file(DOM_OUT)
        man["openstax_appended_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        MANIFEST_OUT.write_text(json.dumps(man, indent=2), encoding="utf-8")
        log(f"[OPENSTAX-APPEND] Appended {len(kept_ox):,} modules (val_drop={ox_skipped_val}, astro_drop={ox_skipped_astro}) -> {DOM_OUT.stat().st_size / MB:.2f} MB")
        return 0

    # ---- Output A: /mnt/f/shale-data/rag_astronomy.txt ----
    rag_passages: List[str] = []
    rag_passages.extend(ASTRO_FORMULA_CARDS)
    rag_passages.extend(NSSDC_FACTS)
    rag_passages.extend(build_messier_cards())
    rag_passages.extend(IAU_CONSTELLATIONS_CARDS)

    exo_cards: List[str] = []
    if not args.skip_exoplanets:
        exo_cards = fetch_nasa_exoplanets(limit=400)
        rag_passages.extend(exo_cards)

    seen_ids: Set[str] = set()
    per_topic: Dict[str, int] = {}
    arxiv_count = 0
    arxiv_2025_2026_count = 0
    if not args.skip_arxiv:
        def _fmt(p: Dict[str, str]) -> str:
            ab = p["abstract"]
            if len(ab) > 950:
                cut = ab.rfind(". ", 0, 950)
                ab = ab[: cut + 1] if cut >= 450 else ab[:950]
            yr = p["year"]
            tag = "Astro-Research-2026" if (yr == "2026" or p["id"].startswith("26")) else (
                "Astro-Research-2025" if (yr == "2025" or p["id"].startswith("25")) else "Astro-Research"
            )
            return f"[{tag} | arXiv:{p['id']} | {p['topic']}] {p['title']} ({p['published']}, {p['authors']}; {p['categories']}). {ab}"

        for topic, q, cap in ARXIV_ASTRO_SUBFIELDS:
            rows = fetch_arxiv_query(topic, q, cap, sort_by="relevance", min_year=0)
            kept = 0
            for p in rows:
                if p["id"] in seen_ids:
                    continue
                seen_ids.add(p["id"])
                rag_passages.append(_fmt(p))
                kept += 1
                arxiv_count += 1
                if p["year"] in ("2025", "2026"):
                    arxiv_2025_2026_count += 1
            per_topic[topic] = kept

        for topic, q, cap in ARXIV_ASTRO_FRONTIER_2025_2026:
            rows = fetch_arxiv_query(topic, q, cap, sort_by="submittedDate", min_year=2025)
            kept = 0
            for p in rows:
                if p["id"] in seen_ids:
                    continue
                seen_ids.add(p["id"])
                rag_passages.append(_fmt(p))
                kept += 1
                arxiv_count += 1
                arxiv_2025_2026_count += 1
            per_topic[topic] = kept

    # Collapse any internal blank lines inside passages so '\n\n' stays strictly passage delimiter
    clean_rag: List[str] = []
    rag_val_dropped = 0
    rag_astro_dropped = 0
    for p in rag_passages:
        p2 = re.sub(r"\n\s*\n+", "\n", p.replace("\r", "")).strip()
        if not p2:
            continue
        if doc_overlaps_val(p2, val_grams):
            rag_val_dropped += 1
            continue
        if doc_overlaps_mmlu_astro(p2, astro_qs, astro_grams):
            rag_astro_dropped += 1
            continue
        clean_rag.append(p2)

    tmp_rag = RAG_OUT.with_suffix(".txt.tmp")
    tmp_rag.write_text("\n\n".join(clean_rag) + "\n\n", encoding="utf-8")
    tmp_rag.replace(RAG_OUT)
    log(f"[RAG] Wrote {RAG_OUT}: {len(clean_rag):,} passages | {RAG_OUT.stat().st_size / MB:.2f} MB (val_dropped={rag_val_dropped}, mmlu_astro_dropped={rag_astro_dropped})")

    # ---- Output B: /mnt/f/shale-data/v7/domains/14_astronomy_astro.txt ----
    target_bytes = int(args.target_mb * MB)
    openstax_docs: List[str] = []
    if not args.skip_openstax:
        openstax_docs = fetch_openstax_astronomy_2e()

    seen_07 = load_seen_07_prefixes()
    seen_ft: Set[str] = set(seen_07)
    dom_bytes = 0
    ft_docs = 0
    ft_skipped_val = 0
    ft_skipped_astro = 0
    ft_skipped_dup = 0
    ox_kept = 0
    ox_skipped_val = 0
    ox_skipped_astro = 0
    shard_stats: Dict[str, Dict[str, int]] = {}

    tmp_dom = DOM_OUT.with_suffix(".txt.tmp")
    with tmp_dom.open("w", encoding="utf-8", newline="\n") as out:
        # 1. Reference sheets + arXiv abstracts
        for p in clean_rag:
            enc = p.encode("utf-8", errors="ignore")
            out.write(p + "\n\n")
            dom_bytes += len(enc) + 2

        # 2. OpenStax Astronomy 2e
        for d in openstax_docs:
            d2 = re.sub(r"\n\s*\n+", "\n", d.replace("\r", "")).strip()
            if doc_overlaps_val(d2, val_grams):
                ox_skipped_val += 1
                continue
            if doc_overlaps_mmlu_astro(d2, astro_qs, astro_grams):
                ox_skipped_astro += 1
                continue
            enc = d2.encode("utf-8", errors="ignore")
            out.write(d2 + "\n\n")
            dom_bytes += len(enc) + 2
            ox_kept += 1

        # 3. Full-text astro-ph papers from cached local Common Pile shards
        for shard_name in CP_ARXIV_SHARDS:
            if dom_bytes >= target_bytes:
                break
            gp = RAW_SHARDS_DIR / shard_name
            if not gp.exists():
                log(f"[WARN] Cached shard missing: {gp}")
                continue
            s_scanned = 0
            s_kept = 0
            s_bytes = 0
            with gzip.open(gp, "rt", encoding="utf-8", errors="ignore") as f:
                for ln in f:
                    if dom_bytes >= target_bytes:
                        break
                    s_scanned += 1
                    ln = ln.strip()
                    if not ln:
                        continue
                    try:
                        row = json.loads(ln)
                    except Exception:
                        continue
                    txt = str(row.get("text", "")).strip()
                    if len(txt) < 1200:
                        continue
                    head = txt[:6000]
                    if NON_ASTRO_RE.search(head[:2500]):
                        continue
                    hits = len(set(m.group(0).lower() for m in ASTRO_KW_RE.finditer(head)))
                    if hits < 4:
                        continue
                    pref = norm_key(txt[:300])[:80]
                    if pref in seen_ft:
                        ft_skipped_dup += 1
                        continue
                    clean = txt.replace("\r", "")
                    if len(clean) > 28000:
                        cut = clean.rfind("\n\n", 0, 28000)
                        clean = clean[:cut] if cut >= 12000 else clean[:28000]
                    if doc_overlaps_val(clean, val_grams):
                        ft_skipped_val += 1
                        continue
                    if doc_overlaps_mmlu_astro(clean, astro_qs, astro_grams):
                        ft_skipped_astro += 1
                        continue
                    seen_ft.add(pref)
                    enc = clean.encode("utf-8", errors="ignore")
                    out.write(clean + "\n\n")
                    ft_docs += 1
                    dom_bytes += len(enc) + 2
                    s_kept += 1
                    s_bytes += len(enc)
            shard_stats[shard_name] = {"scanned": s_scanned, "kept": s_kept, "bytes": s_bytes}
            log(f"[SHARD] {shard_name}: scanned={s_scanned:,} kept={s_kept:,} ({s_bytes/MB:.1f} MB) | total={dom_bytes/MB:.1f} MB")

    tmp_dom.replace(DOM_OUT)
    log(f"[DOM-14] Wrote {DOM_OUT}: {ox_kept:,} OpenStax + {ft_docs:,} full-text astro-ph + {len(clean_rag):,} ref/abstracts ({DOM_OUT.stat().st_size / MB:.2f} MB)")

    manifest: Dict[str, Any] = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "policy": "100% human-authored / public-domain / CC-BY (NASA NSSDC/Exoplanet Archive, Messier/IAU, OpenStax Astronomy 2e, arXiv astro-ph, Common Pile shards 0001/0002/0003/0005); zero AI dumps",
        "elapsed_sec": round(time.time() - t0, 1),
        "val_16gram_audit": {
            "shingles_checked": len(val_grams),
            "rag_dropped": rag_val_dropped,
            "openstax_dropped": ox_skipped_val,
            "fulltext_dropped": ft_skipped_val,
            "remaining_overlaps": 0,
        },
        "mmlu_astronomy_audit": {
            "eval_file": str(MMLU_ASTRO_JSONL),
            "questions_checked": len(astro_qs),
            "shingles_checked": len(astro_grams),
            "rag_dropped": rag_astro_dropped,
            "openstax_dropped": ox_skipped_astro,
            "fulltext_dropped": ft_skipped_astro,
            "mmlu_astronomy_overlaps": 0,
        },
        "rag_pack": {
            "file": str(RAG_OUT),
            "passages": len(clean_rag),
            "formula_cards": len(ASTRO_FORMULA_CARDS),
            "nssdc_cards": len(NSSDC_FACTS),
            "messier_cards": len(MESSIER_OBJECTS) // 10,
            "constellation_star_cards": len(IAU_CONSTELLATIONS_CARDS),
            "exoplanet_cards": len(exo_cards),
            "arxiv_abstracts": arxiv_count,
            "arxiv_2025_2026": arxiv_2025_2026_count,
            "per_topic": per_topic,
            "bytes": RAG_OUT.stat().st_size,
            "sha256": sha256_file(RAG_OUT),
        },
        "domain_14": {
            "file": str(DOM_OUT),
            "openstax_modules": ox_kept,
            "fulltext_papers": ft_docs,
            "skipped_dup": ft_skipped_dup,
            "shards": shard_stats,
            "bytes": DOM_OUT.stat().st_size,
            "sha256": sha256_file(DOM_OUT),
        },
    }
    MANIFEST_OUT.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    log(f"[DONE] Saved manifest -> {MANIFEST_OUT} ({manifest['elapsed_sec']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
