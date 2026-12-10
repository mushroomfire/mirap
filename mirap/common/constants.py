# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Constants: element symbols, the ZBL
screening function and Coulomb constant, and covalent radii (typewise ZBL
cutoffs)."""

PI = 3.141592653589793

ELEMENTS = [
    "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg",
    "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca", "Sc", "Ti", "V", "Cr",
    "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge", "As", "Se", "Br", "Kr",
    "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd",
    "In", "Sn", "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd",
    "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf",
    "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi", "Po",
    "At", "Rn", "Fr", "Ra", "Ac", "Th", "Pa", "U", "Np", "Pu",
    # Transuranics + transactinides (Z = 95–118).
    "Am", "Cm", "Bk", "Cf", "Es", "Fm", "Md", "No", "Lr",
    "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds", "Rg", "Cn",
    "Nh", "Fl", "Mc", "Lv", "Ts", "Og",
]

K_C_SP = 14.399645  # Coulomb constant (eV*Angstrom)

ZBL_PARA = [0.18175, 3.1998, 0.50986, 0.94229, 0.28022, 0.4029, 0.02817, 0.20162]

# Covalent radii in Angstrom, indexed by Z-1.
#
# Z = 1–94:   the covalent radii of DFT-D3 (k2 = 4/3 scaling included):
#             Grimme, Antony, Ehrlich, Krieg, J. Chem. Phys. 132, 154104
#             (2010), Table I (derived from Pyykkö & Atsumi 2009 with
#             empirical adjustments for Li, Be, B, etc.).
# Z = 95–118: Pyykkö, "Additive Covalent Radii for Single-, Double-, and
#             Triple-Bonded Molecules and Tetrahedrally Bonded Crystals: A
#             Summary", J. Phys. Chem. A 119, 2326 (2015), single-bond
#             radii. Grimme D3 only tabulates up to Z=94 (Pu), so this block
#             fills the gap from a different reference — there is a minor
#             scale discontinuity at the Z=94 -> 95 boundary.
COVALENT_RADIUS = [
    0.426667, 0.613333, 1.6, 1.25333, 1.02667, 1.0, 0.946667, 0.84,
    0.853333, 0.893333, 1.86667, 1.66667, 1.50667, 1.38667, 1.46667, 1.36,
    1.32, 1.28, 2.34667, 2.05333, 1.77333, 1.62667, 1.61333, 1.46667,
    1.42667, 1.38667, 1.33333, 1.32, 1.34667, 1.45333, 1.49333, 1.45333,
    1.53333, 1.46667, 1.52, 1.56, 2.52, 2.22667, 1.96, 1.85333,
    1.76, 1.65333, 1.53333, 1.50667, 1.50667, 1.44, 1.53333, 1.64,
    1.70667, 1.68, 1.68, 1.64, 1.76, 1.74667, 2.78667, 2.34667,
    2.16, 1.96, 2.10667, 2.09333, 2.08, 2.06667, 2.01333, 2.02667,
    2.01333, 2.0, 1.98667, 1.98667, 1.97333, 2.04, 1.94667, 1.82667,
    1.74667, 1.64, 1.57333, 1.54667, 1.48, 1.49333, 1.50667, 1.76,
    1.73333, 1.73333, 1.81333, 1.74667, 1.84, 1.89333, 2.68, 2.41333,
    2.22667, 2.10667, 2.02667, 2.04, 2.05333, 2.06667,
    # Pyykkö 2015 single-bond values (see note above the table).
    1.80, 1.69, 1.68, 1.68, 1.65, 1.67, 1.73, 1.76, 1.61,   # Am-Lr
    1.57, 1.49, 1.43, 1.41, 1.34, 1.29, 1.28, 1.21, 1.22,   # Rf-Cn
    1.36, 1.43, 1.62, 1.75, 1.65, 1.57,                       # Nh-Og
]
assert len(COVALENT_RADIUS) == 118
