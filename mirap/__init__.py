# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""
MIRAP — Moment-Invariant Radial–Angular Potential, a machine-learning
interatomic potential. Documentation: ``docs/`` (``mkdocs serve``).

Modules
-------
cli       : the ``mirap`` command (``mirap TOOL ARGS``; ``mirap --help`` lists the tools).
model     ::class:`MIRAPConfig` and :class:`MIRAPModel` (energy, forces, virial).
mp        : message layers on the invariant features (the MP tiers).
xnet      : MIRAP-X, equivariant message layers by SO(2) convolutions
            (so2: edge frames and Wigner matrices; rotop: the rotation ops).
mole      : composition experts (MoLE) of the fitting net.
train     : the trainer, ``mirap train input.toml``.
inputs    : the input files (TOML): read and write.
split     : the train / validation split, ``mirap split``.
report    : the trainer's screen output and run metadata.
export    : the model file read by the LAMMPS pair style ``mirap/kk``.
calculator: the ASE calculator.
arraydata : memory-mapped array datasets for very large training sets.
harmonics : real Schmidt semi-normalised spherical harmonics, any ``l``.
coupling  : real Gaunt tensors and the O(3)-even degree-triple enumeration.
readout   : invariant contractions of degree-wise moments (Gram, bispectrum,
            equivariant coupling for higher correlation orders).
"""

__version__ = "1.0.0"
