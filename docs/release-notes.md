# Release notes

`pip install --upgrade pymirap` installs the newest version. Models and inputs of an
earlier 1.x version work in the later ones.

## Next version

**New**

- [`mirap export --training`](reference/export.md#parameters-for-fine-tuning-in-mdapy) converts
  models with a ZBL takeover too, such as the released ones of MPtrj and SPICE.
- The Muon update of a training step multiplies matrices of like sizes together instead of
  filling all of them up to the largest one: less time and memory per step, same result.

**Fixed**

- A training with [`zbl_takeover = "auto"`](guide/input-parameters.md) resumes with its own
  input: it was refused, as the checkpoint holds the windows found at the start.
- Documentation: the radial functions of the message layers are the same for every pair of
  elements; two formulas wrote them as dependent on the pair.

## 1.2.0

25 December 2026.

**New**

- **A model file for MIRAP-X.** `mirap export` writes X as a
  [`mirap 6` file](reference/model-file.md#mirap-x), which
  [MDAPY's calculator `MIRAP`](md/mdapy.md#mirap-x) runs on a GPU without PyTorch.
- **`mirap export MODEL.pt --training MODEL.npz`** writes the
  [parameters of a model](reference/export.md#parameters-for-fine-tuning-in-mdapy) of the sizes S
  to XL for a fine-tuning by MDAPY's trainer, which does not use PyTorch.
- **Experimental: total charge of the cell.** A model can take the total charge as an
  input ([`charge`](guide/input-parameters.md#total-charge-charge)), for insulators and
  semiconductors with charged defects, and gives atomic charges. It is not yet validated on
  first-principles data of real materials, its interface and its results may change in any
  version, and there are no pretrained models with charge. It runs through the ASE calculator.

**Faster**

- `mirap export_pt2 --mdapy` of a MIRAP-X model: its layers take only the pairs within
  their own cutoff. For the X preset on a V100, 4,000 atoms, 29 % less time per step and
  17 % less memory, with the same energies and forces.

**Fixed**

- `mirap export_pt2 --mdapy --device cpu` of a MIRAP-X model compiles with PyTorch 2.16.

**Coming in MDAPY 2.4.0rc1**

The next pre-release of [MDAPY](md/mdapy.md#new-from-240rc1-on) trains and fine-tunes the sizes S, M, L and XL
on an NVIDIA GPU without PyTorch, runs active learning with them, and runs MIRAP-X on the GPU
from its model file. The two new files of `mirap export` above are for it.

## 1.1.0

23 December 2026.

**New**

- **Magnetic moments, a first version.** A model can take the magnetic moments of the
  atoms as an input ([`spin`](guide/input-parameters.md#magnetic-moments-spin)) and gives
  the magnetic forces $-\partial E/\partial\mathbf m_i$; a model without moments can be the
  start of one with them. Spin-lattice dynamics runs
  [in MDAPY](md/mdapy.md#models-with-magnetic-moments). The interface may still change, and
  there are no pretrained magnetic models yet.
- **Every model in MDAPY, X included**: `mirap export_pt2 --mdapy` compiles a model for
  MDAPY's calculator [`Torch`](md/mdapy.md#every-model-through-pytorch).
- **[`result.json`](guide/outputs.md#resultjson)** at the end of a training: whether it is
  finished, the files, the errors and the energy references, for scripts.
- `mirap extrapolation build --out-report` and `select --out-grades` write
  [their results](tutorials/active-learning.md) to files.

**Faster**

- The neighbour list of XYZ frames and of the ASE calculator takes a time proportional to
  the number of atoms: 1,728 atoms in 0.04 s instead of 1.2 s, with the same pairs.
- `pair_style mirap/kk`: M on a V100, 13 % less time per step.

**Fixed**

- `mirap_final.pt` holds the epochs done and those of the input, and is written whole: a
  job killed while writing leaves no damaged file.
- `mirap extrapolation`: no grade from round-off where the training set spans every
  direction.

## 1.0.0

10 December 2026. The first public release.

- Training from one GPU to several nodes, and fine-tuning of the pretrained models.
- Molecular dynamics in LAMMPS with `pair_style mirap/kk` on NVIDIA and AMD GPUs and on
  CPUs, MIRAP-X through ML-IAP or `pair_style mirap/torch`, and an ASE calculator.
- [Pretrained models](models/index.md) in five sizes.
