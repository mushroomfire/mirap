# Pretrained models

MIRAP comes as five universal models (tiers) for 89 elements, H to Bi and Ac to Pu,
from the fastest (S) to the most accurate (X). Each tier has two versions: an
**OMat24 base** and a **fine-tuned** model for Materials Project compatible energies.

| tier | what it is | OMat24 base | fine-tuned (OMat24 + sAlex + MPtrj) |
|---|---|---|---|
| **S** | local, $l_\text{max}$ 3, net 2 × 128 | `mirap-s-omat.pt` | `mirap-s-oam.pt` |
| **M** | local, $l_\text{max}$ 4, net 2 × 256 | `mirap-m-omat.pt` | `mirap-m-oam.pt` |
| **L** | local, wide descriptor, net 3 × 384 | `mirap-l-omat.pt` | `mirap-l-oam.pt` |
| **XL** | L-type local layer + 1 message layer, net 1 × 512 | `mirap-xl-omat.pt` | `mirap-xl-oam.pt` |
| **X** | local layer + 4 equivariant MIRAP-X layers | `mirap-x-omat.pt` | `mirap-x-oam.pt` |

## Download

The model files are in the releases of <https://github.com/mushroomfire/MIRAP_models>
(license CC BY 4.0), together with models trained on MPtrj alone, on MatPES (PBE and
r2SCAN), on SPICE (organic molecules) and on UNEP-v1 (16 metals).

## Use

In molecular dynamics, export the model once and name the elements of your system;
the kernel keeps only these and adapts the model to the simulated composition
([Molecular dynamics](../md/lammps.md#composition-experts)):

```bash
mirap export mirap-m-omat.pt mirap_m.txt
```

```lammps
pair_style mirap/kk
pair_coeff * * mirap_m.txt Cr Co Ni
```

In Python, the ASE calculator reads the model file directly
([Python](../guide/prediction.md)):

```python
from mirap.calculator import MIRAPCalculator
atoms.calc = MIRAPCalculator("mirap-m-omat.pt", device="cuda")
```

[MDAPY](../md/mdapy.md) reads the compressed model file of the release as it is, on
CPUs and GPUs:

```python
from mdapy.calculators import MIRAP
potential = MIRAP("mirap-m-omat.txt.xz", device="cuda")
```

To adapt a model to your own data, see [Fine-tune a pretrained model](../tutorials/fine-tuning.md).

## Which one to use

- **The OMat24 base (`-omat`)** reproduces OMat24's DFT (PBE/PBE+U with
  OMat24's settings). Use it for molecular dynamics, defects, alloys and
  other work in which energy differences within one system matter.
- **The fine-tuned model (`-oam`)** gives energies compatible with the
  Materials Project (MPtrj, sAlex). Use it to compare with Materials Project
  data, phase diagrams and convex hulls.
- **The tier** trades speed for accuracy: S is the fastest, X the most
  accurate. S, M, L and XL run in `pair_style mirap/kk`; X runs through
  LAMMPS' ML-IAP interface, [MDAPY's `Torch`](../md/mdapy.md#every-model-through-pytorch)
  or the ASE calculator and is much slower.
- **Close encounters** (radiation damage, high pressure): the small tiers
  S and M are the most robust at short distances. Every tier has the
  typewise ZBL repulsion.

## Architecture

Every tier uses the [model equations](../theory.md) with these shared
settings:

- radial cutoff 6 Å, Chebyshev basis of 9 functions, FiLM radial functions
  with 4 modes, neighbour-element modulation rows, coordination
  normalisation;
- channel Gram on degrees 1 and 2, the coupling $(2, 1, 1)$;
- a shared SiLU fitting net with a 32-dimensional element embedding and a
  per-element linear term (`readout_linear`; not in the X model);
- 8 composition experts in every hidden layer;
- typewise ZBL (`zbl` 2.5, `zbl_typewise_factor` 0.7).

The tiers differ in these keys (the presets of `mirap/presets.py`):

| | S | M | L | XL | X |
|---|---|---|---|---|---|
| `cutoff_angular` (Å) | 5 | 5 | 5 | 6 | 6 |
| `widths` | [16, 8, 6, 4] | [24, 12, 10, 8, 6] | [32, 16, 12, 8, 6] | [64, 16, 12, 8, 6] | [64, 16, 12, 8, 6] |
| `probe_ranks` | [2, 2, 1] | [4, 4, 2, 2] | [8, 4, 4, 2] | [8, 4, 4, 2] | [4, 2, 2, 1] |
| `diag_degrees` | [3] | [3, 4] | [3, 4] | [3, 4] | [3, 4] |
| `diag_triples` | (2,2,2), (1,1,2), (1,2,3), (2,3,3) | S's + (1,3,4) | S's + (1,3,4) | S's + (1,3,4) | S's + (1,3,4) |
| `neurons` | [128, 128] | [256, 256] | [384, 384, 384] | [384, 384, 384] | [384, 384, 384] |
| further layers | – | – | – | 1 message layer | 4 MIRAP-X layers |

- **Message layer** (XL): 64 channels, $l_\text{max}$ 3, widths
  [64, 32, 16, 16], probe ranks [8, 4, 2], cutoff 6 Å.
- **MIRAP-X layers** (X): 64 channels, $l_\text{max}$ 4, 4 layers, cutoff
  5 Å, a radial MLP of 64, 4 attention heads.
- The trained XL models set `neurons = [512]` over the preset (one hidden
  layer of 512).

## How they were trained

The full procedure, from the data to the evaluation, is in
[Training the OMat24 models](omat24.md). The inputs are in the repository:
`examples/omat24/input-{s,m,l,xl,x}.toml` for the OMat24 bases and
`examples/finetune/input-{s,m,l,xl}.toml` for the fine-tunes.

- **OMat24 base:** OMat24 (release 241018, PBE/PBE+U), 12 epochs (X: 5) of
  30,000-atom batches, learning rate $4 \cdot 10^{-3}$ to $2 \cdot 10^{-6}$
  (cosine, 0.05-epoch warm-up), loss weights 20 / 20 / 5, compiled with
  TF32; at the end the energy references are refit by L1 on every training
  frame. See [Training](../guide/training.md#very-large-datasets-for-example-omat24).
- **Fine-tune:** one epoch from the base on MPtrj (8 × per epoch), sAlex and
  5 % of OMat24 (forces and stresses only); learning rate
  $3 \cdot 10^{-4}$ to $10^{-6}$ with a 0.1-epoch warm-up; energy weight 160
  (forces 20, virial 5); the element references are refit on the new data
  first.
