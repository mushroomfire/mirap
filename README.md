<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/mirap-dark.svg">
    <img alt="MIRAP" src="docs/assets/mirap-light.svg" width="320">
  </picture>
</p>

<p align="center">
  <a href="https://github.com/mushroomfire/mirap/actions/workflows/tests.yml"><img alt="tests" src="https://github.com/mushroomfire/mirap/actions/workflows/tests.yml/badge.svg"></a>
  <a href="https://codecov.io/gh/mushroomfire/mirap"><img alt="coverage" src="https://codecov.io/gh/mushroomfire/mirap/graph/badge.svg"></a>
  <a href="https://mushroomfire.github.io/mirap/"><img alt="docs" src="https://img.shields.io/badge/docs-online-blue"></a>
  <a href="https://arxiv.org/abs/2612.16718"><img alt="arXiv" src="https://img.shields.io/badge/arXiv-2612.16718-b31b1b"></a>
  <a href="https://pypi.org/project/pymirap/"><img alt="PyPI" src="https://img.shields.io/pypi/v/pymirap"></a>
  <a href="LICENSE"><img alt="License: MPL-2.0" src="https://img.shields.io/badge/license-MPL--2.0-blue"></a>
  <a href="https://github.com/mushroomfire/mirap/stargazers"><img alt="GitHub stars" src="https://img.shields.io/github/stars/mushroomfire/mirap?style=social"></a>
</p>

MIRAP (Moment-Invariant Radial–Angular Potential) is a family of machine-learning
interatomic potentials co-designed with their molecular dynamics engine. Every part
of the model is chosen for its accuracy and for its cost in a simulation, and at
run time the engine specialises a trained model to the elements and the composition
being simulated, so that the models are fast and light on memory in long
simulations of large systems on GPUs.

**mirap** trains MIRAP models and runs them in molecular dynamics:

- **Training:** train on your own data, from a few thousand structures on one GPU to
  10⁸ structures on several GPUs; fine-tune a pretrained model; select new
  structures for DFT by active learning.
- **Molecular dynamics:** [MDAPY](https://github.com/mushroomfire/mdapy), in Python, is
  the MD platform with the most complete support: it runs every MIRAP model, X and
  models with magnetic moments included, on CPUs and NVIDIA GPUs
  ([how](https://mushroomfire.github.io/mirap/latest/md/mdapy/)). For LAMMPS there is
  `pair_style mirap/kk`, on NVIDIA and AMD GPUs, one or many, and on CPUs; for ASE a
  calculator.
- **Pretrained models:** released with mirap, universal models for 89 elements in
  five sizes, from the fastest (S) to the most accurate (X), and models for organic
  molecules, ready to run or to fine-tune.

**Documentation:** <https://mushroomfire.github.io/mirap/>

## Install

Install [PyTorch](https://pytorch.org/get-started/locally/) for your CUDA,
ROCm or CPU setup first, then mirap (installed as `pymirap`, imported as `mirap`):

```bash
pip install pymirap          # or "pymirap[ase]" for the ASE calculator
```

Molecular dynamics needs LAMMPS with the pair style `mirap/kk`, built from the
sources in this repository:

```bash
git clone https://github.com/mushroomfire/mirap.git
LAMMPS_DIR=/path/to/lammps ARCH=HOPPER90 bash mirap/kokkos/compile/cuda.sh
```

`kokkos/compile/{cuda,hip,openmp}.sh` build for NVIDIA GPUs, AMD GPUs and CPUs; see
[Installation](https://mushroomfire.github.io/mirap/installation/).

## Quick start

```bash
mirap train input.toml                                            # train; writes run/mirap.txt
lmp -k on g 1 -sf kk -pk kokkos newton on neigh half -in in.run   # run MD
```

```lammps
pair_style mirap/kk
pair_coeff * * run/mirap.txt Cr Co Ni
```

```python
from mirap.calculator import MIRAPCalculator
atoms.calc = MIRAPCalculator("run/mirap_final.pt", device="cuda")
```

The tutorial [Train and run a model](https://mushroomfire.github.io/mirap/tutorials/first-model/)
goes from labelled data to molecular dynamics with the example in
[`examples/crconi`](examples/crconi).

## Pretrained models

The model files are in the releases of
<https://github.com/mushroomfire/MIRAP_models> (CC BY 4.0);
[Pretrained models](https://mushroomfire.github.io/mirap/models/) describes them and
which one to use. The training inputs are in [`examples/`](examples).

## Tests

The tests check the forces and virials against finite differences of the energy,
and `pair_style mirap/kk` against the PyTorch model (energies, forces, virials and
per-atom quantities, on one and several MPI ranks). Coverage of mirap 1.0:

| code | run on | coverage |
|---|---|---|
| Python package | CPUs (every push) | 87 % |
| Python package | NVIDIA GPUs (two V100, multi-GPU training included) | 90 % |
| `pair_style mirap/kk` | CPUs (Kokkos OpenMP build) | 73 % of lines, 91 % of branches |
| `pair_style mirap/kk` | NVIDIA GPUs (V100 and H200) | 50 of the 51 kernels that run on NVIDIA GPUs |

Most of the pair style's lines not covered on CPUs run only on GPUs. On GPUs a kernel
counts as run when a test launches it, with any of its template parameters.

## Citation

If you use MIRAP, please cite:

> Y. Wu, X. Chang, T. Mäkinen, A. Esfandiarpour, T. Ala-Nissila and M. Alava,
> Co-designing interatomic potentials with molecular dynamics shifts the
> accuracy–speed Pareto frontier, [arXiv:2612.16718](https://arxiv.org/abs/2612.16718) (2026).

## Support

If mirap is useful to you, please give the repository a ⭐ star on GitHub: it helps
others find it. Questions, bug reports and suggestions are welcome in the
[issues](https://github.com/mushroomfire/mirap/issues).

## License

The code is licensed under the [Mozilla Public License 2.0](LICENSE); the pretrained
models under CC BY 4.0.
