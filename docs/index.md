---
title: MIRAP
hide:
  - navigation
---

<h1 class="mp-lockup">
  <img src="assets/mirap-light.svg#only-light" alt="MIRAP">
  <img src="assets/mirap-dark.svg#only-dark" alt="MIRAP">
</h1>

MIRAP (Moment-Invariant Radial–Angular Potential) is a family of machine-learning
interatomic potentials co-designed with their molecular dynamics engine. Every part
of the model is chosen for its accuracy and for its cost in a simulation, and at
run time the engine specialises a trained model to the elements and the composition
being simulated, so that the models are fast and light on memory in long
simulations of large systems on GPUs.

**mirap** trains MIRAP models and runs them in molecular dynamics:

- **Training.** Train on your own data, from a few thousand structures on one GPU to
  10⁸ structures on several GPUs; fine-tune a pretrained model; select new
  structures for DFT by active learning.
- **Molecular dynamics.** [MDAPY](md/mdapy.md), in Python, is the MD platform with the
  most complete support: it runs every MIRAP model, X and models with magnetic moments
  included, on CPUs and NVIDIA GPUs. For LAMMPS there is
  [`pair_style mirap/kk`](md/lammps.md), on NVIDIA and AMD GPUs, one or many, and on
  CPUs; for ASE a [calculator](guide/prediction.md#molecular-dynamics-with-ase).
- **Pretrained models.** Released with mirap: universal models for 89 elements in
  five sizes, from the fastest (S) to the most accurate (X), and models for organic
  molecules, ready to run or to fine-tune.

If mirap is useful to you, please give the
[GitHub repository](https://github.com/mushroomfire/mirap) a ⭐ star: it helps others
find it. Questions and bug reports are welcome in its
[issues](https://github.com/mushroomfire/mirap/issues).

## Contents

- [Installation](installation.md)
- [Theory](theory.md): the model equations (optional reading)
- Tutorials
    - [Train and run a model](tutorials/first-model.md): from labelled data to molecular dynamics
    - [Fine-tune a pretrained model](tutorials/fine-tuning.md)
    - [Select structures for DFT](tutorials/active-learning.md): active learning
- User guide: [training data](guide/training-data.md), [input parameters](guide/input-parameters.md),
  [training](guide/training.md), [training outputs](guide/outputs.md),
  [Python](guide/prediction.md)
- [Molecular dynamics](md/index.md): [LAMMPS with mirap/kk](md/lammps.md),
  [MIRAP-X in LAMMPS](md/mirap-x.md), [checking an MD engine](md/check.md)
- [Pretrained models](models/index.md): the available models and where to download them
- Reference: [export](reference/export.md), [model file format](reference/model-file.md),
  [the mirap/kk kernel](reference/kernel.md), [kernel switches](reference/kernel-switches.md)

## Citation

If you use MIRAP, please cite:

> Y. Wu, X. Chang, T. Mäkinen, A. Esfandiarpour, T. Ala-Nissila and M. Alava,
> Co-designing interatomic potentials with molecular dynamics shifts the
> accuracy–speed Pareto frontier, [arXiv:2612.16718](https://arxiv.org/abs/2612.16718) (2026).

```bibtex
@article{wu2026mirap,
  title   = {Co-designing interatomic potentials with molecular dynamics shifts the accuracy--speed {Pareto} frontier},
  author  = {Wu, Yongchao and Chang, Xiaoya and M{\"a}kinen, Tero and Esfandiarpour, Amin and
             Ala-Nissila, Tapio and Alava, Mikko},
  journal = {arXiv preprint arXiv:2612.16718},
  doi     = {10.48550/arXiv.2612.16718},
  year    = {2026}
}
```

mirap is released under the [Mozilla Public License 2.0](https://github.com/mushroomfire/mirap/blob/main/LICENSE);
the pretrained models under CC BY 4.0.
