# Checking an MD engine

`mirap mdcheck` checks an engine running a checkpoint against the model
itself (float64, eager PyTorch):

```bash
mirap mdcheck model.pt --engine lammps --lmp ./lmp \
    --pair "pair_style mirap/kk" --coeff "pair_coeff * * $PWD/mirap.txt {elements}" \
    --elements "Cr Co Ni" --sizes "5 9" --launch "srun -n {n}" --ranks 2
mirap mdcheck model.pt --engine lammps --lmp ./lmp \
    --pair "pair_style mliap unified $PWD/mirap_mliap.pt 0" --coeff "pair_coeff * * {elements}"
mirap mdcheck model.pt --engine mdcalc --compile true             # mirap.calculator.MIRAPMDCalculator
```

On random fcc alloys of every size it checks:

1. the energy, every force and the stress of a single point (the alloy and
   one element alone);
2. that the largest cell gives the same forces in three fresh runs;
3. the forces along an NVE trajectory (the engine's against the reference on
   each dumped configuration, after neighbour-list rebuilds);
4. the energy drift of that run;
5. with `--ranks n`, several MPI ranks against one.

Each check prints PASS or FAIL against a tolerance for the engine's
precision (`--precision f32|f64`, `--tol-*`); the exit status is 1 if one
fails. Use cells as large as the production runs.

For systems an fcc cell does not suit (covalent solids, molecules: an fcc
cell of carbon at 600 K falls apart), `--structure cell.data` runs every
check on a cell of your own (any ASE-readable file, orthorhombic; `.data`
files are read as LAMMPS `atomic` data), e.g. a few hundred atoms of the
production structure, slightly rattled.

A quicker check of a new LAMMPS build, single points against the float64
evaluation of the model file, is `kokkos/check/check_lammps.py`
([Installation § Check the build](../installation.md#3-check-the-build)).
