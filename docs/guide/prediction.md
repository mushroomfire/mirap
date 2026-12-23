# Python

The ASE calculators run a model on single structures and in molecular dynamics
with ASE; `mirap.predict` evaluates it on a whole dataset. For large molecular
dynamics runs use the MD kernel ([Molecular dynamics](../md/index.md)).

## ASE calculator

```python
from ase.build import bulk
from mirap.calculator import MIRAPCalculator

atoms = bulk("Ni", "fcc", a=3.52, cubic=True).repeat(3)
atoms.calc = MIRAPCalculator("mirap-m-omat.pt", device="cuda")
print(atoms.get_potential_energy())        # eV
print(atoms.get_forces()[:2])              # eV/Å
print(atoms.get_stress())                  # eV/Å³, Voigt order, tensile positive
```

- `get_potential_energies()` gives the site energies.
- Per-atom virials (models with at most one message layer: S, M, L, XL):
  `atoms.calc.get_virials(atoms)` gives the (N, 3, 3) virials $\mathbf{W}_i$
  in eV, the centroid form of the site energies that LAMMPS'
  `compute centroid/stress/atom` reads
  ([Stress and heat flux](../md/lammps.md#stress-and-heat-flux));
  `atoms.get_stresses()` gives ASE's per-atom stresses, $-\mathbf{W}_i / V$
  symmetrised (they add up to `get_stress()`).
- The calculator computes in float64 by default (`dtype=torch.float32` for
  speed) and on the CPU (`device="cuda"` for a GPU).
- Every structure is treated as periodic, as in training: give molecules
  and clusters a vacuum box.
- A model with composition experts uses the composition of each structure
  it is given; no `--composition` is needed here.
- A model with [`spin`](input-parameters.md#magnetic-moments-spin) takes the moments of
  `atoms.set_initial_magnetic_moments` (vectors, or numbers along z; zero when not set) as they
  are, without relaxing them; `atoms.calc.results["mforces"]` holds the magnetic forces (eV/μB).

It works with every ASE tool (optimisers, NEB, phonons, …):

```python
from ase.filters import FrechetCellFilter
from ase.optimize import BFGS

BFGS(FrechetCellFilter(atoms)).run(fmax=0.01)
```

## Molecular dynamics with ASE

`mirap.calculator.MIRAPMDCalculator` is the calculator for MD with ASE:
one structure, many small steps. It gives the energies, forces and stress
of `MIRAPCalculator` at a fraction of the cost per call:

```python
from ase import units
from ase.md.langevin import Langevin
from mirap.calculator import MIRAPMDCalculator

atoms.calc = MIRAPMDCalculator("mirap-m-omat.pt", device="cuda")   # float32 by default
dyn = Langevin(atoms, 1.0 * units.fs, temperature_K=300, friction=0.01 / units.fs)
dyn.run(1000)
```

- The pair lists stay on the device (`skin`, default 1 Å) and are rebuilt
  when an atom has moved more than `skin / 2`.
- Composition experts are merged for the structure's composition
  (`merge_experts=True`), as in the LAMMPS export; the composition must stay
  constant. `merge_experts=False` evaluates the experts.
- On CUDA the step is captured as a CUDA graph (`cuda_graph`, default on).
  `compile=True` compiles the force graph as in training (CUDA only);
  `compile="auto"` does so after `compile_after` calls (default 1000).
- `capacity_factor` (default 1.25) sizes the pair buffers.

## A dataset

### Predictions and parity plots

`mirap.predict` writes a set's predictions next to its reference labels, and
`mirap.plot` draws the parity plots:

```bash
mirap predict run/mirap_final.pt test.xyz --out pred --name test             # writes pred/test.npz
# test: N frames · MAE / RMSE E x / x' meV/atom · F y / y' meV/Å · S z / z' GPa  (pred/test.npz)
torchrun --standalone --nproc_per_node=4 -m mirap.predict run/mirap_final.pt arrays/test --out pred
mirap plot pred/test.npz --out parity.png              # several files overlaid; --density for hexbins
mirap plot run/loss.out                                # the learning curves of a training run: loss.png
```

`DATA` is an XYZ file or an array directory; under `torchrun` the ranks (one
GPU each) share the batches and rank 0 writes the file. Training writes the
same files for its training, validation and test frames with
[`predict = true`](input-parameters.md): `run/predict/{train,valid,test}.npz`,
the final model, on the ranks of the training. One compressed archive per set
(`np.load("pred/test.npz")`):

| key | shape | content |
|---|---|---|
| `energy` | (frames, 2) | energy per atom (eV/atom): reference, predicted |
| `force` | (atoms, 6) | forces (eV/Å): reference x y z, predicted x y z |
| `mforce` | (atoms, 6) | models with `spin` only: magnetic forces (eV/μB): reference x y z, predicted x y z |
| `stress` | (frames, 12) | stress (GPa, positive under tension): reference xx yy zz yz xz xy, predicted xx yy zz yz xz xy |
| `natoms` | (frames,) | atoms per frame (the rows of `force` follow the frames) |
| `meta` | () | JSON: units, conventions, model, data, and the MAE and RMSE |

The frames are in the order of the set (the XYZ file; for a `valid_ratio`
split the order of the split, which `mirap.split` writes out). The values are
float32. A label missing from a frame is NaN and left out of the errors and
plots. The errors in `meta` equal those of `mirap.train.evaluate` on the same
frames (the stress over its 6 independent components, as training reports it).
Options: `--dtype float64`, `--batch-atoms` (atoms per model call, default
20000), `--device`, `--energy-key` (the energy field of the XYZ file).
`mirap.plot` names each set after its file and takes `--label` (the model
name on the axes) and `--title`. See also [Outputs](outputs.md#prediction).

In Python:

```python
import torch
from mirap.common.data import read_xyz
from mirap.train import EFV, build_store, evaluate, load_model

model = load_model("run/mirap_final.pt", device="cuda")
store = build_store(read_xyz("test.xyz"), model.cfg, torch.device("cuda"), torch.float32)
print(evaluate(EFV(model), store, batch_size=32))
# {'E_mae': ..., 'F_mae': ..., 'S_mae': ..., 'E_rmse': ..., 'F_rmse': ..., 'S_rmse': ...}
```

`evaluate` returns the MAE and RMSE of the energy per atom (meV/atom), the
force components (meV/Å) and the stress components (GPa).

Per-structure predictions come from the same objects:

```python
batch = store.collate([0, 1, 2])                                   # frames 0-2
e_atom, forces, virial = EFV(model)(batch, create_graph=False)     # per atom: (N,), (N, 3), (N, 9)
```

For [array datasets](training-data.md#array-datasets),
use `mirap.arraydata.ArrayStore(path, "cuda", torch.float32, model.cfg)` in
place of `build_store`. The OMat24 example has a complete evaluation script
that reports per-subset metrics.
