# Select structures for DFT

A trained model can tell which new structures lie outside what its training set
covers. This page runs the usual active-learning loop: build the active set of the
model from its training set, run MD, choose the frames that are new, compute them
with DFT, add them to the training set and retrain. The selection is the D-optimal
MaxVol selection of Podryabinkin and Shapeev. It runs in Python on a trained model;
to choose frames from an MD run, write them to an extended XYZ file first.

## Choose the structures

```python
from mirap.extrapolation import build_active_set, select_structures

build_active_set("mirap_final.pt", "train.xyz", "active_set.pt")      # once per trained model

res = select_structures("mirap_final.pt", "active_set.pt", "md.xyz",
                        output_xyz="to_dft.xyz", max_frames=200)
```

or on the command line:

```bash
mirap extrapolation build  mirap_final.pt train.xyz --out active_set.pt
mirap extrapolation select mirap_final.pt active_set.pt md.xyz --out to_dft.xyz --max-frames 200
```

`to_dft.xyz` receives the chosen frames verbatim. Compute them with DFT, add them to
the training set and retrain, then rebuild the active set for the new model: it
belongs to one model, and loading it with another raises an error.
`res["index"]` holds the chosen frames in order of choice, `res["grade"]` the grade
of every frame.

A frame's **grade** is the largest grade of its atoms; above 1 it lies outside what
the training set spans. Frames with a grade in (`grade_min`, `grade_max`] are the
candidates. They are visited from the highest grade down, and a frame is taken only
if its grade, recomputed after the frames taken before it were added, still exceeds
`grade_min`: of a group of near-identical frames only the first is taken. A frame
with an element that has no atom in the training set has grade ∞ and is always
taken.

| Argument | Default | Meaning |
|---|---|---|
| `max_frames` | all | Stop after this many frames. |
| `grade_min` | `tol` of the active set (1.01) | Frames at or below it are not candidates. |
| `grade_max` | none | Frames above it are not candidates either. |
| `output_xyz` | none | Write the chosen frames here (`DATA` must be an XYZ file). |
| `output_active_set` | none | Save the active set extended by the chosen frames. |
| `output_grades` | none | Save `index`, `grade_at_choice` and `grade` here (`.npz`). |

`build_active_set(..., output_report="active_set.json")` writes how the active set came
out: `converged` (every training atom has a grade of at most `tol`), `train_gamma_max`
(their largest grade), `n_frames`, `tol`, `features` (K below), and in `elements` for
each element `atoms`, `rank` and `train_gamma_max`.

The frames with the largest grades lie farthest from the training set and can be
unphysical, e.g. after the simulation went wrong. Look at them before sending them
to DFT, and exclude them with `grade_max`.

To look at the grades without choosing:

```python
from mirap.extrapolation import compute_gamma

g = compute_gamma("mirap_final.pt", "active_set.pt", "md.xyz", output_file="grades.npz", per_atom=True)
print((g["grade"] > 1).mean())        # fraction of extrapolating frames
```

or `mirap extrapolation grade mirap_final.pt active_set.pt md.xyz --out grades.npz [--per-atom]`.
The command-line options `--rcond`, `--tol` (of `build`), `--grade-min`, `--grade-max`
(of `select`), `--dtype`, `--batch-atoms`, `--device` and `--energy-key` correspond to
the Python arguments of the same names, and `--out-active-set`, `--out-grades` (of
`select`) and `--out-report` (of `build`) to `output_active_set`, `output_grades` and
`output_report`.

| Key | Shape | Meaning |
|---|---|---|
| `grade` | frames | largest grade of the frame's atoms, max(γ, γ_res) |
| `gamma`, `gamma_res` | frames | their largest values in the frame |
| `atom` | frames | the atom with the largest grade |
| `natoms` | frames | atoms per frame |
| `gamma_atoms`, `gamma_res_atoms` | atoms | every atom (`per_atom=True`) |

## What the grade measures

An atom of element `t` is represented by the gradient of its energy with respect to
the parameters of that element alone,

```text
b = dE_i / d(w_out(t), lin_w(t)) = [h, x]        K = H + F numbers per atom
```

the last hidden layer and the input of the fitting net: the part of the model that
is linear in its parameters, as for moment tensor potentials and the atomic cluster
expansion. The hidden layers are shared by the elements and left out, so the grade
does not see their parameters. The composition of the frame does enter, through h.

For every element the training set gives a matrix of such rows; the **active set** is
the set of rows spanning the largest volume, found by MaxVol. A new row is written in
their basis, `b = c A`, and

```text
gamma = max_j |c_j|
```

γ ≤ 1 lies inside the region the training set spans; γ > 1 lies outside, and putting
the atom into the active set would multiply the volume by γ. Every training atom has
γ ≤ `tol` (1.01) by construction.

The rows are numerically far from full rank, so γ is computed in the leading subspace
of each element: the directions of the Gram matrix `B^T B` whose singular value is
above `rcond` (1e-4) times the largest, the rows whitened in it. The part of `b` outside
is measured by **γ_res**, its norm over the largest such norm in the training set. An
atom's grade is the larger of the two.

The grades are computed from the model in `dtype` (float32 by default); the Gram
matrices, the subspaces and MaxVol always run in float64.

## Descriptors

The same model gives the descriptors of the atoms, for example to compare the
structures of two datasets.

```bash
mirap descriptor MODEL.pt DATA --level fit --out descriptors.npz
```

`DATA` is an extended XYZ file (labels are not needed) or an array directory. The
archive holds `descriptor` (atoms, D), `types` (atoms,), `natoms` (frames,) and
`meta`. In Python, for one structure:

```python
from mirap.calculator import MIRAPCalculator

d = MIRAPCalculator("mirap_final.pt").get_descriptors(atoms, level="fit")   # (N, D)
```

| Level | What it is | D |
|---|---|---|
| `fit` | what the fitting net reads: the standardised descriptor, followed by the features of the message layers if the model has any | the descriptor length of the model, plus the message-layer features |
| `last` | the last hidden layer of the fitting net | the width of that layer |

The per-atom energy is linear in both levels,
`E_i = h · w_out(t) + x · lin_w(t) + e_ref(t)` (plus the ZBL pairs).

What to keep in mind when analysing them:

- **Use `fit` for the distribution of structures** (PCA, comparing datasets). For a
  model without message layers it depends only on the atom's environment within the
  cutoffs. `last` depends on the composition of the whole frame as well, through
  the MoLE experts.
- **Compare within one model.** The descriptors are trained, so another model, or
  the same one retrained, has other coordinates.
- **Scale before a PCA.** The standardisation divides each column by its range over
  the training set, so the columns of a given dataset have very different
  variances. Z-score the dataset you analyse; the leading components change with
  this choice.
- **Treat the elements separately**, or average over the atoms of each element to
  describe a frame.


References: E. V. Podryabinkin and A. V. Shapeev, Comput. Mater. Sci. **140**, 171
(2017); Y. Lysogorskiy et al., Phys. Rev. Materials **7**, 043801 (2023); S. A.
Goreinov et al., in *Matrix Methods: Theory, Algorithms and Applications*, World
Scientific (2010).
