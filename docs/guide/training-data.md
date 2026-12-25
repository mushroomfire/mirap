# Training data

Energies are in eV, forces in eV/Å, virials in eV and lengths in Å, as in
LAMMPS `metal` units. mirap reads two formats:

- **extended XYZ**, the common format of GPUMD, ASE and NEP, for up to
  about 10⁶ frames;
- **array datasets**, flat memory-mapped NumPy arrays, for 10⁶–10⁹ frames
  (OMat24).

## Extended XYZ

One frame:

```text
108
Lattice="10.67 0 0 0 10.67 0 0 0 10.67" Properties=species:S:1:pos:R:3:force:R:3 energy=-591.314 virial="421.66 12.53 -14.86 12.53 540.40 -14.10 -14.86 -14.10 491.29"
Cr  0.000  0.000  0.000  -0.0123  0.2210  0.0310
Co  1.778  1.778  0.000   0.0412 -0.1170  0.0082
...
```

| field | required | meaning |
|---|---|---|
| `Lattice="…"` | yes | 9 numbers: the cell vectors as rows. Every frame is treated as periodic, so put molecules and clusters in a vacuum box (`pbc=` is ignored). |
| `Properties=` | yes | Must contain `species:S:1` and `pos:R:3`. `force:R:3` (or `forces:R:3`) is read when present. Other columns are ignored. |
| `energy=` | no | Total energy (eV). Another key can be selected with `"energy_key"`. |
| `virial="…"` | no | 9 components (eV). |
| `stress="…"` | no | 9 components (eV/Å³), used when there is no virial: virial = −stress · volume. |
| `weight=` | no | Weight of the frame in the loss, in (0, 100]; default 1. |

A frame may lack energy, forces or virial; the missing label then does not
enter the loss. Tag names are case-insensitive.

### Magnetic moments

A model with [`spin`](input-parameters.md#magnetic-moments-spin) reads two more per-atom columns, under exactly
these names:

```text
Properties=species:S:1:pos:R:3:force:R:3:magmoms:R:3:mforces:R:3
```

| column | required | meaning |
|---|---|---|
| `magmoms:R:3` | yes | Magnetic moment of the atom (μB): an input, like the position. `magmoms:R:1` is a collinear moment, taken along z. |
| `mforces:R:3` | no | Magnetic force $-\partial E/\partial\mathbf m_i$ (eV/μB) at fixed positions and moments: a label, like the force. `mforces:R:1` is its z component. |

`mforces` comes from a calculation that constrains the moments (it is the constraining field). A
self-consistent calculation without constraints is at a minimum of the energy with
respect to the moments, so it gives no `mforces`; its frames train the energy, the forces and the virial at
their moments. Models without `spin` ignore both columns.

### Total charge

A model with [`charge`](input-parameters.md#total-charge-charge) (experimental) reads the key `charge=` of the frame: the
total charge of the cell in e (+1: one electron removed), 0 for a neutral cell. A frame without it is an error
unless the model section says `neutral_default = true`. The energies are the raw ones of the periodic cell with a
uniform compensating background: the Coulomb energy of the model holds the finite-size term, so an energy with a
finite-size correction would count it twice. Models without `charge` ignore the key.

A charge can move to any atom whose level is low enough, and frames with defects alone do not tell the model how
far the levels of ordinary atoms are from those of the defects. Add frames of the crystal without defects, at the
temperatures and strains of the simulation, with the key `host_gap=`, the band gap of the frame (eV), and if known
`vbm=`, its valence band maximum (eV, the eigenvalue as the code prints it): the training then keeps the levels of all
their atoms outside the gap (`lambda_host`). Give `host_gap` only to frames without defects.

## Array datasets

For very large datasets the frames are stored as flat arrays in one
directory. At training time they are memory-mapped, or loaded into RAM
(`"arrays_in_memory": true`, the default). Neighbour lists are not stored:
they are searched on the GPU for every batch, so storage is about 25 bytes
per atom.

```text
natoms.npy  (F,)      int32    atoms per frame
offset.npy  (F+1,)    int64    first atom of each frame
pos.npy     (A, 3)    float32  positions (Å), wrapped into the cell
types.npy   (A,)      uint8    index into meta.json "type_names"
forces.npy  (A, 3)    float32  eV/Å
cell.npy    (F, 3, 3) float32  cell vectors as rows
energy.npy  (F,)      float64  eV
virial.npy  (F, 9)    float32  eV  (= −stress · volume)
subset.npy  (F,)      int16    optional, not read in training: subset index, names in meta.json "subset_names" (examples/omat24)
weight.npy  (F,)      float32  optional: the frame's weight in the loss (default 1)
magmoms.npy (A, 3)    float32  optional: magnetic moments (μB)
mforces.npy (A, 3)    float32  optional: magnetic forces (eV/μB)
charge.npy  (F,)      float32  optional: total charge of the cell (e; NaN: not given)
host.npy    (F, 2)    float32  optional: host_gap and vbm (eV; NaN: not given)
labels.npy  (F,)      uint8    optional: bit mask of the labels present (1 energy, 2 forces, 4 virial, 8 magnetic forces; default all)
meta.json             type_names, n_frames, n_atoms, …
```

The virial is positive under compression, so a
stress $\sigma$ (positive under tension) is stored as $\mathsf W = -\sigma V$.
Stress errors are reported in GPa.

Write them with `mirap.arraydata.ArrayWriter`:

```python
from mirap.arraydata import ArrayWriter

w = ArrayWriter("data/train", type_names=["Cr", "Co", "Ni"])
for atoms in frames:                                   # e.g. ase.Atoms with labels
    w.add(atoms.positions, atoms.get_chemical_symbols(), atoms.cell[:],
          atoms.get_potential_energy(), atoms.get_forces(),
          stress=atoms.get_stress(voigt=False))        # or virial=... (3x3, eV)
w.close()
```

`mirap.arraydata.merge_array_dirs(parts, out_dir)` concatenates directories
written in parallel. `examples/omat24/convert.py` converts the OMat24
`aselmdb` shards this way, on all cores; it is also a template for other
databases.

The model's `type_names` need not match the list in `meta.json`: types are
matched by name. A frame containing an element that the model lacks is an
error.
