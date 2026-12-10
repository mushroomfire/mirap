# CrCoNi: train a model and run it

The files of the tutorial [Train and run a model](../../docs/tutorials/first-model.md): a tier-M model
trained on the CrCoNi dataset of Wu et al., checked on its validation set and run in LAMMPS.

| file | purpose |
|---|---|
| `download.sh` | download `train.xyz` (3,030 frames) and `validation.xyz` (623 frames) |
| `input.toml` | the training input (tier-M architecture, the recipe for small and medium datasets) |
| `in.crconi` | LAMMPS NPT of an equimolar CrCoNi alloy with the trained model |

```bash
bash download.sh
mirap train input.toml          # writes run/mirap_final.pt and run/mirap.txt
mirap predict run/mirap_final.pt validation.xyz --out pred --name validation
lmp -k on g 1 -sf kk -pk kokkos newton on neigh half -in in.crconi
```

The dataset is from <https://github.com/mushroomfire/NEP-CrCoNi> (MIT license). If you use it, cite
Y.-C. Wu, T. Mäkinen, M. Alava and A. Esfandiarpour, *Machine-learned interatomic potential for large-scale
simulations of the CrCoNi medium-entropy alloys*, Commun. Mater. **7**, 245 (2026),
<https://doi.org/10.1038/s43246-026-01245-3>.
