# Fine-tuning the OMat24 bases on MPtrj + sAlex

Matbench Discovery places relaxed energies on the Materials Project hull, after
the MP2020 corrections. OMat24 was computed with other pseudopotentials than MP
(PBE_54; Yb alone is off by ~3 eV/atom), so an OMat24 model is fine-tuned on
MP-compatible data first, as every OMat24-based model on the leaderboard is.

1. **Download** (`bash download.sh raw`): MPtrj (12.2 GB JSON, 1,580,395 frames)
   and sAlex (10,447,765 + 553,218 frames, aselmdb shards).
2. **Convert** to array datasets:
   ```bash
   python convert_mptrj.py raw/mptrj/MPtrj_2022.9_full.json arrays/mptrj   # -> train, val (1 % of materials)
   python ../omat24/convert.py raw/salex_train arrays/salex_train 32
   python ../omat24/convert.py raw/salex_val arrays/salex_val 32
   ```
   The energy is MPtrj's `uncorrected_total_energy` (Matbench Discovery applies
   the MP2020 corrections to the prediction itself); MPtrj stresses are VASP's
   (kBar, positive under compression) and become σ = −0.1 GPa · s. sAlex holds
   raw Alexandria PBE energies with MP settings, with every structure whose
   prototype occurs in WBM removed.
3. **Check** the labels against the OMat24 model:
   `python check_labels.py mirap-m-omat.pt arrays/mptrj/val`.
   Forces and stresses must follow the predictions with a slope near +1 (a sign
   error gives −1, a unit slip 10×). The energies agree after per-element
   offsets, the largest being Yb (+3 eV), Cu and Ni.
4. **Fine-tune:** `mirap train input-m.toml` (the input has no
   `[model]` table: the architecture comes from `init_from`, the OMat24 base
   of the tier, e.g. `mirap-m-omat.pt`; the inputs `input-{s,m,l,xl}.toml`
   are the four tiers'). See
   [Fine-tune a pretrained model](../../docs/tutorials/fine-tuning.md).
