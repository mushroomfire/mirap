# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Shared utilities: element and ZBL constants, pair operations, the
extended-XYZ data path and the torch.compile helpers.

- ``constants``: element symbols (``ELEMENTS``), the ZBL constants
  (``ZBL_PARA``, ``K_C_SP``) and covalent radii (``COVALENT_RADIUS``, the
  typewise ZBL cutoffs) — the model's ZBL tables.
- ``ops``: ``pair_cutoff`` (per-species cutoff tables), ``compute_zbl_pair``
  (branch-free ZBL pair term with its analytic gradient) and
  ``accumulate_forces_virial`` (pair gradients to forces and virial) — used
  by the model, the array data and the inference path.
- ``data``: the extended-XYZ reader, ``valid_split_indices`` (the
  random train/validation split), per-species cutoff tables and the numpy
  neighbour list — the XYZ data path, the tests and the kernel tools.
- ``datapath``: the parallel neighbour preprocessing, the streamed frame
  store of XYZ data with its prefetching collate,
  and the batched device search (the tests' reference of the array
  datasets' search).
- ``compiled_autograd``: the make_fx / inductor recipe of the compiled
  force path (``apply_compile_patches``, ``strip_detach``,
  ``inductor_options``), used by ``mirap.train.EFV``.
"""
