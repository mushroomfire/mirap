# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""
The precision of predictions: every evaluation of a model outside the
training steps - validation and test errors, the energy-reference refit,
predictions, the ASE and MD calculators and the LAMMPS ML-IAP layer -
multiplies float32 matrices in full FP32, whatever the caller set (training
may use TF32: ``tf32 = true``). The errors a run reports are then the errors
a user computes with the model and the MD engines.
"""

import contextlib

import torch


@contextlib.contextmanager
def full_fp32():
    """Full-FP32 float32 matrix products (no TF32) inside; the caller's
    setting is restored after. Also a decorator (of a plain function, not of a
    generator)."""
    old = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(old)
