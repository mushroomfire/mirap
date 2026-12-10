# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""pytest conftest: ``mirap`` importable from the repo root or ``tests/``
without an install."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TESTS = Path(__file__).resolve().parent
for p in (ROOT, TESTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

# one preprocessing process; a second OpenMP runtime in the process is tolerated
os.environ.setdefault("MIRAP_PREPROC_WORKERS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

# the frames fixture (the first three frames of the data file), shared by the test modules
from test_model import frames  # noqa: E402, F401
