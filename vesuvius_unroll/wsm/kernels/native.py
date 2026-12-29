"""Fixed uint8 WSM zscore_nonzero normalization, float32 output, no torch dependency."""

import ctypes
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

SOURCE = Path(__file__).with_name("normalize.cpp")
FLAGS = ["-O3", "-std=c++17", "-fno-fast-math", "-ffp-contract=off", "-fPIC", "-shared"]


class Normalizer:
    def __init__(self):
        cc = os.environ.get("CXX", "c++")
        self.compiler = subprocess.check_output(
            [cc, "--version"], text=True
        ).splitlines()[0]
        with tempfile.TemporaryDirectory() as d:
            output = Path(d) / "wsm_norm.so"
            subprocess.run([cc, *FLAGS, str(SOURCE), "-o", str(output)], check=True)
            self.lib = ctypes.CDLL(str(output))
        ptr, size = ctypes.c_void_p, ctypes.c_size_t
        self.lib.wsm_tables.argtypes = [ptr, size, size, ptr]
        self.lib.wsm_apply.argtypes = [ptr, size, size, ptr, ptr]
        self.lib.wsm_tables.restype = self.lib.wsm_apply.restype = None

    def tables(self, x):
        if not (
            isinstance(x, np.ndarray)
            and x.ndim == 4
            and x.dtype == np.uint8
            and x.flags.c_contiguous
            and x.size
            and x[0].size <= 192**3
        ):
            raise ValueError(
                "Expected contiguous nonempty uint8 BZYX, up to 192³ per tile"
            )
        table = np.empty((len(x), 256), np.float32)
        self.lib.wsm_tables(x.ctypes.data, len(x), x[0].size, table.ctypes.data)
        return table

    def normalize(self, x):
        table = self.tables(x)
        out = np.empty(x.shape, np.float32)
        self.lib.wsm_apply(
            x.ctypes.data, len(x), x[0].size, table.ctypes.data, out.ctypes.data
        )
        return out
