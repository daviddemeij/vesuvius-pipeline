"""CUDA inference and bounded, verified CT prefetch for an irregular sheet."""

import hashlib
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from ..ct import fetch
from .mesh import GRID, PACK, planner


def get(item):
    key, etag = item
    return fetch("/".join(map(str, key)), etag, 128).tobytes()


import cupy as cp
import torch

from ..io import require
from .normalize import normalize


def setup():
    s = (
        Path(__file__)
        .with_name("sample.cu")
        .read_text()
        .split('extern "C" __global__ void assemble')[0]
    )
    from ..plan import current

    z, y, x = current().volume
    s = f"#define CT_Z {z}\n#define CT_Y {y}\n#define CT_X {x}\n" + s
    op = cp.RawKernel(s + Path(__file__).with_name("surface.cu").read_text(), "surface")
    op.compile()
    return op


def slab(kernel, ptr, patches, pitch):
    n, d = (384, 21) if pitch == 1 else (192, 16)
    a = np.stack(patches)
    assert a.dtype == PACK and a.shape[1:] == (50, 50)
    grid = torch.from_numpy(a.view("u1")).cuda()
    m = len(patches)
    stack = torch.zeros((m, d, n, n), dtype=torch.uint8, device="cuda")
    coords = torch.full(
        (m, n, n, 3) if pitch == 2 else (1,), 65535, dtype=torch.uint16, device="cuda"
    )
    bad = torch.zeros(1, dtype=torch.int32, device="cuda")
    with cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
        kernel(
            (m * n * n // 256,),
            (256,),
            tuple(np.uint64(q.data_ptr()) for q in (ptr, grid, stack, coords, bad))
            + (np.int32(pitch),),
        )
    return stack, coords, bad


def predict(net, kernel, ptr, patches, amp, trial=False):
    stack, _, bad = slab(kernel, ptr, patches, 1)
    # Match the earlier V5 input orientation without changing stored UV.
    x = normalize(stack.flip(-1))
    if amp == "native-fp16":
        raw, _ = net(x.half())
    else:
        with torch.autocast("cuda", dtype=amp):
            raw, _ = net(x)
    z = torch.sigmoid(raw[:, 0].float()).flip(-1)
    valid = stack[:, 10] != 0
    values = (
        torch.stack((z * valid, stack[:, 10].float(), valid.float()), -1).cpu().numpy()
    )
    require(
        not bad.item() and np.isfinite(values).all(), "Invalid warp or network output"
    )
    if trial:
        i = int(values[..., 2].sum((1, 2)).argmax())
        np.savez(
            "probe.npz",
            stack=stack[i].cpu().numpy(),
            normalized=x[i, 0].cpu().numpy(),
            linear=z[i].cpu().numpy(),
            pins=np.ascontiguousarray(patches[i]),
            pitch=1,
        )
    return values


def flat_inv(inv):
    return {int(np.ravel_multi_index(k, GRID)): (k, v) for k, v in inv.items()}


def wait_for(cache, i):
    data = cache[i].result()
    if isinstance(data, Path):
        return data.read_bytes()
    return data


class Cache:
    def __init__(self, inv, required, capacity, ram=True):
        self.items = flat_inv(inv)
        self.ram = ram
        self.last = {}
        self.ct = {}
        self.pool = ThreadPoolExecutor(26)
        self.ids = {}
        self.storage = torch.empty((capacity, 128**3), device="cuda", dtype=torch.uint8)
        self.free = list(range(capacity))
        self.base = self.storage.data_ptr()
        self.cap = capacity
        self.hits = 0
        self.sent = 0
        self.scan = planner()
        self.present = np.zeros(np.prod(GRID), "u1")
        self.present[list(self.items)] = 1
        self.order = []
        for j, ids in enumerate(required):
            for i in ids:
                if i not in self.last:
                    self.order.append(i)
                self.last[i] = j
        self.progress = 0
        if not ram:
            Path("chunks").mkdir(exist_ok=True)
            require(shutil.disk_usage(".").free > 32 * 1024**3, "Too little cache disk")

    def request(self, i):
        if self.ram:
            return get(self.items[i])
        path = Path(f"chunks/{i}.bin")
        if (
            not path.exists()
            or hashlib.md5(path.read_bytes(), usedforsecurity=False).hexdigest()
            != self.items[i][1]
        ):
            temp = path.with_suffix(".partial")
            temp.write_bytes(get(self.items[i]))
            temp.replace(path)
        return path

    def begin(self, j, keys):
        first = self.progress
        while self.progress < len(self.order) and self.order[self.progress] in keys:
            self.progress += 1
        # The next row may already have been staged partially.
        end = max(self.progress, min(len(self.order), self.progress + 1950))
        for i in self.order[first:end]:
            if i not in self.ct:
                self.ct[i] = self.pool.submit(self.request, i)

    def needs(self, line, width):
        bits = np.zeros(np.prod(GRID), "u1")
        self.scan(line.strides[0] // 12, width, line.ctypes.data, bits.ctypes.data)
        return np.flatnonzero(bits & self.present)

    def device(self, keys):
        require(len(keys) <= self.cap, "CT set exceeds device cache")
        self.hits += len(keys)
        need = set(keys)
        missing = sorted(need - self.ids.keys())
        excess = len(missing) - len(self.free)
        if excess > 0:
            candidates = sorted(self.ids.keys() - need, key=self.last.get)
            for i in candidates[:excess]:
                self.free.append(self.ids.pop(i))
        self.sent += len(missing)
        # Scatter at most 64 MiB from host memory per transfer.
        for start in range(0, len(missing), 32):
            keys2 = missing[start : start + 32]
            a = np.empty((len(keys2), 128**3), "u1")
            idx = []
            for j, i in enumerate(keys2):
                if i not in self.ct:
                    raise ValueError("Missing prefetch request")
                data = wait_for(self.ct, i)
                if not self.ram:
                    require(
                        hashlib.md5(data, usedforsecurity=False).hexdigest()
                        == self.items[i][1],
                        "Stale CT",
                    )
                a[j] = np.frombuffer(data, "u1")
                self.ids[i] = self.free.pop()
                idx.append(self.ids[i])
            self.storage.index_copy_(
                0, torch.tensor(idx, device="cuda"), torch.from_numpy(a).cuda()
            )
        page = np.zeros(np.prod(GRID), "i8")
        page[keys] = [self.base + self.ids[i] * 128**3 for i in keys]
        return torch.from_numpy(page).cuda()

    def end(self, j, keys):
        for i in keys:
            if self.last[i] == j:
                if i in self.ids:
                    self.free.append(self.ids.pop(i))
                result = self.ct.pop(i).result()
                if not self.ram:
                    result.unlink()

    def finish(self):
        self.pool.shutdown()
        require(not self.ct and not self.ids, "CT scheduling mismatch")
