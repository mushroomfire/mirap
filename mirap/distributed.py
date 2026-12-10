# Copyright 2025 Yongchao Wu
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""
Data-parallel training support (one process per GPU, launched by
``torchrun``): the process group, collectives on small tensors, the
gradient sum as one flat all-reduce, and a node-shared copy of the
training arrays.

With a single process every collective is a no-op, so the trainer calls
them unconditionally and the single-device path is unchanged.

Why not ``torch.nn.parallel.DistributedDataParallel``: the trainer calls
the traced energy / force graph with the parameters as explicit inputs
(``make_fx`` + ``torch.compile``), outside any ``forward`` DDP could
wrap, and AOTAutograd runs the whole backward of that graph as one node,
so every parameter gradient appears at once at its end and DDP's bucketed
overlap has nothing to overlap. The loss is also normalised by the label
counts of the global batch, so the gradients are summed, not averaged.
One flat all-reduce per step does all of it.
"""

import atexit
import datetime
import os
import shutil
import signal
import socket
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.distributed as dist


class Comm:
    """Rank, world size and device of this process, and the collectives the
    trainer uses. ``Comm()`` is the single-process instance: every method
    returns its input unchanged."""

    def __init__(self, rank: int = 0, world: int = 1, local_rank: int = 0,
                 device: Optional[torch.device] = None, owns_group: bool = False):
        self.rank, self.world, self.local_rank = rank, world, local_rank
        self.device = device
        self._owns = owns_group

    @property
    def main(self) -> bool:
        return self.rank == 0

    def sum_(self, t: torch.Tensor) -> torch.Tensor:
        if self.world > 1:
            dist.all_reduce(t, op=dist.ReduceOp.SUM)
        return t

    def max_(self, t: torch.Tensor) -> torch.Tensor:
        if self.world > 1:
            dist.all_reduce(t, op=dist.ReduceOp.MAX)
        return t

    def min_(self, t: torch.Tensor) -> torch.Tensor:
        if self.world > 1:
            dist.all_reduce(t, op=dist.ReduceOp.MIN)
        return t

    def broadcast_(self, t: torch.Tensor, src: int = 0) -> torch.Tensor:
        if self.world > 1:
            dist.broadcast(t, src)
        return t

    def barrier(self):
        if self.world > 1:
            dist.barrier()

    def bcast_object(self, obj, src: int = 0):
        if self.world == 1:
            return obj
        box = [obj]
        dist.broadcast_object_list(box, src)
        return box[0]

    def all_gather_object(self, obj) -> List:
        if self.world == 1:
            return [obj]
        out = [None] * self.world
        dist.all_gather_object(out, obj)
        return out

    def close(self):
        """Leave the process group, if :func:`init_distributed` created it."""
        if self._owns and dist.is_initialized():
            dist.barrier()
            dist.destroy_process_group()
            self._owns = False


def init_distributed(device: str) -> Comm:
    """The process group of a ``torchrun`` launch (``WORLD_SIZE`` > 1), or
    the single-process :class:`Comm`. Each rank takes the GPU of its
    ``LOCAL_RANK`` (NCCL, or RCCL on ROCm); ``device: "cpu"`` runs on gloo."""
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world <= 1 and not dist.is_initialized():
        return Comm()
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    gpu = device == "auto" or device.startswith("cuda")
    if gpu and torch.cuda.is_available():
        dev = torch.device("cuda", local_rank % torch.cuda.device_count())
        torch.cuda.set_device(dev)
        backend = "nccl"
    elif device in ("auto", "cpu"):
        dev, backend = torch.device("cpu"), "gloo"
    else:
        raise ValueError(f"distributed training runs on CUDA / ROCm GPUs or on the "
                         f"CPU, not on device {device!r}")
    owns = not dist.is_initialized()
    if owns:
        # generous: the node-shared array copy and the first compilation
        # happen between collectives
        minutes = float(os.environ.get("MIRAP_DIST_TIMEOUT_MIN", "60"))
        kw = {"device_id": dev} if backend == "nccl" else {}
        dist.init_process_group(backend, timeout=datetime.timedelta(minutes=minutes), **kw)
    return Comm(dist.get_rank(), dist.get_world_size(), local_rank, dev, owns)


# ---------------------------------------------------------------------------
# Parameters and gradients

class GradReducer:
    """Sum the gradients over the ranks in place: one all-reduce of all
    gradients flattened into one buffer (per dtype).

    Which parameters receive a gradient is fixed by the graph, not by the
    data, so it is found once, at the first step (a rank with an empty share
    of a batch has none); parameters no rank differentiates keep
    ``grad = None``, as in a single-process run."""

    def __init__(self, params, comm: Comm):
        self.params = [p for p in params if p.requires_grad]
        self.comm = comm
        self.active: Optional[List[torch.nn.Parameter]] = None

    def __call__(self):
        if self.comm.world == 1:
            return
        if self.active is None:
            has = torch.tensor([float(p.grad is not None) for p in self.params],
                               device=self.comm.device)
            self.comm.max_(has)
            self.active = [p for p, h in zip(self.params, has.tolist()) if h > 0]
        groups: Dict[torch.dtype, List] = {}
        for p in self.active:
            groups.setdefault(p.dtype, []).append(p)
        for ps in groups.values():
            flat = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1)
                              for p in ps])
            self.comm.sum_(flat)
            o = 0
            for p in ps:
                n = p.numel()
                g = flat[o:o + n].view(p.shape)
                if not p.is_contiguous():
                    # keep the parameter's layout, as autograd's gradients do
                    # (the readout probes are transposed views)
                    g = torch.empty_like(p).copy_(g)
                p.grad = g
                o += n


def _optimizer_tensors(opt) -> List[torch.Tensor]:
    """State tensors of an optimiser (or of the parts of ``HybridMuon``), in
    an order that is the same on every rank."""
    out = []
    for o in getattr(opt, "opts", [opt]):
        for p in (q for g in o.param_groups for q in g["params"]):
            st = o.state.get(p, {})
            out += [st[k] for k in sorted(st) if torch.is_tensor(st[k])]
    return out


def model_state_tensors(model, opt=None) -> List[torch.Tensor]:
    """Every tensor that must agree across the ranks: parameters, buffers
    and optimiser state."""
    ts = [p.data for p in model.parameters()] + list(model.buffers())
    if opt is not None:
        ts += _optimizer_tensors(opt)
    return ts


@torch.no_grad()
def broadcast_tensors(tensors: Sequence[torch.Tensor], comm: Comm, src: int = 0):
    """Overwrite ``tensors`` with rank ``src``'s values: one broadcast per
    dtype of a flat, contiguous buffer on the communication device (NCCL
    takes neither strided views nor host tensors)."""
    if comm.world == 1:
        return
    groups: Dict[torch.dtype, List[torch.Tensor]] = {}
    for t in tensors:
        if t.numel():
            groups.setdefault(t.dtype, []).append(t)
    for ts in groups.values():
        flat = torch.cat([t.detach().reshape(-1).to(comm.device) for t in ts])
        comm.broadcast_(flat, src)
        o = 0
        for t in ts:
            n = t.numel()
            t.copy_(flat[o:o + n].view(t.shape))
            o += n


def max_divergence(tensors: Sequence[torch.Tensor], comm: Comm) -> float:
    """Largest difference of any element between the ranks (0.0 when the
    ranks hold bitwise identical values)."""
    if comm.world == 1 or not tensors:
        return 0.0
    flat = torch.cat([t.detach().reshape(-1).to(device=comm.device, dtype=torch.float64)
                      for t in tensors])
    hi = comm.max_(flat.clone())
    lo = comm.min_(flat)
    return float((hi - lo).abs().max())


# ---------------------------------------------------------------------------
# Node-shared training arrays

def _memory_room() -> Optional[int]:
    """Bytes this job can still allocate: the tightest memory cgroup limit
    of this process (Slurm's job limit) and the node's available memory;
    None when neither is known."""
    room = None
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    room = int(line.split()[1]) * 1024
    except OSError:
        pass
    try:
        with open("/proc/self/cgroup") as f:
            lines = f.read().splitlines()
    except OSError:
        return room
    for line in lines:
        hier, ctrl, path = line.split(":", 2)
        if hier == "0":                                   # cgroup v2
            d, lim_f, use_f = "/sys/fs/cgroup" + path, "memory.max", "memory.current"
        elif "memory" in ctrl.split(","):                 # cgroup v1
            d, lim_f, use_f = ("/sys/fs/cgroup/memory" + path, "memory.limit_in_bytes",
                               "memory.usage_in_bytes")
        else:
            continue
        while d.startswith("/sys/fs/cgroup"):
            try:
                lim = open(os.path.join(d, lim_f)).read().strip()
                use = int(open(os.path.join(d, use_f)).read().strip())
                if lim != "max" and int(lim) < 1 << 60:
                    free = int(lim) - use
                    room = free if room is None else min(room, free)
            except (OSError, ValueError):
                pass
            d = os.path.dirname(d)
    return room


def _copy_files(src: str, dst: str, names: Sequence[str], threads: int = 16,
                chunk: int = 64 << 20):
    """Copy files as parallel chunked reads (a network file system serves a
    single sequential stream far below its aggregate bandwidth)."""
    fds, jobs = [], []
    try:
        for n in names:
            s, d = os.path.join(src, n), os.path.join(dst, n)
            size = os.path.getsize(s)
            fi = os.open(s, os.O_RDONLY)
            fds.append(fi)
            fo = os.open(d, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            fds.append(fo)
            os.ftruncate(fo, size)
            jobs += [(fi, fo, a, min(chunk, size - a)) for a in range(0, size, chunk)]

        def part(job):
            fi, fo, a, n = job
            done = 0
            while done < n:
                b = os.pread(fi, n - done, a + done)
                if not b:
                    raise OSError(f"short read in {src}")
                mv, w = memoryview(b), 0
                while w < len(b):
                    w += os.pwrite(fo, mv[w:], a + done + w)
                done += len(b)
            try:
                # the source pages would otherwise sit in the page cache,
                # which the job's memory cgroup is charged for as well
                os.posix_fadvise(fi, a, n, os.POSIX_FADV_DONTNEED)
            except (AttributeError, OSError):
                pass
        with ThreadPoolExecutor(threads) as ex:
            for _ in ex.map(part, jobs):
                pass
    finally:
        for fd in fds:
            os.close(fd)


class SharedArrays:
    """One RAM copy of an array directory per node, for all its ranks.

    The lowest rank of each node copies the files to ``shm_dir`` (a tmpfs
    such as ``/dev/shm``) and every rank of the node memory-maps the copy,
    so the node holds the arrays once instead of once per GPU (OMat24:
    57 GB). Once every rank has opened its stores, :meth:`release` unlinks
    the files: the mappings keep the memory alive until the processes
    exit, and nothing is left behind, even after a killed job.

    When the copy does not fit (tmpfs size, or the job's memory limit), the
    ranks fall back to their own RAM copies if those fit, else to a
    memory map of the original files."""

    def __init__(self, src: str, comm: Comm, shm_dir: str, names: Sequence[str],
                 log: Callable = print):
        self.comm = comm
        self._dir: Optional[str] = None
        self._old_handler = None
        hosts = comm.all_gather_object(socket.gethostname())
        local = [r for r, h in enumerate(hosts) if h == hosts[comm.rank]]
        self.leader = local[0] == comm.rank
        token = comm.bcast_object(
            f"mirap-{os.environ.get('SLURM_JOB_ID', 'x')}-{uuid.uuid4().hex[:10]}")
        names = list(names)
        size = sum(os.path.getsize(os.path.join(src, n)) for n in names)
        plan = None
        if self.leader:
            plan = self._prepare(src, os.path.join(shm_dir, token) if shm_dir else "",
                                 names, size, len(local))
        plans = comm.all_gather_object(plan)
        mine = plans[local[0]]
        self.path, self.in_memory, self.how = mine["path"], mine["in_memory"], mine["how"]
        nodes = [plans[r] for r in range(comm.world) if plans[r] is not None]
        hows = sorted({p["how"] for p in nodes})
        log(f"data    training arrays ({size / 1e9:.1f} GB) on {len(nodes)} node(s): "
            + "; ".join(f"{sum(p['how'] == h for p in nodes)} x {h}" for h in hows)
            + f" ({max(p['seconds'] for p in nodes):.1f} s)")

    def _prepare(self, src, dst, names, size, n_local) -> Dict:
        t0 = time.time()
        room = _memory_room()
        margin = 2 << 30
        why = "no shared-memory directory"
        if dst and os.path.isdir(os.path.dirname(dst)):
            free = shutil.disk_usage(os.path.dirname(dst)).free
            # the copy plus a few GB per rank for the processes themselves
            if free < size + margin:
                why = f"{os.path.dirname(dst)} has {free / 1e9:.0f} GB free"
            elif room is not None and room < size + n_local * (4 << 30):
                why = f"the job may allocate {room / 1e9:.0f} GB"
            else:
                try:
                    self._arm_cleanup(dst)
                    os.makedirs(dst, mode=0o700)
                    _copy_files(src, dst, names)
                    return {"path": dst, "in_memory": False, "seconds": time.time() - t0,
                            "how": f"shared copy in {os.path.dirname(dst)}"}
                except OSError as e:
                    why = f"copy failed ({e})"
                    self._cleanup()
                    self._disarm()
        per_rank = room is None or room > n_local * size * 1.1 + margin
        return {"path": src, "in_memory": per_rank, "seconds": time.time() - t0,
                "how": ("per-rank RAM copies" if per_rank else "memory map of the source")
                + f" ({why})"}

    # the directory is removed on any exit before release(): a normal one,
    # an exception, or SIGTERM (Slurm's time limit, torchrun's teardown)
    def _arm_cleanup(self, d):
        self._dir = d
        atexit.register(self._cleanup)
        try:
            self._old_handler = signal.signal(signal.SIGTERM, self._on_term)
        except ValueError:                        # not the main thread
            self._old_handler = None

    def _on_term(self, signum, frame):
        self._cleanup()
        raise SystemExit(128 + signum)

    def _disarm(self):
        if self._old_handler is not None:
            signal.signal(signal.SIGTERM, self._old_handler)
            self._old_handler = None

    def _cleanup(self):
        if self._dir is not None:
            shutil.rmtree(self._dir, ignore_errors=True)
            self._dir = None

    def release(self):
        """Call on every rank once all stores on the copy are open."""
        self.comm.barrier()
        if self.leader:
            self._cleanup()
            self._disarm()


# ---------------------------------------------------------------------------
# Batches

def split_by_atoms(idx, natoms: np.ndarray, parts: int) -> List:
    """``idx`` cut into ``parts`` contiguous pieces of nearly equal atom
    count (a piece may be empty when there are fewer frames than parts)."""
    if len(idx) == 0:
        return [idx[:0]] * parts
    # frame boundaries in atoms; each cut at the boundary nearest to k/parts
    b = np.concatenate([[0], np.cumsum(np.asarray(natoms, dtype=np.int64))])
    t = b[-1] * np.arange(1, parts) / parts
    j = np.clip(np.searchsorted(b, t), 1, len(b) - 1)
    j = np.where(t - b[j - 1] < b[j] - t, j - 1, j)
    cuts = np.concatenate([[0], np.maximum.accumulate(j), [len(b) - 1]])
    return [idx[int(a):int(c)] for a, c in zip(cuts[:-1], cuts[1:])]


def rank_steps(lists: Sequence, natoms: np.ndarray, comm: Comm, mode: str):
    """This rank's frame lists, one per optimiser step, and the atom count
    of every global step.

    ``mode="global"``: each list of ``lists`` is one global batch, split
    across the ranks by atoms (the single-GPU batches, the single-GPU
    gradient). ``mode="per_rank"``: each rank takes whole lists, so a step
    covers ``world`` lists; the last step may leave ranks with nothing."""
    K, r = comm.world, comm.rank
    sizes = np.array([len(l) for l in lists], dtype=np.int64)
    flat = np.concatenate([np.asarray(l, dtype=np.int64) for l in lists]) if len(lists) else sizes
    atoms = np.zeros(len(lists), dtype=np.int64)
    nz = sizes > 0
    if nz.any():
        starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])[nz]
        atoms[nz] = np.add.reduceat(natoms[flat].astype(np.int64), starts)
    atoms = atoms.tolist()
    if K == 1:
        return list(lists), atoms
    if mode == "per_rank":
        n = -(-len(lists) // K)
        empty = lists[0][:0]
        mine = [lists[s * K + r] if s * K + r < len(lists) else empty for s in range(n)]
        return mine, [sum(atoms[s * K:(s + 1) * K]) for s in range(n)]
    if mode != "global":
        raise ValueError(f"ddp_batch {mode!r}")
    return ([split_by_atoms(l, natoms[np.asarray(l, dtype=np.int64)], K)[r] for l in lists],
            atoms)
