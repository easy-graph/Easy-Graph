"""CPU planning, tile packing and GPU dispatch. Each build owns its layout."""

import ctypes as C
from types import SimpleNamespace

import numpy as np
import torch

from .kernels import ScheduledAggregation
from .native import gpu_kernels, native


def ptr(x):
    return C.c_void_p(x.data_ptr() if torch.is_tensor(x) else x.ctypes.data)


def stream():
    return C.c_void_p(torch.cuda.current_stream().cuda_stream)


def csr(a):
    dev = torch.device("cuda", torch.cuda.current_device())
    return ScheduledAggregation(adj(a), dev, gpu_kernels(dev))


def adj(a):
    return SimpleNamespace(csr=lambda: a, sparse_sizes=lambda: (len(a[0]) - 1,) * 2)


def prefix(a, dtype):
    z = np.empty(len(a) + 1, dtype)
    z[0] = 0
    np.cumsum(a, out=z[1:])
    return z


class Hybrid:
    def __init__(self, data):
        (q, p, c, v, *arrays) = data
        self.lib = native()[1]
        o = self.op = csr(tuple(map(torch.from_numpy, (p, c, v))))
        o.regular = o.regular[o.rowptr[o.regular + 1] > o.rowptr[o.regular]]
        self.buf = [torch.from_numpy(x).cuda() for x in arrays]
        (rows, pt, A, cols, has) = self.buf
        self.zero = torch.zeros(len(rows), dtype=torch.int32, device="cuda")
        self.args = (
            *map(ptr, [o.rowptr, o.column, o.weight, o.regular]),
            o.regular.numel(),
            ptr(o.hubs),
            o.hubs.numel(),
            *map(ptr, [rows, pt, A, cols, self.zero]),
            len(rows),
            ptr(has),
        )

    def matmul(self, x):
        x = x.contiguous()
        y = torch.empty_like(x)
        if self.lib.rev(*self.args, ptr(x), ptr(y), x.shape[1], stream()):
            raise RuntimeError("rev")
        return y


def gpu(a):
    return torch.from_numpy(a).cuda()


def newbuf(k, f):
    if 8 + 8 * k + len(f) + 16 >= 2**32:
        raise OverflowError("factor buffer")
    z = np.zeros(8 + 8 * k + len(f) + 16, "u4")
    z[0] = 8 + 8 * k
    z[int(z[0]) : int(z[0]) + len(f)] = f.view("u4")
    return z


class Mapped:
    def __init__(self, data, m):
        (factors, p, c, v, rows, pt, A, cols, has) = data
        n = len(rows)
        sz = np.empty((n, 4), "i4")
        native()[0].counts(n, *map(ptr, [pt, A, sz]), int(m == 1))
        d = np.zeros((n, 10), "i4")
        d[:, :2] = rows
        t = prefix(sz[:, 0], "i4")
        u = prefix(sz[:, 1] + sz[:, 2], "i4")
        d[:, 2] = t[:-1]
        d[:, 3] = t[1:]
        d[:, 4] = u[:-1]
        d[:, 5] = u[:-1] + sz[:, 1]
        d[:, 6] = u[1:]
        degree = np.diff(p)
        fuse = (
            (degree > 0) & (degree <= 4) & (has > 0)
            if m == 3
            else np.zeros(len(degree), bool)
        )
        for j in range(16):
            i = rows[:, 0] + j
            ix = np.minimum(i, len(degree) - 1)
            ok = i < rows[:, 1]
            d[:, 7] |= (ok & (degree[ix] > 0)).astype("i4") << j
            d[:, 8] |= (ok & fuse[ix]).astype("i4") << j
        a = np.zeros((int(t[-1]), 64), "i4")
        b = np.full((len(a), 4), -1, "i4")
        e = np.zeros((int(u[-1]), 32), "i4")
        f = np.full((len(e), 4), -1, "i4")
        native()[0].repack(n, *map(ptr, [pt, A, cols, sz, d, a, b, e, f]), int(m == 1))
        self.stats = dict(
            fused=int(fuse.sum()),
            t16=len(a),
            t8=len(e),
            both=int(((sz[:, 0] > 0) & (sz[:, 1] + sz[:, 2] > 0)).sum()),
        )
        o = self.o = csr(tuple(map(torch.from_numpy, (p, c, v))))
        keep = gpu((degree > 0) & ~fuse)
        o.regular = o.regular[keep[o.regular]]
        aa = newbuf(len(a), factors) if len(a) else np.empty(0, "u4")
        ee = newbuf(len(e), factors) if len(e) else np.empty(0, "u4")
        for hh, half, src, idx, dst in [
            (16, 0, a, b, aa),
            (8, 0, e, f, ee),
            (8, 1, e, f, ee),
        ]:
            if len(src) and native()[0].encode(
                n, hh, half, *map(ptr, [d, src, idx, dst, factors])
            ):
                raise ValueError("non-factorable packed weights")
        self.stats.update(
            old_bytes=a.nbytes + e.nbytes, weight_bytes=aa.nbytes + ee.nbytes
        )
        self.buf = list(map(gpu, [d, aa, b, ee, f, has]))
        self.host_d = d
        self.host_f = f if m == 1 else None
        self.m = m
        self.args = (
            C.cast(o.lib.aggregate, C.c_void_p),
            *map(ptr, [o.rowptr, o.column, o.weight, o.regular]),
            len(o.regular),
            ptr(o.hubs),
            len(o.hubs),
            ptr(self.buf[0]),
            n,
            *map(ptr, self.buf[1:]),
        )

    def call(self, x, prior):
        x = x.contiguous()
        y = torch.empty_like(x)
        rc = native()[1].applymap(
            self.m, prior, *self.args, ptr(x), ptr(y), x.shape[1], stream()
        )
        if rc:
            raise RuntimeError(("mapped", rc))
        return y

    def matmul(self, x):
        return self.call(x, 0)


def make(data, m):
    if m == 0:
        return Hybrid(data)
    return Mapped(data, m)


def pack(s, mask, mode):
    (n, c, p, v, rows, ident) = (s.n, s.c, s.p, s.v, s.rows, s.ident)
    S = F = native()[0]
    slot = np.empty(len(c), "i4")
    left = np.empty(n, "i8")
    tiles = np.empty(len(rows), "i4")
    st = np.zeros((len(rows), 8))
    S.scan(
        n,
        len(rows),
        *map(ptr, [p, c, rows]),
        None,
        *map(ptr, [mask, slot, left, tiles, st]),
    )
    s.counts = st
    (e, split, full, _, _, _, u, k) = st.sum(0)
    k = int(k)
    stats = dict(
        edges=int(e),
        split=float(split / n),
        tc_cols=int(u),
        tiles=k,
        fill=float(e / (64 * k)) if k else 0.0,
        share=float(e / len(c)),
    )
    if not k:
        return (None, stats)
    pr = prefix(left, "i8")
    pt = prefix(tiles, "i4")
    nn = int(pr[-1])
    ci = np.empty(nn, "i8")
    val = np.empty(nn, "f4")
    if not hasattr(s, "factors"):
        s.factors = torch.from_numpy(np.diff(p)).float().pow(-0.5).numpy()
    A = np.zeros((k, 64), "u4") if mode else newbuf(k, s.factors)
    cols = np.full((k, 4), -1, "i4")
    has = np.empty(n, "u1")
    if mode:
        F.pack16(
            8,
            len(rows),
            *map(
                ptr, [p, c, v, ident, ident, rows, slot, pr, pt, ci, val, A, cols, has]
            ),
        )
    elif F.factor16(
        len(rows),
        *map(ptr, [p, c, v, rows, slot, pr, pt, ci, val, A, cols, has, s.factors]),
    ):
        raise ValueError("non-factorable adjacency")
    stats.update(old_bytes=int(k) * 256, weight_bytes=A.nbytes)
    ix = np.flatnonzero(tiles)
    return (
        (
            s.factors,
            pr,
            ci,
            val,
            rows[ix],
            np.r_[pt[ix], pt[-1]],
            A.view("i4"),
            cols,
            has,
        ),
        stats,
    )


class Plan(C.Structure):
    _fields_ = [
        (k, C.c_void_p)
        for k in "p c reg hub v d pt cols bits zero more A B has agg".split()
    ] + [("m", C.c_int)]


def raw(op, m):
    return op.o if m else op.op


class Group:
    def __init__(self, s, op, choice, profile):
        self.op = op
        self.q = (C.c_void_p * 3)()
        m = choice["m"]
        o = raw(op, m)
        rows = op.host_rows[:, 0]
        edge = split_position(s, op, choice, profile)
        cut = int(np.searchsorted(rows, edge))
        self.boundary = edge
        counts = []
        self.keep = []
        for arr in [o.regular, o.hubs]:
            x = arr.cpu().numpy()
            right = x >= edge
            k = len(x) - int(right.sum())
            counts.append([0, k, len(x)])
            self.keep.append(gpu(np.concatenate((x[~right], x[right]))))
        counts.append([0, cut, len(rows)])
        self.cuts = np.array(counts, "i4").T.copy()

        if m:
            (d, A, cols, B, more, has) = op.buf
            pt = bits = zero = None
        else:
            (d, pt, A, cols, has) = op.buf
            bits = None
            zero = op.zero
            more = B = None
        self.plan = Plan(
            *[
                ptr(x) if x is not None else None
                for x in [
                    o.rowptr,
                    o.column,
                    *self.keep,
                    o.weight,
                    d,
                    pt,
                    cols,
                    bits,
                    zero,
                    more,
                    A,
                    B,
                    has,
                ]
            ],
            C.cast(o.lib.aggregate, C.c_void_p),
            m,
        )
        self.lib = native()[1]
        if self.lib.create_pair(self.q):
            raise RuntimeError("stream")

    def matmul(self, x):
        y = torch.empty_like(x)
        if self.lib.schedule(
            C.byref(self.plan),
            self.q,
            ptr(self.cuts),
            ptr(x),
            ptr(y),
            x.shape[1],
            stream(),
        ):
            raise RuntimeError("schedule")
        return y

    def __del__(self):
        if getattr(self, "lib", None) and self.q[0] and torch.cuda.is_initialized():
            with torch.cuda.device(self.keep[0].device):
                self.lib.destroy_pair(self.q)


def split_position(s, op, choice, profile):
    # Minimize the larger predicted stream time over contiguous row windows.
    mode = choice["m"]
    h = choice["h"]
    f = 16 if mode else 8 if h <= 8 else 16 if h <= 16 else 32
    a = profile["lam"]
    scale = profile["beta_B_ns"] * 256
    costs = [
        round(a["16x" + str(f)] * 256),
        round(a["8x16"] * 256),
        *(round(choice[k] * scale) for k in ("csr_ns", "tc_ns")),
    ]
    desc = ptr(op.host_d) if mode else None
    half = ptr(op.host_f) if mode == 1 else None
    j = native()[0].stream_cut(
        mode,
        h,
        len(s.rows),
        ptr(s.rows),
        ptr(s.p),
        ptr(op.host_counts),
        desc,
        half,
        *map(C.c_int64, costs),
        choice["windows"],
    )
    if not 0 < j < len(s.rows):
        raise RuntimeError("Invalid stream partition")
    return int(s.rows[j, 0])


def materialize(s, bits, choices, adjacency, profile):
    # Identical cuts share their encoded adjacency across aggregation widths.
    ops, functions = {}, {}
    for choice in choices:
        key = choice["q"], choice["m"]
        if key not in ops:
            if choice["sp"]:
                data, stats = pack(s, ((bits >> key[0]) & 1).astype("u1"), key[1])
                if data is None or stats["edges"] != choice["sp"]:
                    raise RuntimeError("Invalid hybrid assignment")
                op = make(data, key[1])
                op.host_counts = s.counts
                op.host_rows = data[4]
                del s.counts
            else:
                op = csr(adjacency)
            ops[key] = op
        op = ops[key]
        if choice["par"]:
            group = Group(s, op, choice, profile)
            choice["cut"] = group.boundary
            functions[choice["h"]] = group.matmul
        else:
            functions[choice["h"]] = op.matmul
    for op in ops.values():
        for attr in ("host_counts", "host_rows", "host_d", "host_f"):
            if hasattr(op, attr):
                delattr(op, attr)
    return functions
