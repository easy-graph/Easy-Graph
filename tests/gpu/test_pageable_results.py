"""Checks for packed and paged GPU transfers with a limited pin allowance."""

import gc
import sys

from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest

import easygraph as eg

from easygraph.gpu._cooperative import _retain_arrays


@pytest.fixture
def retained():
    token = _retain_arrays.set(True)
    try:
        yield
    finally:
        _retain_arrays.reset(token)


@pytest.mark.parametrize("kind", ["f8", "f4", "u4"])
def test_pageable_fallback_owns_its_bytes_and_keeps_the_requested_shape(
    kind, monkeypatch, retained
):
    from easygraph.gpu import _cooperative_cuda as t
    from easygraph.gpu import _prepared_graph as pg

    calls = []

    def reserve(size):
        calls.append(size)
        return np.frombuffer(bytearray(size), dtype=np.int32)

    monkeypatch.setattr(t, "_optional_output", lambda shape, dtype: None)
    monkeypatch.setattr(
        pg, "_native", lambda: SimpleNamespace(_pageable_result=reserve)
    )
    # One full boundary and a deliberately unaligned last page.
    item = np.dtype(kind).itemsize
    assert not t._pageable((0,), kind).size
    for count in ((16 << 20) // item - 1, (16 << 20) // item, (16 << 20) // item + 79):
        shape = (1, count)
        out, wait = t.host_result(shape, kind)
        assert wait is True and out.dtype == kind and out.shape == shape
        assert out.flags.writeable and out.flags.c_contiguous
        out[:] = 3
        last = out[0, -97:]
        del out
        gc.collect()
        assert (last == 3).all()
    assert calls == [16 << 20, (16 << 20) + 79 * item]
    other = t._pageable(shape, kind)
    other.fill(123)
    assert (last == 3).all() and not np.shares_memory(last, other)
    for maybe in (None, SimpleNamespace(_pageable_result=lambda size: None)):
        monkeypatch.setattr(pg, "_native", lambda: maybe)
        ordinary, wait = t.host_result(shape, kind)
        assert wait and ordinary.shape == shape and ordinary.dtype == kind
        assert ordinary.flags.owndata


def test_pageable_results_observe_stream_order_and_survive_their_source(
    monkeypatch, retained
):
    from easygraph.gpu import _cooperative_cuda as t
    from easygraph.gpu import _prepared_graph as pg

    calls = []
    devices = []

    def device(index):
        devices.append(index)
        return nullcontext()

    def reserve(size):
        calls.append(size)
        return np.empty(size // 4, np.int32)

    monkeypatch.setattr(
        pg, "_native", lambda: SimpleNamespace(_pageable_result=reserve)
    )
    monkeypatch.setattr(t, "_optional_output", lambda shape, dtype: None)
    monkeypatch.setitem(
        sys.modules, "cupy", SimpleNamespace(cuda=SimpleNamespace(Device=device))
    )

    class Part:
        def __init__(self, n, value):
            self.size = n
            self.dtype = np.dtype("i4")
            self.nbytes = 4 * n
            self.flags = SimpleNamespace(c_contiguous=True)
            self.shape = (n,)
            self.value = value

        def get(self, *, out, blocking=True, **kwargs):
            assert blocking and out.shape == self.shape and out.dtype == self.dtype
            out[:] = self.value

    m = (1 << 21) + 55
    merged = t.gather_rows([(1, Part(m, 7)), (0, Part(m + 77, 9))])
    assert devices == [1, 0] and calls == [merged.nbytes]
    assert (merged[:m] == 7).all() and (merged[m:] == 9).all()
    row = t.download(Part(m * 2, 11))
    assert calls[-1] == row.nbytes and (row == 11).all()


def test_native_pageable_result_survives_partial_pages_and_release():
    cpp = pytest.importorskip("cpp_easygraph")
    prepare = getattr(cpp, "_pageable_result", None)
    if prepare is None:
        pytest.skip("requires a CUDA build with the optional output allocator")
    for size in (0, (16 << 20) - 4, (16 << 20) + 3, (1 << 30) + 4):
        assert prepare(size) is None
    for size in (16 << 20, (16 << 20) + 4, (16 << 20) + 56, (18 << 20) - 8):
        a = prepare(size)
        if a is None:
            pytest.skip("optional memory hints unavailable")
        assert a.nbytes == size and a.flags.c_contiguous and a.flags.writeable
        a.fill(5)
        b = a[-7:]
        del a
        gc.collect()
        assert (b == 5).all()
        b[-1] = 7
        assert b[-1] == 7


def test_pageable_reuse_waits_for_views_and_expires_with_scope(retained):
    from easygraph.gpu import _cooperative_cuda as t

    cpp = pytest.importorskip("cpp_easygraph")
    if not hasattr(cpp, "_PageableOutputs"):
        pytest.skip("requires a build with the pageable output allocator")
    import mmap

    if not sys.platform.startswith("linux") or not hasattr(mmap.mmap, "madvise"):
        pytest.skip("requires MADV_FREE")
    with mmap.mmap(-1, mmap.PAGESIZE, flags=mmap.MAP_PRIVATE) as probe:
        try:
            # Linux asm-generic defines 8 even on Python builds without the name.
            probe.madvise(getattr(mmap, "MADV_FREE", 8))
        except OSError:
            pytest.skip("MADV_FREE disabled")
    if cpp._pageable_result(16 << 20) is None:
        pytest.skip("requires private host mappings")
    idle = cpp._recyclable_output_bytes
    before, pinned = idle(), cpp._registered_output_bytes()
    shape = ((16 << 20) // 8 + 1,)
    with eg.gpu.use(devices=[0]):
        a = t._pageable(shape, "f8")
        a[0] = 13
        view = a[::2]
        del a
        b = t._pageable(shape, "f8")
        b[0] = 17
        assert view[0] == 13 and not np.shares_memory(b, view)
        size, ptr = b.nbytes, b.ctypes.data
        del b
        gc.collect()
        assert idle() == before + size
        c = t._pageable((shape[0] + 1,), "f8")
        assert idle() == before + size
        d = t._pageable(shape, "f8")
        assert d.ctypes.data == ptr and idle() == before
        assert cpp._registered_output_bytes() == pinned
        d[0] = 19
        del c
        gc.collect()
        assert idle() == before + size + 8
    gc.collect()
    assert idle() == before and view[0] == 13 and d[0] == 19
    del view, d
    gc.collect()
    assert idle() == before


def test_immediate_download_keeps_small_heap_storage(monkeypatch):
    from easygraph.gpu import _cooperative_cuda as t
    from easygraph.gpu import _prepared_graph as pg

    calls = []

    def reserve(size):
        calls.append(size)
        return np.empty(size // 4, np.int32)

    monkeypatch.setattr(
        pg, "_native", lambda: SimpleNamespace(_pageable_result=reserve)
    )
    monkeypatch.setattr(t, "_optional_output", lambda shape, dtype: None)
    assert not _retain_arrays.get()
    for k in (16 << 20, (32 << 20) - 8, 32 << 20):
        out, blocking = t.host_result((k // 8,), np.float64)
        assert out.nbytes == k and blocking
    assert calls == [32 << 20]


def test_run_restores_retention_after_nested_calls_and_errors(monkeypatch):
    from easygraph.gpu import _pipeline as api

    g = eg.Graph()
    g.add_edge(0, 1)
    seen = []
    orig = api._dense_cpu

    def check(*args):
        seen.append(_retain_arrays.get())
        if len(seen) == 1:
            eg.gpu.run(g, ["bfs"], source=0, output="array")
            assert _retain_arrays.get()
        if len(seen) == 3:
            raise RuntimeError("interrupted result")
        return orig(*args)

    monkeypatch.setattr(api, "_dense_cpu", check)
    monkeypatch.setitem(sys.modules, "cupy", None)
    monkeypatch.delenv("EASYGRAPH_ENABLE_GPU", raising=False)
    with eg.gpu.use():
        with pytest.raises(RuntimeError, match="interrupted result"):
            eg.gpu.run(g, ["bfs", "bfs"], source=0, output="array")
        assert not _retain_arrays.get()
        for keep in ("none", "last"):
            eg.gpu.run(g, ["bfs", "bfs"], source=0, output="array", keep=keep)
    assert seen == [True, False, True, False, False, False, False]
    assert not _retain_arrays.get()
