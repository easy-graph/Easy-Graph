"""Device output is an explicit ownership and placement contract."""
from contextlib import ExitStack

import numpy as np
import pytest

import easygraph as eg


def _graph(n=137, weight=True):
    m = n - 1
    row = np.arange(n + 1, dtype="i4") * 4
    row[-1] = row[-2]
    col = np.sort(
        (np.arange(m, dtype="i4")[:, None] * 11 + np.arange(4, dtype="i4")) % m, axis=1
    ).ravel()
    w = (np.arange(len(col), dtype="i4") % 11 + 1).astype("u1") if weight else None
    return eg.gpu.from_csr(row, col, w)


def _driver(count):
    cp = pytest.importorskip("cupy")
    cards = tuple(d.id for d in eg.gpu.info().devices if d.supported)
    if len(cards) < count:
        pytest.skip("Not enough supported CUDA devices")
    return cp, cards[:count][::-1]


def test_no_cupy_placement_rejects_before_mutating_weights(monkeypatch):
    from easygraph.gpu import _cooperative as engine

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    g = _graph()
    old = g._mutation_generation
    with pytest.raises(RuntimeError, match="cupy"):
        eg.gpu.run(
            (g, _graph()), "w2", source=0, updates=[[(0, 1, 99)], []], output="cupy"
        )
    assert g._mutation_generation == old
    assert engine._array_output.get() is False
    step = g.run("bfs", source=0).steps[0]
    assert not step.devices and step.backend == "default"
    assert isinstance(step.value, np.ndarray) and step.value[-1] == -1


@pytest.mark.gpu
@pytest.mark.parametrize("count", [1, 2])
@pytest.mark.parametrize("size", [137, 65539])
def test_device_arrays_outlive_workflow_and_retain_their_device(count, size):
    cp, devices = _driver(count)
    g = _graph(size)
    original = cp.cuda.runtime.getDevice()
    with ExitStack() as scoped:
        for d in devices:
            scoped.enter_context(cp.cuda.Device(d))
            scoped.enter_context(cp.cuda.Stream(non_blocking=True))
        ref = g.run("w1", source=0, devices=devices)
        out = g.run("w1", source=0, devices=devices, output="cupy", cache_bytes=0)
        assert cp.cuda.runtime.getDevice() == devices[-1]
    assert cp.cuda.runtime.getDevice() == original
    assert len(out.steps) == len(ref.steps) == 8
    for actual, wanted in zip(out.steps, ref.steps):
        result = actual.value
        assert actual.devices == devices and actual.backend == "cooperative"
        assert isinstance(result, cp.ndarray)
        assert result.device.id == devices[0] and result.flags.c_contiguous
        assert actual.output_path == "device", actual.operation
        assert result.shape == wanted.value.shape and result.dtype == wanted.value.dtype
        np.testing.assert_allclose(result.get(), wanted.value, rtol=1e-9, atol=1e-13)
        with cp.cuda.Device(devices[0]):
            if hasattr(cp, "from_dlpack"):
                alias = cp.from_dlpack(result)
                assert alias.data.ptr == result.data.ptr
    first, last = out.steps[2].value, out.last("bfs")
    with cp.cuda.Device(devices[0]):
        first.fill(7)
        assert int(last[0]) == 0 and int(last[-1]) == -1


@pytest.mark.gpu
@pytest.mark.parametrize("count", [1, 2])
def test_device_distance_rows_and_fallback_upload(monkeypatch, count):
    cp, devices = _driver(count)
    g = _graph(2081, False)
    sources = [*range(0, 34, 2), 2, 0]
    jobs = [
        ("sssp", dict(sources=sources)),
        ("dijkstra", dict(source=41)),
        ("bc", dict(sources=sources)),
        ("closeness", dict(sources=sources)),
    ]
    ref = g.run(jobs, devices=devices)
    copies = []
    if len(devices) > 1:

        def no_copy(dst_ptr, dst, src_ptr, src, size, stream):
            copies.append((src, dst))
            raise cp.cuda.runtime.CUDARuntimeError(801)

        monkeypatch.setattr(cp.cuda.runtime, "memcpyPeerAsync", no_copy)
    with eg.gpu.use(devices=devices):
        gpu = g.run(jobs, output="cupy")
        if len(devices) > 1:
            assert (devices[1], devices[0]) in copies
        assert all(x.output_path == "device" for x in gpu.steps[:2])
        assert gpu.steps[3].shared_with == "bc"
        assert all(x.output_path in ("device", "upload") for x in gpu.steps[2:])
        assert isinstance(g.run("bfs", source=0).last("bfs"), np.ndarray)
    assert len(gpu.steps) == len(ref.steps) == len(jobs)
    for step, wanted in zip(gpu.steps, ref.steps):
        assert step.devices == devices and step.backend == "cooperative"
        assert step.value.device.id == devices[0]
        values = step.value.get()
        if step.operation == "sssp":
            assert values.shape == (17, 2081)
            np.testing.assert_array_equal(values[np.arange(17), np.arange(0, 34, 2)], 0)
            assert np.isposinf(values[:, -1]).all()
        elif step.operation == "closeness":
            assert values.shape == (19,)
            np.testing.assert_allclose(values[-2:], values[[1, 0]])
        np.testing.assert_allclose(values, wanted.value)


@pytest.mark.gpu
def test_device_plan_and_weight_epochs():
    cp, devices = _driver(1)
    changes = [[(0, 1, 8)], [(0, 1, 2)]]

    def run(mode, dry_run=False):
        a, b = _graph(), _graph(139)
        original = b._weight.copy()
        result = eg.gpu.run(
            (a, b),
            "w2",
            source=0,
            updates=changes,
            devices=devices,
            output=mode,
            dry_run=dry_run,
        )
        assert a._mutation_generation == (0 if dry_run else 2)
        assert b._mutation_generation == 0
        np.testing.assert_array_equal(b._weight, original)
        return result

    plan = run("cupy", True)
    host_plan = run("array", True)
    assert (
        plan.device_results
        and plan.retained_array_bytes == host_plan.retained_array_bytes
    )
    assert plan.steps[0].memory_per_device > host_plan.steps[0].memory_per_device
    gpu = run("cupy")
    host = run("array")
    assert len(gpu.steps) == len(host.steps) == 8
    assert sum(s.value.nbytes for s in gpu.steps) == plan.retained_array_bytes
    assert [s.cycle for s in gpu.steps] == [0] * 4 + [1] * 4
    assert [(s.graph_index, s.operation) for s in gpu.steps] == [
        (0, "bfs"),
        (0, "sssp"),
        (1, "bfs"),
        (0, "sssp"),
    ] * 2
    assert [s.generation for s in gpu.steps] == [0, 1, 0, 1, 1, 2, 0, 2]
    distances = []
    for step, ref in zip(gpu.steps, host.steps):
        assert isinstance(step.value, cp.ndarray) and step.generation == ref.generation
        assert step.backend == "cooperative"
        assert step.devices == devices and step.value.device.id == devices[0]
        values = step.value.get()
        np.testing.assert_array_equal(values, ref.value)
        if step.operation == "sssp":
            assert values.dtype == np.float64
            assert values.shape == (1, 137) and np.isposinf(values[0, -1])
            distances.append(values[0, 1])
        else:
            size = 139 if step.graph_index else 137
            assert values.dtype == np.int32 and values.shape == (size,)
            np.testing.assert_array_equal(values[[0, 1, 2, 3, -1]], [0, 1, 1, 1, -1])
    assert distances == [8, 8, 2, 2]
