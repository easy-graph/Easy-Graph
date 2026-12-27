"""Choose a single SSSP representation from immutable, exact certificates."""

from types import SimpleNamespace

import numpy as np
import pytest

import easygraph as eg

from easygraph.gpu._native_run import _compact_sequence
from easygraph.gpu._static_native import StaticNativeSession


@pytest.fixture
def clean(monkeypatch):
    for key in (
        "EGGPU_DYNAMIC_WEIGHT_ROUTE",
        "EGGPU_SSSP_WEIGHT_CERTIFICATION",
        "EGGPU_SINGLE_OWNER_SSSP",
    ):
        monkeypatch.delenv(key, raising=False)


def prepared(n, high):
    native = SimpleNamespace(weighted=True, vertex_count=n, certified_max_u8=high)
    return SimpleNamespace(_native=native)


def path(graph, method="sssp"):
    return (graph, "sssp", {}, method, {})


def test_whole_workload_uses_original_bounds(clean, monkeypatch):
    # (n-1)*255 == UINT32_MAX collides with unreachable, despite fitting in u32.
    n = (2**32 - 1) // 255
    pool = [prepared(n, 255), prepared(n + 1, 255), prepared(n + 1, -1)]
    ready = [path(0), path(0, "pr")]
    assert _compact_sequence(ready, pool, None, 0)
    assert not _compact_sequence([path(0, "bfs")], pool, None, 0)
    assert not _compact_sequence(ready, pool, (), 0)
    assert not _compact_sequence(ready, pool, None, 1)
    assert not _compact_sequence(ready + [path(0, "weighted_pr")], pool, None, 0)
    for i in (1, 2):
        assert not _compact_sequence(ready + [path(i)], pool, None, 0)
    pool[1] = prepared(n + 1, 254)
    assert _compact_sequence(ready + [path(1)], pool, None, 0)
    for k, v in [
        ("EGGPU_DYNAMIC_WEIGHT_ROUTE", "lease_sparse"),
        ("EGGPU_SSSP_WEIGHT_CERTIFICATION", "delta"),
        ("EGGPU_SINGLE_OWNER_SSSP", "1"),
    ]:
        with monkeypatch.context() as temporary:
            temporary.setenv(k, v)
            assert not _compact_sequence(ready, pool, None, 0)


@pytest.mark.parametrize(
    "cost,expected",
    [
        (0.0, True),
        (-0.0, True),
        (255, True),
        (256, False),
        (np.nextafter(1.0, 0.0), False),
        (np.nextafter(0.0, 1.0), False),
    ],
)
def test_inspect_frozen_columns_only(clean, cost, expected):
    cpp = pytest.importorskip("cpp_easygraph")
    if not hasattr(cpp, "cpp_egmgpu_prepare_csr"):
        pytest.skip("requires native host preparation")
    weights = np.array([0.0, 2.0, 4.0, cost, 1.0])
    graph = eg.gpu.from_csr([0, 2, 4, 5], [1, 2, 0, 2, 0], weights, directed=True)
    objects = [graph.prepare(devices=(1, 0))]
    weights[:] = 0.5 if expected else 2.0
    assert _compact_sequence([path(0)], objects, None, 0) is expected


def test_count_real_uploads_only():
    backend = object.__new__(StaticNativeSession)
    backend._workflow_totals = {1: 123, 5: 789}

    def record(devices, amounts):
        rows = [
            dict(
                device_id=d,
                counters={"dynamic.abi_version": 1, "dynamic.weight_full_h2d_bytes": n},
            )
            for d, n in zip(devices, amounts)
        ]
        metrics = {"resource_management": {"after_retention": {"per_device": rows}}}
        backend._record_weight_traffic(metrics)
        return metrics["static_weight_h2d_bytes"]

    assert record([5, 1], [1000, 456]) == 544
    assert record([1, 5], [456, 1000]) == 0
    with pytest.raises(RuntimeError):
        record([1, 5], [455, 1800])
    with pytest.raises(RuntimeError):
        record([1], [500])
    assert record([1, 5], [456, 1000]) == 0
