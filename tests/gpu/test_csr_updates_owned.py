"""Weight ownership across compact input, updates and concurrent reads."""

import pickle

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from io import BytesIO
from threading import Event

import numpy as np
import pytest

import easygraph as eg


def test_pickle_during_edit_keeps_unit_path_decision_consistent():
    graph = eg.gpu.from_csr([0, 1, 1], [1], np.array([1], dtype="u1"))

    class EditOnWeight(pickle.Pickler):
        def persistent_id(self, obj):
            # The only byte column is the weight, even after it is detached.
            if isinstance(obj, np.ndarray) and obj.dtype == np.uint8:
                graph.update_weights([(0, 1, 7)])
            return None

    stream = BytesIO()
    EditOnWeight(stream).dump(graph)
    restored = pickle.loads(stream.getvalue())
    assert graph[0][1]["weight"] == 7
    pair = ["bfs", "sssp"]
    fused = restored.run(pair, source=0).last("sssp")
    separate = restored.run(pair, source=0, fuse=False).last("sssp")
    np.testing.assert_array_equal(fused, separate)
    assert separate[0, 1] == restored[0][1]["weight"] == 1
    clone = deepcopy(restored)
    clone.update_weights([(0, 1, 4)])
    assert clone.run(pair, source=0).last("sssp")[0, 1] == 4
    assert restored[0][1]["weight"] == 1


@pytest.mark.parametrize("dtype", ["f8", "f2"])
def test_swapped_float_buffers_are_owned(dtype):
    values = np.array([1.5], dtype=np.dtype(dtype).newbyteorder("S"))
    weights = memoryview(values)
    csr = eg.gpu.from_csr([0, 1, 1], [1], weights)
    coo = eg.gpu.from_coo([0], [1], weights)
    values[0] = 9
    assert csr[0][1]["weight"] == coo[0][1]["weight"] == 1.5


def test_scalar_integer_checked_before_rounding_or_last_write():
    costs = [np.array(2**53 + 1, dtype="i8"), float(2**53)]
    with pytest.raises(ValueError, match="FP64"):
        eg.gpu.from_csr([0, 1, 2], [1, 0], costs, directed=False)
    with pytest.raises(ValueError, match="FP64"):
        eg.gpu.from_coo([0, 0], [1, 1], costs, duplicates="last")
    graph = eg.gpu.from_coo([0, 1], [1, 0])
    with pytest.raises(ValueError, match="FP64"):
        graph.weight_updates([0, 0], [1, 1], costs)
    valid = [np.array(2**52, dtype="u8"), float(2**53)]
    graph.update_weights(graph.weight_updates([0, 1], [1, 0], valid))
    assert graph[0][1]["weight"] == 2**52
    assert graph[1][0]["weight"] == 2**53


def test_strided_integer_updates_own_exact_values_at_the_limit():
    graph = eg.gpu.from_coo([0, 1], [1, 0])
    values = np.array([2**52, 2**53, 0], dtype=np.dtype("u8").newbyteorder("S"))
    weights = values[::2]
    batch = graph.weight_updates([0, 1], [1, 0], weights)
    weights[0] = 2**52 + 1
    with pytest.raises(ValueError, match="FP64"):
        graph.weight_updates([0, 0], [1, 1], weights)
    graph.update_weights(batch)
    assert graph[0][1]["weight"] == 2**52
    assert graph[1][0]["weight"] == 0


def test_target_reader_detaches_only_the_column_it_uses(monkeypatch):
    from easygraph.gpu import _csr_metrics

    graph = eg.gpu.from_coo([0, 1], [1, 2], [1.0, 3.0])
    ready, first, second = Event(), Event(), Event()
    reference = _csr_metrics._Reference

    def pause(snapshot):
        # Stop between computing distances and reading edges to resolve ties.
        cost = graph[0][1]["weight"]
        resume = first if cost == 1 else second
        ready.set()
        assert resume.wait(5)
        view = reference(snapshot)
        assert view[0][1]["weight"] == cost
        return view

    with ThreadPoolExecutor(2) as pool, monkeypatch.context() as patch:
        patch.setattr(_csr_metrics, "_Reference", pause)
        old = pool.submit(eg.single_source_dijkstra, graph, 0, target=2)
        try:
            assert ready.wait(5)
            before = graph.adj.costs
            copies = 0
            for cost in range(2, 102):
                graph.update_weights([(0, 1, cost)])
                after = graph.adj.costs
                copies += not np.shares_memory(before, after)
                before = after
            assert copies == 1

            # Releasing the old reader must not unpin the second column.
            ready.clear()
            new = pool.submit(eg.single_source_dijkstra, graph, 0, target=2)
            assert ready.wait(5)
            first.set()
            with pytest.raises(RuntimeError, match="Graph changed"):
                old.result(timeout=5)
            graph.update_weights([(0, 1, 0)])
            second.set()
            with pytest.raises(RuntimeError, match="Graph changed"):
                new.result(timeout=5)
        finally:
            first.set()
            second.set()
    assert eg.single_source_dijkstra(graph, 0, target=2) == {0: 0, 1: 0, 2: 3}
