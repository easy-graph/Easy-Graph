"""Large compact paths remain ordinary NumPy values after close and reuse."""

import gc

import numpy as np
import pytest

import easygraph as eg


def _retained(native, n, device):
    # Only one small reachable component. The unreachable suffix crosses the
    # host allocation threshold without requiring a large set of input edges.
    offsets = np.full(n + 1, 4, dtype=np.int32)
    offsets[:4] = [0, 2, 3, 3]
    targets = np.asarray([1, 2, 2, 0], dtype=np.int32)
    costs = np.asarray([1, 7, 3, 2], dtype=np.uint8)
    layout = native._compact_snapshot(device, offsets, targets, costs, False, True)
    hops = layout.query("bfs", source=0)[0]
    paths = layout.query("sssp", source=0, weighted=True)[0]
    assert hops.dtype == np.int32 and paths.dtype == np.float64
    assert hops.shape == paths.shape == (n,)
    np.testing.assert_array_equal(hops[:4], [0, 1, 1, -1])
    np.testing.assert_array_equal(paths[:4], [0, 1, 4, np.inf])
    assert (hops[4:] == -1).all() and np.isposinf(paths[4:]).all()
    left = hops[1::2]
    right = paths[2::3]
    second = layout.query("sssp", source=3, weighted=True)[0]
    np.testing.assert_array_equal(second[:4], [2, 3, 6, 0])
    assert not np.shares_memory(paths, second)
    second[2] = -1
    del hops, paths, layout
    gc.collect()
    assert left[0] == 1 and left[-1] == -1
    assert right[0] == 4 and np.isposinf(right[-1])
    left[-1] = 19
    assert right[0] == 4 and second[2] == -1


@pytest.mark.parametrize("n", [(1 << 21) - 1, 1 << 21, (1 << 22) + 17])
def test_large_path_slices(n):
    native = pytest.importorskip("cpp_easygraph")
    probe = getattr(native, "_compact_cooperative", None)
    if probe is not None:
        # The native snapshot can run without CuPy.
        inventory = eg.gpu.info()
        for card in inventory.devices:
            if (card.supported or not inventory.cupy) and probe(card.id):
                _retained(native, n, card.id)
                return
    pytest.skip("requires a cooperative CUDA device")
