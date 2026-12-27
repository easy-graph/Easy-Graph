import pytest

from easygraph.utils import edges_equal


def test_parallel_edges_with_array_attributes():
    np = pytest.importorskip("numpy")
    a = (0, 1, {"x": np.array([1, 2])})
    b = (1, 0, {"x": np.array([3, 4])})

    assert edges_equal([a, b], [b, a])
    assert edges_equal([a, a, b], [(0, 1, b[2]), (1, 0, a[2].copy()), a])
    assert not edges_equal([a, a, b], [b, a, b])
