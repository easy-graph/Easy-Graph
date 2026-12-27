"""A native host list must keep the same numbers, types and ownership as NumPy."""

import numpy as np
import pytest

from easygraph.gpu import _prepared_graph as host


@pytest.mark.parametrize(
    ("dtype", "special"),
    [
        ("i4", [-(2**31), -300, -1, 0, 256, 2**31 - 1]),
        ("u4", [0, 1, 255, 256, 257, 2**31, 2**32 - 1]),
        ("f8", [-0.0, 1.2e-30, np.nan, -np.inf, np.inf]),
    ],
)
def test_host_lists_preserve_unaligned_values_and_fallback(monkeypatch, dtype, special):
    values = np.ndarray(513, dtype=dtype, buffer=bytearray(513 * 8 + 1), offset=1)
    values[:] = np.resize(np.array(special, dtype=dtype), values.size)
    expected = values.tolist()
    convert = getattr(host._native(), "_graph_list", None)
    if convert is not None:
        np.testing.assert_array_equal(convert(values), expected)
        assert convert(values[::2]) is None
        assert convert(values.reshape(-1, 1)) is None
        assert convert(values.astype(values.dtype.newbyteorder("S"))) is None
        assert convert(values[:0]) == []
    result = host.result_list(values)
    assert isinstance(result, list)
    assert all(type(a) is type(b) for a, b in zip(result, expected))
    if dtype == "f8":
        assert np.signbit(result[0])
    monkeypatch.setattr(host, "_native", lambda: None)
    np.testing.assert_array_equal(host.result_list(values[::-1]), expected[::-1])
    values[:] = 17
    np.testing.assert_array_equal(result, expected)
