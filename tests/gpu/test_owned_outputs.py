"""Output placement and Python result contracts on CPU-only builds."""

import os
import shutil
import subprocess
import sys

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from easygraph.gpu._native_run import _public


@pytest.mark.parametrize("unaligned", [False, True])
def test_dense_bfs_keeps_session_result(unaligned):
    raw = np.empty(8 * 2048 + 1, np.uint8)
    values = np.frombuffer(raw, offset=int(unaligned), dtype=np.float64, count=2048)
    values[:] = np.resize([0.0, 1.0, np.inf, 2047.0], len(values))
    refs = np.resize([0, 1, -1, 2047], len(values))
    src = values.copy()
    values.setflags(write=False)
    for step in (1, 2, -1):
        output = _public(SimpleNamespace(values=values[::step]), None, "bfs", {}, True)
        assert output.dtype == np.int32
        np.testing.assert_array_equal(output, refs[::step])
        output[0] = 55
        np.testing.assert_array_equal(values, src)


def test_int32_conversion_rejects_malformed_session_values():
    cpp = pytest.importorskip("cpp_easygraph")
    if not hasattr(cpp, "_graph_bfs_distances"):
        pytest.skip("needs current native converters")
    for bad in (-np.inf, np.nan, -1.0, 0.25, 2.0**31, 2.0**59):
        with pytest.raises(ValueError, match="BFS distance"):
            cpp._graph_bfs_distances(np.array([0.0, bad]))
    np.testing.assert_array_equal(
        cpp._graph_bfs_distances(np.array([2.0**31 - 1, np.inf])), [2**31 - 1, -1]
    )


@pytest.mark.parametrize(
    "labels",
    [
        range(200),
        tuple(str(i) for i in range(200)),
        tuple((i, "v") for i in range(200)),
    ],
)
def test_group_order_and_original_labels(labels):
    base = SimpleNamespace(nodes=labels)
    for ids in (np.arange(200) % 5, np.zeros(200), np.arange(200)):
        answer = SimpleNamespace(values=ids.astype(np.float64))
        answer.values.setflags(write=False)
        sets = _public(answer, base, "wcc", {}, False)
        assert sets == [
            {labels[i] for i in np.flatnonzero(ids == root)}
            for root in dict.fromkeys(ids)
        ]
        output = _public(answer, base, "wcc", {}, True)
        np.testing.assert_array_equal(output, ids)
        assert output.dtype == np.int32
        assert not np.shares_memory(output, answer.values)


def test_contiguous_and_scattered_worker_outputs(tmp_path):
    compiler = shutil.which(os.environ.get("CXX", "c++"))
    runtime = next(
        (
            p / "cpp_easygraph/runtime"
            for p in Path(__file__).parents
            if (p / "cpp_easygraph/runtime/egmgpu_owned_rows.h").is_file()
        ),
        None,
    )
    if not compiler or not runtime or sys.platform == "win32":
        pytest.skip("needs a source checkout and a Unix C++ compiler")
    source = tmp_path / "owned.cpp"
    source.write_text(_PROGRAM)
    binary = tmp_path / "owned"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-O2",
            "-I",
            str(runtime),
            str(source),
            "-o",
            str(binary),
        ],
        check=True,
    )
    subprocess.run([str(binary)], check=True)


_PROGRAM = r"""
#include "egmgpu_owned_rows.h"
#include <cassert>
#include <vector>

using namespace easygraph::egmgpu::owned_rows;
using u64 = std::uint64_t;
using i64 = std::int64_t;

template<class T>
void check_payload() {
    constexpr T absent = std::numeric_limits<T>::max();
    constexpr T invalid = absent - 1;
    constexpr T last = absent - 2;
    const T payload[] = {invalid, 0, last, absent, invalid};
    for(u64 stride : {1, 3}) {
        const u64 ids[] = {0, stride, 2*stride, 3*stride};
        double output[12] = {};
        auto r = encoded_distances(ids, 1, 4, payload, sizeof(T), output, 1ULL<<36);
        assert(r.checked == 4 && r.unreachable == 1 && r.invalid == 1);
        assert(output[0] == 0 && output[stride] == double(last));
        assert(std::isinf(output[2*stride]));
        r = encoded_distances(ids, 1, 4, payload, sizeof(T), output, 12);
        assert(r.invalid == 2);
        // A valid weighted distance may exceed the global node count.
        r = encoded_distances(ids, 1, 4, payload, sizeof(T), output, 12, u64(last)+1);
        assert(r.invalid == 1 && r.unreachable == 1 && output[stride] == double(last));
        r = encoded_distances(ids, 1, 4, payload, sizeof(T), output, 12, u64(last));
        assert(r.invalid == 2 && r.unreachable == 1);
    }
}

int main() {
    assert(distance_width(false, 5) == 8);
    assert(distance_width(true, 0) == 8);
    assert(distance_width(true, 254) == 1);
    assert(distance_width(true, 255) == 2);
    assert(distance_width(true, 65534) == 2);
    assert(distance_width(true, 65535) == 4);
    assert(distance_width(true, UINT32_MAX) == 8);
    check_payload<std::uint8_t>();
    check_payload<std::uint16_t>();
    check_payload<std::uint32_t>();
    constexpr u64 n = 25;
    const auto inf = std::numeric_limits<double>::infinity();
    assert(!contiguous(nullptr, 0));
    const i64 bfs[]{1, -1, 3, std::numeric_limits<i64>::max(), 0};
    const u64 roots[]{0, 1, 2, 1, 0};
    const double costs[]{0, inf, 0.125, 8.5, inf};
    for (const u64 stride : {1, 2, 4}) {
        const u64 ids[]{4, 4+stride, 4+2*stride, 4+3*stride, 4+4*stride, n+9};
        for (u64 size = 0; size <= 5; ++size) {
            std::vector<double> d(n, -2), c(d), w(d), de(d), ce(d), we(d);
            u64 absent = 0, reached = 0;
            for (u64 j = 0; j < size; ++j) {
                const bool missed = j == 1 || j == 3;
                absent += missed;
                reached += std::isfinite(costs[j]);
                de[ids[j]] = missed ? inf : double(bfs[j]);
                ce[ids[j]] = double(roots[j]);
                we[ids[j]] = costs[j];
            }
            auto check = distances(ids, size, bfs, d.data(), n);
            assert(check.checked == size && check.invalid == 0 && check.unreachable == absent);
            assert(labels(ids, size, roots, c.data(), n) == 0);
            assert(weighted(ids, size, costs, w.data()) == reached);
            assert(de == d && ce == c && we == w);
        }
        std::vector<double> bad(n, -2);
        const i64 invalid[]{0, n, 3, n+1};
        const u64 illegal[]{1, n, 2, ~u64(0)};
        assert(distances(ids, 4, invalid, bad.data(), n).invalid == 2);
        assert(labels(ids, 4, illegal, bad.data(), n) == 2);
        assert(labels(ids+5, 1, roots, bad.data(), n) == 1);
        assert(distances(ids+5, 1, bfs, bad.data(), n).invalid == 1);
    }
}
"""
