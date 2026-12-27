"""Exercise the native single-device path directly, without a fallback."""

import numpy as np
import pytest

import easygraph as eg


def _reference(n, arcs, alpha, sweeps, weighted):
    sources, targets, values = map(np.asarray, zip(*arcs))
    weights = values if weighted else np.ones(len(arcs))
    strength = np.bincount(sources, weights, minlength=n)
    sinks = strength == 0
    valid = strength[sources] > 0
    src = sources[valid]
    probability = weights[valid] / strength[src]
    rank = np.full(n, 1 / n)
    for _ in range(sweeps):
        push = np.bincount(targets[valid], probability * rank[src], minlength=n)
        rank = alpha * push + (1 - alpha + alpha * rank[sinks].sum()) / n
    return rank


@pytest.mark.parametrize(
    "n,spacing", [(1, 1), (31, 0), (32, 3), (255, 2), (256, 0), (257, 1), (8193, 5)]
)
def test_fused_single_rank(n, spacing):
    cpp = pytest.importorskip("cpp_easygraph")
    if not hasattr(cpp, "cpp_egmgpu_single_execute"):
        pytest.skip("requires a native CUDA build")
    cp = pytest.importorskip("cupy")
    device = next((d.id for d in eg.gpu.info().devices if d.supported), None)
    if device is None:
        pytest.skip("requires a supported CUDA device")

    g = cpp.DiGraph()
    g.add_nodes_from(range(n))
    arcs = []
    for u in range(n):
        if spacing > 1 and u % spacing == 0:
            continue
        w = 0.0 if spacing and u % spacing == spacing - 1 else 2.5
        arcs.append((u, (u + 1) % n, w))
        if w and n > 1 and u % 2 == 0:
            arcs.append((u, u, 0.75))
    g.add_edges_from([(u, v, {"fee": w}) for u, v, w in arcs])

    def check(alpha, sweeps, weighted):
        expected = _reference(n, arcs, alpha, sweeps, weighted)
        params = dict(
            alpha=alpha,
            max_iterator=sweeps,
            threshold=0.0,
            weight="fee" if weighted else None,
        )
        result = cpp.cpp_gpu_pagerank(g, **params)
        actual = np.array([result["values"][i] for i in range(n)])
        assert result["kernel_seconds"] > 0
        assert np.abs(actual - expected).sum() < 2e-6
        assert abs(actual.sum() - 1.0) < 1e-12
        assert np.min(actual) >= 0
        again = cpp.cpp_gpu_pagerank_dense(g, **params)["values_dense"]
        np.testing.assert_allclose(again, actual, rtol=2e-6)

    with cp.cuda.Device(device):
        check(0.85, 1, True)
        check(0.85, 23, True)
        check(0.92, 31, False)
        check(0.0, 3, True)
        if n > 2:
            g.add_edge(0, n - 1, fee=7.0)
            arcs.append((0, n - 1, 7.0))
            check(0.85, 23, True)
