"""Ordinary PageRank with a fixed iteration budget and changing sink mass."""

import numpy as np
import pytest

import easygraph as eg

from easygraph._gpu_context import cuda_devices_hidden
from easygraph.utils import gpu_eggpu_backend as backend


@pytest.mark.parametrize(
    "cuda", [False, pytest.param(True, marks=pytest.mark.gpu)], ids=["cpu", "cuda"]
)
def test_dangling_mass_and_stopping_rule(monkeypatch, cuda):
    if cuda and (
        cuda_devices_hidden()
        or not backend._native_cuda_available()
        or not eg.gpu.info().count
    ):
        pytest.skip("requires the native CUDA build and a visible GPU")
    monkeypatch.setenv("EASYGRAPH_ENABLE_GPU", str(cuda))
    monkeypatch.setenv("EASYGRAPH_GPU_STRICT_ERRORS", "TRUE")

    # The second L1 change is exactly 1/16. At tol=1/32 the single pair
    # must take a third step, while the larger graph stops after one.
    for pairs, weight, stop in ((1, None, 3), (257, "weight", 1)):
        graph = eg.DiGraph()
        graph.add_edges_from((i, i + 1) for i in range(0, 2 * pairs, 2))
        if weight:
            # Mix empty and zero-strength rows across blocks and a partial warp.
            graph.add_weighted_edges_from(
                (i + 1, i, 0.0) for i in range(0, 2 * pairs, 4)
            )

        for limit, tol, steps in ((4, 0, 4), (8, 1 / 32, stop), (5, 0, 5)):
            if cuda:
                backend.set_last_kernel_time("pagerank", None)
            scores = eg.pagerank(
                graph, alpha=0.5, weight=weight, max_iter=limit, tol=tol
            )
            if cuda:
                seconds = backend.get_last_kernel_time("pagerank")
                assert seconds is not None and seconds > 0
            # Total source mass starts at 1/2 and obeys s' = 1/2 - s/4.
            source = 0.4 + 0.1 * (-0.25) ** steps
            expected = np.tile([source, 1 - source], pairs) / pairs
            np.testing.assert_allclose(
                [scores[i] for i in range(len(graph))], expected, rtol=1e-13, atol=0
            )
