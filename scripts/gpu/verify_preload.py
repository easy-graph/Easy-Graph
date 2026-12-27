"""Check GPU preparation without running any graph algorithm during preload."""

import argparse
import contextlib
import hashlib
import json
import sys

from unittest.mock import patch

import numpy as np

from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

import easygraph as eg

from easygraph.gpu import _compact_workflow
from easygraph.gpu import _components
from easygraph.gpu import _cooperative
from easygraph.gpu import _cooperative_paths
from easygraph.gpu import _cooperative_rank


def inputs(n, directed, ordinary):
    degree = 4
    pattern = (1, 3, 7, 15) if directed else (-7, -1, 1, 7)
    columns = (
        np.sort((np.arange(n)[:, None] + pattern) % n, axis=1).astype("i4").ravel()
    )
    starts = np.arange(0, n * degree + 1, degree, dtype="i4")
    values = (1 + (np.arange(n).repeat(degree) + columns) % 9).astype("u1")
    if ordinary:
        graph = eg.DiGraph() if directed else eg.Graph()
        graph.add_nodes_from(range(n))
        for u in range(n):
            for j in range(degree * u, degree * (u + 1)):
                graph.add_edge(u, int(columns[j]), weight=int(values[j]))
    else:
        graph = eg.gpu.from_csr(starts, columns, values, directed=directed)
    return graph, csr_matrix((values.copy(), columns, starts), shape=(n, n))


def verify(graph, matrix, devices, budget, ordinary):
    n = matrix.shape[0]
    with eg.gpu.use(devices=devices, cache_bytes=budget):
        config = _cooperative.current()
        before = eg.gpu.last_execution()
        reports = []
        with contextlib.ExitStack() as stack:
            for subject, attr in (
                (_compact_workflow._Execution, "execute"),
                (_cooperative, "dispatch"),
                (_cooperative_paths, "_distances"),
                (_components, "components"),
                (_cooperative_rank, "distributed_ranks"),
            ):
                stack.enter_context(
                    patch.object(
                        subject,
                        attr,
                        side_effect=AssertionError("Unexpected solver call " + attr),
                    )
                )
            for _ in range(2):
                info = eg.gpu.preload(graph, "w1", source=0, output="array")
                assert info.operations == ("pr", "wcc", "bfs", "sssp")
                assert info.devices == (devices,) * 4
                assert info.elapsed_ms > 0
                assert 0 <= info.retained_bytes <= eg.gpu.cache_info()["bytes"]
                assert (info.retained_bytes > 0) == (budget != 0), info
                assert len(config.cache.history) == 0
                assert eg.gpu.last_execution() == before
                reports.append(info)
        assert reports[0].retained_bytes == reports[1].retained_bytes
        assert reports[0].views == reports[1].views
        run = eg.gpu.run(graph, "w1", cycles=1, source=0, output="array")
        assert tuple(step.operation for step in run.steps) == reports[0].operations
        for step in run.steps:
            assert step.devices == devices and step.backend == "cooperative"
        # A regular connected graph. Every vertex has the same in/out degree.
        assert run.last("pr").shape == (n,)
        err = float(np.abs(run.last("pr") - 1 / n).sum())
        assert err <= 1.0e-6
        np.testing.assert_array_equal(run.last("wcc"), np.zeros(n))
        np.testing.assert_array_equal(
            run.last("bfs"), dijkstra(matrix, indices=0, unweighted=True)
        )
        np.testing.assert_array_equal(run.last("sssp"), dijkstra(matrix, indices=[0]))
        copied = run.last("sssp").copy()
        if ordinary:
            graph[0][1]["weight"] = 0
        else:
            graph.update_weights([(0, 1, 0)])
        matrix[0, 1] = 0
        if not graph.is_directed():
            matrix[1, 0] = 0
        eg.gpu.preload(graph, "sssp", source=0, output="array")
        result = eg.gpu.run(graph, "sssp", cycles=1, source=0, output="array")
        (step,) = result.steps
        assert step.devices == devices and step.backend == "cooperative"
        np.testing.assert_array_equal(
            result.last("sssp"), dijkstra(matrix, indices=[0])
        )
        assert result.last("sssp")[0, 1] == 0 and copied[0, 1] > 0
        np.testing.assert_array_equal(run.last("sssp"), copied)
        return dict(
            devices=devices,
            directed=graph.is_directed(),
            ordinary=ordinary,
            n=n,
            budget=budget,
            bytes=reports[0].retained_bytes,
            views=reports[0].views,
            pre_ms=[v.elapsed_ms for v in reports],
            sum_error=err,
            solver=run.steps[0].solver,
            previous=hashlib.sha256(copied).hexdigest(),
            current=hashlib.sha256(result.last("sssp")).hexdigest(),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--devices", nargs="+", type=int, required=True)
    p.add_argument("--cupy", action="store_true")
    args = p.parse_args()
    ds = tuple(args.devices)
    if not __debug__ or min(ds) < 0 or len(set(ds)) != len(ds):
        p.error("Use Python assertions and distinct device ordinals")
    if args.cupy:
        import cupy
    elif len(ds) != 1:
        p.error("Select one GPU for the compiled path")
    for n, ordinary, budget in [(137, True, None), (2053, False, None)] + (
        [(2053, False, 0), (65537, False, None), (530011, False, None)]
        if args.cupy
        else []
    ):
        for flag in [True, False]:
            graph, matrix = inputs(n, flag, ordinary)
            r = verify(graph, matrix, ds, budget, ordinary)
            assert args.cupy or "cupy" not in sys.modules
            r["cupy"] = args.cupy
            print(json.dumps(r, allow_nan=False), flush=True)
