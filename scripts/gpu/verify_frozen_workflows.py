"""Compare prepared and live graphs for immutable queries and private commits."""
import argparse
import gc
import json

from unittest.mock import patch

import numpy as np

import easygraph as eg

from easygraph.gpu import _native_run as native


def graph(directed, compact, extra):
    constructor = eg.DiGraph if directed else eg.Graph
    g = constructor()
    labels = list(range(9)) if compact else ["row-" + str(i) for i in range(9)]
    g.add_nodes_from(labels)
    arcs = [
        (0, 2, 4),
        (1, 3, 7),
        (2, 1, 2),
        (0, 1, 11),
        (3, 4, 5),
        (4, 5, 1),
        (5, 2, 3),
        (6, 7, 2),
    ]
    arcs[0] = (0, 2, 4 + extra)
    if extra:
        arcs.append((7, 0, 1))
    g.add_weighted_edges_from((labels[u], labels[v], w) for u, v, w in arcs)
    if compact:
        rows, dst, data = [0], [], []
        for u in labels:
            for v in sorted(g.adj[u]):
                dst.append(v)
                data.append(g[u][v]["weight"])
            rows.append(len(dst))
        g = eg.gpu.from_csr(
            np.array(rows, dtype=np.int32),
            np.array(dst, dtype=np.int32),
            np.array(data, dtype=np.uint8),
            directed=directed,
        )
    return g, labels


def checked(ids, sequence, directed, compact, partition):
    arity = {"w2": 2, "w3": 3}.get(sequence, 1)
    datasets = [graph(directed, compact, i) for i in range(arity)]
    graphs = [v[0] for v in datasets]
    labels = datasets[0][1]
    source = labels[0]
    snapshots = [
        eg.gpu.prepare(g, weight="weight", devices=ids, partition=partition)
        for g in graphs
    ]
    before = [s.document for s in snapshots]
    options = dict(output="array", source=source, retention="planned", cycles=2)
    if sequence in ("w2", "q3"):
        options["updates"] = [
            [(source, labels[2], 9.0), (source, labels[2], 1.25)],
            [(labels[2], labels[1], 0.5)],
        ]
    if sequence == "w3":
        options["graph_sources"] = [source, labels[7], labels[2]]
    expected = eg.gpu.run(
        graphs, sequence, backend="native", devices=ids, partition=partition, **options
    )
    # No replay of host partitioning or access to the original graph.
    del graphs, datasets
    gc.collect()
    with patch.object(
        native, "_prepare_projections", side_effect=AssertionError("rebuilt")
    ):
        first = eg.gpu.run(snapshots, sequence, **options)
        second = eg.gpu.run(snapshots, sequence, **options)
    assert before == [s.document for s in snapshots]
    assert len(expected.steps) == options["cycles"] * (12 if sequence == "w3" else 4)
    if "updates" in options:
        # Both paths could ignore the same edit. Check 0 -> 2 -> 1 after each batch.
        costs = [s.value[0, 1] for s in expected.steps if s.operation == "sssp"]
        assert costs == ([3.25, 3.25, 1.75, 1.75] if sequence == "w2" else [3.25, 1.75])
    for run in (expected, first, second):
        assert run.cache["workflow_devices"] == ids
        for key in ("new_input_bytes", "reused_input_bytes"):
            assert sum(getattr(s, key) for s in run.steps) == run.cache[key], key
        for key in (
            "weight_full_h2d_bytes",
            "patch_h2d_bytes",
            "cow_d2d_bytes",
            "staged_payload_bytes",
            "peer_payload_bytes",
            "collective_delivery_bytes",
        ):
            amounts = (getattr(s, key) for s in run.steps)
            assert sum(n for n in amounts if n is not None) == run.cache.get(
                key, 0
            ), key
    for actual in (first, second):
        assert len(actual.steps) == len(expected.steps)
        assert actual.cache["prepared_inputs"] == arity
        for a, b in zip(actual.steps, expected.steps):
            assert (a.operation, a.graph_index, a.cycle) == (
                b.operation,
                b.graph_index,
                b.cycle,
            )
            assert a.backend == b.backend == "native" and a.devices == b.devices == ids
            assert a.value.dtype == b.value.dtype and a.value.shape == b.value.shape
            if a.operation == "pr":
                np.testing.assert_allclose(a.value, b.value, atol=1e-10, rtol=1e-9)
            else:
                np.testing.assert_array_equal(a.value, b.value)
    # Replaying the same assignments could conceal a write to the original.
    if sequence in ("w1", "w2", "q3"):
        values = eg.gpu.run(snapshots[0], "sssp", source=source).steps[0].value
        assert values[source][labels[1]] == 6.0
    if sequence == "w1":
        plain = snapshots[0].topology().run("sssp", source=source)
        assert plain.steps[0].value[source][labels[1]] == 1
    return dict(
        sequence=sequence,
        directed=directed,
        compact=compact,
        devices=ids,
        partition=partition,
        comparisons=2 * len(expected.steps),
        snapshots=arity,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", default="0", help="Comma-separated CUDA ordinals")
    args = parser.parse_args()
    ids = tuple(map(int, args.devices.split(",")))
    if not __debug__ or not ids or len(ids) > 2 or len(ids) != len(set(ids)):
        raise ValueError("Run with assertions and one or two distinct devices")
    for directed in (False, True):
        for compact in (False, True):
            for sequence in ("w1", "w2", "w3", "q3"):
                policy = "work" if (sequence in ("q3", "w1")) == compact else "vertices"
                row = checked(ids, sequence, directed, compact, policy)
                print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
