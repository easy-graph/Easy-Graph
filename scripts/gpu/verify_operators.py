"""Verify all Table III functions through one public EasyGraph workflow.

Requires networkx and scipy for independent reference algorithms. For a CPU
control pass --counts 0 by itself. Otherwise use allocated logical GPU counts.
A GPU trial fails when any step silently falls back or changes the device set.
"""

import argparse
import json
import math
import os

import networkx as nx
import numpy as np

import easygraph as eg


def require(value, detail):
    if not value:
        raise AssertionError(detail)


def fixture(n, directed, seed):
    rng = np.random.default_rng(seed)
    graph, reference = (
        (eg.DiGraph(), nx.DiGraph()) if directed else (eg.Graph(), nx.Graph())
    )
    labels = [("v", i) if i % 3 == 0 else f"id{i}" for i in rng.permutation(n).tolist()]
    for target in (graph, reference):
        target.add_nodes_from(labels)
    for u, v in rng.integers(0, n - 1, (3 * n, 2)):
        if u != v:
            value = int(rng.integers(1, 10))
            for target in (graph, reference):
                target.add_edge(labels[u], labels[v], cost=value)
    # Include a triangle, non-uniform ties and an isolated node.
    for target in (graph, reference):
        for u, v, w in [(0, 1, 5), (1, 2, 2), (0, 2, 8)]:
            target.add_edge(labels[u], labels[v], cost=w)
    return graph, reference, labels


def structural(g, nodes, weight):
    """Burt's definitions on mutual strengths, using each alter's own maximum."""
    a = nx.to_numpy_array(g, nodelist=nodes, weight=weight)
    a = a + a.T
    strength = a.sum(axis=1, keepdims=True)
    peak = a.max(axis=1, keepdims=True)
    p = np.divide(a, strength, out=np.zeros_like(a), where=strength > 0)
    m = np.divide(a, peak, out=np.zeros_like(a), where=peak > 0)
    contact = a > 0
    size = ((1 - p @ m.T) * contact).sum(axis=1)
    parts = ((p + p @ p) ** 2) * contact
    cost = parts.sum(axis=1)
    hierarchy = np.zeros(len(nodes))
    for i, d in enumerate(contact.sum(axis=1)):
        if not d:
            size[i] = cost[i] = np.nan
        elif d > 1:
            prob = parts[i, contact[i]] / cost[i]
            hierarchy[i] = (prob * np.log(prob * d)).sum() / math.log(d)
    degree = np.array([g.degree(v, weight=weight) for v in nodes])
    return {
        "effective_size": size,
        "constraint": cost,
        "hierarchy": hierarchy,
        "efficiency": np.divide(
            size, degree, out=np.full_like(size, np.nan), where=degree > 0
        ),
    }


def expected(g, labels, sources, weight, endpoints):
    def rows(mapping, missing=np.inf):
        return np.array([mapping.get(x, missing) for x in labels])

    def components(groups):
        ids = {v: i for i, v in enumerate(labels)}
        result = np.empty(len(labels), dtype=int)
        for group in groups:
            indices = [ids[v] for v in group]
            result[indices] = min(indices)
        return result

    directed = g.is_directed()
    yield ("wcc", {}), components(
        nx.weakly_connected_components(g) if directed else nx.connected_components(g)
    )
    if directed:
        yield ("scc", {}), components(nx.strongly_connected_components(g))
    else:
        yield ("mst", {"weight": "cost"}), nx.minimum_spanning_tree(g, weight="cost")
    yield ("kcore", {}), rows(nx.core_number(g))
    yield ("bfs", {}), rows(nx.single_source_shortest_path_length(g, sources[0]), -1)
    lengths = np.array(
        [
            rows(nx.single_source_dijkstra_path_length(g, u, weight="cost"))
            for u in sources
        ]
    )
    yield ("dijkstra", {}), lengths[0]
    yield ("sssp", {"sources": sources}), lengths
    yield ("bellman_ford", {"sources": sources}), lengths
    yield ("lcc", {"weight": weight}), rows(nx.clustering(g, weight=weight))
    yield ("pagerank", {"weight": weight, "tol": 1e-13, "max_iter": 1000}), rows(
        nx.pagerank(g, weight=weight, tol=1e-13, max_iter=1000)
    )
    yield ("closeness", {"weight": weight}), rows(
        nx.closeness_centrality(
            g.reverse(copy=False) if directed else g, distance=weight
        )
    )
    yield ("bc", {"weight": weight, "endpoints": endpoints}), rows(
        nx.betweenness_centrality(g, weight=weight, endpoints=endpoints)
    )
    for name, scores in structural(g, labels, weight).items():
        yield (name, {"weight": weight}), scores


def check_forest(values, graph, labels, reference):
    # Ties can give several correct forests. Verify coverage, acyclicity and total weight.
    tree = nx.Graph()
    tree.add_nodes_from(labels)
    require(values.shape == (reference.number_of_edges(), 2), values.shape)
    require(values.dtype.kind in "iu", values.dtype)
    for i, j in values:
        require(0 <= i < len(labels) and 0 <= j < len(labels), (i, j))
        u, v = labels[i], labels[j]
        require(graph.has_edge(u, v), (u, v))
        tree.add_edge(u, v, cost=graph[u][v]["cost"])
    require(
        nx.is_forest(tree) and tree.number_of_edges() == len(values), list(tree.edges())
    )
    require(
        tree.size(weight="cost") == reference.size(weight="cost"),
        tree.size(weight="cost"),
    )


def check_step(step, op, devices, where):
    require(step.operation == ("pr" if op == "pagerank" else op), where)
    require((step.cycle, step.graph_index) == (0, 0), where)
    require(
        tuple(step.devices) == devices
        and (not devices or step.backend == "cooperative"),
        (where, step.backend, step.devices),
    )


def verify(count, cases, *, retention="demand", per_device_limit=None):
    devices = tuple(range(count))
    evictions = refaults = 0
    checked = set()
    total = 0
    for index in range(cases):
        for directed in (False, True):
            graph, ref, labels = fixture(13 + index * 3, directed, 4213 + index)
            sources = (labels[0], labels[-1], labels[1])
            with eg.gpu.use(
                devices=devices or None,
                retention=retention,
                per_device_limit=per_device_limit,
            ):
                for version in range(4):
                    if version == 1:
                        for target in (graph, ref):
                            target[labels[0]][labels[2]]["cost"] = 1
                    if version == 2:
                        for target in (graph, ref):
                            target.add_edge(labels[0], labels[-1], cost=3)
                    if version == 3:
                        # Restore the isolate and exercise positive strengths below one.
                        for target in (graph, ref):
                            target.remove_edge(labels[0], labels[-1])
                        for u, v in ref.edges:
                            ref[u][v]["cost"] /= 128
                            graph[u][v]["cost"] = ref[u][v]["cost"]
                    checks = list(
                        expected(
                            ref,
                            labels,
                            sources,
                            "cost" if version else None,
                            version == 1,
                        )
                    )
                    sequence = [step for step, _ in checks]
                    # Exercise both ways a user can specify the same step.
                    # Use function references after the in-place weight update.
                    if version == 1:
                        public = eg.gpu.operators()
                        sequence = [
                            (
                                eg.weakly_connected_components
                                if op == "wcc" and directed
                                else getattr(eg, public[op]),
                                args,
                            )
                            for op, args in sequence
                        ]
                    run = eg.gpu.run(
                        graph,
                        sequence,
                        source=sources[0],
                        weight="cost",
                        output="array",
                        cycles=1,
                    )
                    require(len(checks) == len(run.steps), len(run.steps))
                    for step, ((op, _), oracle) in zip(run.steps, checks):
                        where = (index, directed, version, op, count)
                        check_step(step, op, devices, where)
                        if op == "mst":
                            check_forest(step.value, ref, labels, oracle)
                        else:
                            require(
                                step.value.shape == oracle.shape,
                                (where, step.value.shape, oracle.shape),
                            )
                            np.testing.assert_allclose(
                                step.value,
                                oracle,
                                rtol=1e-9,
                                atol=1e-10,
                                equal_nan=True,
                                err_msg=str(where),
                            )
                        checked.add(op)
                        total += 1
                    if version == 0:
                        first = run.last("sssp")
                        saved = first.copy()
                    if version == 3:
                        # Python results preserve source order and omit unreachable labels.
                        labeled = graph.run(
                            [("sssp", {"sources": sources + sources[:1]})],
                            weight="cost",
                            output="python",
                        )
                        (step,) = labeled.steps
                        check_step(step, "sssp", devices, (index, directed, "python"))
                        rows = labeled.last("sssp")
                        require(tuple(rows) == sources, tuple(rows))
                        for source in sources:
                            lengths = nx.single_source_dijkstra_path_length(
                                ref, source, weight="cost"
                            )
                            require(dict(rows[source]) == lengths, (source, lengths))
                        total += 1
                        np.testing.assert_array_equal(first, saved)
                    info = eg.gpu.cache_info()
                    if per_device_limit is not None:
                        require(
                            all(
                                v <= per_device_limit
                                for v in info["device_bytes"].values()
                            ),
                            info,
                        )
                    require(not info.get("over_budget_bytes"), info)
                evictions += info["evictions"]
                refaults += info.get("refaults", 0)
    require(checked == set(eg.gpu.operators()), sorted(checked))
    result = {"count": count, "functions": sorted(checked), "checks": total}
    if retention != "demand" or per_device_limit is not None:
        result.update(
            retention=retention,
            per_device_limit=per_device_limit,
            evictions=evictions,
            refaults=refaults,
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--counts", nargs="+", type=int, default=[1])
    parser.add_argument("--cases", type=int, default=3)
    parser.add_argument(
        "--retention",
        choices=("demand", "closure", "closure_refault", "lru", "adaptive", "planned"),
        default="demand",
    )
    parser.add_argument("--per-device-bytes", type=int)
    args = parser.parse_args()
    if args.per_device_bytes is not None and args.per_device_bytes < 0:
        parser.error("per-device bytes must be nonnegative")
    if (
        min(args.counts) < 0
        or 0 in args.counts
        and args.counts != [0]
        or args.cases < 1
    ):
        parser.error("use positive counts or a single 0 and a positive case count")
    if args.counts == [0]:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        os.environ["EASYGRAPH_ENABLE_GPU"] = "FALSE"
    for n in args.counts:
        result = verify(
            n,
            args.cases,
            retention=args.retention,
            per_device_limit=args.per_device_bytes,
        )
        print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
