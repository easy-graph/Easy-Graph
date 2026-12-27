"""Check ordinary EasyGraph calls and show where each one ran."""

from math import log

import numpy as np

import easygraph as eg


def main():
    graph = eg.Graph()
    graph.add_weighted_edges_from(
        [(0, 1, 1), (1, 2, 2), (2, 3, 1), (3, 4, 2), (4, 0, 3), (0, 2, 4)]
    )
    directed = eg.DiGraph()
    directed.add_nodes_from(graph.nodes)
    for u, v, data in graph.edges:
        directed.add_edge(u, v, **data)
        directed.add_edge(v, u, **data)

    def checked(operation, value):
        run = eg.gpu.last_execution()
        assert run["operation"] == operation
        assert run["backend"] == ("cooperative" if run["devices"] else "default")
        print(operation, run["backend"], run["devices"], value)
        return value

    def scores(operation, value, expected):
        checked(operation, value)
        if isinstance(value, dict):
            assert set(value) == set(graph.nodes)
            value = [value[node] for node in graph.nodes]
        np.testing.assert_allclose(value, expected, rtol=0, atol=1e-8)

    with eg.gpu.use():
        # Unweighted PageRank at damping 0.85 has three distinct scores.
        a, b, c = 1991 / 8170, 412 / 2451, 2111 / 12255
        ranks = eg.pagerank(graph, max_iter=1000, tol=1e-10)
        scores("pr", dict(ranks), [a, b, a, c, c])
        scores(
            "bc", eg.betweenness_centrality(graph), [1 / 4, 0, 1 / 4, 1 / 12, 1 / 12]
        )
        scores(
            "closeness",
            eg.closeness_centrality(graph),
            [4 / 5, 2 / 3, 4 / 5, 2 / 3, 2 / 3],
        )
        scores("lcc", dict(eg.clustering(graph)), [1 / 3, 1, 1 / 3, 0, 0])
        wcc = checked("wcc", list(eg.connected_components(graph)))
        scc = checked("scc", list(eg.strongly_connected_components(directed)))
        assert wcc == scc == [set(range(5))]
        scores("kcore", eg.k_core(graph), [2] * 5)

        hops = checked("bfs", eg.bfs(graph, 0))
        assert hops == {0: 0, 1: 1, 2: 1, 3: 2, 4: 1}
        costs = {0: 0, 1: 1, 2: 3, 3: 4, 4: 3}
        distances = checked("dijkstra", eg.single_source_dijkstra(graph, 0))
        assert distances == costs
        bf = checked("bellman_ford", eg.multi_source_bellman_ford(graph, [0]))
        sssp = checked("sssp", eg.multi_source_dijkstra(graph, [0]))
        assert bf == sssp == {0: costs}
        tree = checked("mst", list(eg.minimum_spanning_tree(graph).edges))
        assert sorted((min(u, v), max(u, v), d["weight"]) for u, v, d in tree) == [
            (0, 1, 1),
            (1, 2, 2),
            (2, 3, 1),
            (3, 4, 2),
        ]

        scores(
            "effective_size", dict(eg.effective_size(graph)), [7 / 3, 1, 7 / 3, 2, 2]
        )
        scores("efficiency", dict(eg.efficiency(graph)), [7 / 9, 1 / 2, 7 / 9, 1, 1])
        # Nodes 0 and 2 have local constraints 64/324, 81/324 and 36/324.
        h = sum(x / 181 * log(3 * x / 181) for x in (64, 81, 36)) / log(3)
        scores(
            "constraint",
            dict(eg.constraint(graph)),
            [181 / 324, 8 / 9, 181 / 324, 1 / 2, 1 / 2],
        )
        scores("hierarchy", dict(eg.hierarchy(graph)), [h, 0, h, 0, 0])


if __name__ == "__main__":
    main()
