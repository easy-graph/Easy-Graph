import multiprocessing
import unittest
import warnings

import easygraph as eg

from easygraph.tests import require_cpp


def _add_symmetric_edges(graph, edges):
    graph.add_weighted_edges_from(edges)
    if graph.is_directed():
        # Reciprocal arcs and doubled loops give the same modularity.
        graph.add_weighted_edges_from(
            (v, u, 2 * w if u == v else w) for u, v, w in edges
        )


def _check_roundoff_cycle():
    edges = [
        (0, 1, 0.1),
        (0, 2, 0.45),
        (0, 3, 0.45),
        (1, 2, 0.405),
        (1, 3, 0.405),
        (1, 1, 0.045),
        (2, 2, 1.5725),
        (3, 3, 1.5725),
    ]
    for graph in (eg.Graph(), eg.DiGraph()):
        _add_symmetric_edges(graph, edges)
        levels = list(eg.louvain_partitions(graph))
        assert levels[-1] == eg.louvain_communities(graph)
        assert sorted(u for part in levels[-1] for u in part) == [0, 1, 2, 3]
        assert abs(eg.modularity(graph, levels[-1]) - 0.309) < 1e-14


class TestLouvainCommunityDetection(unittest.TestCase):
    def setUp(self):
        self.graph_simple = eg.Graph()
        self.graph_simple.add_edges_from([(0, 1), (1, 2), (3, 4)])

        self.graph_weighted = eg.Graph()
        self.graph_weighted.add_edges_from(
            [(0, 1, {"weight": 5}), (1, 2, {"weight": 3}), (3, 4, {"weight": 2})]
        )

        self.graph_directed = eg.DiGraph()
        self.graph_directed.add_edges_from([(0, 1), (1, 2), (2, 0), (3, 4)])

        self.graph_disconnected = eg.Graph()
        self.graph_disconnected.add_edges_from([(0, 1), (2, 3), (4, 5)])

        self.graph_single_node = eg.Graph()
        self.graph_single_node.add_node(42)

        self.graph_empty = eg.Graph()

    def test_louvain_communities_simple(self):
        communities = eg.functions.community.louvain_communities(self.graph_simple)
        flat = {node for comm in communities for node in comm}
        self.assertSetEqual(flat, set(self.graph_simple.nodes))

    def test_louvain_communities_weighted(self):
        communities = eg.functions.community.louvain_communities(
            self.graph_weighted, weight="weight"
        )
        flat = {node for comm in communities for node in comm}
        self.assertSetEqual(flat, set(self.graph_weighted.nodes))

    def test_louvain_communities_disconnected(self):
        communities = eg.functions.community.louvain_communities(
            self.graph_disconnected
        )
        flat = {node for comm in communities for node in comm}
        self.assertSetEqual(flat, set(self.graph_disconnected.nodes))

    def test_louvain_communities_single_node(self):
        communities = eg.functions.community.louvain_communities(self.graph_single_node)
        self.assertEqual(len(communities), 1)
        self.assertSetEqual(communities[0], {42})

    def test_louvain_communities_empty_graph(self):
        communities = eg.functions.community.louvain_communities(self.graph_empty)
        self.assertEqual(communities, [])

    def test_roundoff_cycle(self):
        # A cycle in the first level would block even next(partitions).
        probe = multiprocessing.get_context("spawn").Process(
            target=_check_roundoff_cycle
        )
        probe.start()
        probe.join(15)
        if probe.is_alive():
            probe.kill()
            probe.join()
            self.fail("Louvain did not finish on four nodes")
        self.assertEqual(probe.exitcode, 0)

    def test_native_singleton_gain(self):
        require_cpp()
        # At weight 0.225 the merge gain for 0 and 1 is exactly zero.
        # The independent pair still improves Q, so an extra merge is visible.
        for cls in (eg.GraphC, eg.DiGraphC):
            for weight, expected in (
                (0.225, [{0}, {1}, {2, 3}]),
                (0.22500000000001, [{0, 1}, {2, 3}]),
            ):
                graph = cls()
                _add_symmetric_edges(
                    graph, [(0, 1, 0.03), (0, 0, 0.06), (1, 1, 0.06), (2, 3, weight)]
                )
                self.assertCountEqual(eg.louvain_communities(graph), expected)

    def test_native_hub_contraction(self):
        require_cpp()
        entries = 0

        class HubGraph(eg.DiGraphC):
            def __getitem__(self, node):
                nonlocal entries
                row = super().__getitem__(node)
                entries += len(row)
                return row

        n = 128
        graph = HubGraph()
        graph.add_weighted_edges_from((0, i, 1) for i in range(1, n + 1))
        graph.add_weighted_edges_from((i, i, 1) for i in range(1, n + 1))
        graph.add_weighted_edges_from([(0, 0, n), (n + 1, n + 2, n)])
        groups = eg.louvain_communities(graph)
        self.assertCountEqual(groups, [{i} for i in range(n + 1)] + [{n + 1, n + 2}])
        # Rebuilding the hub row for every insertion reads n*(n+1)/2 entries.
        self.assertLessEqual(entries, graph.number_of_edges())

    def test_louvain_partitions_progressive_size(self):
        partitions = list(eg.functions.community.louvain_partitions(self.graph_simple))
        for partition in partitions:
            total_nodes = sum(len(p) for p in partition)
            self.assertEqual(total_nodes, len(self.graph_simple.nodes))
            flat = [node for part in partition for node in part]
            self.assertEqual(len(flat), len(set(flat)))

    def test_directed_cycle_and_contraction(self):
        for edges, expected, score in (
            ([(0, 1), (1, 2), (2, 0)], [{0, 1, 2}], 0),
            (
                [(i, i + 1) for i in range(7)],
                [set(range(4)), set(range(4, 8))],
                18 / 49,
            ),
        ):
            graph = eg.DiGraph()
            graph.add_edges_from(edges)
            levels = list(eg.louvain_partitions(graph))
            previous = eg.modularity(graph, [{u} for u in graph])
            for groups in levels:
                self.assertCountEqual([u for group in groups for u in group], graph)
                current = eg.modularity(graph, groups)
                self.assertGreater(current, previous)
                previous = current
            self.assertAlmostEqual(previous, score)
            self.assertCountEqual(levels[-1], expected)
            self.assertCountEqual(eg.louvain_communities(graph), expected)

    def test_directed_weighted_bridge(self):
        graph = eg.DiGraph()
        graph.add_nodes_from(["isolate", 3, 1, 2, 0])
        graph.add_weighted_edges_from(
            [(0, 1, 5), (1, 0, 2), (2, 3, 7), (2, 2, 2)], weight="cost"
        )
        graph.add_edge(1, 2, weight=100)
        groups = eg.louvain_communities(graph, weight="cost")
        self.assertCountEqual(groups, [{0, 1}, {2, 3}, {"isolate"}])
        # Internal weight 16, outgoing/incoming totals (8, 7) and (9, 10).
        self.assertAlmostEqual(eg.modularity(graph, groups, "cost"), 126 / 289)

    def test_loops_and_contracted_degrees(self):
        graph = eg.Graph()
        graph.add_weighted_edges_from([(0, 0, 1), (1, 1, 4), (0, 1, 1)])
        groups = eg.louvain_communities(graph)
        self.assertCountEqual(groups, [{0}, {1}])
        self.assertAlmostEqual(eg.modularity(graph, groups), 5 / 24)

        graph = eg.Graph()
        graph.add_edges_from([(0, 1), (1, 2), (2, 3), (2, 4), (3, 4)])
        expected = [{0, 1}, {2, 3, 4}]
        levels = list(eg.louvain_partitions(graph))
        self.assertEqual(len(levels), 1)
        self.assertCountEqual(levels[0], expected)
        self.assertAlmostEqual(eg.modularity(graph, levels[0]), 0.22)
        self.assertCountEqual(eg.louvain_communities(graph), expected)

    def test_selected_weight_and_zero_total(self):
        graph = eg.Graph()
        graph.add_edge("a", 1, weight=0, cost=1)
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            for key in ("cost", None, "missing"):
                self.assertEqual(eg.louvain_communities(graph, key), [{"a", 1}])
            self.assertEqual(eg.louvain_communities(graph), [{"a"}, {1}])
            graph["a"][1]["cost"] = 0
            self.assertEqual(list(eg.louvain_partitions(graph, "cost")), [[{"a"}, {1}]])

    def test_parallel_edges_count_once_per_key(self):
        for cls in (eg.MultiGraph, eg.MultiDiGraph):
            graph = cls()
            graph.add_node(("alone", 1))
            graph.add_edge(0, 0, cost=2)
            graph.add_edge(1, 1, cost=2)
            graph.add_edge(0, 1, key="a", cost=3)
            graph.add_edge(0, 1, key="b", cost=2)
            if graph.is_directed():
                graph.add_edge(1, 0, cost=1)
            groups = eg.louvain_communities(graph, weight="cost")
            self.assertCountEqual(groups, [{0, 1}, {("alone", 1)}])
            self.assertEqual(graph[0][1], {"a": {"cost": 3}, "b": {"cost": 2}})


if __name__ == "__main__":
    unittest.main()
