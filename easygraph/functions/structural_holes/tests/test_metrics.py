import unittest

from importlib.util import find_spec

import easygraph as eg

from easygraph.functions.structural_holes.metrics import nodes_of_max_cc_without_shs
from easygraph.functions.structural_holes.metrics import structural_hole_influence_index
from easygraph.functions.structural_holes.metrics import sum_of_shortest_paths


class TestMetricInputs(unittest.TestCase):
    def test_structural_holes_keep_valid_labels(self):
        graph_types = [eg.Graph]
        spec = find_spec("cpp_easygraph")
        if spec is not None and spec.origin is not None:
            graph_types.append(eg.GraphC)
        for graph_type in graph_types:
            g = graph_type()
            g.add_edges_from([(1, 2), (2, 3), (2, 4)])
            before = eg.single_source_bfs(g, 1)
            for metric, expected in (
                (sum_of_shortest_paths, 36),
                (nodes_of_max_cc_without_shs, 1),
            ):
                with self.assertWarnsRegex(UserWarning, "Node '2'") as caught:
                    self.assertEqual(metric(g, iter(["2", 2, 2, 8])), expected)
                self.assertEqual(len(caught.warnings), 1)
            with self.assertWarnsRegex(UserWarning, "Node 8"):
                self.assertEqual(sum_of_shortest_paths(g, [8]), 0)
            self.assertEqual(sum_of_shortest_paths(g, list(g)), -18)
            self.assertEqual(eg.single_source_bfs(g, 1), before)

    def test_directed_pair_distances_and_weak_components(self):
        g = eg.DiGraph()
        g.add_weighted_edges_from([("x", 0, 2), ("left", 0, 1), (0, "leaf", 3)])
        self.assertEqual(nodes_of_max_cc_without_shs(g, ["leaf"]), 3)
        # The unreachable-pair penalty is ceil(n^3/3) in each graph.
        before = 2 + 1 + 3 + 5 + 4 + 7 * 22
        after = 2 + 1 + 4 * 9
        self.assertEqual(sum_of_shortest_paths(g, ["leaf"]), after - before)

    def test_seeded_influence_handles_strings_isolates_and_disconnected_seeds(self):
        import random

        from easygraph.functions.structural_holes.SHII_metric import (
            structural_hole_influence_index as compatibility,
        )

        g = eg.Graph()
        g.add_edge("hub", (7, 1))
        g.add_nodes_from([0, 900])
        groups = [["hub", 0, 900], [(7, 1)]]
        self.assertIs(compatibility, structural_hole_influence_index)
        state = random.getstate()
        for mode in ("IC", "LT"):
            opts = dict(randSeedIter=2, countIterations=4, seed=7)
            # The seed can reach only one neighbor even when its community
            # asks for more seeds than the reachable component contains.
            with self.assertWarnsRegex(UserWarning, "Node '0'"):
                actual = compatibility(
                    g, ["hub", "0", 900], groups, mode, seedRatio=1, **opts
                )
            self.assertEqual(actual, {"hub": 0.5, 900: 0.0})
            variant = compatibility(
                g, ["hub"], groups, mode, seedRatio=1, variant=True, **opts
            )
            self.assertEqual(variant, {"hub": 1.0})
            self.assertEqual(
                compatibility(g, ["hub"], groups, mode, **opts),
                compatibility(g, ["hub"], groups, mode, **opts),
            )
            with self.assertWarnsRegex(UserWarning, "has no community"):
                self.assertEqual(compatibility(g, ["hub"], groups[:1], mode), {})
        self.assertEqual(random.getstate(), state)

    def test_influence_direction_on_reciprocal_projection(self):
        g = eg.DiGraph()
        g.add_edges_from([(8, "x"), ("x", "a"), ("a", "x")])
        opts = dict(seed=2, countIterations=1, randSeedIter=1, seedRatio=5)
        for directed, expected in [(True, 0.5), (False, 2 / 3)]:
            result = structural_hole_influence_index(
                g, ["x"], [["x"], [8, "a"]], "LT", Directed=directed, **opts
            )
            self.assertAlmostEqual(result["x"], expected)


class TestStructuralHoleMetrics(unittest.TestCase):
    def setUp(self):
        self.G = eg.datasets.get_graph_karateclub()
        self.shs = [3, 9, 20]
        self.communities = [
            [1, 2, 3, 4, 5, 6, 7, 8, 11, 12, 13, 14, 17, 18, 20, 22],
            [9, 10, 15, 16, 19, 21, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34],
        ]

    def test_sum_of_shortest_paths_valid(self):
        result = sum_of_shortest_paths(self.G, self.shs)
        self.assertIsInstance(result, (int, float))

    def test_sum_of_shortest_paths_empty(self):
        result = sum_of_shortest_paths(self.G, [])
        self.assertEqual(result, 0)

    def test_nodes_of_max_cc_without_shs(self):
        result = nodes_of_max_cc_without_shs(self.G, self.shs)
        self.assertIsInstance(result, int)
        self.assertLessEqual(result, self.G.number_of_nodes())

    def test_nodes_of_max_cc_without_all_nodes(self):
        result = nodes_of_max_cc_without_shs(self.G, list(self.G.nodes))
        self.assertEqual(result, 0)

    def test_structural_hole_influence_index_IC(self):
        result = structural_hole_influence_index(
            self.G,
            self.shs,
            self.communities,
            model="IC",
            Directed=False,
            seedRatio=0.1,
            randSeedIter=2,
            countIterations=5,
        )
        self.assertIsInstance(result, dict)
        self.assertTrue(all(isinstance(k, int) for k in result))
        self.assertTrue(all(isinstance(v, float) for v in result.values()))

    def test_structural_hole_influence_index_LT(self):
        result = structural_hole_influence_index(
            self.G,
            self.shs,
            self.communities,
            model="LT",
            Directed=False,
            seedRatio=0.1,
            randSeedIter=2,
            countIterations=5,
        )
        self.assertIsInstance(result, dict)

    def test_structural_hole_influence_index_variant_LT(self):
        result = structural_hole_influence_index(
            self.G,
            self.shs,
            self.communities,
            model="LT",
            variant=True,
            Directed=False,
            seedRatio=0.1,
            randSeedIter=2,
            countIterations=5,
        )
        self.assertIsInstance(result, dict)

    def test_structural_hole_influence_index_empty_shs(self):
        result = structural_hole_influence_index(
            self.G, [], self.communities, model="IC", Directed=False
        )
        self.assertEqual(result, {})

    def test_structural_hole_influence_index_directed_flag(self):
        result = structural_hole_influence_index(
            self.G,
            self.shs,
            self.communities,
            model="IC",
            Directed=True,
            seedRatio=0.1,
            randSeedIter=2,
            countIterations=5,
        )
        self.assertIsInstance(result, dict)

    def test_structural_hole_influence_index_no_shs_in_any_community(self):
        result = structural_hole_influence_index(
            self.G, [34], self.communities, model="LT", Directed=False
        )
        self.assertIn(34, result)


if __name__ == "__main__":
    unittest.main()
