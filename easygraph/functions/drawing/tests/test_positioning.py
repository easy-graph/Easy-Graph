import unittest

import matplotlib.pyplot as plt
import numpy as np

import easygraph as eg


class TestPositioning(unittest.TestCase):
    def setUp(self):
        self.ds = eg.datasets.get_graph_karateclub()
        self.edges = [
            (1, 4),
            (2, 4),
            ("String", "Bool"),
            (4, 1),
            (0, 4),
            (4, 256),
            ((1, 2), (3, 4)),
        ]
        self.test_graphs = [eg.Graph(), eg.DiGraph()]
        self.test_graphs.append(eg.classes.DiGraph(self.edges))
        self.shs = eg.common_greedy(self.ds, int(len(self.ds.nodes) / 3))

    def test_random_position(self):
        print()
        for i in self.test_graphs:
            print(eg.random_position(i))

    def test_circular_position(self):
        print()
        for i in self.test_graphs:
            print(eg.circular_position(i))

    def test_shell_position(self):
        print()
        for i in self.test_graphs:
            print(eg.shell_position(i))

    def test_rescale_position(self):
        self.assertEqual(eg.rescale_position(np.empty((0, 2))).shape, (0, 2))
        for graph in self.test_graphs:
            coords = np.asarray(list(eg.random_position(graph).values()))
            result = eg.rescale_position(coords)
            self.assertEqual(len(result), len(graph))
            self.assertTrue(np.all(np.isfinite(result)))

    def test_single_vertex_layout_keeps_its_label(self):
        for name in (0, "room", ("host", 1)):
            g = eg.Graph()
            g.add_node(name)
            for layout in (
                eg.circular_position,
                eg.shell_position,
                eg.kamada_kawai_layout,
            ):
                with self.subTest(node=name, layout=layout):
                    pos = layout(g, center=(2, 3))
                    self.assertEqual(list(pos), [name])
                    np.testing.assert_array_equal(pos[name], [2, 3])

    def test_missing_and_partial_positions(self):
        g = eg.path_graph(3)
        self.assertEqual(eg.shell_position(g, nlist=[]), {})
        self.assertEqual(eg.shell_position(g, nlist=[[]]), {})
        given = {0: [0, 0], 2: [0, 0]}
        with self.assertWarnsRegex(UserWarning, "default starting positions"):
            result = eg.kamada_kawai_layout(g, pos=given)
        self.assertEqual(given, {0: [0, 0], 2: [0, 0]})
        self.assertEqual(set(result), set(g))
        self.assertTrue(np.isfinite(list(result.values())).all())
        self.assertEqual(eg.kamada_kawai_layout(g, dim=1)[0].shape, (1,))

    def test_kamada_kawai_layout(self):
        print()
        for i in self.test_graphs:
            print(eg.kamada_kawai_layout(i))


if __name__ == "__main__":
    unittest.main()
