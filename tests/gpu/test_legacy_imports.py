"""The historical cycle helpers are also ordinary graph algorithms."""

import os
import subprocess
import sys

import pytest


@pytest.mark.parametrize("first", ["legacy", "pagerank", "cycle", "wildcard"])
@pytest.mark.parametrize("block_torch", [False, True])
def test_cycle_helpers_do_not_depend_on_import_order(first, block_torch):
    program = (
        f"import sys\nsys.path[:] = {list(map(str, sys.path))!r}\n"
        + """
if sys.argv[2] == "blocked":
    sys.modules["torch"] = None
import easygraph as eg

g = eg.Graph()
g.add_edges([(0, 1), (1, 2), (2, 0)])
first = sys.argv[1]
if first == "legacy":
    legacy = eg.functions.centrality
    assert "cycle_ratio_centrality" in dir(legacy)
    assert not hasattr(legacy, "unknown_algorithm")
    assert "easygraph.functions.hypergraph.centrality.cycle_ratio" not in sys.modules
    assert legacy.cycle_ratio_centrality(g)[0] == 3
elif first == "pagerank":
    eg.pagerank(g)
elif first == "cycle":
    eg.cycle_ratio_centrality(g)
else:
    exec("from easygraph import *", {})

from easygraph.functions.hypergraph.centrality import cycle_ratio
for name in cycle_ratio.__all__:
    original = getattr(cycle_ratio, name)
    assert getattr(eg.functions.centrality, name) is original
    assert getattr(eg, name) is original
assert eg.cycle_ratio_centrality(g) == {0: 3, 1: 3, 2: 3}
assert list(eg.functions.centrality.my_all_shortest_paths(g, 0, 1)) == [[0, 1]]
assert all(abs(rank - 1 / 3) < 1e-6 for rank in eg.pagerank(g).values())
assert not hasattr(eg.functions.centrality, "unknown_algorithm")
if first != "wildcard":
    assert "easygraph._legacy_exports" not in sys.modules
    assert sys.modules.get("torch") is None
if first == "legacy":
    from importlib.util import find_spec
    from easygraph.functions.hypergraph import centrality as hyper

    assert legacy.cycle_ratio is cycle_ratio
    if sys.argv[2] == "blocked" or find_spec("torch") is None:
        assert not hasattr(legacy, "s_eccentricity")
    else:
        names = ("hyepergraph_degree_centrality", "size_independent_hypercoreness",
                 "frequency_based_hypercoreness", "s_betweenness", "s_closeness",
                 "s_eccentricity", "vector_centrality", "hypercoreness", "s_centrality")
        for name in names:
            assert getattr(legacy, name) is getattr(hyper, name)
        assert "easygraph._legacy_exports" not in sys.modules
        exec("from easygraph import *", {})
        assert eg.centrality is eg.functions.centrality is hyper
        assert legacy.s_eccentricity is eg.centrality.s_eccentricity
        from easygraph.functions.centrality import pagerank
        assert all(abs(rank - 1 / 3) < 1e-6 for rank in pagerank(g).values())
"""
    )
    subprocess.run(
        [
            sys.executable,
            "-IB",
            "-c",
            program,
            first,
            "blocked" if block_torch else "auto",
        ],
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
        timeout=60,
        check=True,
    )
