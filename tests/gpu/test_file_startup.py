"""File analysis must remain usable before and after full namespace loading."""

import os
import subprocess
import sys

from importlib import import_module
from pathlib import Path


def test_file_run_and_subsequent_device_access(tmp_path):
    import easygraph

    script = """
import io
import sys
import easygraph as eg
from easygraph.readwrite import parse_edgelist

assert parse_edgelist is eg.parse_edgelist
g = eg.read_weighted_edgelist(io.BytesIO(b"8 2 3.5\\n2 3 2\\n5 9 1\\n"), nodetype=int)
assert g[8][2]["weight"] == 3.5
assert not any(k.startswith("easygraph.readwrite.") and not k.endswith(".edgelist")
               for k in sys.modules)
assert "easygraph.functions._primitives" not in sys.modules
result = eg.gpu.run(g, ["wcc", "pr"], source=8)
assert not any(s.devices for s in result.steps)
assert {frozenset(c) for c in result.last("wcc")} == {
    frozenset([8, 2, 3]), frozenset([5, 9])
}
assert abs(sum(result.last("pr").values()) - 1.0) < 1e-10
assert not any(name in sys.modules for name in (
    "easygraph.gpu._planner", "easygraph.gpu._inventory", "easygraph.gpu._placement",
    "easygraph._legacy_exports", "easygraph.functions.centrality.closeness",
))
try:
    with eg.gpu.use(count=0):
        pass
except ValueError:
    pass
else:
    raise AssertionError("count=0 accepted")
second = eg.gpu.run(g, ["wcc"], source=8, output="array")
assert second.steps[0].value.tolist() == [0, 0, 0, 3, 3]
assert not eg.gpu.info().devices
assert not second.steps[0].devices
assert callable(eg.read_graphml)
assert callable(eg.closeness_centrality)
assert callable(eg.functions.centrality.closeness.single_source_bfs)
assert eg.parse_edgelist is parse_edgelist
"""
    env = os.environ.copy()
    env.update(
        CUDA_VISIBLE_DEVICES="",
        PYTHONPATH=os.pathsep.join(
            [str(Path(easygraph.__file__).resolve().parent.parent), *map(str, sys.path)]
        ),
    )
    result = subprocess.run(
        [sys.executable, "-B", "-c", script],
        cwd=tmp_path,
        env=env,
        text=True,
        capture_output=True,
        timeout=40,
    )
    assert not result.returncode, result.stdout + result.stderr
    assert not list(tmp_path.iterdir())


def test_wildcard_preserves_format_exports_and_identities():
    import easygraph as eg
    import easygraph.readwrite as readers

    expected = {}
    for owner in (
        "edgelist",
        "gexf",
        "gml",
        "graphml",
        "graphviz",
        "json_graph",
        "pajek",
        "pickle",
        "ucinet",
    ):
        module = import_module("easygraph.readwrite." + owner)
        expected[owner] = module
        default = (name for name in vars(module) if not name.startswith("_"))
        for name in getattr(module, "__all__", default):
            expected[name] = getattr(module, name)
    exports = {}
    exec("from easygraph.readwrite import *", exports)
    assert [k for k in exports if not k.startswith("_")] == list(expected)
    assert set(expected).issubset(dir(readers))
    for name, value in expected.items():
        assert exports[name] is getattr(readers, name) is value
        if callable(value):
            assert getattr(eg, name) is value


def test_module_aliases_match_device_and_placement_types():
    from easygraph import gpu
    from easygraph.gpu import _cooperative
    from easygraph.gpu import _placement
    from easygraph.gpu import _prepared_graph

    assert "Device" in dir(_cooperative) and _cooperative.Device is gpu.Device
    assert _prepared_graph.PlacementHistory is _placement.PlacementHistory
