"""Exercise graph construction and utility exports in fresh interpreters."""

import subprocess
import sys


def test_utility_exports_after_graph_construction():
    subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            """
import easygraph as eg
import sys
G = eg.Graph()
G.add_edge("u", "v")
assert G.has_edge("v", "u")
later = ("download", "logging", "mapped_queue", "convert_to_matrix")
assert not any("easygraph.utils." + m in sys.modules for m in later)
from easygraph.classes.operation import to_numpy_array
from easygraph.utils.convert_to_matrix import to_numpy_array as direct
assert to_numpy_array is direct
import easygraph.utils as tools
assert tools.to_numpy_array is direct
assert "to_numpy_array" in dir(tools)
public = {}
exec("from easygraph.utils import *", public)
assert public["to_numpy_array"] is direct
for name in later:
    assert public[name] is sys.modules["easygraph.utils." + name]
for name in ("EasyGraphError", "hybrid", "pairwise", "sparse_dropout", "MappedQueue"):
    assert public[name] is getattr(tools, name)
assert not hasattr(tools, "_not_exported")
from importlib import import_module

for path in ("classes.operation", "functions.path.path"):
    inherited = import_module("easygraph." + path)
    assert inherited.to_numpy_array is direct
    assert not hasattr(inherited, "gpu_runtime")
""",
        ],
        check=True,
    )
