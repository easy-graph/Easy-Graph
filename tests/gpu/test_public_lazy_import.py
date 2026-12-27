"""Normal Python imports, without a replacement easygraph namespace."""

import os
import subprocess
import sys

import pytest


def run(script, *, timeout=30):
    # Ignore PYTHONOPTIMIZE and avoid -c putting the checkout before pytest's paths.
    script = f"import sys\nsys.path[:] = {list(map(str, sys.path))!r}\n" + script
    result = subprocess.run(
        [sys.executable, "-I", "-B", "-c", script],
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if result.returncode:
        raise AssertionError(result.stdout + result.stderr)


@pytest.mark.parametrize(
    "statement",
    [
        "from easygraph.gpu import Session",
        "from easygraph import gpu; Session = gpu.Session",
    ],
)
def test_session_import_defers_optional_application_modules(statement):
    run(
        statement
        + """
import sys, easygraph
assert Session.__module__ == 'easygraph.gpu.session'
assert not hasattr(easygraph, '__wrapped__')
assert not any(name in sys.modules for name in
               ('torch', 'sklearn', 'matplotlib', 'easygraph._legacy_exports'))
assert not easygraph._legacy_loaded
"""
    )


def test_direct_import_order_and_reference_stability():
    script = """
import sys
import easygraph as eg
from easygraph._direct_dispatch import direct_original, is_direct_public_function
from easygraph._gpu_operators import DIRECT_PUBLIC_FUNCTIONS

_graph = eg.path_graph(4)
import io
_reader = eg.read_weighted_edgelist
assert _reader(io.BytesIO(b"u v 2.5\\n"))["u"]["v"] == {"weight": 2.5}
assert eg.bfs(_graph, 0) == {0:0, 1:1, 2:2, 3:3}
entries = {name: getattr(eg,name) for op,name in DIRECT_PUBLIC_FUNCTIONS}
entries["weakly_connected_components"]=eg.weakly_connected_components
ordinary = {name: getattr(eg, name) for name in eg.functions._FAMILY}
assert all(map(callable, ordinary.values()))
assert set(eg.ego_graph(_graph, 1)) == {0, 1, 2}
assert eg.ego_betweenness(_graph, 1) == 1.0
assert not any(k in sys.modules for k in (
    'torch', 'sklearn', 'matplotlib', 'easygraph._legacy_exports',
    'easygraph.egmgpu', 'cupy', 'cpp_easygraph',
))
import warnings as _warnings
with _warnings.catch_warnings(record=True) as _caught:
    _warnings.simplefilter("always", UserWarning)
    from easygraph import *
    assert eg.single_source_bfs(_graph, "0") == {}
    _warnings.warn("application warning")
    _messages = [str(item.message) for item in _caught]
    assert any("Source node '0'" in msg for msg in _messages)
    assert "application warning" in _messages
from easygraph.classes.graph import GraphC
from easygraph.classes.directed_graph import DiGraphC
assert GraphC is eg.GraphC and DiGraphC is eg.DiGraphC
assert eg._legacy_loaded
assert "easygraph.functions.drawing._artists" not in sys.modules
assert _reader is eg.read_weighted_edgelist
for name, fn in ordinary.items():
    assert getattr(eg, name) is fn, name
for name, fn in entries.items():
    assert getattr(eg,name) is fn, name
    assert is_direct_public_function(fn)
    assert direct_original(fn) is getattr(eg.functions, name), name
assert eg.bfs(_graph,0)=={0:0,1:1,2:2,3:3}
"""
    run(script, timeout=60)


def test_inventory_startup_needs_no_array_runtime_and_lazy_exports_are_stable():
    script = """
import sys
from easygraph import gpu
assert gpu.info().count == 0
assert not {"numpy","scipy","cupy","torch"}.intersection(sys.modules)
assert {"info", "from_edgelist", "from_npz"}.issubset(gpu.__all__)
assert set(gpu.__all__).issubset(dir(gpu))
from easygraph.gpu import *
for name in gpu.__all__:
    assert globals()[name] is getattr(gpu, name)
"""
    run(script)
