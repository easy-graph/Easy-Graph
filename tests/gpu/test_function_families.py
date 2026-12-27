"""Public dispatch must retain the callable registered by graph programs."""

import os
import subprocess
import sys
import textwrap

from pathlib import Path

import easygraph


def test_lazy_families_keep_direct_callables_through_wildcard_import():
    program = """
        import sys
        from concurrent.futures import ThreadPoolExecutor

        import easygraph as eg
        from easygraph import bfs
        from easygraph._gpu_operators import DIRECT_PUBLIC_FUNCTIONS

        g = eg.Graph()
        g.add_edge("a", "b")
        assert bfs(g, "a") == {"a": 0, "b": 1}
        assert "easygraph.functions.structural_holes" not in sys.modules
        assert "easygraph.functions.centrality" not in sys.modules
        assert "easygraph._legacy_exports" not in sys.modules

        names = [name for _, name in DIRECT_PUBLIC_FUNCTIONS]
        names += ["weakly_connected_components", "path_graph", "is_isolate"]
        with ThreadPoolExecutor(5) as pool:
            values = list(pool.map(lambda name: getattr(eg, name), names * 2))
        assert all(a is b for a, b in zip(values, values[len(names):]))
        assert eg.bfs is bfs
        assert not eg.is_isolate(g, "a")
        assert "easygraph._legacy_exports" not in sys.modules

        # A scheduler may still hold the same keys after a notebook uses *.
        from easygraph import *
        assert eg.bfs is bfs
        for name, fn in zip(names, values):
            assert getattr(eg, name) is fn, name
        assert eg.bfs(eg.path_graph(3), 0) == {0: 0, 1: 1, 2: 2}
    """
    root = Path(easygraph.__file__).resolve().parents[1]
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        PYTHONPATH=os.pathsep.join([str(root), *map(str, sys.path)]),
    )
    result = subprocess.run(
        [sys.executable, "-B", "-c", textwrap.dedent(program)],
        env=env,
        check=False,
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
