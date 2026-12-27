"""Exercise first imports and the public graph calls in fresh interpreters."""

import os
import subprocess
import sys
import textwrap

from pathlib import Path

import pytest


def _fresh(tmp_path, program, *args):
    root = Path(__file__).resolve().parents[2]
    env = dict(
        os.environ,
        HOME=str(tmp_path),
        USERPROFILE=str(tmp_path),
        MPLCONFIGDIR=str(tmp_path / "mpl"),
        PYTHONPATH=os.pathsep.join([str(root), *map(str, sys.path)]),
        CUDA_VISIBLE_DEVICES="",
        EASYGRAPH_ENABLE_GPU="FALSE",
    )
    env.pop("PYTHONOPTIMIZE", None)
    result = subprocess.run(
        [sys.executable, "-B", "-c", textwrap.dedent(program), *args],
        env=env,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_matrix_and_exception_exports_without_torch(tmp_path):
    _fresh(
        tmp_path,
        """
        import sys
        from pathlib import Path
        import pytest

        assert Path.home().samefile(Path.cwd())
        sys.modules["torch"] = sys.modules["fastjsonschema"] = None
        import easygraph as eg
        import easygraph.exception as errors
        import easygraph.utils as tools

        assert eg.NodeNotFound is errors.NodeNotFound
        from easygraph import from_numpy_array
        import easygraph.utils.convert_to_matrix as matrix
        assert from_numpy_array is matrix.from_numpy_array
        for name in matrix.__all__:
            assert getattr(eg, name) is getattr(matrix, name)
        assert "easygraph.utils.download" not in sys.modules
        import numpy as np
        graph = eg.DiGraph(np.array([[0, 3, 0], [0, 0, 0], [0, 0, 0]]))
        assert list(graph) == [0, 1, 2]
        assert eg.to_numpy_array(graph, [2, 1, 0]).tolist() == [
            [0, 0, 0], [0, 0, 0], [0, 3, 0]
        ]
        assert "easygraph._legacy_exports" not in sys.modules
        assert "easygraph.datasets" not in sys.modules

        cycles = eg.cycle_ratio_centrality
        assert "easygraph._legacy_exports" not in sys.modules
        assert "NodeNotFound" in dir(eg)
        public, utilities = {}, {}
        exec("from easygraph import *", public)
        exec("from easygraph.utils import *", utilities)
        import easygraph.utils.exception as aliases
        assert public["easygraph"] is eg
        triangle = eg.Graph()
        triangle.add_edges([(0, 1), (1, 2), (2, 0)])
        assert public["cycle_ratio_centrality"] is cycles
        assert cycles(triangle) == dict.fromkeys(range(3), 3.0)
        assert list(eg.my_all_shortest_paths(triangle, 0, 2)) == [[0, 2]]
        rank = eg.centrality.pagerank(triangle)
        assert rank == pytest.approx(dict.fromkeys(range(3), 1 / 3))
        assert public["gpu"] is eg.gpu
        assert public["utils"] is eg.utils is tools
        assert public["exception"] is eg.exception is errors
        assert utilities["exception"] is tools.exception is aliases
        for name in errors.__all__:
            assert public[name] is getattr(errors, name)
        for name in aliases.__all__:
            assert utilities[name] is public[name]
        for name in matrix.__all__:
            assert utilities[name] is public[name] is getattr(matrix, name)
        with pytest.raises(aliases.EasyGraphNotImplemented) as exc:
            eg.weakly_connected_components(eg.Graph())
        assert isinstance(exc.value, errors.EasyGraphException)
        assert not {"Hypergraph", "fastjsonschema", "egmgpu"}.intersection(public)
        with pytest.raises(ImportError, match="requires PyTorch"):
            eg.Hypergraph
        assert "easygraph.egmgpu" not in sys.modules
        assert not (Path.home() / ".easygraph").exists()
        """,
    )


@pytest.mark.parametrize("order", ["direct", "star"])
def test_pickle_public_functions_and_spawn_worker(tmp_path, order):
    _fresh(
        tmp_path,
        """
        import inspect
        import multiprocessing
        import pickle
        import pytest
        import sys
        from concurrent.futures import ProcessPoolExecutor

        sys.modules["torch"] = None
        import easygraph as eg
        from easygraph._gpu_operators import DIRECT_PUBLIC_FUNCTIONS

        public = {}
        if sys.argv[1] == "star":
            exec("from easygraph import *", public)
        names = [name for _, name in DIRECT_PUBLIC_FUNCTIONS]
        names.append("weakly_connected_components")
        functions = {name: getattr(eg, name) for name in names}
        import easygraph._direct_dispatch as direct

        for name, fn in functions.items():
            original = getattr(eg.functions, name)
            assert fn is not original, name
            assert direct.is_direct_public_function(fn), name
            assert direct.direct_original(fn) is original, name
            assert fn.__name__ == name and fn.__doc__ == original.__doc__
            assert inspect.signature(fn) == inspect.signature(original)
            assert inspect.unwrap(fn) is inspect.unwrap(original)
            assert pickle.loads(pickle.dumps(fn)) is fn
        if not public:
            assert "easygraph._legacy_exports" not in sys.modules
            exec("from easygraph import *", public)
        assert all(public[name] is fn for name, fn in functions.items())
        g = eg.Graph()
        g.add_edge("a", 7)
        # Exercise placement through the reference obtained before the other
        # import style. Pickle identity alone also passes for unwrapped calls.
        entry = public if sys.argv[1] == "star" else functions
        for devices in ([0], (0, 1)):
            with eg.gpu.use(devices=devices):
                with pytest.raises(RuntimeError, match="CUDA_VISIBLE_DEVICES"):
                    entry["pagerank"](g)
                with pytest.raises(RuntimeError, match="CUDA_VISIBLE_DEVICES"):
                    entry["bfs"](g, "a")
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(1, mp_context=context) as pool:
            assert pool.submit(eg.bfs, g, "a").result(15) == {"a": 0, 7: 1}
            assert pool.submit(eg.pagerank, g).result(15) == {"a": 0.5, 7: 0.5}
        """,
        order,
    )


def test_first_reference_during_full_export_keeps_dispatch(tmp_path):
    _fresh(
        tmp_path,
        """
        import sys
        from concurrent.futures import ThreadPoolExecutor
        from threading import Barrier
        from unittest.mock import patch
        import pytest

        sys.modules["torch"] = None
        import easygraph as eg
        import easygraph._direct_dispatch as direct
        from easygraph import bfs

        rendezvous = Barrier(2, timeout=15)
        install = direct.install_direct_public_api
        def pause(namespace):
            rendezvous.wait()
            rendezvous.wait()
            return install(namespace)

        with patch.object(direct, "install_direct_public_api", pause):
            with ThreadPoolExecutor(1) as worker:
                listing = worker.submit(dir, eg)
                rendezvous.wait()
                rank = eg.pagerank
                rendezvous.wait()
                assert "pagerank" in listing.result(15)
        assert eg.bfs is bfs and eg.pagerank is rank
        assert "easygraph.egmgpu" not in sys.modules
        g = eg.Graph()
        g.add_edge("left", "right")
        with eg.gpu.use(devices=(0, 1)):
            with pytest.raises(RuntimeError, match="CUDA_VISIBLE_DEVICES"):
                rank(g)
        """,
    )


def test_calls_during_first_gpu_enable(tmp_path):
    _fresh(
        tmp_path,
        """
        import builtins
        from concurrent.futures import ThreadPoolExecutor
        from threading import Barrier
        from unittest.mock import patch

        import easygraph as eg
        from easygraph import bfs, pagerank

        g = eg.Graph()
        g.add_edge("left", "right")
        rendezvous = Barrier(2, timeout=15)
        dependencies = {"numpy", "_cooperative_cuda"}
        load = builtins.__import__
        def pause(name, globals=None, *args, **kwargs):
            if (
                name in dependencies and globals
                and globals.get("__name__") == "easygraph.gpu._cooperative"
            ):
                dependencies.remove(name)
                rendezvous.wait()
                rendezvous.wait()
            return load(name, globals, *args, **kwargs)

        with patch("builtins.__import__", pause), ThreadPoolExecutor(1) as worker:
            enabling = worker.submit(eg.gpu.enable)
            for _ in range(2):
                rendezvous.wait()
                try:
                    assert bfs(g, "left") == {"left": 0, "right": 1}
                    assert pagerank(g) == {"left": 0.5, "right": 0.5}
                finally:
                    rendezvous.wait()
            enabling.result(15)
        assert bfs(G=g, source="right") == {"right": 0, "left": 1}
        assert eg.gpu.last_execution()["operation"] == "bfs"
        assert pagerank(g) == {"left": 0.5, "right": 0.5}
        assert eg.gpu.last_execution()["operation"] == "pr"
        """,
    )


def test_cpu_bfs_after_full_import(tmp_path):
    _fresh(
        tmp_path,
        """
        import inspect
        import sys
        from unittest.mock import patch
        import pytest

        sys.modules["torch"] = None
        import easygraph as eg
        dir(eg)
        graph = eg.Graph()
        graph.add_node("alone")
        assert eg.bfs(graph, "alone") == {"alone": 0}
        with patch("inspect.signature", wraps=inspect.signature) as signature:
            for _ in range(10):
                assert eg.bfs(graph, "alone") == {"alone": 0}
            assert signature.call_count == 0
        with pytest.raises(TypeError):
            eg.bfs(graph, "alone", source="again")
        with pytest.warns(UserWarning, match="Source node") as caught:
            assert eg.bfs(graph, "missing") == {}
        assert len(caught) == 1
        """,
    )


def test_component_direction_on_compact_graphs(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")

    import numpy as np

    import easygraph as eg

    from easygraph.classes._csr_view import ReadOnlyCSR

    offsets = np.array([0, 1, 2, 2], dtype=np.int32)
    indices = np.array([1, 0], dtype=np.int32)
    undirected = eg.gpu.from_csr(offsets, indices, directed=False)
    bulk = ReadOnlyCSR()
    bulk._bind(offsets, indices, None, None, directed=False, ordered=True, loops=0)
    with eg.gpu.use():
        for graph in (eg.Graph(), undirected, bulk):
            for fn in (
                eg.weakly_connected_components,
                eg.strongly_connected_components,
            ):
                with pytest.raises(eg.EasyGraphNotImplemented, match="undirected"):
                    list(fn(G=graph))
    assert list(eg.connected_components(undirected)) == [{0, 1}, {2}]
    directed = eg.gpu.from_csr([0, 1, 3, 3, 3], [1, 0, 2])
    assert list(eg.weakly_connected_components(directed)) == [{0, 1, 2}, {3}]
    assert list(eg.strongly_connected_components(directed)) == [{0, 1}, {2}, {3}]
