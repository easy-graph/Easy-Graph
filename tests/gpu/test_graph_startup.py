"""Ensure a first owned-CSR call never changes the caller's CUDA device."""
import os
import subprocess
import sys
import textwrap

import pytest


@pytest.mark.parametrize("auto", [False, True])
def test_owned_csr_imports_overlap_only_once(auto):
    code = """
        import os, sys, threading
        import numpy as np
        import importlib.util
        import cpp_easygraph as cpp
        import easygraph as eg

        n = 1 << 18
        if not hasattr(cpp, "_CompactWorkflow"):
            cpp._CompactWorkflow = object
        owner = threading.get_ident()
        from easygraph.gpu import _csr_files as files, _discovery as discovery
        ready, started = threading.Event(), threading.Event()
        auto = sys.argv[1] == "1"
        used = []

        class StopBeforeDispatch(Exception):
            pass

        def driver(lib):
            assert threading.get_ident() == owner
            started.set()
            assert ready.wait(12)
            raise StopBeforeDispatch()

        start = discovery._start
        def worker(fn, name):
            def check():
                try:
                    assert threading.get_ident() != owner
                    assert started.wait(12)
                    fn()
                finally:
                    ready.set()
            return start(check, name)

        discovery._start = worker
        discovery._driver = lambda: used.append(1) or object()
        discovery._init = driver
        original = importlib.util.find_spec
        importlib.util.find_spec = lambda name, *a, **kw: (
            object() if name == "cupy" else original(name, *a, **kw)
        )
        args = {} if auto else {"devices": [0]}
        graph = eg.gpu.from_csr(np.arange(n+1, dtype="i4"), np.arange(n, dtype="i4"))
        assert not used
        files._prepare_graph_runtime(args)
        assert not used
        files.cuda_devices_hidden = lambda: False
        for opts in (dict(dry_run=True), dict(backend="native"), dict(snapshot={}),
                     dict(devices=[0, 0]), dict(count=0), dict(devices=[-1]),
                     dict(backend="python"), dict(output="cupy")):
            files._prepare_graph_runtime(opts)
        assert not used and "easygraph.gpu._pipeline" not in sys.modules
        try:
            graph.run("bfs", source=0, **args)
        except StopBeforeDispatch:
            pass
        else:
            raise AssertionError("Did not reach driver initialization")
        assert used == [1] and ready.is_set()
        assert "easygraph.gpu._pipeline" in sys.modules and "cupy" not in sys.modules
        assert ("easygraph.gpu._planner" in sys.modules) == auto
        files._prepare_graph_runtime(args)
        assert used == [1]
        assert not any(t.name == "EGGPU imports" for t in threading.enumerate())
    """
    pytest.importorskip("cpp_easygraph")
    subprocess.run(
        [sys.executable, "-B", "-c", textwrap.dedent(code), str(int(auto))],
        env=dict(os.environ, CUDA_VISIBLE_DEVICES="", OPENBLAS_NUM_THREADS="1"),
        check=True,
        timeout=40,
    )


def test_delayed_view_class_keeps_original_identity():
    from easygraph.gpu._prepared_graph import DeviceViews
    from easygraph.gpu._retained_views import DeviceViews as actual

    assert DeviceViews is actual
