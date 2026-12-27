"""A cold disk reader may overlap work but must leave placement to the caller."""

import importlib.util
import os
import subprocess
import sys
import textwrap

from types import SimpleNamespace

import numpy as np
import pytest


def test_early_probe_only_for_fixed_candidates(monkeypatch):
    from easygraph.gpu import _csr_files as files

    calls = []
    fake = SimpleNamespace(
        _compact_free_bytes=calls.append,
        _compact_pair_bytes=lambda *ids: calls.append(ids),
    )
    monkeypatch.setitem(sys.modules, "cpp_easygraph", fake)
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object())
    r, c, w = np.array([0, 1], "i4"), np.array([0], "i4"), np.ones(1, "u1")
    opt = {"devices": [1]}
    for d in (None, 1, "0", [True], [-1], [2**31], [], (1, 1), (1, 0, 2), iter([0])):
        files._warm_device({"devices": d}, r, c, None)
    for extra in (
        {"count": 1},
        {"output": "cupy"},
        {"backend": "python"},
        {"cache_bytes": 0},
        {"updates": []},
        {"retention": False},
        {"beta": 0},
    ):
        files._warm_device(dict(opt, **extra), r, c, w)
    for a, b, z in (
        (r[:1], c, w),
        (r, c[:0], None),
        (r.astype("i8"), c, w),
        (r, c.astype("i8"), w),
        (r, c, w.astype("f4")),
    ):
        files._warm_device(opt, a, b, z)
    assert not calls
    files._warm_device(opt, r, c, w)
    files._warm_device({"devices": (0,)}, r, c, None)
    files._warm_device({"devices": [1, 0]}, r, c, None)
    assert calls == [1, 0, (1, 0)]
    monkeypatch.setattr(importlib.util, "find_spec", lambda _: None)
    files._warm_device(opt, r, c, None)
    assert calls == [1, 0, (1, 0)]


@pytest.mark.parametrize("mode", ["one", "sync", "auto", "bad", "disabled", "failure"])
def test_file_loader_wakes_and_preserves_error(mode):
    # Exercise a real first import. The main test runner may already have loaded
    # CuPy or the Python implementation of an algorithm.
    code = """
        import sys, threading
        from easygraph.gpu import _csr_files as files, _discovery as discovery

        mode = sys.argv[1]
        main = threading.get_ident()
        seen = []
        files.cuda_devices_hidden = lambda: False
        files.is_gpu_suspended = lambda: False
        discovery._driver = lambda: object()

        def init(lib):
            assert main == threading.get_ident()
            seen.append("init")
            return None if mode == "failure" else lib

        def probe(*args):
            assert main == threading.get_ident()
            assert args[1:] == (1, 2, 3)
            seen.append("probe")

        def columns(*args):
            if mode == "bad":
                raise ValueError("broken file")
            return 1, 2, 3

        discovery._init = init
        files._warm_device = probe
        files.columns = columns
        if mode == "sync":
            discovery._start = lambda fn, name: fn()
        options = {"dry_run": mode == "disabled"}
        if mode != "auto":
            options["devices"] = [0]
        try:
            assert files.request("", "", None, "npy", options) == (1, 2, 3)
            assert mode != "bad"
        except ValueError as exc:
            assert mode == "bad" and str(exc) == "broken file"
        expected = [] if mode == "disabled" else ["init"]
        if mode in ("one", "sync"):
            expected.append("probe")
        assert seen == expected, (seen, expected)
    """
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OPENBLAS_NUM_THREADS="1")
    subprocess.run(
        [sys.executable, "-B", "-c", textwrap.dedent(code), mode],
        check=True,
        env=env,
        timeout=40,
    )


def test_raw_probe_checks_both_endpoints_and_joins_reader(tmp_path):
    code = """
        import sys,threading
        from pathlib import Path
        from easygraph.gpu import _csr_files as files, _discovery as discovery
        files.cuda_devices_hidden = lambda: False
        files.is_gpu_suspended = lambda: False
        discovery._driver = lambda: object()
        main = threading.get_ident()
        probed = threading.Event()
        read = files._read
        def read_after_probe(*args):
            assert threading.get_ident()!=main
            assert probed.wait(5), "raw loading and device probe did not overlap"
            return read(*args)
        def probe(ids):
            assert threading.get_ident()==main and ids==(1,0)
            probed.set()
        files._probe=probe
        files._read=read_after_probe
        where=Path(sys.argv[1])
        row,col=where/"row",where/"col"
        row.write_bytes(bytes(4)+bytes([1,0,0,0]))
        col.write_bytes(bytes(4))
        r,c,w=files.request(row,col,None,"raw",{"devices":[1,0]})
        assert probed.is_set() and r.tolist()==[0,1] and c.tolist()==[0] and w is None
        for data in [bytes(8),bytes(4),bytes(7),bytes([1,0,0,0])*2]:
            row.write_bytes(data)
            with row.open("rb") as f,col.open("rb") as g:
                rows=[(s,files._stamp(p.stat()))for s,p in ((f,row),(g,col))]
                assert not files._raw_eligible(rows)
                assert not f.tell()
    """
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OPENBLAS_NUM_THREADS="1")
    subprocess.run(
        [sys.executable, "-B", "-c", textwrap.dedent(code), str(tmp_path)],
        check=True,
        env=env,
        timeout=40,
    )


def test_cold_array_request_leaves_driver_on_its_calling_thread():
    code = """
        import os, sys, threading
        import numpy as np
        import easygraph as eg
        from easygraph.gpu import _csr_files as files, _discovery as discovery

        main = threading.get_ident()
        events = []
        def start(lib):
            assert threading.get_ident() == main
            events.append("start")
            return None

        discovery._driver = lambda: object()
        discovery._init = start
        devices = dict(devices=[0])
        files._prepare_array_runtime(devices)
        assert not events
        files.cuda_devices_hidden = lambda: False
        for skip in ({}, {"count": 1}, dict(devices, dry_run=True),
                     dict(devices, backend="native"), dict(devices, beta=0.5)):
            files._prepare_array_runtime(skip)
        assert not events
        suspension = files.is_gpu_suspended
        files.is_gpu_suspended = lambda: True
        files._prepare_array_runtime(devices)
        files.is_gpu_suspended = suspension
        assert not events
        files._prepare_array_runtime(devices)
        assert events == ["start"]
        assert not any(t.name == "EGGPU imports" for t in threading.enumerate())
        assert "cupy" not in sys.modules and "cpp_easygraph" not in sys.modules
        assert "easygraph.gpu._pipeline" in sys.modules
        files._prepare_array_runtime(devices)
        assert events == ["start"]
    """
    subprocess.run(
        [sys.executable, "-B", "-c", textwrap.dedent(code)],
        check=True,
        env=dict(os.environ, CUDA_VISIBLE_DEVICES="", OPENBLAS_NUM_THREADS="1"),
        timeout=40,
    )


@pytest.mark.parametrize("count", [None, 2])
def test_first_automatic_csr_overlaps_only_imports(count):
    code = """
        import sys, threading
        import numpy as np
        from easygraph.gpu import _csr_files as files, _discovery as discovery
        from easygraph.gpu._upload import run_csr

        caller = threading.get_ident()
        began = threading.Event()
        imports = threading.Event()
        def driver(lib):
            assert threading.get_ident() == caller
            began.set()
            assert imports.wait(20)
        class StopBeforeDispatch(Exception):
            pass
        original = files._preload_placement
        def prefetch():
            assert threading.get_ident() != caller
            assert began.wait(20)
            original()
            imports.set()
            raise StopBeforeDispatch()

        discovery._driver = lambda: object()
        discovery._init = driver
        files._preload_placement = prefetch
        options = {"count": int(sys.argv[1])} if sys.argv[1] != "None" else {}
        files._prepare_array_runtime(options, automatic=True)
        assert not began.is_set()
        files.cuda_devices_hidden = lambda: False
        files._prepare_array_runtime(dict(options, dry_run=True), automatic=True)
        assert not began.is_set()
        try:
            run_csr(np.array([0, 1, 1], "i4"), np.array([1], "i4"),
                    ["bfs"], source=0, **options)
        except StopBeforeDispatch:
            pass
        else:
            raise AssertionError("lost a prefetch error")
        assert began.is_set() and imports.is_set()
        assert "cpp_easygraph" not in sys.modules and "cupy" not in sys.modules
        assert "easygraph.gpu._planner" in sys.modules
        assert not any(t.name == "EGGPU imports" for t in threading.enumerate())
    """
    subprocess.run(
        [sys.executable, "-B", "-c", textwrap.dedent(code), str(count)],
        env=dict(os.environ, CUDA_VISIBLE_DEVICES="", OPENBLAS_NUM_THREADS="1"),
        check=True,
        timeout=50,
    )


def test_cpu_graph_can_preview_then_run_without_cuda_workflow():
    # Once the graph owns its input, unrelated adapters need not be installed
    # in the cold process. A subsequent direct request still validates columns.
    code = """
        import sys
        import numpy as np
        from easygraph import gpu

        row = np.array([0, 1, 2, 2, 2], np.int32)
        col = np.array([1, 2], np.int32)
        graph = gpu.from_csr(row, col, directed=True)
        paths = ["bfs", "sssp"]
        def check(run):
            assert not any(s.devices for s in run.steps)
            np.testing.assert_array_equal(run.steps[0].value, [0, 1, 2, -1])
            np.testing.assert_array_equal(run.steps[1].value, [[0, 1, 2, np.inf]])

        assert len(graph.run(paths, source=0, dry_run=True).steps) == 2
        check(graph.run(paths, source=0))
        assert "easygraph.gpu._upload" not in sys.modules
        check(gpu.run_csr(row, col, paths, source=0))
        assert "easygraph.gpu._compact_workflow" not in sys.modules
        col[-1] = 4
        try:
            gpu.run_csr(row, col, paths, source=0)
        except ValueError:
            pass
        else:
            raise AssertionError("Out-of-bounds column was accepted")
    """
    subprocess.run(
        [sys.executable, "-B", "-c", textwrap.dedent(code)],
        check=True,
        env=dict(os.environ, CUDA_VISIBLE_DEVICES="", OPENBLAS_NUM_THREADS="1"),
        timeout=40,
    )
