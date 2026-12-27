"""CPU import isolation and retained legacy context behavior; no CUDA calls."""
import os
import subprocess
import sys

import pytest


PRELUDE = """
import sys, types, importlib.abc
def no_cuda(*args, **kwargs):
    raise AssertionError('CUDA invocation is forbidden in CPU import tests')
cp = types.ModuleType('cupy')
cp.RawModule = cp.RawKernel = no_cuda
sys.modules['cupy'] = cp
"""

BLOCK_LEGACY = """
class RejectLegacy(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in ('torch', 'sklearn', 'matplotlib', 'pandas') or fullname in (
            'easygraph.classes', 'easygraph.utils', 'easygraph.functions', 'easygraph._legacy_exports'):
            raise AssertionError('Unexpected legacy import: ' + fullname)
sys.meta_path.insert(0, RejectLegacy())
"""


def run(script, *, optimize=False):
    # Use pytest's import order and enable optimization only for the explicit -O test.
    paths = f"import sys\nsys.path[:] = {list(map(str, sys.path))!r}\n"
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            *(["-O"] if optimize else []),
            "-c",
            paths + PRELUDE + script,
        ],
        env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
        # -O may have to compile all dependencies from source on a cold runner.
        capture_output=True,
        text=True,
        timeout=90 if optimize else 30,
    )
    if result.returncode:
        raise AssertionError(result.stdout + result.stderr)


@pytest.mark.parametrize(
    "statement",
    [
        "from easygraph.gpu._arena.public_session_final import PublicExecutor",
        "from easygraph.gpu._arena.public_session_release import PublicExecutor",
        """
from easygraph.gpu._arena.input_hotpath import owned_csr_v6 as owned
from easygraph.gpu._arena.input_hotpath.confirm_candidate_v1 import ConfirmCandidateAdapter
class ReachedOwnedSession(Exception): pass
def stop_before_allocation(self, *args, **kwargs): raise ReachedOwnedSession
owned.OwnedCSRSession.__init__ = stop_before_allocation
try:
    ConfirmCandidateAdapter({}, budget_bytes=4096)
except ReachedOwnedSession:
    pass
else:
    raise AssertionError('The actual adapter must reach the owned session constructor')
""",
    ],
)
def test_actual_arena_construction_import_chain_avoids_legacy(statement):
    run(
        BLOCK_LEGACY
        + statement
        + """
import easygraph
assert not easygraph._legacy_loaded
assert not any(name in sys.modules for name in
    ('torch', 'sklearn', 'matplotlib', 'pandas', 'easygraph.classes', 'easygraph.utils'))
"""
    )


def test_legacy_context_still_installs_nested_dispatch_and_restores_originals():
    run(
        """
from easygraph.gpu._arena import public_session_final as public
from types import SimpleNamespace
utils = types.ModuleType('easygraph.utils')
backend = types.ModuleType('easygraph.utils.gpu_eggpu_backend')
originals = {}
for name in public._names:
    def original(graph, *args, _name=name, **kwargs): return ('original', _name)
    originals[name] = original
    setattr(backend, name, original)
utils.gpu_eggpu_backend = backend
sys.modules['easygraph.utils'] = utils
sys.modules['easygraph.utils.gpu_eggpu_backend'] = backend
closed = []
def make(label):
    session = public.EasyGraphSession.__new__(public.EasyGraphSession)
    session.closed = False
    session._context_token = None
    session.endpoint_unsubscribe, session.unsubscribe = [], []
    session.engine = SimpleNamespace(close=lambda: closed.append(label))
    for name in ('pending', 'tables', 'graphs', 'edge_positions', 'labels', 'index', 'names', 'endpoint_depth'):
        setattr(session, name, {})
    session.accepts = lambda *args: True
    session._dispatch = lambda graph, name, kwargs: (label, name)
    return session
a, b = make('outer'), make('inner')
with a:
    assert backend.pagerank(None) == ('outer', 'pagerank')
    with b:
        assert backend.pagerank(None) == ('inner', 'pagerank')
    assert backend.pagerank(None) == ('outer', 'pagerank')
assert closed == ['inner', 'outer']
assert public._users == 0 and public._active.get() is None
assert all(getattr(backend, name) is original for name, original in originals.items())
a.close()
assert closed == ['inner', 'outer']
"""
    )


def test_legacy_constructor_loads_observer_only_when_used():
    run(
        """
from easygraph.gpu._arena import public_session_final as public
from types import SimpleNamespace
classes = types.ModuleType('easygraph.classes')
classes.__path__ = []
tracking = types.ModuleType('easygraph.classes._state_tracking')
tracking.subscribe = lambda *args: None
sys.modules['easygraph.classes'] = classes
sys.modules['easygraph.classes._state_tracking'] = tracking
calls = []
def typed(inputs, *args, **kwargs):
    calls.append((inputs, args, kwargs))
    return SimpleNamespace(executor=object(), close=lambda: None)
public.TypedSession = typed
public.PublicExecutor = lambda executor: executor
session = public.EasyGraphSession({}, budget_bytes=4096)
assert calls[0][0] == [] and calls[0][1][0] == 4096
session.close()
assert session.closed
"""
    )


def test_owned_coo_without_optional_jit():
    run(
        BLOCK_LEGACY
        + """
import numpy as np
sys.modules["numba"] = None
from easygraph.gpu._arena.input_hotpath import fused_producer_v7 as fast
from easygraph.gpu._arena.input_hotpath.fused_producer_v8 import _produce
native = fast._native()
for compiled in [True, False]:
    if not compiled:
        fast._native = lambda: None
    for lower, offsets in [
        (-(1 << 63), [0, 1, 2, 3]),
        ((1 << 63) - 8, [0, 1, 4, 7]),
        (-123, [0, 7, 88, 129]),
    ]:
        nodes = np.array([lower + i for i in offsets], dtype=np.int64)
        edges = nodes[[[0, 1], [0, 2], [2, 3], [3, 0]]]
        weights = np.array([0., 2., 3., 5.])
        for dtype in [np.int64, ">i8", np.uint64] if lower > 0 else [np.int64, ">i8"]:
            for order in [np.arange(4), np.array([2, 1, 3, 0])]:
                n, a, w = nodes.copy(), edges[order].astype(dtype), weights[order]
                copy, taken, profile = _produce(n, a, w)
                if (compiled and hasattr(native, "_graph_ordered_rows")
                        and dtype == np.int64 and order[0] == 0 and offsets[-1] < 8):
                    assert profile["mapping"].startswith("fused_")
                    assert profile["dense_endpoint_temporary_bytes"] == 0
                n[:], a[:], w[:] = 0, 0, 1
                labels, row, col, cost = taken._consume()
                for value in [copy, labels, row, col, cost]:
                    assert not value.flags.writeable
                np.testing.assert_array_equal(labels, nodes)
                np.testing.assert_array_equal(row, [0, 2, 2, 3, 4])
                np.testing.assert_array_equal(col, [1, 2, 3, 0])
                np.testing.assert_array_equal(cost, weights)
                try:
                    taken._consume()
                except RuntimeError:
                    pass
                else:
                    raise AssertionError("Ownership transferred twice")
    labels = np.arange(-128, 128, dtype=np.int16)
    for dtype in [np.int8, np.int32]:
        arr = np.array([[-128, 127], [127, -128]], dtype=dtype)
        _, token, info = _produce(labels, arr, [0., 1.])
        np.testing.assert_array_equal(token._consume()[2], [255, 0])
        if compiled and hasattr(native, "_graph_ordered_rows") and dtype == np.int32:
            assert info["mapping"] == "fused_contiguous"
"""
    )


def test_owned_coo_rejects_malformed_pairs_even_under_python_optimization():
    run(
        """
import numpy as np
sys.modules["numba"] = None
from easygraph.gpu._arena.input_hotpath import fused_producer_v7 as fast
from easygraph.gpu._arena.input_hotpath.fused_producer_v8 import _produce
bad = [
    ([0, 1, 2], [[0, 1], [0, 1]], [1., 2.]),
    ([0, 2, 3], [[0, 1]], [1.]),
    ([0, 1], [[0, 2]], [1.]),
    ([0, 1], [[-1, 1]], [1.]),
    ([0, 1], [[0, 1]], [np.inf]),
    ([0, 1], [[0, 1]], [np.nan]),
    ([0, 1], [[0, 1]], [-1.]),
    ([0, 1], [[0, 1]], []),
    ([0, 0], [[0, 0]], [1.]),
    ([1, 0], [[0, 1]], [1.]),
    ([0, 1], np.array([[0, 2**63]], np.uint64), [1.]),
    ([-2**63, 2**63-1], [[0, 2**63-1]], [1.]),
]
for compiled in [True, False]:
    if not compiled:
        fast._native = lambda: None
    for data in bad:
        try:
            _produce(*data)
        except ValueError:
            continue
        raise RuntimeError("Invalid input accepted: %r" % (data,))
""",
        optimize=True,
    )
