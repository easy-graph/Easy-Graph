"""CPU regressions for existing benchmark and native-session callers."""

import importlib.util
import sys

from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from easygraph import gpu
from easygraph.gpu import _native_run
from easygraph.gpu import _sequence
from easygraph.gpu._native import UnifiedNativeSession
from easygraph.gpu.io import write_partitioned_graph
from tests.gpu.test_dmaintain import Workers


def test_wcc_reference_is_resolved_next_to_the_driver(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[2]
    path = root / "scripts/gpu/icde_checks.py"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(sys.modules, "reference_answers", None)
    before = sys.path.copy()
    spec = importlib.util.spec_from_file_location("standalone_checks", path)
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    row = np.array([0, 0, 1, 1])
    col, weights = np.array([0]), np.array([1])
    assert driver.validate("wcc", [0, 0, 2], row, col, weights, 0) == 2
    with pytest.raises(ValueError, match="minimum vertex"):
        driver.validate("wcc", [0, 0, 0], row, col, weights, 0)
    assert sys.path == before


@pytest.mark.parametrize(
    "group, expected", [(frozenset({0, 2}), (0, 2)), ((2, 0), (2, 0))]
)
def test_native_group_has_a_stable_order(group, expected):
    steps = ((1.0, ((group, 1.0),)),)
    assert _native_run._common(steps) == expected


def test_old_and_current_device_groups_intersect_before_ties_are_broken():
    older = (1.0, ((frozenset({2}), 1.0), (frozenset({0}), 1.0)))
    newer = (1.0, (((2,), 1.0), ((0,), 1.0)))
    assert _native_run._common((older, newer)) == (0,)
    assert _native_run._common((newer, older)) == (0,)


def test_duplicate_group_preserves_the_faster_plan_in_either_order():
    group = ((0, 2), 4.0)
    older = (frozenset({2, 0}), 1.0)
    other = ((2, 0), 2.0)
    for plans in ((older, group, other), (group, other, older)):
        assert _native_run._common(((1, plans),), max_slowdown=0) == (0, 2)


def test_original_query_signature_keeps_committed_weights_separate(
    tmp_path, monkeypatch
):
    path = write_partitioned_graph(
        3, [(0, 1), (1, 2)], tmp_path / "input", graph_id="A", weights=[2, 1]
    )
    original = UnifiedNativeSession.query

    def query(self, graph_id, algorithm, parameters=None):
        return original(self, graph_id, algorithm, parameters)

    monkeypatch.setattr(UnifiedNativeSession, "query", query)
    with gpu.Session.native({"a": path}, cpp=Workers(), budgets={0: 64}) as session:
        first = session.query("a", "sssp", {"source": 0})
        session.commit_weights("a", "b", [(0, 0, 7)], tmp_path / "output")
        assert session.query("b", "sssp", {"source": 0}).values[2] == 8
        assert session.query("a", "sssp", {"source": 0}).values[2] == 3
        # An old backend must fail explicitly if the caller needs the version.
        with pytest.raises(TypeError, match="logical"):
            _sequence.planned_query(
                session, "b", "sssp", {"source": 0}, version=("A", "b")
            )
    np.testing.assert_array_equal(first.values, [0, 2, 3])


def test_only_mutable_graph_passes_a_logical_version(monkeypatch):
    cpp = pytest.importorskip("cpp_easygraph")
    if not hasattr(cpp, "cpp_egmgpu_prepare_csr"):
        pytest.skip("requires native host preparation")
    session = SimpleNamespace(
        inventory=lambda: {"managed_resident_bytes": 0, "per_device": []},
        commit_weights=lambda *a, **kw: {},
        drop_snapshot=lambda name: None,
    )
    monkeypatch.setattr(gpu.Session, "native", lambda *a, **kw: nullcontext(session))
    seen = []

    def query(owner, handle, method, args, future, **options):
        seen.append((handle, method, options))
        resource = dict(
            after_retention={"managed_resident_bytes": 0},
            history_stats={"declared_lookahead": len(list(future))},
            actions=[],
            new_input_bytes=0,
            reused_input_bytes=0,
        )
        return SimpleNamespace(
            values=np.array([0.0, 1.0]),
            backend_metrics={"resource_management": resource},
        )

    monkeypatch.setattr(_sequence, "planned_query", query)
    graphs = [gpu.from_csr([0, 1, 1], [1], [2]) for _ in range(2)]
    gpu.run(
        graphs,
        "w2",
        cycles=1,
        source=0,
        devices=(0,),
        backend="native",
        updates=[[(0, 1, 7)]],
        retention="planned",
        output="array",
    )
    updated = {"version": ("graph-0", "version-1")}
    assert seen == [
        ("graph-0-edges", "bfs", {"version": ("graph-0", "graph-0")}),
        ("version-1", "sssp", updated),
        ("graph-1", "bfs", {}),
        ("version-1", "sssp", updated),
    ]
