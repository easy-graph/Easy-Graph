"""Version-bound streaming and declared next-use retention."""

from types import SimpleNamespace

import numpy as np
import pytest

from easygraph.gpu import Session
from easygraph.gpu import StaleRequestError
from easygraph.gpu._controller import StateSwitchController
from easygraph.gpu.contracts import GraphDescriptor
from easygraph.gpu.contracts import GraphVersion
from easygraph.gpu.contracts import NodeDomain


class Worker:
    session_id = "sequence"

    def __init__(self, policy="closure", budgets=True):
        self.controller = StateSwitchController(
            None, [0], budgets={0: 128} if budgets else None, policy=policy
        )
        self.metadata = {
            k: {"id": "tree", "generation": i} for i, k in enumerate("abc", 1)
        }
        self.log = []
        self.failure = False

    def describe(self, key):
        row = self.metadata[key]
        return GraphDescriptor(
            row["id"],
            key,
            "managed",
            GraphVersion(0, row["generation"], 0, 0, "checked"),
            NodeDomain.from_nodes(np.arange(3)),
            True,
            True,
            {},
        )

    def capability_descriptor(self):
        return SimpleNamespace(algorithms=("bfs", "sssp", "pr", "weighted_pr"))

    def query(self, key, op, kw):
        self.log.append((key, op, kw.copy(), self.controller._upcoming))
        if self.failure:
            raise RuntimeError("failed on purpose")
        values = np.arange(3)
        values.flags.writeable = False
        return SimpleNamespace(graph=self.describe(key), values=values)

    def close(self):
        pass


def calls():
    return [
        ("a", "sssp", {"source": 0}),
        ("b", "pr"),
        ("a", "bfs", {"source": 1}),
        ("c", "sssp", {"source": 2}),
    ]


@pytest.mark.parametrize("lookahead", [0, 1, 2, 32])
@pytest.mark.parametrize(
    "policy,budgets",
    [
        ("closure", True),
        ("closure", False),
        ("gdsf", True),
        ("closure_search", True),
        ("closure_refault", True),
    ],
)
def test_stream_bounded_and_isolated(lookahead, policy, budgets):
    w = Worker(policy, budgets)
    read = []

    def feed():
        for j in calls():
            read.append(j)
            yield j

    with Session(w, kind="test") as session:
        results = session.sequence(feed(), lookahead=lookahead)
        assert not read and not w.log
        count = lookahead if budgets and policy == "closure" else 0
        first = next(results)
        assert len(read) == min(1 + count, 4)
        assert not w.controller._upcoming
        session.query("b", "pr")
        assert w.log[1][-1] == ()
        last = list(results)
        record = w.log[:1] + w.log[2:]
        assert len(last) == 3 and len(record) == 4 and not w.controller._upcoming
        for i, (key, op, _, hints) in enumerate(record):
            assert calls()[i][:2] == (key, op)
            assert list(hints) == [
                w.controller.future_key("tree", w.metadata[j[0]]["generation"], j[1])
                for j in calls()[i + 1 : i + 1 + count]
            ]
        assert not np.shares_memory(first.values, last[1].values)
    np.testing.assert_array_equal(first.values, [0, 1, 2])


def test_stale_future_after_interleaved_update():
    w = Worker()
    with Session(w, kind="test") as session:
        stream = session.sequence(calls())
        next(stream)
        w.metadata["b"]["generation"] = 5
        with pytest.raises(StaleRequestError):
            next(stream)
        assert not w.controller._upcoming
        assert len(w.log) == 1


def test_stream_cleanup_after_failure_and_abandonment():
    w = Worker()
    with Session(w, kind="test") as session:
        stream = session.sequence(calls())
        next(stream)
        stream.close()
        assert not w.controller._upcoming
        w.failure = True
        with pytest.raises(RuntimeError, match="failed on purpose"):
            next(session.sequence(calls()))
        assert not w.controller._upcoming and len(w.log) == 2
        w.failure = False
        session.query("b", "pr")
        assert w.log[-1][-1] == ()


def test_bad_input_does_not_run_ahead():
    w = Worker()
    with Session(w, kind="test") as session:
        for x in (-1, 33, True, 1.2):
            with pytest.raises(ValueError):
                session.sequence(calls(), lookahead=x)
        for bad in ("ab", [("a",)], ["ab"], [None], [("a", "pr", {}, 0)]):
            with pytest.raises(TypeError):
                list(session.sequence(bad))
        with pytest.raises(NotImplementedError):
            list(session.sequence([("a", "pr"), ("a", "invalid")]))
        assert not w.log and not w.controller._upcoming


def test_next_use_respects_version_and_worker_compatibility():
    ctrl = Worker().controller
    ctrl._upcoming = (
        ctrl.future_key("tree", 2, "weighted_pr"),
        ctrl.future_key("tree", 1, "sssp"),
    )
    owners = {
        i: dict(owner_id=i, kind=kind, graph_id=key, generation=g, algorithm=op)
        for i, kind, key, g, op in (
            (0, "view", "tree", 2, "pr"),
            (1, "view", "tree", 1, "sssp"),
            (2, "view", "tree", 3, "pr"),
            (3, "workspace", "", 0, "pagerank"),
        )
    }
    choices = [
        dict(
            closure_owner_ids=group,
            owner_ids=group,
            demand_score=1.0,
            last_use=1,
            predicted_freed_bytes=2,
        )
        for group in ((0,), (1,), (2,), (3,), (2, 3))
    ]
    ordered = ctrl._planned_order(choices, owners)
    assert [x["next_use"] for x in ordered] == [None, 2, 1, 1, 1]
    assert ordered[0]["owner_ids"] == (2,)


def test_native_plan_respects_updates_cycles_and_physical_methods():
    from easygraph.gpu._native_run import _upcoming

    # A unit shortest path uses BFS storage. After a commit the weighted
    # route is bound to a new graph handle. Never use the old name for it.
    routes = [{"bfs": "a", "sssp": "b"}, {"bfs": "c"}]
    unit = (0, "sssp", {}, "bfs", {})
    path = (0, "sssp", {}, "sssp", {})
    scan = (1, "bfs", {}, "bfs", {})
    work = [unit, None, path, scan, path]
    assert list(_upcoming(work, 0, 2, routes)) == []
    assert list(_upcoming(work, 2, 2, routes)) == [
        ("c", "bfs"),
        ("b", "sssp"),
        ("a", "bfs"),
    ]
    assert list(_upcoming(work, 3, 1, routes)) == [("b", "sssp")]
    assert list(_upcoming(work, 4, 1, routes)) == []
    assert list(_upcoming([unit], 0, 10**12, routes)) == [("a", "bfs")] * 32


@pytest.mark.parametrize("budgets", [False, True])
def test_native_hints_match_streaming_and_restore_state(budgets):
    from easygraph.gpu._sequence import planned_query

    worker = Worker(budgets=budgets)
    with Session(worker, kind="test") as session:
        jobs = calls()
        list(session.sequence(jobs))
        reference = list(worker.log)
        worker.log.clear()
        for index, (key, method, *params) in enumerate(jobs):
            future = (j[:2] for j in jobs[index + 1 :])
            planned_query(session, key, method, params[0] if params else {}, future)
            assert worker.controller._upcoming == ()
        assert worker.log == reference
        worker.failure = True
        with pytest.raises(RuntimeError, match="failed on purpose"):
            planned_query(session, "a", "pr", {}, [("c", "bfs")])
        assert worker.controller._upcoming == ()
