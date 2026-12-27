"""Bounded, explicit scheduling hints for multi-graph native queries."""

from collections import deque

from ._controller import HISTORY_WINDOW
from ._controller import StateSwitchController


def sequence(session, jobs, lookahead):
    """Return a lazy iterator. Reading a task never runs its query."""
    if type(lookahead) is not int or not 0 <= lookahead <= HISTORY_WINDOW:
        raise ValueError(
            f"lookahead must be an integer from 0 through {HISTORY_WINDOW}"
        )
    if isinstance(jobs, (str, bytes)):
        raise TypeError("Expected (graph, operation[, parameters]) jobs")
    controller = getattr(session._backend, "controller", None)
    if not (
        lookahead
        and isinstance(controller, StateSwitchController)
        and controller.policy == "closure"
        and controller.budgets is not None
    ):
        controller = None
    return _execute(session, iter(jobs), controller, lookahead if controller else 0)


def _future_key(session, controller, graph, method):
    meta = session._backend.metadata[graph]
    return controller.future_key(meta["id"], meta.get("generation", 0), method)


def _execute_bound(session, controller, request, upcoming, logical=None):
    """Install hints only while the current query owns the session lock."""
    previous = controller._upcoming
    controller._upcoming = tuple(upcoming)
    try:
        if logical is not None:
            return session.execute(request, _logical=logical)
        return session.execute(request)
    finally:
        controller._upcoming = previous


def planned_query(session, graph, method, args, future=None, *, version=None):
    """Bind an optional logical version and only already known eviction hints.

    A BFS view may span many weight snapshots. History must distinguish
    those requests even though releasing the view affects all of them.
    """
    with session._lock:
        controller = session._backend.controller
        if not isinstance(controller, StateSwitchController):
            return session.query(graph, method, args)
        if controller.policy != "closure" or controller.budgets is None:
            future = None
        if future is None and version is None:
            return session.query(graph, method, args)
        logical = None
        if version is not None:
            name, snapshot = version
            logical = (name, session._backend.snapshot_hashes[snapshot])
        request = session.request(graph, method, args)
        upcoming = (
            _future_key(session, controller, gid, op) for gid, op in future or ()
        )
        return _execute_bound(session, controller, request, upcoming, logical)


def _execute(session, jobs, controller, count):
    # Retain just the next requests, never an array of past results. A
    # suspended iterator holds neither the session lock nor a device lease.
    pending = deque()
    exhausted = False
    while True:
        while not exhausted and len(pending) <= count:
            try:
                job = next(jobs)
            except StopIteration:
                exhausted = True
                break
            if not isinstance(job, (tuple, list)) or len(job) not in (2, 3):
                raise TypeError("Expected (graph, operation[, parameters])")
            with session._lock:
                req = session.request(*job)
                key = None
                if controller is not None:
                    key = _future_key(session, controller, req.graph_id, req.spec.name)
                pending.append((req, key))
        if not pending:
            return
        request, _ = pending.popleft()
        if controller is None:
            yield session.execute(request)
            continue
        with session._lock:
            result = _execute_bound(
                session, controller, request, (key for _, key in pending)
            )
        yield result
        del result
