"""Weak mutation observers for optional graph-analysis sessions.

Observers live outside graph instances so graph copying/serialization retains
its existing contract. The generation identifies one committed mutation. An
attribute notification refines the generic notification for that generation.
"""

from weakref import WeakKeyDictionary
from weakref import WeakMethod
from weakref import ref


_observers = WeakKeyDictionary()


class EdgeChanges(dict):
    """Map columns to changed dictionary IDs, or None for a full column."""


class _GroupListener(WeakMethod):
    """An observer that accepts EdgeChanges in addition to single records."""


def group_limit(graph):
    """Largest sparse patch needed by any active view, or None for per-edge delivery."""
    limit = 0
    for listener in tuple(_observers.get(graph, ())):
        if type(listener) is not _GroupListener:
            return None
        bound = listener.limit()
        if bound is not None:
            limit = max(limit, bound())
    return limit


def subscribe(graph, callback, *, group_limit=None):
    listeners = _observers.setdefault(graph, set())
    reference = WeakMethod if getattr(callback, "__self__", None) is not None else ref
    if group_limit is not None and reference is WeakMethod:
        reference = _GroupListener
    weak_callback = reference(callback, listeners.discard)
    if reference is _GroupListener:
        weak_callback.limit = WeakMethod(group_limit)
    listeners.add(weak_callback)

    def unsubscribe():
        listeners = _observers.get(graph)
        if listeners is not None:
            listeners.discard(weak_callback)
            if not listeners:
                _observers.pop(graph, None)

    return unsubscribe


def observed(graph):
    """True when a view is tracking mutations on this graph."""
    return bool(_observers and _observers.get(graph))


def notify(graph, edge_data=None, keys=None):
    if not _observers:
        return
    listeners = _observers.get(graph)
    if not listeners:
        return
    for weak_callback in tuple(listeners):
        callback = weak_callback()
        if callback is None:
            listeners.discard(weak_callback)
        else:
            callback(
                graph,
                graph._mutation_generation,
                edge_data,
                None if keys is None else frozenset(keys),
            )
