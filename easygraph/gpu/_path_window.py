"""Bounded overlap of compact W2/W3 path transfers on different GPUs.

One caller issues all CUDA operations, in the specified order. Only complete
single-source traversals with dedicated host or device results can return a
private ticket. No partially filled array leaves this module.
"""

from dataclasses import replace
from time import perf_counter

import numpy as np


class PendingPath:
    def __init__(self, views, result, graph, start):
        import cupy as cp

        self.device, stream, self._row = result
        self.output_path = "device" if isinstance(self._row, cp.ndarray) else None
        self.graph = graph
        self.generation = graph._mutation_generation
        self.start = start
        self.slot = self.follower = None
        # Cache eviction or a later request must not release any kernel
        # operands or scratch until the last device read has completed.
        self._views = views
        with cp.cuda.Device(self.device):
            self.done = cp.cuda.Event(disable_timing=True)
            self.done.record(stream)

    def follow(self):
        return _PendingCosts(self)

    def wait(self, history):
        import cupy as cp

        with cp.cuda.Device(self.device):
            self.done.synchronize()
        stop = perf_counter()
        self._views = self.done = None
        row, self._row = self._row, None
        if self.slot is None:  # dispatch aborted before it could publish a step
            return
        if self.generation != self.graph._mutation_generation:
            raise RuntimeError("Graph changed during GPU execution")
        step = history[self.slot]
        value = None
        if step.value is self:
            if step.operation == "bfs":
                value = row.view(np.int32)
            else:
                value = row.astype(np.float64, copy=False)[None, :]
        elapsed = (stop - self.start) * 1000
        self.info["elapsed_ms"] = elapsed
        history[self.slot] = replace(step, value=value, elapsed_ms=elapsed)
        if self.follower is not None:
            follower, self.follower = self.follower, None
            follower.complete(history, row.view(np.int32))


class _PendingCosts(PendingPath):
    """A logical result behind an existing event. It owns no GPU operands."""

    def __init__(self, producer):
        self.producer = producer
        self.device = producer.device
        self.output_path = producer.output_path
        self.done = self._views = self._row = None
        self.slot = None

    def complete(self, history, hops):
        from ._unit_paths import _costs

        step = history[self.slot]
        start = perf_counter()
        value = None
        if step.value is self:
            if self.output_path == "device":
                from ._device_output import unit_costs

                costs = unit_costs(hops)
            else:
                costs = _costs(hops)
            value = costs[None, :]
        elapsed = (perf_counter() - start) * 1000
        self.info["elapsed_ms"] = elapsed
        history[self.slot] = replace(step, value=value, elapsed_ms=elapsed)


class PathWindow:
    """At most one outstanding row per device and per graph."""

    def __init__(self, history):
        self.history = history
        self.busy = {}
        self.count = self.peak = self.followers = 0
        self.expected = None

    def arm(self, graph, op):
        # Only the direct call made by the workflow may return a ticket.
        self.expected = graph, op

    def claim(self, graph, op):
        expected, self.expected = self.expected, None
        return expected is not None and graph is expected[0] and op == expected[1]

    def before(self, graph, selected):
        for d, row in tuple(self.busy.items()):
            if d in selected or row.graph is graph:
                self._finish(d)
        self.graph = graph
        self.start = perf_counter()

    def submit(self, views, result):
        if result[0] in self.busy:
            raise RuntimeError("Outstanding result on the selected device")
        row = PendingPath(views, result, self.graph, self.start)
        self.busy[row.device] = row
        self.count += 1
        self.peak = max(self.peak, len(self.busy))
        return row

    def bind(self, row, info, location=None):
        row.slot = len(self.history) - 1
        row.info = info
        if isinstance(row, _PendingCosts):
            producer = row.producer
            if (
                self.busy.get(row.device) is not producer
                or producer.follower is not None
            ):
                raise RuntimeError("Expected the outstanding BFS traversal")
            producer.follower, row.producer = row, None
            self.followers += 1

    def _finish(self, d):
        self.busy.pop(d).wait(self.history)

    def drain(self):
        first_error = None
        for d in tuple(self.busy):
            try:
                self._finish(d)
            except BaseException as error:
                if first_error is None:
                    first_error = error
        if first_error is not None:
            raise first_error
