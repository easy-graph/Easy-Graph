"""Run high-level sequences on a user-owned native host snapshot."""

from math import sqrt

from . import _lazy_exports
from ._native_options import _update_weight


__getattr__, __dir__ = _lazy_exports(globals(), {"PreparedInput": "._memory"})


class FrozenGraph:
    """Per-run cursor. Commits advance the cursor, never the supplied snapshot."""

    _eggpu_frozen = True

    def __init__(self, snapshot):
        from ._memory import PreparedInput

        if type(snapshot) is not PreparedInput:
            raise TypeError("Use one prepared input per graph in this sequence")
        if snapshot._summary is None:
            raise ValueError("Prepare the graph with eg.gpu.prepare before running it")
        self.snapshot = snapshot
        self._mutation_generation = 0

    def __len__(self):
        return len(self.snapshot.nodes)

    def __contains__(self, node):
        try:
            self.snapshot.index(node)
        except (KeyError, TypeError):
            return False
        return True

    def is_directed(self):
        return self.snapshot._native.directed

    def is_multigraph(self):
        return False

    @property
    def weighted(self):
        return self.snapshot._native.weighted

    def profile(self):
        from ._planner import GraphProfile

        native = self.snapshot._native
        n = native.vertex_count
        m = native.adjacency_count
        peak, squares = self.snapshot._summary
        # Only device-bound planning and memory estimates use this profile.
        # No sampled distances are available for a prepartitioned input.
        return GraphProfile(
            n,
            native.edge_count,
            m,
            native.directed,
            m / n if n else 0.0,
            peak,
            sqrt(max(0, n * squares - m * m)) / m if m else 0.0,
            peak / max(1, n - 1),
            0,
            0,
            weight_bytes=8 if self.weighted else 0,
        )

    def patch(self, batch):
        if not self.weighted:
            raise ValueError("Prepare a weighted graph to use changes")
        # The prepared CSR reader validates distinct numeric edges and finite
        # nonnegative costs in bulk. Check the workflow's stricter integer
        # bound before conversion. Keep the checked triples immutable.
        if (
            self.snapshot._index is None
            and type(batch) in (list, tuple)
            and len(batch) >= 128
        ):
            rows = tuple(batch)
            limit = (1 << 53) // max(1, len(self))
            if all(
                type(r) is tuple
                and len(r) == 3
                and type(r[0]) is int
                and type(r[1]) is int
                and (type(r[2]) is float or (type(r[2]) is int and 0 <= r[2] <= limit))
                for r in rows
            ):
                try:
                    return self.snapshot.updates(rows)
                except (KeyError, ValueError):
                    # Repeated edges are legal here. Preserve error ordering
                    # and last-write semantics in the general path below.
                    batch = rows
        # Match update_weights: last assignment wins, including reverse
        # orientations of a single undirected edge within one batch.
        updates = {}
        for u, v, w in batch:
            w = _update_weight(w, len(self))
            try:
                i, j = self.snapshot.index(u), self.snapshot.index(v)
            except (KeyError, TypeError):
                raise ValueError(f"Unknown edge: {(u, v)!r}") from None
            if j < i and not self.is_directed():
                i, j = j, i
            updates[i, j] = u, v, w
        try:
            return self.snapshot.updates(list(updates.values()))
        except KeyError:
            raise ValueError("Unknown edge in prepared graph") from None


def bind(inputs, partition):
    graphs = tuple(FrozenGraph(g) for g in inputs)
    first = inputs[0]
    if any(g.devices != first.devices for g in inputs[1:]):
        raise ValueError("Prepared inputs must use the same ordered devices")
    if any(g._partition != first._partition for g in inputs[1:]):
        raise ValueError("Prepared inputs use different partition policies")
    if partition != "vertices" and partition != first._partition:
        raise ValueError("A prepared layout cannot be repartitioned during a run")
    return graphs, first._partition
