"""Single-card adapter used by the owned-CSR executor."""
import numpy as np


def _update_rows(kind, rows):
    from easygraph.gpu._arena.round4_switch.journal import _integer
    from easygraph.gpu._arena.round4_switch.journal import _weight

    def endpoint(value):
        # A homogeneous array with fractional weights can have integral floats.
        if isinstance(value, (float, np.floating)) and value.is_integer():
            value = int(value)
        return _integer(value)

    for row in rows:
        try:
            src, dst, *values = row
        except (TypeError, ValueError) as error:
            raise ValueError("Each update requires two endpoints") from error
        if len(values) > 1:
            raise ValueError("Expected at most one edge weight")
        if kind == "set" and not values:
            raise ValueError("set requires two endpoints and an explicit weight")
        weight = None
        if values and kind != "delete":
            if isinstance(values[0], (complex, np.complexfloating)):
                raise ValueError("Real finite nonnegative weight required")
            weight = _weight(values[0])
        yield endpoint(src), endpoint(dst), weight


def _set_columns(rows):
    """Keep typed batches vectorized without promoting Python labels to floats."""
    if isinstance(rows, np.ndarray) and rows.dtype.kind in "iuf":
        if rows.ndim != 2 or rows.shape[1] != 3:
            raise ValueError("set requires two endpoints and an explicit weight")
        pairs = rows[:, :2]
        if pairs.dtype.kind == "f" and (
            not np.isfinite(pairs).all() or np.any(pairs != np.trunc(pairs))
        ):
            raise ValueError("Node labels must be integers")
        if pairs.dtype.kind != "i" and (
            int(pairs.min()) < -(1 << 63) or int(pairs.max()) >= 1 << 63
        ):
            raise ValueError("Node label exceeds int64")
        return pairs.astype(np.int64, copy=False), rows[:, 2]

    pairs = np.empty((len(rows), 2), np.int64)
    weights = np.empty(len(rows), np.float64)
    for i, (src, dst, weight) in enumerate(_update_rows("set", rows)):
        pairs[i, 0], pairs[i, 1], weights[i] = src, dst, weight
    return pairs, weights


class EGGPUAdapter:
    def __init__(self, data, *, candidate=False, budget_bytes=1024 << 20, **kwargs):
        from easygraph.gpu._arena.bulk_assign import assignment_session
        from easygraph.gpu._arena.connectivity import ConnectivityExecutor
        from easygraph.gpu._arena.connectivity import connectivity_session
        from easygraph.gpu._arena.public_session_release import PublicExecutor
        from easygraph.gpu._arena.replacement import ReplacementSession

        self.nodes = {k: v["nodes"] for k, v in data.items()}
        cls = connectivity_session(ReplacementSession)
        if candidate:
            cls = assignment_session(cls)
        self.candidate = candidate
        inputs = [
            dict(name=k, nodes=v["nodes"], edges=v["edges"], weights=v["weights"])
            for k, v in data.items()
        ]
        self.session = cls(
            inputs,
            budget_bytes,
            4 << 20,
            "ordinary",
            None,
            host_producer="shared",
            host_index_budget_bytes=0,
            change_budget_bytes=8 << 20,
        )
        core = PublicExecutor(self.session.executor.base)
        if candidate:
            from easygraph.gpu._arena.low_degree import LowDegreeExecutor

            core = LowDegreeExecutor(core)
        self.session.executor = ConnectivityExecutor(core)
        self.last = {}

    def query(self, gid, algorithm, parameters):
        function = "pr" if algorithm == "weighted_pr" else algorithm
        attr = "message_count" if algorithm in ("weighted_pr", "sssp") else None
        source = (
            int(np.searchsorted(self.nodes[gid], parameters["source"]))
            if algorithm in ("bfs", "sssp")
            else 0
        )
        self.session.executor.pr = (
            0.85,
            getattr(self, "pr_max_iter", 10000),
            getattr(self, "pr_tolerance_l1", 1e-6) / max(1, len(self.nodes[gid])),
        )
        value = self.session.query(gid, function, attr, source)
        self.last = dict(self.session.last)
        return value

    def update(self, gid, batch):
        from easygraph.gpu._arena.round4_switch.journal import Mutation

        if (
            self.candidate
            and not len(batch.get("delete", ()))
            and not len(batch.get("insert", ()))
        ):
            rows = batch.get("set", ())
            if not len(rows):
                return None
            return self.session.mutate_set_edges(gid, *_set_columns(rows))
        # Only the ordered journal checks insert against earlier edits in this batch.
        operations = [
            Mutation(kind, *row)
            for kind in ("delete", "set", "insert")
            for row in _update_rows(kind, batch.get(kind, ()))
        ]
        return self.session.mutate(gid, operations)

    def stats(self):
        return self.session.stats()

    def close(self):
        self.session.close()
        self.nodes.clear()
