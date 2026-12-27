"""Select from feasible subsets, then learn from actual graph calls."""

from collections import OrderedDict
from statistics import median

from . import _width_policy
from ._decision import recent
from ._decision import summarize


def _trial_bytes(profile, operation):
    # CSR, a possible transpose, row slices and the weight column. This
    # conservative bound covers retained topology, not transient scratch
    # (the planner checks the latter separately against device free bytes).
    if operation not in ("bc", "closeness", "scc"):
        return 0
    size = 12 * (profile.nodes + 1) + (10 + profile.weight_bytes) * profile.arcs
    return size if size <= 64 << 20 else 0


def _ready(inventory, active, devices):
    # Do not initialize a cold CUDA context for an opportunistic trial.
    warm = {
        d.id
        for d in inventory.devices
        if (d.id in active or d.context_active)
        and d.compute_processes in (0, 1)
        and d.free_bytes is not None
    }
    return all(d in warm for d in devices)


class PlacementHistory:
    """Keep cold observations separate, and never replay application requests."""

    def __init__(self):
        self.records = OrderedDict()
        self.detail = None
        self.reason = None
        self.requires_neighborhood = False

    def _record(self, operation, graph, params, devices, dense=False):
        precision = None
        if operation == "pr":
            from ._cooperative import _rank_precision

            precision = _rank_precision.get()
        sizing = params
        if operation == "lcc" and params.get("nodes") is not None:
            from ._planner import _sizing_params

            # A container vertex is one row, even if its length would overflow.
            sizing = _sizing_params(graph.original, operation, params)
            if sizing is not params:
                # Scalar labels can compare equal but have distinct saved tunings.
                # Do not cache a caller's object or its plan for the next request.
                return {"times": {}, "epoch": None}, sizing
        targets = sizing.get("nodes")
        if targets is None:
            targets = params.get("sources")
        try:
            count = graph.n if targets is None else len(targets)
        except TypeError:
            count = 1
        if targets is None or isinstance(targets, range):
            target_key = targets
        elif isinstance(targets, (tuple, list)) and count <= 256:
            target_key = tuple(targets)
        else:
            # Avoid retaining an unbounded vector of node labels. A different
            # set of the same size must not inherit a measured calibration.
            target_key = object()
        key = (
            operation,
            precision,
            dense,
            target_key,
            devices,
            params.get("weight"),
            count,
            params.get("source"),
            params.get("target"),
            params.get("alpha"),
            params.get("tol"),
            params.get("max_iter"),
            params.get("algorithm"),
            params.get("normalized"),
            params.get("endpoints"),
            params.get("ignore_nan"),
            params.get("metrics"),
        )
        entry = self.records.get(key)
        if entry is None:
            entry = self.records[key] = {"times": {}, "epoch": None}
            if len(self.records) > 32:
                self.records.popitem(last=False)
        else:
            self.records.move_to_end(key)
        return entry, sizing

    def choose(
        self,
        operation,
        graph,
        params,
        devices,
        *,
        inventory=None,
        count=None,
        active=(),
        dense=False,
        layout_calls=0,
        preload_weights=False,
        preferred=None,
        capture=False,
    ):
        self.detail = None
        self.reason = None
        self.requires_neighborhood = False
        max_slowdown = _width_policy.current.get()
        if inventory is None:
            # The CUDA runtime can still be usable when low-level telemetry is
            # unavailable. Explore prefixes on repeated, expensive requests.
            if count:
                return devices[:count], None
            if len(devices) <= 1 or graph.n < 4096:
                return devices[:1], None
            record, _ = self._record(operation, graph, params, devices, dense)
            samples = record["times"]
            timings = {}
            for width in range(1, len(devices) + 1):
                ids = devices[:width]
                # The original standalone history keyed prefix trials by
                # width. Only here does width uniquely identify the devices.
                if width in samples:
                    window = samples.setdefault(ids, [])
                    window.extend(samples.pop(width))
                    if len(window) > 6:
                        del window[1:-5]
                if len(samples.get(ids, ())) < 3:
                    return ids, samples
                timings[ids] = median(samples[ids][1:])
                if width == 1 and timings[ids] < 0.002:
                    break
            limit = (1 + max_slowdown) * min(timings.values())
            return (
                min((ids for ids in timings if timings[ids] <= limit), key=len),
                samples,
            )

        record, sizing = self._record(operation, graph, params, devices, dense)
        scope = count, layout_calls, preload_weights, capture, max_slowdown
        if record["epoch"] is not inventory or record.get("scope") != scope:
            from ._planner import _profile
            from ._planner import _rank
            from ._tuning import _lookup

            if graph.profile is None:
                graph.profile = _profile(graph.original, prepared=graph)
            plan = _rank(
                graph.profile,
                operation,
                sizing,
                inventory,
                count=count,
                allowed=devices,
                active=active,
                dense=dense,
                layout_calls=layout_calls,
                preload_weights=preload_weights,
                measured=_lookup(graph.original, operation, params, dense, inventory),
            )
            # Feasibility and score ratios depend on the current telemetry.
            # Recompute them once per snapshot, not on every tiny query.
            selected = plan.devices
            peers = ()
            alternative = None
            trial_bytes = 0
            if (
                not count
                and selected
                and len(devices) > 1
                and all(c.measured_ms is None for c in plan.candidates)
            ):
                best = next(c.score for c in plan.candidates if c.devices == selected)
                if len(selected) == 1 and operation in (
                    "bfs",
                    "sssp",
                    "dijkstra",
                    "bellman_ford",
                    "wcc",
                ):
                    peers = tuple(
                        c.devices[0]
                        for c in plan.candidates
                        if len(c.devices) == 1 and c.score <= best * 1.10
                    )
                # A second billion-edge layout can take seconds. Only consider
                # small replicas in continued, unplanned sessions. Measured
                # tune() choices, fixed counts and workflow layouts take priority.
                if (
                    graph.compact
                    and not layout_calls
                    and graph.storage.policy != "planned"
                ):
                    trial_bytes = _trial_bytes(graph.profile, operation)
                if not graph.compact or trial_bytes:
                    # The compact kernel model is usually close. Limit
                    # exploration to ambiguous choices to amortize the
                    # one-time cost of preparing a second device layout.
                    margin = 1.12 if trial_bytes else 1.6
                    alternative = next(
                        (
                            c.devices
                            for c in plan.candidates
                            if len(c.devices) != len(selected)
                            and c.score <= margin * best
                            and (
                                not trial_bytes
                                or set(c.devices).issubset(selected)
                                or set(selected).issubset(c.devices)
                            )
                        ),
                        None,
                    )
            record.update(
                epoch=inventory,
                scope=scope,
                trial_bytes=trial_bytes,
                selected=selected,
                peers=peers,
                alternative=alternative,
                reason=plan.reason,
                detail=summarize(plan) if capture else None,
                requires_neighborhood=getattr(plan, "requires_neighborhood", False),
            )
        self.detail = record["detail"]
        self.reason = record["reason"]
        self.requires_neighborhood = record["requires_neighborhood"]
        selected = record["selected"]
        peers = record["peers"]
        if preferred in peers:
            if capture:
                self.detail = {"plan_basis": "workflow"}
            self.reason = (
                "The workflow's graph layouts fit the planned per-device budgets"
            )
            return (preferred,), None
        if len(peers) > 1:
            selected = (graph.storage.prefer_forward(graph.key, peers),)
            if selected != record["selected"]:
                if capture:
                    self.detail = {"plan_basis": "reuse"}
                self.reason = (
                    "Chosen among similarly fast GPUs for graph reuse and available"
                    " cache"
                )
        alternative = record["alternative"]
        if alternative is None:
            return selected, None
        samples = record["times"]
        current = samples.get(selected, ())
        trial_bytes = record["trial_bytes"]
        required = 4 if trial_bytes else 3
        other = samples.get(alternative, ())
        if len(current) < required:
            return selected, samples
        if not other and median(current[1:]) < (0.00055 if trial_bytes else 0.001):
            return selected, samples
        # Explore at most one nearby width on subsequent real requests.
        if len(other) < required:
            if trial_bytes and (
                not _ready(inventory, active, alternative)
                or not graph.storage.fits(alternative, trial_bytes)
            ):
                return selected, samples
            if capture:
                self.detail = {"plan_basis": "trial"}
            self.reason = "Measuring a nearby GPU count on this request"
            return alternative, samples
        timings = {ids: median(samples[ids][1:]) for ids in (selected, alternative)}
        limit = (1 + max_slowdown) * min(timings.values())
        best = min((ids for ids in timings if timings[ids] <= limit), key=len)
        if trial_bytes:
            # Three warm observations usually suffice. If the losing
            # placement produced both a clearly faster sample and a
            # much slower sample, allow at most two more real requests.
            # Ignore the initial layout allocation and isolated slow tails.
            challenger = alternative if best == selected else selected
            window = samples[challenger][1:]
            if (
                len(window) < 5
                and min(window) < 0.95 * timings[best]
                and max(window) > 1.12 * min(window)
                and _ready(inventory, active, challenger)
                and graph.storage.fits(challenger, trial_bytes)
            ):
                if capture:
                    self.detail = {"plan_basis": "trial"}
                self.reason = "Checking variable GPU timings on this request"
                return challenger, samples
        if capture:
            self.detail = recent(timings, best)
        self.reason = f"Recent median on this placement {1000 * timings[best]:.3f} ms"
        return best, samples

    @staticmethod
    def observe(samples, placement, seconds):
        if samples is not None:
            window = samples.setdefault(placement, [])
            window.append(seconds)
            if len(window) > 6:
                del window[1]
