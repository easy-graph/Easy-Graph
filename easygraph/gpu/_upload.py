"""Direct CSR requests use the same compiler, scope and result types as run."""

import sys


def _snapshot_floor(graph, cost, plan):
    """Bound arena and conversion scratch. CUDA checks actual costs again."""
    if (
        cost is not None
        and len(graph) * 255 >= 2**31 - 1
        and any(k.get("weighted") for _, k in plan)
    ):
        bounds = getattr(graph, "_range", None)
        maximum = int(bounds[1]) if bounds is not None else int(cost.max())
        if len(graph) * maximum >= 2**31 - 1:
            return None

    incoming = any(op == "pr" or (op == "kcore" and kw["directed"]) for op, kw in plan)
    input_bytes = graph._row.nbytes + graph._col.nbytes
    # Include tiled queues, visited masks and the bounded-distance spill.
    work = (56 if incoming else 28) * len(graph) + len(graph._col) // 8 + 1024
    if incoming and graph.is_directed():
        work += 5 * input_bytes
    if cost is not None:
        work += cost.nbytes
        n = len(graph)
        if (
            (1 << 18) <= n < (1 << 27)
            and n <= len(graph._col) <= 4 * n
            and not (
                incoming
                and getattr(
                    sys.modules.get("cpp_easygraph"),
                    "_compact_shared_path_scratch",
                    False,
                )
            )
        ):
            # Older runtimes reserve a separate queue for aligned rows.
            work += 9 * n
    # Keep at least 256 MiB and one eighth of available memory free.
    # free - floor(free / 8) >= need iff free > (need - 1) * 8 / 7.
    need = input_bytes + work
    return max(need + (256 << 20), (need - 1) * 8 // 7 + 1)


def _fits_snapshot(graph, cost, plan, free):
    minimum = _snapshot_floor(graph, cost, plan)
    return minimum is not None and free >= minimum


def _pair_factory(native, n, plan):
    # Paired PageRank streams bounded tiles. Older extensions only support
    # two full slots and graphs of up to four million vertices.
    pair = getattr(native, "_CompactPair", None)
    limit = (1 << 27) if hasattr(pair, "_rank_exchange") else (1 << 22)
    for op, _ in plan:
        if op == "kcore" or (op == "pr" and not 2 <= n <= limit):
            return None
    return pair


def _planned_pair(native, graph, cost, plan, devices):
    """Check cooperative launch and context headroom on both selected GPUs."""
    factory = _pair_factory(native, len(graph), plan)
    probe = getattr(native, "_compact_pair_bytes", None)
    if factory is None or probe is None:
        return None
    # Probe only after the planner found a shared idle pair, and both
    # inventory readings were large enough for the replicated layout.
    free = probe(*devices)
    if not free or not _fits_snapshot(graph, cost, plan, free):
        return None
    return factory


class _Upload:
    """Describe input for placement and compilation. Validate before execution."""

    _compact_csr = True
    _mutation_generation = 0

    def __init__(self, row, col, cost, directed, *, from_file=False):
        from ._compact import _RangeIndex

        self.nodes = range(len(row) - 1)
        self._index = _RangeIndex(len(self.nodes))
        self._row, self._col, self._weight = row, col, cost
        self._directed = bool(directed)
        self._from_file = from_file

    def __len__(self):
        return len(self.nodes)

    def __contains__(self, value):
        return value in self._index

    def is_directed(self):
        return self._directed

    def host(self, active=None, jobs=()):
        """Keep the normal graph when the one-pass CUDA path does not apply."""
        from ._compact import CSRGraph

        verify_for = None
        if (
            not self._directed
            and len(self._col) >= 1 << 23
            and active is not None
            and active.pool is None
            and active.budget is None
            and active.cache.per_device_limit is None
            and active.cache.policy == "demand"
            and "cupy" in sys.modules
            and jobs
            and all(
                job is not None
                and job[2] in ("bfs", "sssp", "dijkstra", "pr", "wcc", "kcore")
                for job in jobs
            )
        ):
            # The request will use these columns immediately. Keep weights
            # only for weighted paths. Forward rows can serve any operation.
            # Verification still checks every reverse weight in both cases.
            verify_for = next(
                (
                    op
                    for _, _, op, _, kw in jobs
                    if op in ("sssp", "dijkstra") and kw.get("weight") is not None
                ),
                (),
            )
        graph = CSRGraph.__new__(CSRGraph)
        graph._initialize(
            self._row,
            self._col,
            self._weight,
            self._directed,
            None,
            private=self._from_file,
            verify_for=verify_for,
        )
        return graph

    def _profile(self, native):
        """Use identical bounded observations for live and dry requests."""
        from ._planner import GraphProfile
        from ._planner import _sample_distance
        from ._planner import _sample_rows

        # Only offsets and a bounded sample enter planning. All accesses
        # to caller-owned columns here use Python/NumPy bounds checks.
        summary = getattr(native, "_graph_row_summary", None)
        if summary is None:
            return None
        n, m = len(self), len(self._col)
        if self._row[0] or self._row[-1] != m:
            raise ValueError("Invalid compact offsets")
        peak, squares, first = summary(self._row)
        if first < 0:
            raise ValueError("Invalid compact offsets")

        def neighbors(u):
            if u < 0 or u >= n:
                raise ValueError("CSR column out of range")
            return self._col[self._row[u] : self._row[u + 1]]

        far, diameter, sampled = _sample_distance(neighbors, first, 2048)
        _, second, used = _sample_distance(neighbors, far, 4096 - sampled)
        avg = m / n
        remote, sinks, light = _sample_rows(self, 4096, avg, None)
        # This transient estimate uses stored arcs for work and transfer.
        # An undirected self-loop occupies one slot. Only the fully checked
        # host graph exposes an exact count of undirected edges to callers.
        return GraphProfile(
            n,
            m if self._directed else (m + 1) // 2,
            m,
            self._directed,
            avg,
            peak,
            max(0, squares * n - m * m) ** 0.5 / m,
            peak / max(1, n - 1),
            max(diameter, second),
            sampled + used,
            int(self._weight is not None),
            remote,
            sinks,
            False,
            light,
            True,
        )

    def _placement(self, active, jobs, cycles, dense, native):
        """Use the normal device scoring before selecting a private snapshot."""
        from ._pipeline import _layout_calls
        from ._planner import _rank

        profile = self._profile(native)
        if profile is None:
            return (), ()
        choices = ()
        reasons = []
        calls = _layout_calls(jobs, cycles)
        for _, _, op, _, params in jobs:
            pick = _rank(
                profile,
                op,
                params,
                active.inventory,
                count=active.count,
                dense=dense,
                layout_calls=calls.get((id(self), op), 0),
                transient_csr=(
                    len(calls) == 1 and len(jobs) * cycles == calls.get((id(self), op))
                ),
            )
            if pick.count not in (1, 2) or (choices and pick.devices != choices):
                return (), ()
            choices = pick.devices
            reasons.append(pick.reason)
        return choices, reasons

    def _compiler(self, engine, active, jobs):
        """Check call shape and build features without creating a CUDA layout."""
        from ._compact_dispatch import eligible

        if not eligible(engine, active, allow_pair=True):
            return None
        from ._compact_workflow import _arguments

        plan = _arguments(self, jobs, None)
        if not plan:
            return None
        from ._prepared_graph import _native

        native = _native()
        build = getattr(native, "_compact_snapshot", None)
        usable = getattr(native, "_compact_cooperative", None)
        if any(op == "kcore" for op, _ in plan) and not hasattr(
            getattr(native, "_CompactWorkflow", None), "_core"
        ):
            return None
        if build is None or usable is None:
            return None
        return native, plan, build, usable

    def execution(self, engine, active, jobs, dense, cycles):
        compiler = self._compiler(engine, active, jobs)
        if compiler is None:
            return None
        from ._compact_workflow import _compact_choice
        from ._compact_workflow import _Execution

        native, plan, build, usable = compiler
        pair = len(active.requested or ()) == 2
        if pair:
            build = _pair_factory(native, len(self), plan)
            if build is None:
                return None
        choice = _compact_choice(
            engine,
            active,
            native,
            jobs,
            lambda: self._placement(active, jobs, cycles, dense, native),
        )
        if choice is None:
            return None
        devices, reasons, free = choice
        # Undirected inputs must prove symmetry even for unweighted queries.
        cost = (
            self._weight
            if not self._directed or any(k.get("weighted") for _, k in plan)
            else None
        )
        if not _fits_snapshot(self, cost, plan, free):
            return None
        if not pair and len(devices) == 2:
            build = _planned_pair(native, self, cost, plan, devices)
            if build is None:
                return None
            pair = True
        if not pair and not usable(devices[0]):
            return None
        return _Execution(
            0,
            engine,
            active,
            self,
            build,
            None,
            devices,
            plan,
            reasons,
            None,
            dense,
            jobs,
            upload=True,
        )


def run_csr(
    offsets,
    indices,
    sequence="w1",
    *,
    weights=None,
    directed=True,
    file_format=None,
    **options,
):
    """Run once from CSR columns, without keeping a separate input graph.

    Accepts the same sequence and options as from_csr(...).run(...).
    For example, run_csr(row, col, "bfs", source=0, devices=[0]).
    When every step selects the same GPU or the same eligible pair,
    a compiled CUDA build can copy contiguous int32 columns and optional
    uint8 costs directly to a private device snapshot. It checks bounds,
    order, uniqueness and, for undirected graphs, the reverse arcs and
    their weights before using the snapshot.
    Keep host buffers unchanged during the call. No raw array is retained.
    Other inputs and placements use normal graph construction and dispatch.

    For files, pass one local path per column and set file_format="npy"
    for NumPy arrays or "raw" for headerless little-endian int32 offsets,
    int32 indices and optional uint8 costs. Each file holds one vector.
    """
    if "max_slowdown" in options:
        # Opening a file may already prepare the CUDA runtime.
        from ._width_policy import validate

        options["max_slowdown"] = validate(options["max_slowdown"])
    if options.get("snapshot") is not None and options.get("dry_run") is not True:
        raise ValueError("snapshot requires dry_run=True")
    if file_format is not None:
        from ._csr_files import request

        offsets, indices, weights = request(
            offsets, indices, weights, file_format, options
        )

    import numpy as np

    options.setdefault("output", "array")
    if (
        isinstance(directed, (bool, np.bool_))
        and options.get("backend", "auto") == "auto"
        and options.get("snapshot") is None
        and options.get("beta") is None
        and options.get("cache_bytes") is None
        and options.get("retention") is None
        and options.get("updates") is None
        and options["output"] != "cupy"
        and all(
            type(x) in (np.ndarray, np.memmap)
            and x.ndim == 1
            and x.dtype == np.int32
            and x.flags.c_contiguous
            for x in (offsets, indices)
        )
        and 1 < len(offsets) <= (1 << 27) + 1
        and 0 < len(indices) <= 2**31 - 257
        and (
            weights is None
            or (
                type(weights) in (np.ndarray, np.memmap)
                and weights.ndim == 1
                and weights.dtype == np.uint8
                and weights.flags.c_contiguous
                and len(weights) == len(indices)
            )
        )
    ):
        if file_format is None and __package__ + "._pipeline" not in sys.modules:
            from ._csr_files import _prepare_array_runtime

            count = options.get("count")
            automatic = options.get("devices") is None and (
                count is None or (type(count) is int and 1 <= count <= 2)
            )
            _prepare_array_runtime(options, automatic=automatic)
        from ._pipeline import run

        request = _Upload(
            offsets, indices, weights, directed, from_file=file_format is not None
        )
        del offsets, indices, weights
        try:
            return run(request, sequence, **options)
        finally:
            # Profilers and exception tracebacks can keep completed frames.
            # An input may be a multi-gigabyte memory map. Drop our own
            # references even in those frames, independently of cyclic GC.
            request._row = request._col = request._weight = None
    from ._compact import CSRGraph

    make = CSRGraph._from_owned if file_format is not None else CSRGraph
    graph = make(offsets, indices, weights, directed=directed)
    del offsets, indices, weights
    return graph.run(sequence, **options)
