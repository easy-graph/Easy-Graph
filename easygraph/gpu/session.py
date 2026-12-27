"""Version-bound atomic requests over the shared state-retention contract.

An operator request captures semantic input identity. Physical residency remains
the executor's responsibility. This prevents requests prepared before a mutable
graph update from silently reading the new version; native immutable snapshots
use the same check. Backend numerical contracts remain attached to each result.
"""
from __future__ import annotations

import hashlib
import json
import operator

from contextlib import nullcontext
from dataclasses import dataclass
from threading import RLock
from typing import Any

from easygraph._gpu_context import require_cuda_visibility


def _native_extension(cpp):
    # The public factory also accepts an already imported extension.
    # Reference executors used without a driver need no CUDA context.
    if cpp is None or getattr(cpp, "__name__", None) == "cpp_easygraph":
        require_cuda_visibility()
    if cpp is None:
        import cpp_easygraph as cpp
    return cpp


class StaleRequestError(RuntimeError):
    """The requested semantic snapshot changed before execution."""


@dataclass(frozen=True)
class OperatorSpec:
    name: str
    reads: tuple[str, ...]
    private_state: tuple[str, ...]
    completion: str = "complete owning host output before return"


OPERATORS = {
    "bfs": OperatorSpec("bfs", ("topology", "outgoing"), ("frontier", "distance")),
    "sssp": OperatorSpec(
        "sssp", ("topology", "outgoing", "weights"), ("frontier", "distance")
    ),
    "pr": OperatorSpec(
        "pr", ("topology", "incoming", "out_degree"), ("rank", "residual")
    ),
    "weighted_pr": OperatorSpec(
        "weighted_pr",
        ("topology", "incoming", "weights", "out_strength"),
        ("rank", "residual"),
    ),
    "wcc": OperatorSpec("wcc", ("topology", "undirected"), ("labels",)),
}


def _identity(graph):
    """Authoritative semantic identity, independent of lazy materialization.

    Arena journal commits advance logical_revision before dependent device
    arrays are refreshed. Native input is an immutable registered manifest or
    an internally constructed memory snapshot with a real content signature.
    Observational provenance and materialized generations are deliberately
    excluded: preparing a valid representation must preserve request identity.
    """
    value = {
        "graph_id": graph.graph_id,
        "scope": graph.identity_scope,
        "backend": graph.backend,
        "nodes": graph.node_domain.to_dict(),
        "directed": graph.directed,
        "weighted": graph.weighted,
    }
    if graph.backend == "managed":
        value["version"] = [
            graph.version.ref_generation,
            graph.version.logical_revision,
        ]
    elif graph.backend == "native":
        value["version"] = graph.version.ref_generation
        if graph.provenance.get("snapshot_storage") == "native_memory":
            snapshot = graph.provenance.get("snapshot_document_sha256")
            if (
                not isinstance(snapshot, str)
                or len(snapshot) != 64
                or any(c not in "0123456789abcdef" for c in snapshot)
            ):
                raise ValueError(
                    "Native memory snapshot requires its real document SHA-256"
                )
            value["native_memory_snapshot"] = snapshot
        else:
            value["manifest"] = graph.provenance["manifest_document_sha256"]
    else:
        raise ValueError("Unsupported semantic graph descriptor")
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


@dataclass(frozen=True)
class OperatorRequest:
    session_id: str
    graph_id: str
    snapshot_identity: str
    spec: OperatorSpec
    parameters: tuple[tuple[str, Any], ...]


class Session:
    """One owner for explicit graph operations and their lifetime checks.

    Public factories never choose a different backend on failure. Native uses
    partition manifests and per-device retained-state budgets. Arena uses owned
    COO inputs and a single backing-allocation budget. The distinct budget meanings
    are exposed by ``capabilities`` and ``inventory``.
    """

    def __init__(self, backend, *, kind):
        self._backend = backend
        self.kind = kind
        self._uses_cuda = kind == "arena" or (
            getattr(getattr(backend, "cpp", None), "__name__", None) == "cpp_easygraph"
        )
        self._lock = RLock()
        self.closed = False
        self.session_id = backend.session_id
        self.dispatch_plan = None
        self._snapshot_leases = set()

    @classmethod
    def create(
        cls,
        inputs,
        *,
        devices=(0,),
        state_model="static",
        algorithms=("bfs", "sssp", "wcc", "pr"),
        budget_bytes=None,
        input_format=None,
        **options,
    ):
        """Create the route selected by a fixed workload capability policy.

        Use ``plan_session`` to inspect the decision without importing CUDA.
        A single-device static/journal session takes a mapping of COO inputs
        (nodes, edges, weights) and requires ``budget_bytes`` for its backing
        arena. Snapshot sessions and multi-device static sessions take partition
        manifests; their optional per-device budget uses ``budgets`` in options.
        These budget meanings are intentionally not silently converted.

        ``input_format='csr'`` selects the existing owned-CSR admission on the
        same single-device arena. Each graph supplies sorted original ``nodes``,
        canonical ``offsets`` and destination-position ``indices``, plus optional
        nonnegative ``weights`` (unit weights when absent). Rows are explicit
        outgoing arcs; reciprocal graphs supply both orientations. All validation
        and owned copying happen during creation. Journal updates retain their
        existing directed-arc semantics.

        The selected backend is never changed after an error. This factory does
        not convert inputs or choose a different implementation for each graph.
        Fixed-backend scaling should use ``Session.native`` for every GPU count.
        """
        from ._dispatch import plan_session

        plan = plan_session(
            devices=devices,
            state_model=state_model,
            algorithms=algorithms,
            input_format=input_format,
        )
        if plan.backend == "arena":
            if budget_bytes is None:
                raise ValueError(
                    "The single-device arena requires explicit budget_bytes"
                )
            if plan.input_kind == "owned_csr":
                options["input_format"] = "csr"
            result = cls.arena(
                inputs, budget_bytes=budget_bytes, device=plan.devices[0], **options
            )
        else:
            if budget_bytes is not None:
                raise ValueError(
                    "Native retained-state budgets use per-device budgets, not"
                    " budget_bytes"
                )
            result = cls.native(inputs, devices=plan.devices, **options)
        result.dispatch_plan = plan
        return result

    @classmethod
    def _open_native(cls, backend, manifests, devices, cpp, options):
        from ._budgets import native_options

        options = native_options(manifests, options)
        owner = backend(_native_extension(cpp), manifests, devices=devices, **options)
        try:
            return cls(owner, kind="native")
        except BaseException:
            owner.close()
            raise

    @classmethod
    def native(cls, manifests, *, devices=(0,), cpp=None, **options):
        """Open an immutable graph registry with lazy, versioned weight commits.

        Updates use sparse exclusive writes or copy-on-write when eligible.
        Memory commits hash flat FP64 payloads by default. commit_digest="overlay"
        allows sparse updates to use the verified base SHA-256 and all active
        replacements. The per-partition digest_scheme records this encoding.
        File snapshots always use flat hashes.
        transfer_cache_bytes is an opt-in host byte limit per device worker
        for repeated uploads of bit-exact byte-encodable FP64 weight bases.
        Zero disables it. It cannot be combined with persistent_full.
        Both device storage and the original host graph remain FP64.
        Use route="persistent_full" for full uploads. With per-device budgets
        or beta, the default retention policy is "closure" (A-Retain).
        Use budget_inputs to supply one footprint per logical graph when
        multiple projections are registered. See gpu.retention_budgets.
        Native PageRank accepts tolerance_l1, max_iter and alpha (default 0.85).
        Defaults are a total L1 change below 1e-9 and at most 1000 steps.
        Optional nstart is a nonnegative score vector in the current node
        order. Request creation freezes and normalizes it. Even a converged
        start runs a new iteration and checks the current graph.
        The default output_mode="auto" adopts verified private buffers when
        supported. "owned" requires them and "legacy" runs the legacy route.
        """
        from ._dynamic import DynamicNativeSession

        options.setdefault("route", "lease_sparse")
        return cls._open_native(DynamicNativeSession, manifests, devices, cpp, options)

    @classmethod
    def native_static(
        cls,
        manifests,
        *,
        devices=(0,),
        cpp=None,
        sssp_encoding="u8_exact_u32_exact",
        sssp_delta_rule="fixed16",
        **options,
    ):
        """Create immutable native inputs with one explicit exact SSSP policy.

        Compact encoding accepts original FP64 integer weights in [0,255]
        only when (N-1)*maxW is strictly below the uint32 unreachable sentinel.
        All weights are certified during creation, before runtime startup.
        Invalid inputs raise; no silent casting, fallback, or graph-specific
        policy selection occurs. Public results remain independent readonly
        FP64 arrays. Choose ``sssp_encoding='f64'`` for the general FP64 domain.
        ``sssp_delta_rule='certified_bound_plus_one'`` explicitly uses B+1
        for each certified compact graph; it rejects B+1 < maxW. The default
        ``fixed16`` preserves the existing numerical scheduling policy.

        ``inventory_reporting='on_demand'`` retains all prepared state in an
        unbudgeted session and exports allocation details when the caller
        invokes ``inventory()``. The default ``per_query`` exports
        a fresh inventory after every query. Budgeted sessions retain that
        per-query accounting and retention behavior.

        This static factory has no dynamic commits, snapshot registration,
        retention requests, or readonly device lease capability. Existing
        ``Session.native`` retains its FP64 dynamic/lease execution contract.
        """
        from ._static_native import StaticNativeSession

        options.update(sssp_encoding=sssp_encoding, sssp_delta_rule=sssp_delta_rule)
        return cls._open_native(StaticNativeSession, manifests, devices, cpp, options)

    @classmethod
    def arena(
        cls,
        graphs,
        *,
        budget_bytes,
        device=0,
        pr_tolerance_l1=1e-6,
        pr_max_iter=10000,
        input_format="coo",
    ):
        """Create one bounded arena with an explicit PageRank stopping contract.

        ``pr_tolerance_l1`` bounds the sum of consecutive-iterate differences,
        not a per-vertex tolerance or an independently certified final residual.
        Defaults preserve the historical arena behavior.

        ``input_format='csr'`` accepts canonical outgoing CSR as documented by
        ``create``; it does not infer symmetry or add reverse arcs.
        """
        if input_format not in ("coo", "csr"):
            raise ValueError("Arena input_format must be coo or csr")
        if isinstance(device, bool):
            raise ValueError("device must be a nonnegative integer")
        device = operator.index(device)
        if device < 0:
            raise ValueError("device must be a nonnegative integer")
        require_cuda_visibility()
        import cupy as cp

        from ._core import CoreManagedSession

        with cp.cuda.Device(device):
            options = {"input_format": "csr"} if input_format == "csr" else {}
            backend = CoreManagedSession(
                graphs,
                budget_bytes=budget_bytes,
                pr_tolerance_l1=pr_tolerance_l1,
                pr_max_iter=pr_max_iter,
                **options,
            )
        result = cls(backend, kind="arena")
        result._device = device
        return result

    def _open(self):
        if self.closed:
            raise RuntimeError("Session closed")
        if self._uses_cuda:
            require_cuda_visibility()

    def _device_context(self, *, closing=False):
        # Always permit teardown of allocations made before a CPU-only mask.
        if not closing and self.kind == "arena":
            self._open()
        if self.kind == "arena":
            import cupy as cp

            return cp.cuda.Device(self._device)
        return nullcontext()

    def request(self, graph_id, algorithm, parameters=None):
        with self._lock:
            self._open()
            caps = self._backend.capability_descriptor()
            if algorithm not in caps.algorithms or algorithm not in OPERATORS:
                raise NotImplementedError(f"{self.kind} does not support {algorithm}")
            params = dict(parameters or {})
            if algorithm in ("bfs", "sssp"):
                from ._bridge import source_parameter

                params = {"source": source_parameter(params)}
            elif algorithm in ("pr", "weighted_pr") and self.kind == "native":
                from ._native_options import _rank_parameters

                n = len(self._backend.nodes[graph_id]) if "nstart" in params else None
                params = _rank_parameters(params, n)
            elif (
                algorithm == "wcc"
                and self.kind == "native"
                and params == {"projection": "weak"}
            ):
                pass
            elif params:
                raise ValueError("This backend exposes its fixed PR/WCC contract")
            return OperatorRequest(
                self.session_id,
                graph_id,
                _identity(self._backend.describe(graph_id)),
                OPERATORS[algorithm],
                tuple(sorted(params.items())),
            )

    def execute(self, request, *, _logical=None):
        with self._lock, self._device_context():
            self._open()
            if not isinstance(request, OperatorRequest):
                raise TypeError("execute expects an OperatorRequest")
            if request.session_id != self.session_id:
                raise ValueError("Request belongs to another session")
            if OPERATORS.get(request.spec.name) != request.spec:
                raise ValueError("Unknown operator dependency contract")
            if request.graph_id in getattr(self._backend, "_retired_names", ()):
                raise StaleRequestError("Snapshot was dropped after request creation")
            if (
                _identity(self._backend.describe(request.graph_id))
                != request.snapshot_identity
            ):
                raise StaleRequestError(
                    "Graph changed after request creation; create a new request"
                )
            options = {} if _logical is None else {"logical": _logical}
            result = self._backend.query(
                request.graph_id, request.spec.name, dict(request.parameters), **options
            )
            if (
                result.graph is None
                or _identity(result.graph) != request.snapshot_identity
            ):
                raise RuntimeError("Executor returned a different graph version")
            if result.values.flags.writeable or not result.values.flags.owndata:
                raise RuntimeError(
                    "Executor must return independent immutable host values"
                )
            return result

    def query(self, graph_id, algorithm, parameters=None):
        with self._lock:
            return self.execute(self.request(graph_id, algorithm, parameters))

    def sequence(self, jobs, *, lookahead=32):
        """Stream independent results for (graph_id, operation[, parameters]) jobs.

        Example: ``for result in session.sequence([("a", "pr"), ("b", "wcc")]): ...``.
        A budgeted native session with the default closure policy may read
        up to 32 upcoming jobs to avoid dropping a view just before reuse.
        Entries read ahead are bound to the existing graph versions; a later
        update cannot silently redirect them. Set lookahead=0 for interactive
        producers or to keep the same retention decisions as individual calls.
        Other policies and unbudgeted sessions read one job at a time.
        """
        from ._sequence import sequence

        return sequence(self, jobs, lookahead)

    def update(self, graph_id, batch):
        with self._lock, self._device_context():
            self._open()
            if self.kind != "arena":
                raise NotImplementedError(
                    "Native snapshots use commit_weights/register_snapshot"
                )
            return self._backend.update(graph_id, batch)

    def commit_weights(
        self, base_name, new_name, updates, directory=None, *, storage="files"
    ):
        """Commit absolute weights to a new immutable snapshot.

        An update iterator may read existing snapshots. It cannot register,
        commit or drop snapshots or close this session during the commit.
        """
        with self._lock:
            self._open()
            if self.kind != "native":
                raise NotImplementedError("Arena graphs use update")
            return self._backend.commit_weights(
                base_name, new_name, updates, directory, storage=storage
            )

    def partition_array(self, graph_id, partition, column, *, start=0, stop=None):
        """Copy one native snapshot column, including any committed edits.

        Arguments after graph_id follow PreparedInput.partition_array.
        This host read returns an independent NumPy array and does not
        acquire a device view or change the retention order.
        """
        from ._memory import _partition_array

        with self._lock:
            self._open()
            if self.kind != "native":
                raise NotImplementedError("Only native sessions have CSR partitions")
            graph = self._backend.graphs[graph_id]
            return _partition_array(graph, partition, column, start, stop)

    def register_snapshot(self, name, manifest):
        with self._lock:
            self._open()
            if self.kind != "native":
                raise NotImplementedError(
                    "Native manifest registration requires native backend"
                )
            return self._backend.register_snapshot(name, manifest)

    def free_memory(self, *snapshots, dry_run=False):
        """Reclaim idle native GPU state. Keep host graphs and returned values.

        Name one or more snapshots to release their views and attached
        workspaces. With no names release all views and workspaces. Both
        forms also trim idle catalog arrays. Shared arrays remain until
        their last user leaves. A live reader or explicit retention blocks
        release of its snapshot. dry_run only predicts physical bytes.
        A release with no names also clears the optional host transfer cache.
        The receipt counts GPU allocations only.
        """
        with self._lock:
            self._open()
            if self.kind != "native" or not hasattr(self._backend, "release"):
                raise NotImplementedError("Only native sessions support free_memory")
            from ._free_memory import free_memory

            report = free_memory(self._backend, snapshots, dry_run)
            if (
                not dry_run
                and not snapshots
                and getattr(self._backend, "transfer_cache_bytes", 0)
            ):
                self._backend.cpp.cpp_egmgpu_set_weight_transfer_cache(
                    self._backend.devices, self._backend.transfer_cache_bytes
                )
            return report

    def drop_snapshot(self, name):
        """Forget an immutable version in this native session only.

        Query the next version first to reuse the previous input plan. This
        drops the old registration, its unleased views and cached host plans.
        It never deletes files. Existing outputs, user-owned prepared inputs,
        aliases and shared allocations can still own memory. Names cannot be
        reassigned in this session. Close readers and release explicit
        retention before dropping a snapshot.
        """
        with self._lock:
            self._open()
            if self.kind != "native" or not hasattr(self._backend, "drop_snapshot"):
                raise NotImplementedError(
                    "Only Session.native has mutable registration"
                )
            if any(r.snapshot == name and not r.closed for r in self._snapshot_leases):
                raise RuntimeError("A reader still holds this snapshot")
            return self._backend.drop_snapshot(name)

    def snapshot_lease(self, name):
        """Hold the current SSSP and weighted PageRank inputs for a reader.

        First query both functions on the same FP64 snapshot. Use
        `with session.snapshot_lease(name) as reader:` to protect its GPU
        arrays across later requests. reader.read_weights() downloads owned
        copies in each kernel's layout for inspection. Reads and queries are
        serialized. Closing the session also closes all its readers.
        """
        from ._snapshot_lease import acquire_snapshot_lease

        with self._lock:
            self._open()
            if self.kind != "native" or not hasattr(self._backend, "_snapshot_lineage"):
                raise NotImplementedError("Read-only leases require Session.native")
            reader = acquire_snapshot_lease(self, name)
            self._snapshot_leases.add(reader)
            return reader

    def retain_snapshot(self, name):
        with self._lock:
            self._open()
            if self.kind != "native":
                raise NotImplementedError(
                    "Explicit native view retention requires native backend"
                )
            return self._backend.retain_snapshot(name)

    def release_snapshot(self, name):
        with self._lock:
            self._open()
            if self.kind != "native":
                raise NotImplementedError(
                    "Explicit native view retention requires native backend"
                )
            return self._backend.release_snapshot(name)

    def capabilities(self):
        with self._lock:
            self._open()
            return self._backend.capability_descriptor()

    def inventory(self):
        with self._lock:
            self._open()
            return (
                self._backend.resource_inventory()
                if self.kind == "native"
                else self._backend.snapshot()
            )

    def close(self):
        with self._lock, self._device_context(closing=True):
            if not self.closed:
                # A rejected close from an update iterator must leave readers open.
                if self._snapshot_leases and getattr(
                    self._backend, "_writing_registry", False
                ):
                    raise RuntimeError(
                        "Cannot close the session during a snapshot registry change"
                    )
                for lease in tuple(self._snapshot_leases):
                    lease.close()
                try:
                    self._backend.close()
                except BaseException:
                    # Cache cleanup may have failed even though the runtime stopped.
                    self.closed = getattr(self._backend, "closed", False)
                    raise
                self.closed = True

    def __enter__(self):
        self._open()
        return self

    def __exit__(self, *exc):
        self.close()
