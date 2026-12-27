"""Explicit typed-column query/adoption and unchanged recovery objective."""
import time

from functools import partial

import numpy as np

from easygraph.gpu._arena.factorized_session import RepresentationSession
from easygraph.gpu._arena.factorized_session import portfolio_request_bytes
from easygraph.gpu._arena.round4_switch.admitted_v2 import packet_payload_bytes
from easygraph.gpu._arena.round6_recovery.session_v2 import RecoverySession
from easygraph.gpu._arena.round7_recovery.packet_cost import (
    PacketPrice as OriginalPacketPrice,
)
from easygraph.gpu._arena.round8_columns.authority import Store
from easygraph.gpu._arena.round8_columns.bulk import commit_add_edges
from easygraph.gpu._arena.round8_columns.columns import TransitionColumns
from easygraph.gpu._arena.round8_columns.columns import deletion
from easygraph.gpu._arena.round8_columns.columns import insert_count
from easygraph.gpu._arena.round8_columns.columns import source_count
from easygraph.gpu._arena.round8_columns.columns import topology
from easygraph.gpu._arena.round8_columns.delta import prepare_delta
from easygraph.gpu._arena.round8_host.packet import make_packet
from easygraph.gpu._arena.round8_lazy.session import LazySession
from easygraph.gpu._arena.round8_startup.session import StartupSession
from easygraph.gpu._arena.round8_startup.session import StartupTransferKernels
from easygraph.gpu._arena.session_manager import request_boundary
from easygraph.gpu._arena.session_manager import token


class PacketPrice(OriginalPacketPrice):
    @staticmethod
    def features(old_edges, changes):
        return (
            ("topology", max(1, old_edges + len(changes)))
            if insert_count(changes)
            else ("attribute", max(1, len(changes)))
        )


class Session(StartupSession):
    def __init__(
        self,
        *args,
        fast_input=True,
        lazy_module=True,
        change_budget_bytes=8 << 20,
        input_lut_budget_bytes=8 << 20,
        packed_input_sort=True,
        transfer_backend="nvrtc",
        transfer_resolution="demand",
        **kwargs,
    ):
        if fast_input is not True:
            raise ValueError(
                "Typed transition candidate retains the qualified prepared-input path"
            )
        if transfer_backend != "nvrtc" or transfer_resolution != "demand":
            raise ValueError("The candidate uses uniform NVRTC demand")
        kernels = StartupTransferKernels(transfer_backend, transfer_resolution)
        factory = partial(
            Store,
            change_budget_bytes=change_budget_bytes,
            input_lut_budget_bytes=input_lut_budget_bytes,
            packed_input_sort=packed_input_sort,
        )
        LazySession.__init__(
            self, *args, lazy_module=lazy_module, store_factory=factory, **kwargs
        )
        self.fast_input = True
        self.input_lut_budget_bytes = input_lut_budget_bytes
        self.packed_input_sort = packed_input_sort
        self.packet_price = PacketPrice()
        self.transfer_kernels = kernels

    @request_boundary
    def _query_columns(
        self, gid, function, attr=None, source=0, result="array", selected=None
    ):
        started = time.perf_counter()
        self.logical_tick += 1
        if self.last_graph is not None and self.last_graph != gid:
            self.counters["graph_switches"] += 1
        self.last_graph = gid
        ref = self.refs[gid]
        changes = self.journal.peek_pending(ref)
        self._sync_snapshot(gid)
        changed_topology = topology(changes)
        needs_values = function == "sssp" or (function == "pr" and attr is not None)
        needed = bool(changes) and (
            self.mode != "buffer_scoped" or changed_topology or needs_values
        )
        detail = None
        if needed:
            detail = self._adopt(self.journal.flush(ref), self.mode != "buffer_refresh")
        elif changes:
            self.counters["dependency_scoped_deferred_queries"] += 1
        graph = self.graphs[gid]
        # Ordinary prepare plans only the components of this request.
        if (
            self.strategy != "ordinary"
            and self.executor.workspace_bytes + portfolio_request_bytes(graph)
            > self.arena.budget
        ):
            raise MemoryError("Current graph request exceeds shared arena budget")
        with graph.r2_state.lease():
            answer = RepresentationSession.query(
                self, gid, function, attr, source, result, selected
            )
        self._reconcile_residence()
        for key in self._requirements(graph, function, attr):
            name = token(key)
            if name in self.residence:
                self.counters["maintained_then_consumed"] += 1
                self.counters["maintenance_to_consumption_ticks"] += (
                    self.logical_tick - self.residence.pop(name)[1]
                )
        self.last.update(
            seconds=time.perf_counter() - started,
            deferred_host_materialization=needed,
            journal_maintenance=detail,
            graph_epoch=ref.generation,
        )
        return answer

    def query(self, gid, function, attr=None, source=0, result="array", selected=None):
        with self.lock:
            if self.batch_requests is None:
                with self.batch([(gid, function, attr, source)]):
                    return self.query(gid, function, attr, source, result, selected)
            if (
                self.batch_index >= len(self.batch_requests)
                or (gid, function, attr, source)
                != self.batch_requests[self.batch_index]
            ):
                raise ValueError("Call differs from the submitted epoch")
            value = self._query_columns(gid, function, attr, source, result, selected)
            self.last["declared_batch_index"] = self.batch_index
            self.batch_index += 1
            return value

    def _advance(self, gid, old_state, new_state, changes, names):
        """One shared packet and growth operation for this graph's survivors."""
        if getattr(self, "packet_engine", "legacy") == "legacy":
            return super()._advance(gid, old_state, new_state, changes, names)
        if not names or not changes:
            return {}, {}
        if deletion(changes):
            self.counters["deletion_refreshes"] += 1
            return {}, {"path": "deletion_refresh"}
        host_started = time.perf_counter()
        kinds = {key[1:] for key in names.values()}
        outgoing = ("out_weight", "message_count")
        incoming = ("weight", "message_count")
        count = len(changes)
        if outgoing in kinds and len(kinds) > 1 and self.batch_keys:
            # Only weight edits can include out_weight. Add its padded int32
            # positions to the PR estimate and share values when both are present.
            size = packet_payload_bytes(
                kinds,
                new_count=0,
                change_count=count,
                changed_source_rows=source_count(changes),
            )
            size += (4 * count + 7) // 8 * 8
            if incoming not in kinds:
                size += 8 * count
            if self.arena.live + size > self.arena.budget:
                requested = self.batch_keys[self.batch_index]
                names = {name: key for name, key in names.items() if name in requested}
                kinds = {key[1:] for key in names.values()}
        # A standalone SSSP patch can cost more than reloading the weights.
        if outgoing in kinds and incoming not in kinds and 12 * count > 8 * new_state.m:
            names.pop(token((gid, *outgoing)))
            kinds.remove(outgoing)
            if not names:
                return {}, {}
        delta, certificate, evidence = prepare_delta(
            self.journal, self.refs[gid], old_state, new_state, changes
        )
        self.counters[
            "certificate_delta_hits"
            if certificate is not None
            else "certificate_delta_fallbacks"
        ] += 1
        self.counters["certificate_delta_borrowed_payload_bytes"] += evidence[
            "borrowed_payload_bytes"
        ]
        self.counters["certificate_delta_owned_payload_peak_bytes"] = max(
            self.counters["certificate_delta_owned_payload_peak_bytes"],
            evidence["owned_payload_bytes"],
        )
        started = time.perf_counter()
        packet = make_packet(
            old_state.outgoing,
            old_state.incoming,
            new_state,
            delta,
            kinds,
            index=self.journal.index,
            certificate=certificate,
        )
        return self._apply_packet(
            gid,
            old_state,
            new_state,
            names,
            packet,
            host_started,
            started,
            packet_implementation="typed_columns_r8",
            delta_preparation=evidence,
        )

    def _adopt_columns(self, flush, allow_advance):
        return self._publish_flush(
            flush,
            allow_advance,
            topology(flush.changes),
            patch_outgoing=self.strategy == "ordinary"
            and self.packet_engine == "vector",
        )

    @staticmethod
    def _change_counts(changes):
        return insert_count(changes), deletion(changes), source_count(changes)

    @staticmethod
    def _first_insertion(changes, outgoing):
        if not isinstance(changes, TransitionColumns):
            return RecoverySession._first_insertion(changes, outgoing)
        added = (changes.flags & 1) == 0
        rows, cols = (
            (changes.src, changes.dst) if outgoing else (changes.dst, changes.src)
        )
        first = rows[added].min()
        return first, cols[added & (rows == first)].min()

    def stats(self):
        result = super().stats()
        result["transition_representation"] = "immutable typed journal columns"
        return result


class TypedSession(Session):
    @request_boundary
    def mutate_add_edges(self, gid, edges, weights=None, *, fail_after=None):
        if self.batch_requests is not None:
            raise RuntimeError("Updates commit between analysis epochs")
        started = time.perf_counter()
        self.logical_tick += 1
        ref = self.refs[gid]
        self._sync_snapshot(gid)
        if fail_after == "before_commit":
            raise RuntimeError("Injected before logical mutation commit")
        if fail_after is not None:
            raise ValueError("Unknown mutation failure point")
        receipt = commit_add_edges(self.journal, ref, edges, weights)
        for flush in receipt.auto_flushed:
            self._retire_graph(flush.ref.graph_id)
            self._adopt(flush, False)
            self.counters["host_pressure_flushes"] += 1
        detail = None
        if self.mode == "eager" and self.journal.peek_pending(ref):
            detail = self._adopt(self.journal.flush(ref), True)
        self.counters["logical_operations"] += len(edges)
        self.counters["mutation_batches"] += 1
        self.counters["array_mutation_batches"] += 1
        self._reconcile_residence()
        return dict(
            seconds=time.perf_counter() - started,
            logical_version=receipt.version,
            maintenance=detail,
            auto_flushed=[x.ref.graph_id for x in receipt.auto_flushed],
        )
