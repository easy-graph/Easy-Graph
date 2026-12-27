"""Versioned graph and partition metadata for native CSR manifests."""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import replace
from typing import Hashable
from typing import Optional
from typing import Sequence


MAX_LOCAL_ADJACENCY_ENTRIES = (1 << 31) - 1
# Manifest v1 and the current CUDA ABI store local IDs in signed int32.  A
# shard may contain 2^31 local vertices (IDs 0..2^31-1), while global IDs and
# aggregate counts remain uint64.
MAX_LOCAL_VERTICES = 1 << 31


@dataclass(frozen=True)
class GraphSnapshot:
    """Immutable host-graph identity for one generation.

    ``generation`` must advance whenever topology or relevant edge attributes
    change.  The two signatures let a native integration reject accidental
    metadata reuse even when a caller fails to advance the generation.
    """

    graph_id: Hashable
    generation: int
    vertex_count: int
    adjacency_entries: int
    topology_signature: str
    weight_signature: Optional[str] = None

    def __post_init__(self) -> None:
        try:
            hash(self.graph_id)
        except TypeError as exc:
            raise TypeError("graph_id must be hashable") from exc
        if self.generation < 0:
            raise ValueError("generation must be non-negative")
        if self.vertex_count < 0 or self.adjacency_entries < 0:
            raise ValueError("graph sizes must be non-negative")
        if not self.topology_signature:
            raise ValueError("topology_signature must be non-empty")

    def mutated(
        self,
        *,
        topology_signature: Optional[str] = None,
        weight_signature: Optional[str] = None,
        vertex_count: Optional[int] = None,
        adjacency_entries: Optional[int] = None,
    ) -> "GraphSnapshot":
        """Return the next immutable generation after a graph mutation."""

        return replace(
            self,
            generation=self.generation + 1,
            topology_signature=(
                self.topology_signature
                if topology_signature is None
                else topology_signature
            ),
            weight_signature=(
                self.weight_signature if weight_signature is None else weight_signature
            ),
            vertex_count=(self.vertex_count if vertex_count is None else vertex_count),
            adjacency_entries=(
                self.adjacency_entries
                if adjacency_entries is None
                else adjacency_entries
            ),
        )


@dataclass(frozen=True)
class ViewKey:
    """Graph generation plus the semantic signature of a prepared view."""

    graph_id: Hashable
    generation: int
    signature: str

    def __post_init__(self) -> None:
        if self.generation < 0:
            raise ValueError("generation must be non-negative")
        if not self.signature:
            raise ValueError("view signature must be non-empty")

    @classmethod
    def for_snapshot(cls, snapshot: GraphSnapshot, signature: str) -> "ViewKey":
        return cls(snapshot.graph_id, snapshot.generation, signature)


@dataclass(frozen=True)
class PartitionMetadata:
    """Contiguous vertex-owner partition metadata for one device."""

    partition_id: int
    device_id: int
    vertex_begin: int
    vertex_end: int
    adjacency_entries: int
    halo_vertices: int = 0
    cut_edges: int = 0
    local_id_bits: int = 32

    def __post_init__(self) -> None:
        if self.partition_id < 0 or self.device_id < 0:
            raise ValueError("partition and device identifiers must be non-negative")
        if self.vertex_begin < 0 or self.vertex_end < self.vertex_begin:
            raise ValueError("invalid half-open vertex range")
        if self.adjacency_entries < 0 or self.halo_vertices < 0 or self.cut_edges < 0:
            raise ValueError("partition sizes must be non-negative")
        if self.local_id_bits != 32:
            raise ValueError("the current partition contract uses 32-bit local IDs")
        if self.local_vertex_count + self.halo_vertices > MAX_LOCAL_VERTICES:
            raise ValueError("partition exceeds the 32-bit local vertex-ID domain")
        if self.adjacency_entries > MAX_LOCAL_ADJACENCY_ENTRIES:
            raise ValueError(
                "partition exceeds the signed 32-bit adjacency-entry limit"
            )

    @property
    def local_vertex_count(self) -> int:
        return self.vertex_end - self.vertex_begin


def validate_partition_set(
    snapshot: GraphSnapshot,
    partitions: Sequence[PartitionMetadata],
    device_group: Optional[Sequence[int]] = None,
) -> None:
    """Validate complete, non-overlapping ownership of all global vertices."""

    if not partitions:
        raise ValueError("at least one partition is required")
    ordered = sorted(partitions, key=lambda item: item.vertex_begin)
    if ordered[0].vertex_begin != 0 or ordered[-1].vertex_end != snapshot.vertex_count:
        raise ValueError("partitions must cover the complete global vertex range")
    for left, right in zip(ordered, ordered[1:]):
        if left.vertex_end != right.vertex_begin:
            raise ValueError("partition vertex ranges must be contiguous and disjoint")
    partition_ids = [item.partition_id for item in partitions]
    if len(set(partition_ids)) != len(partition_ids):
        raise ValueError("partition identifiers must be unique")
    devices = [item.device_id for item in partitions]
    if len(set(devices)) != len(devices):
        raise ValueError("one partition per device is required")
    if device_group is not None and set(devices) != set(device_group):
        raise ValueError("partition devices do not match the state device group")
