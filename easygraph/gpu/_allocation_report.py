"""Allocation accounting at a completed workflow or an explicit live read.

These are managed graph buffers, excluding CUDA contexts, allocator pools,
other processes, and caller-owned result arrays. No allocation identity,
memory address, graph key or vertex label is retained in a report.
"""

import sys

from dataclasses import dataclass
from typing import Optional
from typing import Tuple


@dataclass(frozen=True)
class DeviceMemory:
    """One logical device. Exclusive, shared and catalog-only bytes partition bytes."""

    device: int
    bytes: int
    allocations: Optional[int] = None
    exclusive_bytes: Optional[int] = None
    shared_bytes: Optional[int] = None
    catalog_only_bytes: Optional[int] = None
    duplicate_reference_bytes: Optional[int] = None
    active_bytes: Optional[int] = None

    def __post_init__(self):
        if type(self.device) is not int or self.device < 0:
            raise ValueError("Invalid logical GPU ID")
        if type(self.bytes) is not int or self.bytes < 0:
            raise ValueError("Invalid retained bytes")
        fields = (
            self.allocations,
            self.exclusive_bytes,
            self.shared_bytes,
            self.catalog_only_bytes,
            self.duplicate_reference_bytes,
            self.active_bytes,
        )
        if all(x is None for x in fields):
            return
        if (
            any(type(x) is not int or x < 0 for x in fields)
            or self.exclusive_bytes + self.shared_bytes + self.catalog_only_bytes
            != self.bytes
            or self.active_bytes > self.bytes
            or self.duplicate_reference_bytes < self.shared_bytes
            or (not self.shared_bytes and self.duplicate_reference_bytes)
            or (not self.allocations and self.bytes)
        ):
            raise ValueError("Inconsistent allocation accounting")


@dataclass(frozen=True, repr=False)
class MemoryReport:
    """An immutable snapshot of managed allocations. Unknown fields are None."""

    backend: str
    at_completion: bool
    devices: Tuple[DeviceMemory, ...]

    def __post_init__(self):
        if (
            self.backend not in ("cooperative", "native", "none")
            or type(self.at_completion) is not bool
            or type(self.devices) is not tuple
            or any(not isinstance(r, DeviceMemory) for r in self.devices)
            or len({r.device for r in self.devices}) != len(self.devices)
            or (self.backend == "none" and self.devices)
        ):
            raise ValueError("Invalid memory snapshot")

    @property
    def bytes(self):
        """Count each allocation once. None means no snapshot was taken."""
        if self.backend == "none":
            return None
        return sum(d.bytes for d in self.devices)

    def to_dict(self):
        """JSON-compatible scalar counts with no graph or allocation identifiers."""
        return {
            "backend": self.backend,
            "at_completion": self.at_completion,
            "bytes": self.bytes,
            "devices": [vars(d).copy() for d in self.devices],
        }

    def __repr__(self):
        if self.backend == "none":
            return "No managed GPU allocation snapshot"
        if not self.devices:
            return f"Managed graph memory · {self.backend} · no retained buffers"
        when = "at workflow completion" if self.at_completion else "at inspection"
        lines = [f"Managed graph memory · {self.backend} · {when}"]
        for row in self.devices:
            detail = ""
            if row.shared_bytes is not None:
                detail = (
                    f"    exclusive {_size(row.exclusive_bytes)}"
                    f"    shared {_size(row.shared_bytes)}"
                    f"    catalog only {_size(row.catalog_only_bytes)}"
                )
            lines.append(f"GPU {row.device}    {_size(row.bytes)}{detail}")
        return "\n".join(lines)


def _size(n):
    if n is None:
        return "—"
    if n < 1024:
        return f"{n} B"
    if n < 1 << 20:
        return f"{n / 1024:,.2f} KiB"
    if n < 1 << 30:
        return f"{n / (1 << 20):,.2f} MiB"
    return f"{n / (1 << 30):,.2f} GiB"


def _device(device, expected, allocations):
    buffers = exclusive = shared = idle = duplicates = busy = 0
    for amount, owners, active in allocations:
        size = int(amount)
        buffers += 1
        if not owners:
            idle += size
        elif owners == 1:
            exclusive += size
        else:
            shared += size
            duplicates += size * (owners - 1)
        if active:
            busy += size
    return DeviceMemory(
        int(device),
        int(expected),
        buffers,
        exclusive,
        shared,
        idle,
        duplicates,
        busy,
    )


def _cooperative(cache, *, completed=False):
    # The caller holds cache.lock. Identities include the logical device,
    # since the same numeric address can occur in two address spaces.
    sizes, active = {}, set()
    for key, (_, parts) in cache.entries.items():
        sizes.update(parts)
        if key in cache.active:
            active.update(parts)
    if sizes.keys() != cache.references.keys():
        raise RuntimeError("Device cache reference inventory changed")
    groups = {d: [] for d in cache.device_bytes}
    for addr, size in sizes.items():
        groups[addr[0]].append((size, cache.references[addr], addr in active))
    rows = tuple(_device(d, cache.device_bytes[d], groups[d]) for d in sorted(groups))
    report = MemoryReport("cooperative", completed, rows)
    if report.bytes != cache.bytes:
        raise RuntimeError("Device cache total disagrees with per-device footprints")
    return report


def _native(snapshot, *, completed=False):
    from ._controller import validate_native_row

    def amounts(row):
        owners = validate_native_row(row)
        for allocation in row["allocations"]:
            # The catalog's own bookkeeping reference does not make a
            # buffer shared with the first real view or workspace.
            holders = [owners[k] for k in allocation["owners"]]
            count = sum(o["kind"] != "catalog" for o in holders)
            active = any(int(o["active_leases"]) for o in holders)
            yield allocation["bytes"], count, active

    def device(row):
        number = row["device_id"]
        size = row["managed_resident_bytes"]
        # Older backends can report the footprint without an owner inventory.
        if row.get("allocations") is None and row.get("owners") is None:
            return DeviceMemory(int(number), int(size))
        if row.get("allocations") is None or row.get("owners") is None:
            raise RuntimeError(
                f"Incomplete native allocation inventory on GPU {number}"
            )
        return _device(number, size, amounts(row))

    try:
        rows = tuple(device(row) for row in snapshot["per_device"])
        total = snapshot["managed_resident_bytes"]
    except KeyError as exc:
        raise RuntimeError(f"Missing native inventory field {exc}") from exc
    report = MemoryReport("native", completed, rows)
    if report.bytes != total:
        raise RuntimeError("Native total disagrees with per-device footprints")
    return report


def _from_cache(cache):
    details = cache.get("allocation_summary")
    recorded = {int(k): v for k, v in (cache.get("device_bytes") or {}).items()}
    if details is None:
        # Never fill in a missing observation from the live allocator.
        rows = tuple(DeviceMemory(d, int(size)) for d, size in recorded.items())
        # A cooperative schedule can also record workflow_devices.
        kind = "native" if "sssp_encoding" in cache else "cooperative"
        report = MemoryReport(kind if rows else "none", True, rows)
        if rows and "bytes" in cache and cache["bytes"] != report.bytes:
            raise ValueError("Memory report disagrees with the recorded cache")
        return report
    try:
        rows = tuple(DeviceMemory(**d) for d in details["devices"])
        report = MemoryReport(details["backend"], True, rows)
    except (KeyError, TypeError) as exc:
        raise ValueError("Malformed allocation summary in the recorded cache") from exc
    if (
        details.get("at_completion") is not True
        or (report.backend != "native" and any(d.allocations is None for d in rows))
        or report.bytes != details.get("bytes")
        or report.bytes != cache.get("bytes")
        or {d.device: d.bytes for d in rows} != recorded
    ):
        raise ValueError("Memory report disagrees with the recorded cache")
    return report


def memory_report(source=None):
    """Inspect a live cooperative cache, a completed Run or a native Session.

    With no argument, inspect the current cooperative scope. A Run records
    the whole scope at completion, which may include state from earlier
    queries. A native run uses the final inventory before session close.
    Unavailable allocation details remain None. Only a live native Session
    reads its current inventory. No algorithm is rerun.
    """
    if source is None:
        # An unused process has no active cooperative scope. Opening an
        # inspector alone must not import NumPy or the CUDA execution stack.
        if __package__ + "._cooperative" not in sys.modules:
            return MemoryReport("none", False, ())
        from ._cooperative import current

        config = current()
        if config is None:
            return MemoryReport("none", False, ())
        with config.cache.inspection():
            return _cooperative(config.cache)
    if __package__ + "._pipeline" in sys.modules:
        from ._pipeline import Run

        if isinstance(source, Run):
            return _from_cache(source.cache)
    if __package__ + ".session" in sys.modules:
        from .session import Session

        if isinstance(source, Session) and source.kind == "native":
            return _native(source.inventory())
    raise TypeError("Expected a completed Run or an open native Session")
