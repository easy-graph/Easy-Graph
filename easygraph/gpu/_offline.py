"""Read the placement fields of a GPU snapshot without probing CUDA."""

import json
import os
import re

from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import fields as record_fields
from operator import attrgetter
from operator import is_
from pathlib import Path

from ._inventory import Device
from ._inventory import Inventory
from ._inventory import Link
from ._inventory import _idle


_MAX_BYTES = 4 << 20
_MAX_CARDS = 64


def _fields(items):
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("duplicate key in GPU snapshot")
    return result


def _integer(value, name, high=1 << 60, low=0):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"invalid {name} in GPU snapshot")
    return value


def _flag(value, name):
    if value is not None and type(value) is not bool:
        raise ValueError(f"invalid {name} in GPU snapshot")
    return value


def _rate(value):
    if value is None:
        return None
    if type(value) not in (int, float) or not 1e-6 <= value <= 1e6:
        raise ValueError("invalid bandwidth in GPU snapshot")
    return float(value)


def _rows(values, limit, kind):
    if not isinstance(values, (list, tuple)) or len(values) > limit:
        raise ValueError(f"expected up to {limit} {kind} in GPU snapshot")
    for entry in values:
        if type(entry) is not dict and not isinstance(entry, Mapping):
            raise ValueError(f"invalid {kind} in GPU snapshot")
    return values


_LIMITS = (
    ("utilization", 100),
    ("memory_utilization", 100),
    ("compute_processes", 1 << 24),
    ("clock_mhz", 1 << 20),
    ("memory_mhz", 1 << 20),
    ("memory_bus_bits", 1 << 20),
    ("cores", 1 << 26),
    ("fp32_per_fp64", 1 << 16),
    ("l2_bytes", 1 << 48),
    ("pcie_gen", 9),
    ("pcie_width", 128),
)


# A sanitized snapshot can be passed to more than one offline plan. Reuse
# only frozen values already in canonical form. Any field outside this
# allowlist must retain its exact default, including future device fields.
_PLACEMENT = {
    "id",
    "name",
    "capability",
    "sm_count",
    "total_bytes",
    "supported",
    "reserved_bytes",
    "free_bytes",
    "used_bytes",
    "upload_gbs",
    "download_gbs",
    *(key for key, _ in _LIMITS),
}
_DEVICE_FIELDS = frozenset(f.name for f in record_fields(Device))
_LINK_FIELDS = frozenset(f.name for f in record_fields(Link))
_PRIVATE = tuple(f for f in record_fields(Device) if f.name not in _PLACEMENT)
_UNSET = tuple("" if f.name in ("uuid", "pci_bus") else f.default for f in _PRIVATE)
_REST = attrgetter(*(f.name for f in _PRIVATE))


def _device(row, installed, item=None):
    # Capabilities come from CUDA. Never infer them from a model string.
    name = row.get("name")
    if not isinstance(name, str) or not 0 < len(name) <= 256 or not name.isprintable():
        raise ValueError("invalid device name in GPU snapshot")
    cc = row.get("capability")
    if not isinstance(cc, (list, tuple)) or len(cc) != 2:
        raise ValueError("invalid capability in GPU snapshot")
    cc = (_integer(cc[0], "capability", 255), _integer(cc[1], "capability", 255))
    total = _integer(row.get("total_bytes"), "total_bytes")
    fields = {}
    for k in ("reserved_bytes", "free_bytes", "used_bytes"):
        value = row.get(k)
        if value is not None:
            fields[k] = _integer(value, k, total)
    for k, bound in _LIMITS:
        value = row.get(k)
        if value is not None:
            fields[k] = _integer(value, k, bound)
    if fields.get("free_bytes", 0) + fields.get("reserved_bytes", 0) > total:
        raise ValueError("free plus reserved memory exceeds total in GPU snapshot")
    supported = _flag(row.get("supported"), "supported")
    verified = _flag(row.get("verified"), "verified")
    # A foreign CUDA context cannot belong to this caller. Ignore any
    # claims of ownership or cached availability, even for Inventory input.
    eligible = bool(
        installed
        and supported
        and verified is not False
        and cc >= (6, 0)
        and _idle(
            total,
            fields.get("reserved_bytes"),
            fields.get("free_bytes"),
            fields.get("utilization"),
            fields.get("memory_utilization"),
            fields.get("compute_processes"),
        )
        is True
        and not row.get("process_memory_bytes")
    )
    number = _integer(row.get("id"), "id", 65535)
    sms = _integer(row.get("sm_count"), "sm_count", 65535)
    up = _rate(row.get("upload_gbs"))
    down = _rate(row.get("download_gbs"))
    if (
        type(item) is Device
        and eligible is item.supported
        and type(item.capability) is tuple
        and up is item.upload_gbs
        and down is item.download_gbs
        and _DEVICE_FIELDS == row.keys()
        and all(map(is_, _REST(item), _UNSET))
    ):
        return item
    return Device(
        number,
        name,
        "",
        "",
        cc,
        sms,
        total,
        upload_gbs=up,
        download_gbs=down,
        supported=eligible,
        **fields,
    )


_LINK_NAME = re.compile(
    r"NV(?:[1-9][0-9]?|Link|Switch)|SYS|NODE|PHB|PXB|PIX|SOC|board|unknown|PCIe"
)


def _link(row, ids, seen, item=None):
    a = _integer(row.get("source"), "source", 65535)
    b = _integer(row.get("target"), "target", 65535)
    pair = (a, b) if a < b else (b, a)
    if a == b or a not in ids or b not in ids or pair in seen:
        raise ValueError("invalid or duplicate GPU snapshot link")
    seen.add(pair)
    path = row.get("path", "unknown")
    if not isinstance(path, str) or _LINK_NAME.fullmatch(path) is None:
        raise ValueError("invalid link path in GPU snapshot")
    lanes = row.get("nvlinks")
    ports = row.get("switch_ports")
    if lanes is not None:
        _integer(lanes, "nvlinks", 128, 1)
        if path not in ("NVLink", f"NV{lanes}"):
            raise ValueError("inconsistent NVLink count in GPU snapshot")
    if ports is not None:
        _integer(ports, "switch_ports", 128, 1)
        if path != "NVSwitch":
            raise ValueError("inconsistent switch ports in GPU snapshot")
    peer = _flag(row.get("peer"), "peer")
    rate = _rate(row.get("transfer_gbs"))
    if type(item) is Link and rate is item.transfer_gbs and _LINK_FIELDS == row.keys():
        return item
    return Link(a, b, peer, path, lanes, rate, ports)


def read_snapshot(value):
    """Read placement data once for offline recommendations and dry runs.

    Accept an Inventory, a mapping or a JSON file containing the output
    of eg.gpu.info().to_dict().
    The returned Inventory keeps device numbers, measured links and sizing
    data. It omits UUIDs, PCI addresses, process details and local context
    ownership. Only compatible cards observed idle qualify for placement.
    It never polls or reserves hardware. Read a new snapshot to see changes.
    """
    if isinstance(value, (str, os.PathLike)):
        path = Path(value)
        if not path.is_file():
            raise ValueError("expected a regular GPU snapshot file")
        with path.open("rb") as f:
            payload = f.read(_MAX_BYTES + 1)
        if len(payload) > _MAX_BYTES:
            raise ValueError("GPU snapshot exceeds 4 MiB")
        try:
            value = json.loads(payload, object_pairs_hook=_fields)
        except RecursionError as exc:
            raise ValueError("GPU snapshot nested too deeply") from exc
    inventory = isinstance(value, Inventory)
    if inventory:
        installed = _flag(value.cupy, "cupy")
        devices = tuple(value.devices)
        if len(devices) > _MAX_CARDS:
            raise ValueError("too many devices in GPU snapshot")
        cards = tuple(_device(vars(d), installed, d) for d in devices)
    else:
        if not isinstance(value, Mapping):
            raise TypeError(
                "snapshot must be an Inventory, a mapping or a JSON file path"
            )
        installed = _flag(value.get("cupy", True), "cupy")
        devices = _rows(value.get("devices"), _MAX_CARDS, "devices")
        cards = tuple(_device(row, installed) for row in devices)
    ids = {card.id for card in cards}
    if len(ids) != len(cards):
        raise ValueError("duplicate device id in GPU snapshot")
    limit = len(cards) * (len(cards) - 1) // 2
    seen = set()
    if inventory:
        rows = tuple(value.links)
        if len(rows) > limit:
            raise ValueError("too many links in GPU snapshot")
        links = tuple(_link(vars(link), ids, seen, link) for link in rows)
    else:
        rows = _rows(value.get("links", ()), limit, "links")
        links = tuple(_link(row, ids, seen) for row in rows)
    return Inventory(cards, links, None, "snapshot", None, bool(installed))


class _SnapshotCapacity(ValueError):
    """A valid request needs more free memory than a recorded GPU has."""


def check_steps(inventory, steps, peaks=None):
    """Require available devices even for a fixed group or a prepared graph."""
    free = {d.id: d.free_bytes for d in inventory.devices if d.supported}
    for position, step in enumerate(steps):
        required = peaks.get(position) if peaks else None
        for j, device in enumerate(step.devices):
            if device not in free:
                raise ValueError(
                    "Explicit IDs must be compatible idle GPUs in the snapshot"
                )
            need = required[j] if required else step.memory_per_device
            if free[device] is None or free[device] < need:
                raise _SnapshotCapacity(
                    f"Insufficient free memory in the GPU snapshot on GPU {device} "
                    f"for {step.operation} ({need} bytes required)"
                )


@contextmanager
def preview_scope(inventory, devices, count, cache_bytes, limit, retention):
    """Keep a remote preview independent of enclosing live GPU scopes."""
    from . import _cooperative as engine

    token = engine._reservation.set((inventory, None))
    try:
        with engine.use(
            devices,
            count=count,
            cache_bytes=cache_bytes,
            per_device_limit=limit,
            retention="demand" if retention is None else retention,
        ):
            yield
    finally:
        engine._reservation.reset(token)
