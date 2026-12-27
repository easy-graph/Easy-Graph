"""Read logical CUDA device IDs from the driver, never from NVML enumeration.

NVML is optional. Discovery does not create a CUDA context or execute a kernel.
Only an explicit check can submit work. PCI bus IDs alone cannot identify MIG
instances, and NVML indices need not match CUDA_VISIBLE_DEVICES.
"""

import csv
import ctypes as ct
import importlib.util
import math
import os
import re
import subprocess
import sys
import time
import uuid

from dataclasses import asdict
from dataclasses import dataclass
from dataclasses import replace
from typing import Optional
from typing import Tuple

from easygraph._gpu_context import cuda_devices_hidden

from ._discovery import _acquire
from ._discovery import _placement_only
from ._discovery import _start
from ._discovery import _try
from ._discovery import mygpu as mygpu


def _subset(inventory, ids):
    return replace(
        inventory,
        devices=tuple(d for d in inventory.devices if d.id in ids),
        links=tuple(
            link
            for link in inventory.links
            if link.source in ids and link.target in ids
        ),
    )


def _idle(total, reserved, free, utilization, traffic, processes, *, explain=False):
    """Use the same thresholds for placement and device information."""
    if processes:
        if explain:
            return "1 process" if processes == 1 else f"{processes} processes"
        return False
    if (utilization or 0) > 5:
        return "GPU activity above 5%" if explain else False
    if (traffic or 0) > 5:
        return "memory I/O above 5%" if explain else False
    if free is not None and free < (total - (reserved or 0)) * 0.95:
        return "under 95% of usable VRAM free" if explain else False
    if processes is None:
        return "process count unavailable" if explain else None
    if utilization is None:
        return "GPU activity unavailable" if explain else None
    if free is None:
        return "free VRAM unavailable" if explain else None
    return "" if explain else True


@dataclass(frozen=True)
class Device:
    """A CUDA-visible device. Memory is in bytes and utilization is a percentage."""

    id: int
    name: str
    uuid: str
    pci_bus: str
    capability: Tuple[int, int]
    sm_count: int
    total_bytes: int
    cuda_bytes: Optional[int] = None
    reserved_bytes: Optional[int] = None
    cores: Optional[int] = None
    free_bytes: Optional[int] = None
    used_bytes: Optional[int] = None
    utilization: Optional[int] = None
    compute_processes: Optional[int] = None
    temperature_c: Optional[int] = None
    power_w: Optional[float] = None
    clock_mhz: Optional[int] = None
    memory_mhz: Optional[int] = None
    memory_bus_bits: Optional[int] = None
    pcie_gen: Optional[int] = None
    pcie_width: Optional[int] = None
    supported: bool = False
    verified: Optional[bool] = None
    reason: str = ""
    context_active: bool = False
    cores_estimated: bool = False
    fp32_per_fp64: Optional[int] = None
    l2_bytes: Optional[int] = None
    host_numa_nodes: Tuple[int, ...] = ()
    upload_gbs: Optional[float] = None
    download_gbs: Optional[float] = None
    # Time spent reading/writing VRAM. This is independent of its occupancy.
    memory_utilization: Optional[int] = None
    current_sm_mhz: Optional[int] = None
    current_memory_mhz: Optional[int] = None
    current_pcie_gen: Optional[int] = None
    current_pcie_width: Optional[int] = None
    # One anonymous reading per compute process, largest first. No PIDs or
    # command lines enter snapshots. An unknown process size stays unknown.
    process_memory_bytes: Tuple[Optional[int], ...] = ()
    # NVML total since the driver was last loaded. May be unsupported even
    # on a device which exposes instantaneous power.
    energy_mj: Optional[int] = None

    @property
    def memory_bandwidth_gbs(self):
        """Theoretical DDR data rate, not measured application throughput."""
        if not self.memory_mhz or not self.memory_bus_bits:
            return None
        return 2 * self.memory_mhz * self.memory_bus_bits / 8000

    @property
    def idle(self):
        """Conservative snapshot, not a reservation. None means unobservable."""
        return _idle(
            self.total_bytes,
            self.reserved_bytes,
            self.free_bytes,
            self.utilization,
            self.memory_utilization,
            self.compute_processes,
        )

    @property
    def idle_reason(self):
        """First busy or missing signal in this sample, empty when idle."""
        return _idle(
            self.total_bytes,
            self.reserved_bytes,
            self.free_bytes,
            self.utilization,
            self.memory_utilization,
            self.compute_processes,
            explain=True,
        )


@dataclass(frozen=True)
class Link:
    """Bidirectional CUDA peer access and observed interconnect."""

    source: int
    target: int
    peer: Optional[bool]
    path: str
    nvlinks: Optional[int] = None
    transfer_gbs: Optional[float] = None
    # Smaller number of live GPU-to-switch ports at the two endpoints.
    # This does not assert that the route owns that many dedicated links.
    switch_ports: Optional[int] = None

    @property
    def description(self):
        if self.switch_ports:
            return f"{self.path} (up to {self.switch_ports} endpoint links)"
        return self.path


@dataclass(frozen=True, repr=False)
class Inventory:
    devices: Tuple[Device, ...]
    links: Tuple[Link, ...]
    physical_count: Optional[int]
    telemetry: str
    driver: Optional[str]
    cupy: bool
    message: str = ""

    @property
    def count(self):
        return len(self.devices)

    @property
    def supported_count(self):
        return sum(d.supported for d in self.devices)

    @property
    def verified_count(self):
        """Number of devices that actually passed the optional kernel check."""
        return sum(d.verified is True for d in self.devices)

    @property
    def idle_count(self):
        return sum(d.idle is True for d in self.devices)

    @property
    def available(self):
        """Compatible logical GPU IDs currently observed as idle."""
        return tuple(d.id for d in self.devices if d.supported and d.idle is True)

    @property
    def unknown_count(self):
        return sum(d.idle is None for d in self.devices)

    def to_dict(self):
        from ._operations import operators

        result = asdict(self)
        result["devices"] = list(result["devices"])
        for d, row in zip(self.devices, result["devices"]):
            row.update(
                idle=d.idle,
                idle_reason=d.idle_reason,
                memory_bandwidth_gbs=d.memory_bandwidth_gbs,
            )
        result.update(
            count=self.count,
            supported_count=self.supported_count,
            verified_count=self.verified_count,
            available=self.available,
            idle_count=self.idle_count,
            unknown_count=self.unknown_count,
            operators=operators(),
            operator_count=len(operators()),
        )
        return result

    def _repr_html_(self):
        from html import escape

        return "<pre>" + escape(repr(self)) + "</pre>"

    def __repr__(self):
        from ._operations import operators

        def fmt(value, suffix=""):
            return "?" if value is None else f"{value}{suffix}"

        lines = [
            f"EasyGraph GPU | {self.count} visible | {self.supported_count} compatible"
            f" | {self.idle_count} idle | {self.unknown_count} unknown load"
            f" | {len(operators())} operators",
            f"Driver {fmt(self.driver)} | {self.telemetry} | "
            f"CuPy {'installed' if self.cupy else 'missing'}"
            f" | {fmt(self.physical_count)} physical GPU(s) reported",
        ]
        if self.message:
            lines.append(self.message)
        if self.verified_count < self.supported_count:
            lines.append(
                "Compatibility is preliminary. Use eg.gpu.info(check=True) to test idle"
                " GPUs."
            )
        for d in self.devices:
            status = {True: "idle", False: "busy", None: "unknown"}[d.idle]
            if d.idle is not True:
                status += f" ({d.idle_reason})"
            free = "?" if d.free_bytes is None else str(d.free_bytes >> 20)
            used = "?" if d.used_bytes is None else str(d.used_bytes >> 20)
            support = (
                "verified"
                if d.verified
                else ("compatible" if d.supported else "unavailable")
            )
            bus = (
                f"PCIe Gen{d.pcie_gen} x{d.pcie_width} max"
                if d.pcie_gen and d.pcie_width
                else "PCIe unknown"
            )
            if d.host_numa_nodes:
                bus += " | host NUMA " + ", ".join(map(str, d.host_numa_nodes))
            if d.upload_gbs and d.download_gbs:
                bus += (
                    f"\n    Host -> GPU {d.upload_gbs:.2f} GB/s | GPU -> host"
                    f" {d.download_gbs:.2f} GB/s (pinned)"
                )
            estimate = "~" if d.cores_estimated else ""
            bandwidth = d.memory_bandwidth_gbs
            cache = "?" if not d.l2_bytes else f"{d.l2_bytes / (1 << 20):g} MiB"
            peak = "?" if not bandwidth else f"{bandwidth:.1f} GB/s"
            lines.append(
                f"[{d.id}] {d.name} | CC {d.capability[0]}.{d.capability[1]} |"
                f" {d.sm_count} SM | {estimate}{fmt(d.cores)} CUDA cores |"
                f" {support}{' (' + d.reason + ')' if d.reason else ''}\n    {free} MiB"
                f" free | {used} MiB used | {d.total_bytes >> 20} MiB total |"
                f" {(d.cuda_bytes or d.total_bytes) >> 20} MiB CUDA |"
                f" {fmt(d.utilization, '%')} GPU |"
                f" {fmt(d.memory_utilization, '%')} memory activity | {status} |"
                f" {fmt(d.temperature_c, ' C')} | {fmt(d.power_w, ' W')}\n   "
                f" {cache} L2 | {peak} peak memory bandwidth | {bus}"
            )
        lines.extend(self._link_lines())
        return "\n".join(lines)

    def _link_lines(self):
        for link in self.links:
            peer = {True: "yes", False: "no", None: "unknown"}[link.peer]
            yield (
                f"[{link.source}] <-> [{link.target}] {link.description} | CUDA P2P"
                f" {peer}"
                + (
                    f" | measured {link.transfer_gbs:.2f} GB/s"
                    if link.transfer_gbs
                    else ""
                )
            )


def _as_text(value):
    return value.decode(errors="replace") if isinstance(value, bytes) else str(value)


def _bus(value):
    return _as_text(value).lower()[-12:]


def _core_estimate(capability, sms):
    # CUDA Samples Common/helper_cuda.h, _ConvertSMVer2Cores. Never
    # extrapolate a new, unlisted architecture from its product name.
    if capability in {(6, 0), (7, 0), (7, 2), (7, 5), (8, 0)}:
        return sms * 64
    if capability in {
        (5, 0),
        (5, 2),
        (5, 3),
        (6, 1),
        (6, 2),
        (8, 6),
        (8, 7),
        (8, 9),
        (9, 0),
        (10, 0),
        (10, 1),
        (10, 3),
        (10, 7),
        (11, 0),
        (12, 0),
        (12, 1),
    }:
        return sms * 128
    return None


_nominal = {}


def _spec(uuid, key, read, *args):
    """Keep scalar hardware specs for up to a minute, never a live sample.

    Querying the two nominal clock rates can cost more than all the load
    counters together. Re-resolve each UUID on every discovery. No handle,
    reader, array or CUDA ordinal is retained, including after a fork.
    """
    if not uuid:
        return read(*args)
    ident = os.getpid(), uuid, key
    now = time.monotonic()
    cached = _nominal.get(ident)
    if cached is not None and now < cached[0]:
        return cached[1]
    value = read(*args)
    if value:
        if len(_nominal) >= 512:
            _nominal.clear()
        _nominal[ident] = now + 60, value
    return value


def _driver_devices(lib):
    if cuda_devices_hidden():
        return (), {}
    if lib is None:
        raise OSError("CUDA driver unavailable")

    # Query the driver even when CuPy is absent. It observes the calling
    # process's real CUDA order, including masks, reordering and MIG.
    def call(name, *args):
        rc = getattr(lib, "cu" + name)(*args)
        if rc:
            raise OSError(f"cu{name} returned {rc}")

    n = ct.c_int()
    call("DeviceGetCount", ct.byref(n))
    devices, handles, peers = [], [], {}
    for i in range(n.value):
        handle = ct.c_int()
        call("DeviceGet", ct.byref(handle), i)
        handles.append(handle)

        def attr(key, handle=handle):
            value = ct.c_int()
            call("DeviceGetAttribute", ct.byref(value), key, handle)
            return value.value

        name, pci, uid = (
            ct.create_string_buffer(256),
            ct.create_string_buffer(32),
            ct.create_string_buffer(16),
        )
        total = ct.c_size_t()
        call("DeviceGetName", name, len(name), handle)
        call("DeviceGetPCIBusId", pci, len(pci), handle)
        call("DeviceTotalMem_v2", ct.byref(total), handle)
        call(
            (
                "DeviceGetUuid_v2"
                if hasattr(lib, "cuDeviceGetUuid_v2")
                else "DeviceGetUuid"
            ),
            uid,
            handle,
        )
        flags, active = ct.c_uint(), ct.c_int()
        try:
            call("DevicePrimaryCtxGetState", handle, ct.byref(flags), ct.byref(active))
        except (AttributeError, OSError):
            pass

        def optional(key, scale=1):
            # Some virtual devices omit clocks and detailed performance
            # attributes. A missing clock does not hide all visible GPUs.
            try:
                return attr(key) // scale or None
            except (AttributeError, OSError):
                return None

        ratio = optional(
            87
        )  # CU_DEVICE_ATTRIBUTE_SINGLE_TO_DOUBLE_PRECISION_PERF_RATIO
        devices.append(
            Device(
                i,
                _as_text(name.value),
                str(uuid.UUID(bytes=uid.raw)),
                _bus(pci.value),
                (attr(75), attr(76)),
                attr(16),
                total.value,
                clock_mhz=_spec(uid.raw, "clock", optional, 13, 1000),
                memory_mhz=_spec(uid.raw, "memory", optional, 36, 1000),
                memory_bus_bits=optional(37),
                context_active=bool(active.value),
                fp32_per_fp64=ratio,
                l2_bytes=optional(38),
            )
        )
    for i, left in enumerate(handles):
        for j in range(i + 1, len(handles)):
            right = handles[j]
            a, b = ct.c_int(), ct.c_int()
            try:
                call("DeviceCanAccessPeer", ct.byref(a), left, right)
                call("DeviceCanAccessPeer", ct.byref(b), right, left)
                peers[i, j] = bool(a.value and b.value)
            except (AttributeError, OSError):
                peers[i, j] = None
    return tuple(devices), peers


def _handle(nv, device):
    for prefix in ("GPU-", "MIG-"):
        handle = _try(nv, "DeviceGetHandleByUUID", prefix + device.uuid)
        if handle is not None:
            return handle
    return None


def _placement_inventory():
    """Read device, process, link and memory checks without extra sensor data."""
    from ._discovery import _placement_inventory as read

    return read(mygpu)


def _process_bytes(value):
    # NVML reports missing GPU memory as None or an unsigned sentinel.
    return value if type(value) is int and 0 <= value < 1 << 63 else None


def _process_sizes(values):
    sizes = [_process_bytes(n) for n in values]
    return tuple(sorted(sizes, key=lambda n: -1 if n is None else n, reverse=True))


def _sample(nv, handle, device, static):
    def read(name, *args):
        return _try(nv, "DeviceGet" + name, handle, *args)

    memory = (
        read("MemoryInfo", nv.nvmlMemory_v2) if hasattr(nv, "nvmlMemory_v2") else None
    )
    if memory is None:
        memory = read("MemoryInfo")
    util = read("UtilizationRates")
    details = not _placement_only.get()
    power = read("PowerUsage") if details else None
    energy = read("TotalEnergyConsumption") if details else None
    if type(energy) is not int or not 0 <= energy < (1 << 63):
        energy = None
    processes = read("ComputeRunningProcesses")
    sizes = _process_sizes(getattr(p, "usedGpuMemory", None) for p in processes or ())
    more = {}
    if details:
        more.update(
            current_sm_mhz=read("ClockInfo", getattr(nv, "NVML_CLOCK_SM", 1)),
            current_memory_mhz=read("ClockInfo", getattr(nv, "NVML_CLOCK_MEM", 2)),
            current_pcie_gen=read("CurrPcieLinkGeneration"),
            current_pcie_width=read("CurrPcieLinkWidth"),
            temperature_c=read("Temperature", 0),
        )
    if static:
        more.update(
            cores=_spec(device.uuid, "cores", read, "NumGpuCores"),
            pcie_gen=read("MaxPcieLinkGeneration"),
            pcie_width=read("MaxPcieLinkWidth"),
        )
    return replace(
        device,
        total_bytes=getattr(memory, "total", device.total_bytes),
        cuda_bytes=device.cuda_bytes or device.total_bytes,
        reserved_bytes=getattr(memory, "reserved", None),
        free_bytes=getattr(memory, "free", None),
        used_bytes=getattr(memory, "used", None),
        utilization=getattr(util, "gpu", None),
        memory_utilization=getattr(util, "memory", None),
        compute_processes=None if processes is None else len(processes),
        process_memory_bytes=sizes,
        power_w=None if power is None else round(power / 1000, 1),
        energy_mj=energy,
        **more,
    )


def _nvlinks(nv, handle):
    # An enabled link to another GPU is evidence for that pair only. A
    # switch endpoint alone does not prove reachability to every other GPU.
    result = {}
    switch_ports = 0
    for k in range(getattr(nv, "NVML_NVLINK_MAX_LINKS", 18)):
        enabled = _try(nv, "DeviceGetNvLinkState", handle, k)
        if enabled is None:
            break
        if enabled:
            kind = _try(nv, "DeviceGetNvLinkRemoteDeviceType", handle, k)
            if kind is not None and kind == getattr(
                nv, "NVML_NVLINK_DEVICE_TYPE_SWITCH", None
            ):
                switch_ports += 1
                continue
            pci = _try(nv, "DeviceGetNvLinkRemotePciInfo", handle, k)
            if pci is not None:
                bus = _bus(pci.busId)
                result[bus] = result.get(bus, 0) + 1
    return result, switch_ports


def _nv_route(nv, left, right, a, b, endpoints):
    """Require evidence for this pair before inferring any switched route."""
    (direct_a, ports_a), (direct_b, ports_b) = endpoints
    width = min(direct_a.get(b.pci_bus, 0), direct_b.get(a.pci_bus, 0))
    if width:
        return f"NV{width}", width, None
    index = getattr(nv, "NVML_P2P_CAPS_INDEX_NVLINK", None)
    ok = getattr(nv, "NVML_P2P_STATUS_OK", 0)
    if index is not None and all(
        _try(nv, "DeviceGetP2PStatus", x, y, index) == ok
        for x, y in ((left, right), (right, left))
    ):
        if ports_a and ports_b:
            return "NVSwitch", None, min(ports_a, ports_b)
        return "NVLink", None, None
    return None, None, None


def _host_affinity(nv, handles, devices):
    """Resolve preferred CPU memory nodes only for matched CUDA UUIDs."""
    scope = getattr(nv, "NVML_AFFINITY_SCOPE_NODE", None)
    if scope is None:
        return devices
    out = []
    for h, device in zip(handles, devices):
        if h is not None:
            affinity = _try(nv, "DeviceGetMemoryAffinity", h, 1, scope)
            if affinity is not None and len(affinity):
                bits = int(affinity[0])
                nodes = tuple(
                    j for j in range(8 * ct.sizeof(ct.c_ulong)) if (bits >> j) & 1
                )
                device = replace(device, host_numa_nodes=nodes)
        out.append(device)
    return tuple(out)


def _host_staging_only(peers):
    """Skip physical path detail only when it cannot affect any choice."""
    if not _placement_only.get() or not all(v is False for v in peers.values()):
        return False
    from ._link_probe import _has_samples
    from ._tuning import _has_profiles

    # Measured transfers and calibrated operation times both key their
    # records by physical identity. Always resolve that identity for them.
    return not (_has_samples() or _has_profiles())


def _sample_cards(nv, handles, devices, static):
    """Overlap independent NVML counters without retaining handles or workers."""
    rows = list(devices)
    present = [i for i, handle in enumerate(handles) if handle is not None]

    def read(indices):
        for i in indices:
            rows[i] = _sample(nv, handles[i], devices[i], static)

    # Overlap the costly energy query only for full device information.
    # Never initialize CUDA or make driver calls on the auxiliary thread.
    if (
        len(present) < 2
        or _placement_only.get()
        or not hasattr(nv, "nvmlDeviceGetTotalEnergyConsumption")
    ):
        read(present)
        return tuple(rows)

    errors = []

    def other():
        try:
            read(present[1::2])
        except BaseException as exc:
            errors.append(exc)

    worker = _start(other, "EGGPU NVML")
    try:
        read(present[::2])
    finally:
        if worker is not None:
            worker.join()
    if errors:
        raise errors[0]
    return tuple(rows)


def _nvml(devices, peers, static):
    import pynvml as nv

    _acquire(nv)
    count = _try(nv, "DeviceGetCount")
    driver = _try(nv, "SystemGetDriverVersion")
    handles = [_handle(nv, d) for d in devices]
    sampled = _sample_cards(nv, handles, devices, static)
    links = ()
    if static and _host_staging_only(peers):
        # A proven non-peer route always uses host staging. Keep CUDA
        # ordinals and every live load check. Do not claim a physical path.
        links = tuple(Link(i, j, False, "unknown") for i, j in peers)
    elif static:
        sampled = _host_affinity(nv, handles, sampled)
        if peers:
            links = _nvml_links(nv, handles, devices, peers)
    return sampled, links, count, _as_text(driver) if driver else None


def _nvml_links(nv, handles, devices, peers):
    paths = {0: "board", 10: "PIX", 20: "PXB", 30: "PHB", 40: "NODE", 50: "SYS"}
    links = []
    remote = [_nvlinks(nv, h) if h is not None else ({}, 0) for h in handles]
    for (i, j), peer in peers.items():
        path, width, switch_ports = "unknown", None, None
        if handles[i] is not None and handles[j] is not None:
            path, width, switch_ports = _nv_route(
                nv,
                handles[i],
                handles[j],
                devices[i],
                devices[j],
                (remote[i], remote[j]),
            )
            if path is None:
                ancestor = _try(
                    nv, "DeviceGetTopologyCommonAncestor", handles[i], handles[j]
                )
                path = paths.get(ancestor, "unknown")
        links.append(Link(i, j, peer, path, width, switch_ports=switch_ports))
    return tuple(links)


def _smi(args):
    return subprocess.run(
        ["nvidia-smi"] + args,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        check=True,
        text=True,
        timeout=3,
    ).stdout


def _number(value):
    try:
        return int(value)
    except ValueError:
        return None


def _fallback(devices):
    common = "--query-gpu=uuid,driver_version,memory.total,memory.free,memory.used,utilization.gpu,temperature.gpu"
    live = ",utilization.memory,clocks.current.sm,clocks.current.memory,pcie.link.gen.current,pcie.link.width.current,power.draw"
    fmt = "--format=csv,noheader,nounits"
    try:
        output = _smi([common + live, fmt])
    except subprocess.CalledProcessError:
        # Older system tools may lack one of the optional live counters.
        output = _smi([common, fmt])
    rows = list(csv.reader(output.splitlines(), skipinitialspace=True))
    lookup = {
        r[0][4:] if r[0].startswith("GPU-") else r[0]: r[2:]
        for r in rows
        if len(r) in (7, 13)
    }
    driver = rows[0][1] if rows and len(rows[0]) >= 2 else None
    devices = tuple(devices)
    if not any(d.uuid in lookup for d in devices):
        return devices, len(rows), driver
    try:
        try:
            apps = _smi(["--query-compute-apps=gpu_uuid,used_memory", fmt])
        except subprocess.CalledProcessError:
            apps = _smi(["--query-compute-apps=gpu_uuid", "--format=csv,noheader"])
        jobs = {}
        for fields in csv.reader(apps.splitlines(), skipinitialspace=True):
            if not fields:
                continue
            mib = _number(fields[1]) if len(fields) > 1 else None
            jobs.setdefault(fields[0].strip(), []).append(
                None if mib is None else mib << 20
            )
    except (OSError, subprocess.SubprocessError):
        jobs = None
    result = []
    for d in devices:
        if d.uuid in lookup:
            row = lookup[d.uuid]
            total, free, used, util, temp = map(_number, row[:5])
            mem_load = sm = memory_clock = gen = width = watts = None
            if len(row) == 11:
                mem_load, sm, memory_clock, gen, width = map(_number, row[5:10])
                try:
                    value = float(row[10])
                    if math.isfinite(value) and value >= 0:
                        watts = round(value, 1)
                except ValueError:
                    pass
            d = replace(
                d,
                total_bytes=d.total_bytes if total is None else total << 20,
                cuda_bytes=d.cuda_bytes or d.total_bytes,
                free_bytes=None if free is None else free << 20,
                used_bytes=None if used is None else used << 20,
                utilization=util,
                memory_utilization=mem_load,
                current_sm_mhz=sm,
                current_memory_mhz=memory_clock,
                current_pcie_gen=gen,
                current_pcie_width=width,
                power_w=watts,
                energy_mj=None,
                temperature_c=temp,
                compute_processes=(
                    None if jobs is None else len(jobs.get("GPU-" + d.uuid, ()))
                ),
                process_memory_bytes=(
                    ()
                    if jobs is None
                    else _process_sizes(jobs.get("GPU-" + d.uuid, ()))
                ),
            )
        result.append(d)
    return tuple(result), len(rows), driver


def _smi_topology(devices, links):
    """Map physical topo matrix headings to CUDA logical IDs by UUID."""
    rows = csv.reader(
        _smi(
            [
                "--query-gpu=uuid,index,pcie.link.gen.max,pcie.link.width.max",
                "--format=csv,noheader,nounits",
            ]
        ).splitlines(),
        skipinitialspace=True,
    )
    by_uuid = {r[0][4:]: r[1:] for r in rows if len(r) == 4 and r[0].startswith("GPU-")}
    sampled, physical = [], {}
    for d in devices:
        row = by_uuid.get(d.uuid)
        if row and row[0].isdigit():
            physical[d.id] = "GPU" + row[0]
            d = replace(d, pcie_gen=_number(row[1]), pcie_width=_number(row[2]))
        sampled.append(d)
    if not links or len(physical) < 2:
        return tuple(sampled), links
    try:
        table = _smi(["topo", "-m"])
    except (OSError, subprocess.SubprocessError):
        return tuple(sampled), links
    header, routes = [], {}
    for line in re.sub(r"\x1b\[[0-9;]*m", "", table).splitlines():
        fields = line.split()
        if not fields or not re.fullmatch(r"GPU\d+", fields[0]):
            continue
        if not header:
            header = fields
            continue
        for target, path in zip(header, fields[1:]):
            if re.fullmatch(r"NV\d+|SYS|NODE|PHB|PXB|PIX|SOC", path):
                routes[fields[0], target] = path
    mapped = []
    for link in links:
        a, b = physical.get(link.source), physical.get(link.target)
        path = routes.get((a, b))
        if path and path == routes.get((b, a)):
            width = int(path[2:]) if path.startswith("NV") else None
            link = replace(link, path=path, nvlinks=width)
        mapped.append(link)
    return tuple(sampled), tuple(mapped)


def _telemetry(devices, peers, static=True):
    if not static:
        # A missing UUID on refresh must not repeat the previous timestamp's
        # counters. A removed or restricted device has unknown activity.
        devices = tuple(
            replace(
                d,
                free_bytes=None,
                used_bytes=None,
                utilization=None,
                memory_utilization=None,
                current_sm_mhz=None,
                current_memory_mhz=None,
                current_pcie_gen=None,
                current_pcie_width=None,
                compute_processes=None,
                process_memory_bytes=(),
                temperature_c=None,
                power_w=None,
                energy_mj=None,
            )
            for d in devices
        )
    try:
        return (*_nvml(devices, peers, static), "NVML")
    except (ImportError, OSError):
        pass
    links = tuple(Link(i, j, peer, "unknown") for (i, j), peer in peers.items())
    try:
        sampled, count, driver = _fallback(devices)
        if static and sampled:
            try:
                sampled, links = _smi_topology(sampled, links)
            except (OSError, subprocess.SubprocessError):
                pass
        return sampled, links, count, driver, "nvidia-smi"
    except (OSError, subprocess.SubprocessError):
        return devices, links, None, None, "no telemetry"


def _verify(d):
    if not d.supported:
        return d
    if d.idle is not True:
        return replace(d, reason="check skipped: busy or unknown load")
    try:
        import cupy as cp

        with cp.cuda.Device(d.id):
            output = cp.zeros(1, dtype=cp.float64)
            kernel = cp.RawKernel(
                'extern "C" __global__ void probe(double* x){atomicAdd(x,1.0);}',
                "probe",
            )
            kernel((1,), (32,), (output,))
            if output.get()[0] != 32:
                raise RuntimeError("unexpected result")
    except Exception as exc:
        # CuPy compiler failures are not always RuntimeError subclasses.
        # Report the failed check on this card and continue with its peers.
        return replace(
            d,
            verified=False,
            supported=False,
            reason=f"check failed: {type(exc).__name__}",
        )
    return replace(d, verified=True)


def _report(lib, check):
    message = ""
    try:
        devices, peers = _driver_devices(lib)
    except (OSError, AttributeError):
        devices, peers = (), {}
        message = "CUDA unavailable. Check the driver and CUDA_VISIBLE_DEVICES."
    if not devices and not message:
        message = "No visible CUDA devices. Check CUDA_VISIBLE_DEVICES and the driver."
    from ._link_probe import _attach
    from ._link_probe import _attach_host

    sampled, links, count, driver, source = _telemetry(devices, peers)
    sampled = _attach_host(sampled, driver)
    links = _attach(sampled, links, driver)
    try:
        cupy = importlib.util.find_spec("cupy") is not None
    except (ImportError, ValueError):
        cupy = sys.modules.get("cupy") is not None
    result = []
    for d in sampled:
        reason = ""
        if d.capability < (6, 0):
            reason = "compute capability below 6.0"
        elif not cupy:
            reason = "install a matching CuPy package"
        if d.cores is None:
            estimate = _core_estimate(d.capability, d.sm_count)
            d = replace(d, cores=estimate, cores_estimated=estimate is not None)
        d = replace(d, supported=not reason, reason=reason)
        result.append(_verify(d) if check else d)
    return Inventory(tuple(result), links, count, source, driver, cupy, message)
