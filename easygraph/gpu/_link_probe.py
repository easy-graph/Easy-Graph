"""Explicit point-to-point transfer calibration. Importing this module runs no CUDA."""

import os

from dataclasses import replace
from operator import index
from threading import RLock
from time import perf_counter


_samples = {}
_host_samples = {}
_failed_peers = set()
_lock = RLock()


def _reset():
    global _samples, _host_samples, _lock
    _samples = {}
    _host_samples = {}
    _failed_peers.clear()
    _lock = RLock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset)


def _has_samples():
    with _lock:
        return bool(_samples or _host_samples)


def _peer_result(devices, enabled):
    """Record CUDA mapping failures on cache misses for passive profile reads."""
    if enabled and not _failed_peers:
        return True
    with _lock:
        before = len(_failed_peers)
        if enabled:
            # Only the sorted pair refreshes the LRU entry used by WCC and
            # the probe. Other orders and larger groups have their own entries.
            _failed_peers.discard(devices)
        else:
            # A group can fail on just one edge. Only that pair is unusable.
            _failed_peers.add(tuple(sorted(devices)))
        if _samples and len(_failed_peers) != before:
            from ._cooperative import current

            config = current()
            if config is not None and config.pool is None:
                config.updated = float("-inf")
    return enabled


def _blocked(pair):
    if not _failed_peers or pair.peer is not True:
        return False
    a, b = pair.source, pair.target
    return (min(a, b), max(a, b)) in _failed_peers


def _device_key(card):
    return (
        card.uuid,
        card.pci_bus,
        card.name,
        card.capability,
        card.pcie_gen,
        card.pcie_width,
        card.host_numa_nodes,
    )


def _host_key(card, driver, affinity):
    return driver, _device_key(card), affinity


def _key(devices, link, driver, affinity):
    # Store results by physical identity. A changed CUDA_VISIBLE_DEVICES
    # ordering must not assign a measured rate to a different pair.
    endpoints = tuple(
        sorted((_device_key(devices[link.source]), _device_key(devices[link.target])))
    )
    key = (
        driver,
        endpoints,
        link.path,
        link.peer,
        link.nvlinks,
        link.switch_ports,
        affinity,
    )
    # Older peer samples could include host staging after a failed mapping.
    return key + ("direct",) if link.peer is True else key


def _attach(devices, links, driver):
    with _lock:
        if not _samples:
            return links
        by_id = {d.id: d for d in devices}
        affinity = _mask()
        return tuple(
            replace(
                pair,
                transfer_gbs=None
                if _blocked(pair)
                else _samples.get(_key(by_id, pair, driver, affinity)),
            )
            for pair in links
        )


def _affinity():
    try:
        return frozenset(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return None


def _mask():
    allowed = _affinity()
    return tuple(sorted(allowed)) if allowed is not None else None


def _attach_host(devices, driver):
    with _lock:
        if not _host_samples:
            return devices
        affinity = _mask()
        result = []
        for d in devices:
            pair = _host_samples.get(_host_key(d, driver, affinity))
            result.append(
                replace(d, upload_gbs=pair[0], download_gbs=pair[1]) if pair else d
            )
        return tuple(result)


def _host_rates(device, size, repeats):
    """Time pinned DMA separately from host packing. Verify the round trip."""
    from statistics import median

    import cupy as cp
    import numpy as np

    from ._cooperative_cuda import pinned_array

    with cp.cuda.Device(device), cp.cuda.Stream(non_blocking=True) as stream:
        src = pinned_array((size,), np.uint8)
        dst = pinned_array((size,), np.uint8)
        source = np.random.default_rng(194)
        for i in range(0, size, 1 << 20):
            span = src[i : i + (1 << 20)]
            span[:] = source.integers(0, 256, len(span), dtype=np.uint8)
        buf = cp.empty(size, dtype=cp.uint8)
        up, down = [], []
        try:
            for rep in range(repeats + 1):
                src[0] = rep
                dst[0] = 255
                start = perf_counter()
                buf.set(src, stream=stream)
                stream.synchronize()
                mid = perf_counter()
                buf.get(out=dst, stream=stream, blocking=False)
                stream.synchronize()
                end = perf_counter()
                if dst[0] != rep:
                    raise RuntimeError("Stale host transfer")
                up.append(mid - start)
                down.append(end - mid)
        finally:
            stream.synchronize()
        if not np.array_equal(src, dst):
            raise RuntimeError("Host transfer verification failed")
    return size * 1.0e-9 / median(up[1:]), size * 1.0e-9 / median(down[1:])


def _rate(src, dst, size, repeats, peer):
    """Wall time for a completed point-to-point message, including staging."""
    from statistics import median

    import cupy as cp
    import numpy as np

    from ._cooperative_cuda import can_read_peers
    from ._cooperative_cuda import pinned_array

    # Link.peer describes capability. A staged sample cannot price a direct
    # route, which can also have a different payload size (e.g. WCC).
    if peer and not can_read_peers(os.getpid(), (min(src, dst), max(src, dst))):
        return None
    with cp.cuda.Device(src):
        stream_out = cp.cuda.Stream(non_blocking=True)
        with stream_out:
            x = cp.full(size, 173, dtype=cp.uint8)
        stream_out.synchronize()
    with cp.cuda.Device(dst):
        stream_in = cp.cuda.Stream(non_blocking=True)
        y = cp.empty(size, dtype=cp.uint8)
    staging = None if peer else pinned_array((size,), np.uint8)
    samples = []
    for _ in range(repeats + 1):
        start = perf_counter()
        if not peer:
            with cp.cuda.Device(src):
                x.get(out=staging, stream=stream_out, blocking=False)
                stream_out.synchronize()
        with cp.cuda.Device(dst):
            if peer:
                cp.cuda.runtime.memcpyPeerAsync(
                    y.data.ptr, dst, x.data.ptr, src, size, stream_in.ptr
                )
            else:
                y.set(staging, stream=stream_in)
            stream_in.synchronize()
        samples.append(perf_counter() - start)
    with cp.cuda.Device(dst):
        if not bool((y == 173).all().item()):
            raise RuntimeError("GPU transfer verification failed")
    return size * 1e-9 / median(samples[1:])


def benchmark_links(
    *, devices=None, size=8 << 20, repeats=5, include_host=False, save=None
):
    """Time both directions between compatible, idle CUDA devices.

    Set include_host=True to measure pinned host transfers too. This also
    works with a single GPU and leaves CPU affinity unchanged. Upload and
    download rates exclude preparation of the host buffer.

    The returned Inventory has Link.transfer_gbs in decimal GB/s. This is
    the slower directional median of a completed transfer, including both
    legs on a host-staged route. Peer-capable pairs whose direct mapping
    fails are skipped. Later info() and recommend() calls use these rates
    in the same process. Pass save='links.json' to reuse the measurements
    in another process with load_links().
    """
    import numpy as np

    from . import _link_profile
    from ._cooperative import current
    from ._cooperative_cuda import can_read_peers
    from ._inventory import mygpu
    from ._ordinals import _ids

    if not isinstance(include_host, bool):
        raise TypeError("include_host must be True or False")
    if isinstance(size, (bool, np.bool_)) or isinstance(repeats, (bool, np.bool_)):
        raise ValueError("size and repeats must be integers")
    size, repeats = index(size), index(repeats)
    _link_profile.validate_probe(size, repeats)
    requested = _ids(devices)
    config = current()
    inventory = mygpu()
    idle = set(inventory.available)
    eligible = {
        d.id
        for d in inventory.devices
        if d.id in idle and d.free_bytes >= 3 * size + (256 << 20)
    }
    if requested is None and config is not None and config.requested is not None:
        eligible.intersection_update(config.requested)
    minimum = 1 if include_host else 2
    if requested is not None:
        if len(requested) < minimum or not set(requested).issubset(eligible):
            raise RuntimeError(
                f"Select at least {minimum} compatible idle GPU(s) with enough free"
                " memory"
            )
        eligible = set(requested)
    if len(eligible) < minimum:
        if save is not None:
            raise RuntimeError(
                f"Cannot record measurements. Need {minimum} compatible idle GPU(s)."
            )
        return replace(
            inventory,
            message=f"Link probe skipped. Need {minimum} compatible idle GPU(s).",
        )
    by_id = {d.id: d for d in inventory.devices}
    new = {}
    skipped = []
    host = {}
    affinity = _mask()
    if include_host:
        for d in sorted(eligible):
            host[_host_key(by_id[d], inventory.driver, affinity)] = _host_rates(
                d, size, repeats
            )
    refresh_peers = True
    for pair in inventory.links:
        a, b = pair.source, pair.target
        if a not in eligible or b not in eligible:
            continue
        key = _key(by_id, pair, inventory.driver, affinity)
        peer = pair.peer is True
        if peer and refresh_peers:
            # Recheck mappings once per explicit probe. Both directions and
            # subsequent executions share the freshly populated CUDA cache.
            can_read_peers.cache_clear()
            refresh_peers = False
        forward = _rate(a, b, size, repeats, peer)
        reverse = _rate(b, a, size, repeats, peer) if forward is not None else None
        if reverse is None:
            # Suppress stale direct rates, even if a file is reloaded before
            # a successful probe. Never write a failed mapping to the file.
            with _lock:
                _samples[key] = None
            skipped.append(f"{a}-{b}")
            continue
        new[key] = min(forward, reverse)

    # Drop a stale planner snapshot without discarding any prepared graph.
    if config is not None:
        config.updated = float("-inf")
    note = ""
    if skipped:
        note = f" Peer mapping unavailable. Skipped pairs {', '.join(skipped)}."
    if save is not None:
        if not new and not host:
            raise RuntimeError("No transfers were measured." + note)
        _link_profile.save(save, host, new, size, repeats)
    with _lock:
        _samples.update(new)
        _host_samples.update(host)
    return replace(
        inventory,
        devices=_attach_host(inventory.devices, inventory.driver),
        links=_attach(inventory.devices, inventory.links, inventory.driver),
        message=(
            "Load sampled before the probe. GPU pairs report the slower directional"
            " median."
            + note
        ),
    )


def load_links(path, *, max_age=86400):
    """Reuse measured bandwidths from a local JSON profile, without running kernels.

    Only entries matching the current driver, physical endpoints, route and
    CPU affinity are imported. Logical CUDA IDs may be reordered or masked.
    Reject profiles older than max_age seconds at load time. Utilization,
    memory pressure, visible IDs and support are always queried live.
    """
    from ._cooperative import current
    from ._inventory import mygpu
    from ._link_profile import select

    inventory = mygpu()
    by_id = {d.id: d for d in inventory.devices}
    affinity = _mask()
    paths = {
        _key(by_id, pair, inventory.driver, affinity): pair for pair in inventory.links
    }
    host, pairs = select(
        path,
        max_age,
        (_host_key(d, inventory.driver, affinity) for d in inventory.devices),
        paths,
    )
    with _lock:
        pairs = {
            k: v
            for k, v in pairs.items()
            if not _blocked(paths[k]) and _samples.get(k, 0) is not None
        }
        if not host and not pairs:
            raise ValueError("No matching transfer paths with usable peer access")
        _samples.update(pairs)
        _host_samples.update(host)
    config = current()
    if config is not None:
        config.updated = float("-inf")
    return replace(
        inventory,
        devices=_attach_host(inventory.devices, inventory.driver),
        links=_attach(inventory.devices, inventory.links, inventory.driver),
        message=(
            f"Loaded measurements for {len(host)} host path(s) and {len(pairs)} GPU"
            " pair(s)."
        ),
    )
