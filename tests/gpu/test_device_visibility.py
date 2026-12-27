"""Device identity, live placement inputs and visibility without CUDA hardware."""

import sys

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from types import SimpleNamespace

import pytest

import easygraph as eg

from easygraph.gpu import Device
from easygraph.gpu import Inventory
from easygraph.gpu import Link
from easygraph.gpu import _discovery
from easygraph.gpu import _inventory


def _card():
    return Device(
        0,
        "CUDA",
        "0",
        "0",
        (8, 9),
        128,
        48 << 30,
        cores=16384,
        free_bytes=47 << 30,
        used_bytes=1 << 30,
        utilization=0,
        memory_utilization=0,
        supported=True,
        current_sm_mhz=1740,
        current_memory_mhz=10501,
        compute_processes=0,
    )


@pytest.mark.parametrize("mask", ["6", "6,2,5"])
def test_info_matches_visible_uuids_before_reading_topology(
    monkeypatch, tmp_path, mask
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask)
    uuids = ("six",) if mask == "6" else ("six", "two", "missing")
    devices = tuple(
        Device(i, "CUDA", uuid, str(i), (8, 9), 128, 48 << 30)
        for i, uuid in enumerate(uuids)
    )
    peers = {} if len(devices) == 1 else {(0, 1): False, (0, 2): True, (1, 2): False}
    order = []

    def handle(uuid):
        order.append(("uuid", uuid))
        if uuid == "GPU-six":
            return 6
        if uuid == "MIG-two":
            return 2
        raise OSError("unknown UUID")

    def load(h):
        order.append(("load", h))
        return SimpleNamespace(gpu={6: 3, 2: 89}[h], memory=5)

    nv = SimpleNamespace(
        NVMLError=OSError,
        NVML_AFFINITY_SCOPE_NODE=2,
        nvmlDeviceGetCount=lambda: 8,
        nvmlSystemGetDriverVersion=lambda: "test",
        nvmlDeviceGetHandleByIndex=lambda *a: pytest.fail("physical ID lookup"),
        nvmlDeviceGetHandleByUUID=handle,
        nvmlDeviceGetUtilizationRates=load,
        nvmlDeviceGetMemoryInfo=lambda h: SimpleNamespace(
            total=48 << 30, used=1 << 30, free=47 << 30
        ),
        nvmlDeviceGetComputeRunningProcesses=lambda h: [],
        nvmlDeviceGetPowerUsage=lambda h: 42300 + h * 100,
        nvmlDeviceGetTemperature=lambda h, sensor: 42 + h,
        nvmlDeviceGetTotalEnergyConsumption=lambda h: 12300 + h,
        nvmlDeviceGetMemoryAffinity=lambda h, n, s: order.append(("numa", h, n, s))
        or [9],
        nvmlDeviceGetTopologyCommonAncestor=lambda a, b: order.append(("link", a, b))
        or 50,
    )
    monkeypatch.setitem(sys.modules, "pynvml", nv)
    monkeypatch.setattr(_discovery, "_driver", lambda: object())
    monkeypatch.setattr(_discovery, "_init", lambda lib: lib)
    monkeypatch.setattr(_inventory, "_driver_devices", lambda lib: (devices, peers))
    monkeypatch.setattr(_inventory, "_acquire", lambda nv: None)
    monkeypatch.setattr(_inventory, "_verify", lambda d: pytest.fail("kernel check"))
    monkeypatch.setattr(_inventory, "_smi", lambda args: pytest.fail("unexpected SMI"))
    info = eg.gpu.info()
    assert info.physical_count == 8 and info.count == len(devices)
    assert [d.uuid for d in info.devices] == list(uuids)
    assert not list(tmp_path.iterdir())

    # Loads can overlap, but all of them precede NUMA and link queries.
    handles = [6] if len(devices) == 1 else [6, 2]
    lookups = ["GPU-six"]
    if len(devices) > 1:
        lookups.extend(["GPU-two", "MIG-two", "GPU-missing", "MIG-missing"])
    assert order[: len(lookups)] == [("uuid", key) for key in lookups]
    rest = order[len(lookups) :]
    assert sorted(rest[: len(handles)]) == sorted(("load", h) for h in handles)
    topology = [("numa", h, 1, 2) for h in handles]
    if len(handles) == 2:
        topology.append(("link", 6, 2))
    assert rest[len(handles) :] == topology
    for d, h in zip(info.devices, handles):
        assert d.host_numa_nodes == (0, 3) and d.used_bytes == 1 << 30
        assert d.compute_processes == 0 and d.temperature_c == 42 + h
        assert d.power_w == pytest.approx(42.3 + h / 10)
        assert d.energy_mj == 12300 + h
    assert info.devices[0].utilization == 3 and info.devices[0].idle
    if len(devices) == 1:
        assert not info.links
    else:
        assert info.devices[1].utilization == 89 and info.devices[1].idle is False
        missing = info.devices[2]
        assert missing.idle is missing.utilization is missing.used_bytes is None
        assert missing.compute_processes is None and missing.host_numa_nodes == ()
        assert info.links == (
            Link(0, 1, False, "SYS"),
            Link(0, 2, True, "unknown"),
            Link(1, 2, False, "unknown"),
        )


def test_idle_and_live_counters_are_independent_of_memory_occupancy(monkeypatch):
    d = _card()
    nv = SimpleNamespace(
        NVMLError=OSError,
        nvmlDeviceGetMemoryInfo=lambda h: SimpleNamespace(
            total=d.total_bytes, free=d.free_bytes, used=d.used_bytes
        ),
        nvmlDeviceGetUtilizationRates=lambda h: SimpleNamespace(gpu=1, memory=49),
        nvmlDeviceGetClockInfo=lambda h, k: {1: 1560, 2: 5001}[k],
        nvmlDeviceGetCurrPcieLinkWidth=lambda h: 8,
        nvmlDeviceGetCurrPcieLinkGeneration=lambda h: 3,
        nvmlDeviceGetComputeRunningProcesses=lambda h: [],
    )
    a = _inventory._sample(nv, 0, d, False)
    assert d.idle and not a.idle
    assert (a.memory_utilization, a.current_sm_mhz, a.current_memory_mhz) == (
        49,
        1560,
        5001,
    )
    assert (a.current_pcie_width, a.current_pcie_gen) == (8, 3)
    row = "GPU-0, driver, 49152, 48128, 1024, 1, 40, 49, 1560, 5001, 3, 8, 19.53\n"
    monkeypatch.setattr(
        _inventory,
        "_smi",
        lambda args: row if args[0].startswith("--query-gpu") else "",
    )
    b = _inventory._fallback((d,))[0][0]
    assert b == replace(a, temperature_c=40, power_w=19.5)
    row = row.replace("19.53", "nan")
    assert _inventory._fallback((d,))[0][0].power_w is None
    monkeypatch.setattr(_inventory, "_nvml", lambda dev, *args: (dev, (), 0, None))
    old = _inventory._telemetry((a,), {}, False)[0][0]
    assert (
        old.memory_utilization is old.current_memory_mhz is old.current_sm_mhz is None
    )
    assert old.current_pcie_width is old.current_pcie_gen is old.idle is None


def test_anonymous_process_footprints_match_and_disappear(monkeypatch):
    d = _card()
    usages = (None, (1 << 64) - 1, 0, 500 << 20)
    nv = SimpleNamespace(
        NVMLError=OSError,
        nvmlDeviceGetComputeRunningProcesses=lambda h: [
            SimpleNamespace(pid=709832, usedGpuMemory=value) for value in usages
        ],
        nvmlDeviceGetProcessUtilization=lambda *a: pytest.fail("unexpected history"),
    )
    card = _inventory._sample(nv, 0, d, False)
    expected = (500 << 20, 0, None, None)
    assert card.process_memory_bytes == expected and card.compute_processes == 4
    assert card.idle is False
    result = Inventory((card,), (), 1, "NVML", "test", True)
    assert "709832" not in str(result.to_dict())
    responses = [
        "GPU-0,driver,49152,48128,1024,0,42",
        "GPU-7,700\nGPU-0,N/A\nGPU-0,0\nGPU-0,500\nGPU-0,[Insufficient Permissions]",
    ]
    monkeypatch.setattr(_inventory, "_smi", lambda args: responses.pop(0))
    sampled = _inventory._fallback((d,))[0][0]
    assert sampled.compute_processes == 4 and sampled.process_memory_bytes == expected
    monkeypatch.setattr(_inventory, "_nvml", lambda dev, *args: (dev, (), 0, None))
    gone = _inventory._telemetry((card,), {}, False)[0][0]
    assert (
        gone.compute_processes is None
        and gone.process_memory_bytes == ()
        and gone.idle is None
    )


@pytest.mark.parametrize("mask", ["", "-1"])
def test_cpu_mask_overrides_cached_runtime_and_cached_selection(monkeypatch, mask):
    from easygraph._gpu_context import cuda_devices_hidden
    from easygraph._gpu_context import require_cuda_visibility
    from easygraph.gpu import _cooperative

    cfg = _cooperative.Configuration(None, None)
    cfg.devices = (0, 1)
    monkeypatch.setenv("EASYGRAPH_ENABLE_GPU", "1")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask)
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace())
    monkeypatch.setattr(
        _discovery, "_driver", lambda: pytest.fail("unexpected CUDA driver lookup")
    )
    monkeypatch.setattr(
        _inventory, "_telemetry", lambda *a, **k: ((), (), 2, "test", "NVML")
    )
    from easygraph.utils import gpu_eggpu_backend

    monkeypatch.setattr(gpu_eggpu_backend, "_native_cuda_available", lambda: True)
    assert cuda_devices_hidden()
    assert not gpu_eggpu_backend.eggpu_backend_enabled()
    with pytest.raises(RuntimeError, match="CUDA_VISIBLE_DEVICES"):
        require_cuda_visibility()
    assert eg.gpu.info(check=True).count == 0
    assert not cfg.probe()
    assert not _cooperative.Configuration(None, None).probe()
    for request in (
        _cooperative.Configuration((1,), None),
        _cooperative.Configuration(None, None, 1),
    ):
        with pytest.raises(RuntimeError, match="CUDA_VISIBLE_DEVICES"):
            request.probe()
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    assert not cuda_devices_hidden() and cfg.probe() == (0, 1)
    assert gpu_eggpu_backend.eggpu_backend_enabled()


@pytest.mark.parametrize("mask", ["", "-1"])
def test_hidden_native_sessions_reject_work_but_allow_shutdown(monkeypatch, mask):
    from easygraph.gpu.session import Session

    extension = SimpleNamespace(__name__="cpp_easygraph")
    events = []
    owner = Session(
        SimpleNamespace(
            session_id="test", cpp=extension, close=lambda: events.append("closed")
        ),
        kind="native",
    )
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask)
    for factory in (Session.native, Session.native_static):
        with pytest.raises(RuntimeError, match="CUDA_VISIBLE_DEVICES"):
            factory({}, cpp=extension)
    with pytest.raises(RuntimeError, match="CUDA_VISIBLE_DEVICES"):
        Session.arena({}, budget_bytes=1024)
    with pytest.raises(RuntimeError, match="CUDA_VISIBLE_DEVICES"):
        owner.query("g", "bfs")
    owner.close()
    owner.close()
    assert events == ["closed"]


def test_placement_checks_live_load_without_limiting_concurrent_readers(monkeypatch):
    observed = []
    device = _card()
    active = []
    nv = SimpleNamespace(
        NVMLError=OSError,
        nvmlDeviceGetMemoryInfo=lambda h: SimpleNamespace(
            total=device.total_bytes, free=device.free_bytes, used=device.used_bytes
        ),
        nvmlDeviceGetUtilizationRates=lambda h: SimpleNamespace(gpu=0, memory=0),
        nvmlDeviceGetComputeRunningProcesses=lambda h: active,
        nvmlDeviceGetPowerUsage=lambda h: observed.append(h) or 42300,
        nvmlDeviceGetTotalEnergyConsumption=lambda h: 83291,
    )

    def full():
        return _inventory._sample(nv, 0, device, True)

    def during_placement():
        from contextvars import Context

        with ThreadPoolExecutor(max_workers=1) as pool:
            sample = pool.submit(Context().run, full)
            light = full()
            assert sample.result().power_w == 42.3
        return light

    monkeypatch.setattr(_inventory, "mygpu", during_placement)
    first = _inventory._placement_inventory()
    assert first.idle and first.power_w is None and first.energy_mj is None
    active.append(SimpleNamespace(usedGpuMemory=1024))
    second = _inventory._placement_inventory()
    assert not second.idle and second.compute_processes == 1
    assert observed == [0, 0]
    assert full().energy_mj == 83291
    assert observed == [0, 0, 0]


def test_stale_energy_is_cleared_on_fallback(monkeypatch):
    device = _card()
    nv = SimpleNamespace(
        NVMLError=OSError, nvmlDeviceGetTotalEnergyConsumption=lambda h: 431799
    )
    active = _inventory._sample(nv, 0, device, False)
    assert active.energy_mj == 431799
    nv.nvmlDeviceGetTotalEnergyConsumption = lambda h: (1 << 64) - 1
    assert _inventory._sample(nv, 0, active, False).energy_mj is None
    monkeypatch.setattr(_inventory, "_nvml", lambda d, *a: (d, (), 0, None))
    assert _inventory._telemetry((active,), {}, False)[0][0].energy_mj is None


@pytest.mark.parametrize(
    "changes,idle,reason",
    [
        ({}, True, ""),
        ({"free_bytes": 189}, False, "under 95% of usable VRAM free"),
        ({"compute_processes": 1, "utilization": 0}, False, "1 process"),
        ({"compute_processes": 3, "utilization": 80}, False, "3 processes"),
        ({"memory_utilization": 6}, False, "memory I/O above 5%"),
        ({"memory_utilization": None}, True, ""),
        ({"utilization": 6}, False, "GPU activity above 5%"),
        ({"utilization": None}, None, "GPU activity unavailable"),
        ({"compute_processes": None}, None, "process count unavailable"),
        ({"free_bytes": None}, None, "free VRAM unavailable"),
        (
            {"compute_processes": None, "free_bytes": 0},
            False,
            "under 95% of usable VRAM free",
        ),
        ({"utilization": None, "memory_utilization": 85}, False, "memory I/O above 5%"),
    ],
)
def test_load_reason_follows_live_status(changes, idle, reason):
    base = replace(
        _card(),
        total_bytes=211,
        reserved_bytes=11,
        free_bytes=190,
        utilization=5,
        memory_utilization=5,
    )
    card = replace(base, **changes)
    inv = Inventory((card,), (), 1, "NVML", "test", True)
    assert card.idle is idle and card.idle_reason == reason
    data = inv.to_dict()
    assert data["available"] == ((0,) if idle else ())
    assert data["devices"][0]["idle"] is idle
    assert data["devices"][0]["idle_reason"] == reason
    if reason:
        assert reason in str(inv) and reason in inv._repr_html_()
    data["devices"][0]["name"] = "custom"
    assert inv.to_dict()["devices"][0]["name"] == base.name
