"""CPU-only checks of GPU placement and native resource accounting."""

from dataclasses import replace
from subprocess import CalledProcessError

import numpy as np
import pytest

import easygraph as eg


def _pair(mib):
    card = eg.gpu.Device(
        0,
        "GPU",
        "b",
        "",
        (8, 0),
        80,
        mib << 20,
        free_bytes=mib << 20,
        utilization=0,
        compute_processes=0,
        supported=True,
    )
    return eg.gpu.Inventory(
        (card, replace(card, id=1, uuid="a")), (), 2, "fixture", None, True
    )


def test_w2_prices_the_edited_column_without_applying_it():
    n = 65536
    row = np.arange(n + 1, dtype=np.int32)
    col = np.roll(row[:-1], -1)
    graphs = tuple(eg.gpu.from_csr(row, col, np.ones(n)) for _ in range(2))

    def preview(mib, updates):
        return eg.gpu.run(
            graphs,
            "w2",
            source=0,
            cycles=len(updates),
            updates=updates,
            dry_run=True,
            output="array",
            snapshot=_pair(mib),
        )

    # The budget requires separate cards. Only unit paths fit on either card.
    for updates in ([[]], [[(0, 1, 1)]], [[], [(0, 1, 2), (0, 1, 1)]]):
        first, path, other, revisit = preview(234, updates).steps
        assert first.devices and first.devices == path.devices == revisit.devices
        assert other.devices and other.devices != first.devices

    weighted = [[(0, 1, 2)]]
    tight = preview(234, weighted)
    assert [s.operation for s in tight.steps] == ["bfs", "sssp", "bfs", "sssp"]
    for step in tight.steps:
        if step.operation == "sssp":
            assert step.devices == ()
        else:
            assert step.devices and 0 < step.memory_per_device <= 234 << 20
    later = preview(234, [[], *weighted, [(0, 1, 1)]])
    assert not later.steps[1].devices and not later.steps[3].devices
    roomy = preview(512, weighted)
    assert all(s.devices and s.memory_per_device > 0 for s in roomy.steps)
    assert all(g.size(weight="weight") == n for g in graphs)
    graphs[0].update_weights([(0, 1, 2)])
    assert not preview(234, [[]]).steps[1].devices
    edited = graphs[0].run("sssp", source=0, dry_run=True, snapshot=_pair(512))
    required = edited.steps[0].memory_per_device
    assert required > 234 << 20
    assert (
        roomy.steps[1].memory_per_device == roomy.steps[3].memory_per_device == required
    )


def test_device_order_survives_an_independent_snapshot(monkeypatch):
    from easygraph.gpu import _cooperative

    inv = _pair(1024)
    monkeypatch.setattr(_cooperative, "mygpu", lambda: inv)
    graph = eg.gpu.from_csr([0, 1, 2, 2], [1, 0])
    with eg.gpu.use(devices=(1, 0)):
        live = graph.run("w1", source=0, cycles=1, dry_run=True)
        assert [s.devices for s in live.steps] == [(1, 0)] * 4
        single = graph.run("bfs", source=0, count=1, snapshot=inv, dry_run=True)
        assert len(single.steps[0].devices) == 1
        with pytest.raises(ValueError, match="Source node 99"):
            graph.run("bfs", source=99, dry_run=True)
        native = graph.run("w1", source=0, cycles=1, backend="native", dry_run=True)
        assert [s.devices for s in native.steps] == [(1, 0)] * 4


@pytest.mark.parametrize("legacy", [False, True])
def test_smi_queries_processes_and_topology_for_visible_matches(monkeypatch, legacy):
    from easygraph.gpu import _inventory

    calls = []

    def unavailable(*args):
        raise ImportError

    def query(args):
        calls.append(args)
        if args[0].startswith("--query-gpu=uuid,index"):
            return "GPU-a,3,4,16\nGPU-b,5,3,8\n"
        if args == ["topo", "-m"]:
            return "GPU3 GPU5\nGPU3 X NV2\nGPU5 NV2 X\n"
        if args[0].startswith("--query-gpu="):
            if legacy and len(calls) == 1:
                raise CalledProcessError(1, args)
            extra = "" if legacy else ",0,900,800,4,16,25"
            return (
                f"GPU-a,555,512,502,10,0,40{extra}\nGPU-b,555,512,512,0,0,40{extra}\n"
            )
        if legacy and "used_memory" in args[0]:
            raise CalledProcessError(1, args)
        return "GPU-a\n" if legacy else "GPU-a,10\n"

    monkeypatch.setattr(_inventory, "_nvml", unavailable)
    monkeypatch.setattr(_inventory, "_smi", query)
    cards = _pair(512).devices
    hidden = tuple(replace(d, uuid=f"x{d.id}") for d in cards)
    attempts = 2 if legacy else 1
    assert _inventory._fallback(()) == ((), 2, "555")
    assert len(calls) == attempts
    for matches in range(3):
        calls.clear()
        visible = cards[:matches] + hidden[matches:]
        sampled, links, count, driver, source = _inventory._telemetry(
            visible, {(0, 1): True}
        )
        assert (count, driver, source) == (2, "555", "nvidia-smi")
        apps = sum(args[0].startswith("--query-compute-apps=") for args in calls)
        assert apps == (attempts if matches else 0)
        assert calls.count(["topo", "-m"]) == (matches == 2)
        assert sampled[matches:] == visible[matches:]
        pcie = [(d.pcie_gen, d.pcie_width) for d in sampled[:matches]]
        assert pcie == [(3, 8), (4, 16)][:matches]
        path, width = ("NV2", 2) if matches == 2 else ("unknown", None)
        assert links == (eg.gpu.Link(0, 1, True, path, width),)
    assert [(d.id, d.compute_processes, d.idle) for d in sampled] == [
        (0, 0, True),
        (1, 1, False),
    ]
    assert sampled[1].process_memory_bytes == ((None,) if legacy else (10 << 20,))


def test_native_traffic_distinguishes_absent_and_zero():
    from easygraph.gpu._transfers import _digest_traffic
    from easygraph.gpu._transfers import _exchange
    from easygraph.gpu._transfers import _transfer_stats

    patch = {
        "per_device_delta": {
            0: {"patch_h2d_bytes": 4, "transfer_cache_hits": 0},
            1: {"patch_h2d_bytes": 8, "cow_d2d_bytes": None},
        },
        "after_counters": {0: {"transfer_cache_limit": 24, "transfer_cache_bytes": 0}},
    }
    assert _transfer_stats(patch) == {
        "patch_h2d_bytes": 12,
        "transfer_cache_hits": 0,
        "transfer_cache_bytes": 0,
    }
    patch = {"per_device_delta": {0: {}}, "after_counters": {0: {}}}
    assert _transfer_stats(patch) == {}
    patch["after_counters"][0] = {"transfer_cache_limit": 0, "transfer_cache_bytes": 0}
    assert _transfer_stats(patch) == {"transfer_cache_bytes": 0}
    patch["after_counters"] = {
        0: {"transfer_cache_bytes": 4},
        1: {"transfer_cache_bytes": 8},
        2: {"transfer_cache_bytes": None},
    }
    assert _transfer_stats(patch) == {"transfer_cache_bytes": 12}
    first = {"digest_h2d_bytes_first_prepare": 24}
    assert _digest_traffic(first) == {"digest_h2d_bytes": 24}
    assert _digest_traffic(dict(first, host_view_cache_hit=True)) == {
        "digest_h2d_bytes": 0
    }
    wcc = dict(
        communication_backend="host_staging",
        physical_transfer_bytes=0,
        wire_saved_bytes=7,
    )
    assert _exchange("wcc", (0, 1), wcc) == {
        "staged_payload_bytes": 0,
        "wcc_copy_saved_bytes": 14,
    }
    assert _exchange("wcc", (0,), wcc) == {}
    pr = dict(host_staging_bytes=0, peer_to_peer_bytes=0, nccl_halo_active=True)
    assert _exchange("pr", (1, 0), pr) == {}
    pr["nccl_halo_remote_logical_bytes"] = 0
    assert _exchange("pr", (1, 0), pr) == {"collective_delivery_bytes": 0}


def test_receipts_only_track_recency_for_bounded_retention():
    from easygraph.gpu._receipts import ReceiptRetentionController

    resident = {0: ["z", "a"], 1: ["b"]}

    class Backend:
        def cpp_egmgpu_managed_state_inventory(self, devices):
            rows = []
            for d in devices:
                names = resident[d]
                owners = [
                    dict(owner_id=k, graph_id=k, algorithm="bfs", kind="view")
                    for k in names
                ]
                allocations = [
                    dict(device_id=d, allocation_id=k, bytes=1, owners=[k])
                    for k in names
                ]
                rows.append(
                    dict(
                        device_id=d,
                        managed_resident_bytes=len(names),
                        catalog_idle_bytes=0,
                        owners=owners,
                        allocations=allocations,
                    )
                )
            total = sum(len(resident[d]) for d in devices)
            return dict(per_device=rows, managed_resident_bytes=total)

        def cpp_egmgpu_managed_evict(self, owner_ids, devices, **options):
            resident[devices[0]].remove(owner_ids[0])
            after = self.cpp_egmgpu_managed_state_inventory(devices)
            return dict(released_bytes=1, after_inventory=after)

    unbounded = ReceiptRetentionController(Backend(), [0, 1])
    first = unbounded.finish_query("z", "bfs")
    assert first["after_retention"]["managed_resident_bytes"] == 3
    assert not first["actions"] and not unbounded.last_use
    lru = ReceiptRetentionController(Backend(), [0], budgets={0: 2})
    lru.finish_query("z", "bfs")
    lru.finish_query("a", "bfs")
    resident[0].append("m")
    report = lru.finish_query("m", "bfs")
    assert report["actions"][0]["owner_ids"] == ["z"]
    assert report["after_retention"]["managed_resident_bytes"] == 2
    zero = ReceiptRetentionController(Backend(), [0, 1], budgets={0: 0, 1: 0})
    cleared = zero.finish_query("m", "bfs")
    assert cleared["control_counts"]["receipt_device_rows"] == 3
    fresh = unbounded.finish_query("m", "bfs")
    assert fresh["after_retention"]["managed_resident_bytes"] == 0
