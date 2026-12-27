"""Count physical storage and transfers using native receipts without a GPU."""

from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest

import easygraph as eg

from easygraph.gpu import _native_run
from easygraph.gpu._free_memory import InputStorage
from easygraph.gpu.session import Session


def test_native_input_storage_is_physical_and_generation_aware():
    def inventory(keys):
        owners = [
            dict(owner_id=i, kind="view", algorithm="sssp", graph_id="g", generation=g)
            for i, g in enumerate((7, 8))
        ]
        owners.append({"owner_id": 2, "kind": "workspace"})
        return {
            "per_device": [
                {
                    "device_id": d,
                    "owners": owners,
                    "allocations": [
                        {"allocation_id": k, "owners": refs, "bytes": 64}
                        for k, refs in enumerate([[0, 1], [0], [1], [2]])
                        if k in keys
                    ],
                }
                for d in (0, 1)
            ]
        }

    # The same allocation IDs on two workers are distinct. Generations 7
    # and 8 share one allocation on each worker.
    counter = InputStorage(inventory({0, 1, 3}))
    boundary = {
        "before_retention": inventory(range(4)),
        "after_retention": inventory({0, 2}),
    }
    counter.record(boundary, {"id": "g", "generation": 8}, "sssp")
    assert (boundary["new_input_bytes"], boundary["reused_input_bytes"]) == (128, 128)
    counter.record(boundary, {"id": "g", "generation": 8}, "sssp")
    assert (boundary["new_input_bytes"], boundary["reused_input_bytes"]) == (0, 256)
    absent = {"before_retention": None, "after_retention": None}
    counter.record(absent, {"id": "g"}, "sssp")
    assert "new_input_bytes" not in absent and "reused_input_bytes" not in absent


def native_run(monkeypatch, requests, devices=(2, 5)):
    graph = eg.gpu.from_csr([0, 1, 2], [1, 0], [2.0, 3.0])
    base = SimpleNamespace(
        nodes=range(2), index=int, _native=SimpleNamespace(directed=True)
    )
    answers = {
        "bfs": [0, 1],
        "sssp": [0, 2],
        "wcc": [0, 0],
        "pr": [0.5, 0.5],
        "weighted_pr": [0.5, 0.5],
    }
    routes = {op: "g" for op in answers}
    monkeypatch.setattr(
        _native_run, "_prepare", lambda *a: ({"g": base}, {0: base}, {0: routes})
    )
    pending = iter(requests)

    def query(handle, method, args):
        expected, metrics = next(pending)
        assert handle == "g" and method == expected
        managed = {
            "new_input_bytes": 0,
            "reused_input_bytes": 3072,
            "after_retention": {"managed_resident_bytes": 3072},
            "actions": [],
        }
        return SimpleNamespace(
            values=np.array(answers[method], dtype=np.float64),
            backend_metrics=dict(metrics, resource_management=managed),
        )

    session = SimpleNamespace(
        query=query,
        inventory=lambda: {"managed_resident_bytes": 3072, "per_device": []},
    )
    monkeypatch.setattr(Session, "native", lambda *a, **kw: nullcontext(session))
    sequence = [
        ("pr", {"weight": "weight"}) if op == "weighted_pr" else op
        for op, _ in requests
    ]
    run = graph.run(
        sequence,
        source=0,
        output="array",
        devices=devices,
        backend="native",
        transfer_cache_bytes=128,
    )
    assert next(pending, None) is None
    assert [s.solver for s in run.steps] == [op for op, _ in requests]
    assert run.cache["new_input_bytes"] == 0
    assert run.cache["reused_input_bytes"] == len(requests) * 3072
    return run


def test_partition_exchange_uses_payload_receipts_and_preserves_unknowns(monkeypatch):
    wcc = dict(
        communication_backend="host_staging",
        physical_transfer_bytes=32,
        wire_saved_bytes=16,
    )
    bfs = dict(
        communication_backend="peer_to_peer",
        physical_transfer_bytes=45,
        payload_transfer_bytes=40,
        control_transfer_bytes=5,
    )
    halo = dict(
        communication_backend="nccl",
        nccl_halo_active=True,
        nccl_halo_remote_logical_bytes=130,
        host_staging_bytes=0,
        peer_to_peer_bytes=0,
    )
    # A scalar collective can coexist with staged halo copies.
    staged = dict(
        communication_backend="nccl",
        nccl_halo_active=False,
        host_staging_bytes=54,
        peer_to_peer_bytes=0,
    )
    zero = dict(communication_backend="peer_to_peer", payload_transfer_bytes=0)
    run = native_run(
        monkeypatch,
        [
            ("wcc", wcc),
            ("bfs", bfs),
            ("pr", halo),
            ("pr", staged),
            ("bfs", zero),
            ("bfs", {}),
        ],
    )
    assert [s.peer_payload_bytes for s in run.steps if s.operation == "bfs"] == [
        45 - 5,
        0,
        None,
    ]
    assert run.steps[0].staged_payload_bytes == run.steps[0].wcc_copy_saved_bytes == 32
    assert run.steps[2].collective_delivery_bytes == 130
    assert run.steps[2].staged_payload_bytes is None
    assert run.steps[3].staged_payload_bytes == 54
    assert run.steps[3].collective_delivery_bytes is None
    assert run.cache["staged_payload_bytes"] == 86
    assert run.cache["peer_payload_bytes"] == 40
    assert run.cache["collective_delivery_bytes"] == 130
    assert run.cache["wcc_copy_saved_bytes"] == 32

    single = native_run(
        monkeypatch, [("sssp", dict(zero, payload_transfer_bytes=512))], (2,)
    )
    assert single.steps[0].peer_payload_bytes is None
    assert "peer_payload_bytes" not in single.cache


@pytest.mark.parametrize("reused", [0, 8192])
def test_digest_traffic_excludes_reused_pages(monkeypatch, reused):
    first = dict(
        digest_h2d_bytes_first_prepare=8192 - reused,
        digest_reused_bytes_first_prepare=reused,
        digest_d2h_bytes_first_prepare=64,
    )
    run = native_run(
        monkeypatch,
        [
            ("weighted_pr", dict(first, host_view_cache_hit=False)),
            ("weighted_pr", dict(first, host_view_cache_hit=True)),
            ("weighted_pr", {}),
        ],
    )
    for key, expected in (
        ("digest_h2d_bytes", 8192 - reused),
        ("digest_reused_bytes", reused),
        ("digest_d2h_bytes", 64),
    ):
        assert [getattr(s, key) for s in run.steps] == [expected, 0, None]
        assert run.cache[key] == expected


def test_rank_traffic_separates_reuse_from_transfers(monkeypatch):
    full = {2: {"rank_sum_weight_full_h2d_bytes": 3200}}
    changes = {
        2: {"rank_sum_patch_h2d_bytes": 12, "rank_sum_cow_d2d_bytes": 1600},
        5: {"rank_sum_patch_h2d_bytes": 24, "patch_h2d_bytes": 60},
    }
    first = dict(
        initial_rank_h2d_bytes=0,
        initial_rank_resident_bytes=0,
        native_dynamic_patch={"per_device_delta": full},
    )
    second = dict(
        initial_rank_h2d_bytes=0,
        initial_rank_resident_bytes=16,
        native_dynamic_patch={"per_device_delta": changes},
    )
    run = native_run(monkeypatch, [("weighted_pr", first), ("weighted_pr", second)])
    assert [s.initial_rank_resident_bytes for s in run.steps] == [0, 16]
    assert [s.initial_rank_h2d_bytes for s in run.steps] == [0, 0]
    last = eg.gpu.last_execution()
    assert last["initial_rank_resident_bytes"] == 16
    assert last["initial_rank_h2d_bytes"] == 0
    assert run.cache["initial_rank_resident_bytes"] == 16
    assert run.cache["initial_rank_h2d_bytes"] == 0
    assert run.cache["rank_sum_weight_full_h2d_bytes"] == 3200
    assert run.cache["rank_sum_patch_h2d_bytes"] == 36
    assert run.cache["rank_sum_cow_d2d_bytes"] == 1600
    assert run.cache["patch_h2d_bytes"] == 60


def test_initial_rank_upload_and_missing_receipt(monkeypatch):
    key = "initial_rank_h2d_bytes"
    run = native_run(monkeypatch, [("weighted_pr", {key: n}) for n in (0, 16, 16)])
    assert [s.initial_rank_h2d_bytes for s in run.steps] == [0, 16, 16]
    assert eg.gpu.last_execution()[key] == 16
    assert run.cache[key] == 32

    legacy = native_run(monkeypatch, [("weighted_pr", {})])
    assert legacy.steps[0].initial_rank_h2d_bytes is None
    assert key not in eg.gpu.last_execution() and key not in legacy.cache


def test_packed_weight_uploads_are_a_subset_and_host_usage_is_a_gauge(monkeypatch):
    requests = [("sssp", {"native_dynamic_patch": {"per_device_delta": {}}})]
    for i in range(2):
        patch = {
            "per_device_delta": {
                2: {
                    "weight_full_h2d_bytes": 15,
                    "transfer_packed_h2d_bytes": 15,
                    "transfer_saved_h2d_bytes": 217,
                    "transfer_pair_bytes": 15,
                    "transfer_paired_values": 29,
                    "transfer_packed_uploads": 1,
                    "transfer_cache_hits": i,
                },
                5: {
                    "weight_full_h2d_bytes": 14,
                    "transfer_packed_h2d_bytes": 12,
                    "transfer_saved_h2d_bytes": 84,
                    "transfer_packed_uploads": 1,
                },
            },
            "after_counters": {
                2: {"transfer_cache_bytes": 15, "transfer_cache_limit": 20},
                5: {"transfer_cache_bytes": 12 - i, "transfer_cache_limit": 20},
            },
        }
        requests.append(("sssp", {"native_dynamic_patch": patch}))
    run = native_run(monkeypatch, requests)
    assert [s.weight_full_h2d_bytes for s in run.steps] == [None, 29, 29]
    assert [s.transfer_packed_h2d_bytes for s in run.steps] == [None, 27, 27]
    assert [s.transfer_cache_bytes for s in run.steps] == [None, 27, 26]
    state = run.cache
    assert state["weight_full_h2d_bytes"] == 58
    assert state["transfer_packed_h2d_bytes"] == 54
    assert state["transfer_saved_h2d_bytes"] == 602
    assert state["transfer_pair_bytes"] == 30
    assert state["transfer_paired_values"] == 58
    assert state["transfer_cache_hits"] == 1
    assert state["transfer_packed_uploads"] == 4
    assert state["peak_transfer_cache_bytes"] == 27
    assert "transfer_cache_bytes" not in state
    last = eg.gpu.last_execution()
    assert (
        last["transfer_cache_bytes"] == 26 and last["transfer_saved_h2d_bytes"] == 301
    )


@pytest.mark.parametrize("size", [False, -1, 1.2, 2**63])
def test_upload_limit_must_be_explicit_native_and_bounded(size):
    graph = eg.DiGraph()
    graph.add_edge(1, 2)
    with pytest.raises(ValueError, match="transfer_cache_bytes"):
        eg.gpu.run(
            graph,
            "bfs",
            source=1,
            backend="native",
            transfer_cache_bytes=size,
            dry_run=True,
        )
    with pytest.raises(ValueError, match="requires backend"):
        eg.gpu.run(graph, "bfs", source=1, transfer_cache_bytes=128, dry_run=True)
