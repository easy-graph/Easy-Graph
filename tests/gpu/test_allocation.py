"""Request history when W2 keeps a BFS view across weight commits."""

import pytest

from easygraph.gpu._controller import StateSwitchController


def _inventory(*graphs):
    owners = [
        dict(
            owner_id=name,
            graph_id=name,
            generation=7,
            kind="view",
            device_id=0,
            algorithm="bfs",
            active_leases=0,
        )
        for name in graphs
    ]
    allocations = [
        dict(
            allocation_id=name,
            owners=[name],
            bytes=16,
            device_id=0,
            catalog_retained=False,
            catalog_only_idle=False,
            catalog_external_references=0,
            inventoried_shared_references=0,
            untracked_shared_references=0,
        )
        for name in graphs
    ]
    total = 16 * len(graphs)
    row = dict(
        device_id=0,
        owners=owners,
        allocations=allocations,
        managed_resident_bytes=total,
    )
    return dict(per_device=[row], devices=[0], managed_resident_bytes=total)


@pytest.mark.parametrize(
    "policy", ["closure", "closure_search", "closure_refault", "gdsf"]
)
def test_weight_commit_changes_demand_without_replacing_bfs_view(policy):
    ctl = StateSwitchController(None, [0], {0: 32}, policy=policy)
    ctl.inventory = lambda: _inventory("G-edges", "H-edges")

    def release(ids, devices):
        assert (ids, devices) == (["G-edges"], [0])
        return dict(after_inventory=_inventory("H-edges"), released_bytes=16)

    ctl.evict = release

    def bfs(graph, logical=None):
        ctl.set_request(graph, "bfs", {"source": 0}, generation=7, logical=logical)
        return ctl.finish_query(graph, "bfs")

    for _ in range(5):
        bfs("H-edges")
    for _ in range(2):
        bfs("G-edges", ("G", "v0"))
    # Equal-sized views. Only the current version doubles, so G costs
    # 2 + 2 < 5. Merging versions would make G cost 6 and evict H.
    ctl.budgets[0] = 16
    result = bfs("G-edges", ("G", "v1"))
    assert result["history_stats"]["distinct_requests"] == 3
    [decision] = result["decisions"]
    chosen = decision["chosen"]
    assert chosen["last_use"] == 8
    assert chosen["estimated_reacquire_demand"] == 4
    assert chosen["affected_requests"] == [
        dict(signature=["G", "bfs", '{"source":0}', "v0"], count=2, demand=2),
        dict(signature=["G", "bfs", '{"source":0}', "v1"], count=1, demand=2),
    ]
    assert result["after_retention"]["managed_resident_bytes"] == 16
    assert result["actions"][0]["prediction_error_bytes"] == 0


def test_request_expires_from_old_holder_but_stays_in_worker_pool():
    state = _inventory("edges")
    row = state["per_device"][0]
    view = row["owners"][0]
    row["owners"].extend(
        [
            dict(view, owner_id="next", generation=8),
            dict(view, owner_id="pool", graph_id="", kind="workspace"),
        ]
    )
    ctl = StateSwitchController(None, [0])
    ctl.inventory = lambda: state

    def bfs(generation):
        ctl.set_request("edges", "bfs", generation=generation, logical=("G", "v1"))
        ctl.finish_query("edges", "bfs")

    bfs(7)
    for _ in range(31):
        bfs(8)
    assert ctl.last_use == {"edges": 1, "next": 32, "pool": 32}
    assert ctl._demand(row, ["edges", "next", "pool"], union=True)[0] == 64
    bfs(8)
    assert ctl._demand(row, ["edges"], union=True)[0] == 1
    assert ctl._demand(row, ["next", "pool"], union=True)[0] == 64


def test_logical_name_cannot_acknowledge_a_physical_completion():
    ctl = StateSwitchController(None, [0])
    ctl.inventory = lambda: _inventory("edges")
    ctl.set_request("edges", "bfs", generation=7, logical=("G", "v1"))
    with pytest.raises(RuntimeError, match="native completion"):
        ctl.finish_query("G", "bfs")
    assert not ctl.history


def test_equal_byte_receipt_cannot_release_the_wrong_owner():
    ctl = StateSwitchController(None, [0], {0: 16})
    ctl.inventory = lambda: _inventory("G", "H")

    def wrong(ids, devices):
        assert ids == ["H"]
        # Keep the allocation identity the controller expects, but attach
        # it to the wrong remaining view. Byte and allocation checks pass.
        state = _inventory("H")
        state["per_device"][0]["allocations"][0]["allocation_id"] = "G"
        return dict(after_inventory=state, released_bytes=16)

    ctl.evict = wrong
    ctl.set_request("G", "bfs", generation=7)
    with pytest.raises(RuntimeError, match="prediction/receipt mismatch"):
        ctl.finish_query("G", "bfs")


@pytest.mark.parametrize("planned", [False, True])
def test_public_w2_with_host_commits_and_cpu_workers(monkeypatch, tmp_path, planned):
    """Real host commits and controller. Only the worker ABI is simulated."""
    from pathlib import Path

    import numpy as np

    from easygraph.gpu import session
    from easygraph.gpu._native import _OUTPUT_SWITCHES
    from easygraph.gpu.io import write_partitioned_graph
    from tests.gpu.test_dmaintain import Workers
    from tests.gpu.test_static_native_encoding import NativeDouble

    native = pytest.importorskip("cpp_easygraph")
    if not hasattr(native, "cpp_egmgpu_commit_weights_memory") or not hasattr(
        getattr(native, "_EGMGPUPartitionCSR", None), "_column"
    ):
        pytest.skip("requires native host commits")
    for key in _OUTPUT_SWITCHES["bfs"] + _OUTPUT_SWITCHES["sssp"]:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[2] / "scripts/gpu")
    )
    import verify_w2_history

    class RingWorkers(Workers):
        _eggpu_result_abi = 1
        uploaded = 0
        cpp_egmgpu_commit_weights_memory = staticmethod(
            native.cpp_egmgpu_commit_weights_memory
        )

        def _inventory(self, devices):
            state = super()._inventory(devices)
            state["per_device"][0]["counters"][
                "dynamic.weight_full_h2d_bytes"
            ] = self.uploaded
            return state

        def view(self, graph, op):
            key = f"0/{graph.graph_id}/{graph.generation}/{op}"
            hit = key in self.live
            if not hit and op == "sssp":
                self.uploaded += graph.adjacency_count * 8
            self.live[key] = dict(
                owner_id=key,
                kind="view",
                algorithm=op,
                device_id=0,
                graph_id=graph.graph_id,
                generation=graph.generation,
                active_leases=0,
            )
            return [dict(device_id=0, device_view_cache_hit=hit)]

        def cpp_egmgpu_partitioned_bfs(self, graph, source, *, devices, **options):
            n = graph.vertex_count
            col = graph.partition(0)._column("indices", slice(None))
            values = np.full(n, np.inf)
            v = source
            for distance in range(n):
                values[v] = distance
                v = col[v]
            return dict(
                values_dense=values,
                devices_used=devices,
                unreachable_vertex_count=0,
                per_device=self.view(graph, "bfs"),
                output_representation="owning_fp64_dense",
                host_assembly="workers",
                result_assembly="direct",
                output_mode="move",
                bfs_worker_public_output=dict(
                    version="native_bfs_worker_public_fp64_v1",
                    requested="1",
                    eligible=True,
                    used=True,
                    reason="complete_private_worker_scatter",
                    producer="numpy_owned_fp64_worker_scatter_normalize",
                    complete_vertices=n,
                    checked_vertices=n,
                    unreachable_vertices=0,
                    invalid_vertices=0,
                    values_bytes=n * 8,
                    intermediate_int64_bytes_avoided=n * 8,
                    intermediate_payload_read_write_bytes_avoided=n * 16,
                ),
            )

        def cpp_egmgpu_partitioned_sssp(
            self, graph, *args, public_fp64_output, **kwargs
        ):
            part = graph.partition(0)
            path = write_partitioned_graph(
                graph.vertex_count,
                list(enumerate(part._column("indices", slice(None)))),
                tmp_path / str(len(self.deltas)),
                weights=part._column("weights", slice(None)),
                directed=True,
                graph_id=graph.graph_id,
            )
            result = NativeDouble.cpp_egmgpu_partitioned_sssp(
                self, path, *args, **kwargs
            )
            result["per_device"] = self.view(graph, "sssp")
            result["sssp_native_output_ownership"].update(
                requested="1",
                used=True,
                reason="private_numpy_owner",
                producer="numpy_owned_fp64_worker_scatter",
            )
            return result

    workers = RingWorkers()
    monkeypatch.setattr(session, "_native_extension", lambda cpp: workers)
    report = verify_w2_history.run(1, planned)
    assert [row["weight_full_h2d_bytes"] for row in report["traffic"]] == [
        0,
        64,
        0,
        0,
    ] * 2
    assert workers.starts == 1 and not workers.running
