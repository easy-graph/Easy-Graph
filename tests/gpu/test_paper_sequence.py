"""CPU checks for ICDE request order, FP64 inputs and benchmark accounting."""

import hashlib
import importlib.util
import json

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def bench(monkeypatch):
    pytest.importorskip("resource")
    folder = Path(__file__).resolve().parents[2] / "scripts" / "gpu"
    monkeypatch.syspath_prepend(str(folder))
    spec = importlib.util.spec_from_file_location(
        "state", folder / "benchmark_state.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_fp64_archive_and_independent_checks(bench, monkeypatch, tmp_path):
    row = np.array([0, 1, 2], dtype="<i4")
    col = np.array([1, 0], dtype="<i4")
    costs = np.array([1, 16], dtype="<f8")
    digests = []
    for key, data in zip(("offsets", "indices", "weights"), (row, col, costs)):
        data.tofile(tmp_path / (key + ".bin"))
        digests.append(hashlib.sha256(data).hexdigest())
    monkeypatch.setitem(bench.DATASETS, "test", (2, 2, True, *digests))
    compact, original = bench.read_dataset(tmp_path)
    arrays, preserved = bench.read_dataset(tmp_path, preserve_fp64=True)
    assert original == preserved and compact[2].dtype == np.uint8
    assert arrays[2].dtype == np.float64 and not arrays[2].flags.writeable
    assert bench.validate("sssp", [16, 0], *arrays, 1) == 2
    assert bench.validate("weighted_pr", [0.5, 0.5], *arrays, 1) < 1e-15
    # The stationary distribution here is independent of the two weights.
    # Invalid costs must be rejected even when a residual would otherwise pass.
    for value in (0, 1.5, 17, np.inf, np.nan):
        for op, result in (("sssp", [0, 1]), ("weighted_pr", [0.5, 0.5])):
            with pytest.raises(ValueError, match="w16"):
                bench.validate(op, result, row, col, np.array([1.0, value]), 0)
    costs[::-1].tofile(tmp_path / "weights.bin")
    with pytest.raises(ValueError, match="SHA-256"):
        bench.read_dataset(tmp_path, preserve_fp64=True)


def test_check_inputs_and_settings(bench, capsys, monkeypatch):
    bench.main(["q4", "--icde", "--smoke", "--check-inputs"])
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [r["graph"] for r in rows] == ["US", "OR", "IN", "UK"]
    assert all(r["synthetic"] and r["weight_bytes"] == 8 * r["arcs"] for r in rows)
    cap = "EGMGPU_SHARED_DEVICE_CACHE_BYTES"
    monkeypatch.delenv(cap, raising=False)
    with bench._worker_settings(512):
        assert bench.os.environ[cap] == str(512 << 20)
        with bench._worker_settings(0):
            assert bench.os.environ[cap] == "0"
        assert bench.os.environ[cap] == str(512 << 20)
    assert cap not in bench.os.environ
    for extra in (
        ["--static-sssp", "f64"],
        ["--lookahead", "1"],
        ["--transfer-cache-mib", "1"],
        ["--length", "31"],
    ):
        with pytest.raises(SystemExit):
            bench.options(["q4", "--icde", "--smoke", "--check-inputs", *extra])


def test_request_order_and_prefixes(bench, monkeypatch):
    """Record only the API calls, without claiming a GPU execution."""

    class Journal:
        def __init__(self, items, **options):
            self.icde = items[0].icde
            self.session = SimpleNamespace(close=lambda: None)
            self.log = []
            self.warmup = []

        def query(self, graph, op, version=0, *args, **kwargs):
            self.log.append((graph.name, op, version))
            return {"traffic": {"patch_h2d_bytes": 0, "weight_full_h2d_bytes": 0}}

        def commit(self, graph, cycle, edges):
            self.log.append((graph.name, "commit", cycle + 1))

        def drop(self, graph, cycle, name):
            assert name == graph.name + str(cycle)

        def finish(self):
            return {"steps": self.log, "warmup": self.warmup}

    monkeypatch.setattr(bench, "Run", Journal)

    def runs(mode, *args):
        parsed = bench.options([mode, "--smoke", "--icde", "--check-inputs", *args])
        graphs = [
            SimpleNamespace(
                name=name,
                icde=True,
                w=np.ones(1),
                edits=lambda n, rho=1e-4: iter([([0], [2], [])] * n),
            )
            for name in parsed.graphs
        ]
        return list(bench.variants(parsed, graphs, 0))

    visit = ("bfs", "sssp", "wcc", "weighted_pr")
    for rho, cycles in (("0", 2), ("1e-6", 2), ("1e-4", 20), ("0.01", 2)):
        (result,) = runs("q3seq", "--rho", rho, "--treatments", "patch")
        assert result["warmup"] == [("IN", op, 0) for op in visit]
        assert result["steps"] == [
            ("IN", op, version)
            for version in range(1, cycles + 1)
            for op in ("commit", *visit)
        ]
    policies = ("none", "lru", "closure_lru", "gdsf", "closure")
    assert tuple(bench.options(["q4", "--smoke", "--check-inputs"]).policy) == policies
    order = [(g, op, 0) for g in ("US", "OR", "IN", "UK") for op in visit]
    sweep = runs("q4", "--policy", "closure", "--beta", "0", "0.25", "0.5", "0.75", "1")
    for result in sweep:
        assert result["steps"] == order * (8 if result["beta"] == 0.25 else 2)
    (prefix,) = runs("q4", "--policy", "closure", "--length", "32")
    assert prefix["steps"] == order * 2
    assert list(bench._q4_order("ABCD", 5))[-1] == ("A", "bfs")
    arms = runs("factorial")
    assert len({(arm["policy"], arm["route"]) for arm in arms}) == 4
    for arm in arms:
        assert arm["beta"] == 0.25
        assert arm["steps"] == [
            (g, op, version)
            for version in range(1, 9)
            for g in ("IN", "UK", "OR")
            for op in ("commit", *visit)
        ]


def test_native_file_rebuild_matches_memory_commit(bench):
    cpp = pytest.importorskip("cpp_easygraph")
    if not hasattr(cpp, "_load_verified_partition_snapshot"):
        pytest.skip("requires the native host snapshot loader")
    g = bench.Input("IN", (0, 1), None, icde=True)
    assert sum(g.receipt["fp64_bytes_by_device"].values()) == g.w.nbytes
    _, _, edits = next(g.edits())
    memory = cpp.cpp_egmgpu_commit_weights_memory(
        g.main._native, "IN1", g.main.updates(edits)
    )
    registered = {}

    def register(key, path):
        registered[key] = cpp._load_verified_partition_snapshot(
            str(path), path.read_bytes()
        )

    run = bench.Run.__new__(bench.Run)
    run.devices = g.devices
    run.log = []
    run.session = SimpleNamespace(
        register_snapshot=register, _backend=SimpleNamespace(graphs=registered)
    )
    run.rebuild_files(g, 0, g.w, edits)
    assert (
        registered["IN1u"].topology_signature
        == g.snapshots["INu"]._native.topology_signature
    )
    assert registered["IN1"].topology_signature == g.main._native.topology_signature
    assert registered["IN1"].weight_signature == memory["weight_sha256"]
    assert run.log[0]["fp64_bytes_by_device"] == g.receipt["fp64_bytes_by_device"]


def test_device_traffic_and_revisit_totals(bench):
    devices = (0, 1)
    empty = {
        "per_device": [
            dict(device_id=d, managed_resident_bytes=0, owners=[], allocations=[])
            for d in devices
        ]
    }
    control = dict(
        before_retention=empty,
        after_retention=empty,
        actions=[
            dict(devices=[0, 1], reason="lru"),
            dict(devices=[0], reason="idle_catalog"),
        ],
    )
    counters = {
        d: dict(
            abi_version=1,
            transfer_cache_limit=0,
            transfer_cache_bytes=0,
            shared_device_cache_budget_bytes=512 << 20,
        )
        for d in devices
    }
    delta = {
        0: dict(
            weight_full_h2d_bytes=32,
            patch_h2d_bytes=12,
            patch_positions=1,
            weight_reload_overlay_bytes=12,
        ),
        1: dict(patch_h2d_bytes=24, patch_positions=2, cow_d2d_bytes=40),
    }
    metrics = dict(
        resource_management=control,
        native_dynamic_patch=dict(after_counters=counters, per_device_delta=delta),
    )
    workers = bench._icde_devices(metrics, devices)
    assert workers[0]["idle_trims"] == 1 and not workers[1]["idle_trims"]
    counters[0]["transfer_packed_h2d_bytes"] = 4
    with pytest.raises(AssertionError):
        bench._icde_devices(metrics, devices)
    del counters[0]["transfer_packed_h2d_bytes"]
    for invalid in (
        dict(patch_positions=-1, patch_h2d_bytes=-12, weight_reload_overlay_bytes=-12),
        dict(rank_sum_patch_positions=-1, rank_sum_patch_h2d_bytes=-12),
        dict(cow_d2d_bytes=-8),
        dict(weight_reload_overlay_bytes=-1),
    ):
        with pytest.raises(AssertionError), pytest.MonkeyPatch.context() as patch:
            patch.setitem(delta, 0, invalid)
            bench._icde_devices(metrics, devices)
    traffic = dict(
        weight_full_h2d_bytes=32,
        patch_h2d_bytes=36,
        weight_reload_overlay_bytes=12,
        cow_d2d_bytes=40,
    )
    for graphs, rounds, expected in ((4, 8, 112), (4, 2, 16), (3, 8, 84), (1, 20, 76)):
        rows = [
            dict(
                op=op,
                graph=g,
                version=v,
                ms=1,
                required_view_bytes=41,
                reused_input_bytes=2,
                new_input_bytes=39,
                required_input_mapping_complete=True,
                traffic=traffic,
                removed_views=1,
                released_allocations=2,
                released=30,
                retired_bytes=0,
                controller_ms=0.5,
                evictions=2,
                per_device=workers,
            )
            for v in range(rounds)
            for g in range(graphs)
            for op in bench.VISIT
        ]
        totals = bench._icde_totals(rows, [])
        assert totals["revisit_queries"] == expected
        assert totals["revisit_preparation_bytes"] == expected * 39
        assert totals["weight_h2d_bytes"] == len(rows) * (32 + 36)
        assert totals["device_actions"] == 3 * len(rows)
        assert totals["idle_trims"] == len(rows)
        rows[-1].update(required_input_mapping_complete=False, new_input_bytes=None)
        partial = bench._icde_totals(rows, [])
        assert partial["revisit_mapping_observations"] == expected - 1
        assert partial["revisit_preparation_bytes"] is None
        assert partial["revisit_required_input_bytes"] is None
        assert partial["revisit_resident_required_input_bytes"] is None
        assert partial["new_graph_input_bytes"] is None
        assert partial["traffic"] == totals["traffic"]


@pytest.mark.parametrize("op", ["bfs", "wcc"])
def test_rebuild_transient_view_accounting(bench, op):
    """Replay native counters after the uncached view has gone out of scope."""
    from easygraph.gpu._free_memory import InputStorage

    devices = (0, 1)
    state = dict(per_device=[], managed_resident_bytes=0)
    ranks = []
    for d in devices:
        # An unrelated workspace survives during warm-up. Rank order may differ
        # from inventory order, and shared bytes exclude private route arrays.
        sizes = {op: 24 + 8 * d, "sssp": 128}
        state["per_device"].append(
            dict(
                device_id=d,
                managed_resident_bytes=sum(sizes.values()),
                counters={op + "_pool_active_fallbacks": 0},
                owners=[
                    dict(
                        owner_id=k,
                        kind="workspace",
                        policy="per_worker",
                        algorithm=k,
                        referenced_bytes=v,
                        active_leases=0,
                    )
                    for k, v in sizes.items()
                ],
                allocations=[
                    dict(allocation_id=k, bytes=v, owners=[k]) for k, v in sizes.items()
                ],
            )
        )
        state["managed_resident_bytes"] += sum(sizes.values())
        ranks.append(
            dict(
                device_id=d,
                resident_device_bytes=sizes[op] + 64 + 16 * d,
                device_view_cache_hit=False,
                shared_array_hits=0,
                shared_array_new_bytes=48,
                shared_array_retained_bytes=0,
            )
        )
    control = dict(
        before_retention=state,
        after_retention=state,
        actions=[],
        retention_policy="closure",
        control_counts={},
    )
    meta = {"id": "edges"}
    InputStorage(state).record(control, meta, op)
    counters = dict(
        abi_version=1,
        transfer_cache_limit=0,
        transfer_cache_bytes=0,
        shared_device_cache_budget_bytes=0,
    )
    metrics = dict(
        resource_management=control,
        private_output_adopted=True,
        devices_used=devices,
        per_device=ranks[::-1],
        native_dynamic_patch=dict(
            route="persistent_full",
            release=None,
            after_counters=dict.fromkeys(devices, counters),
            per_device_delta={d: {} for d in devices},
        ),
    )
    g = SimpleNamespace(
        name="G",
        directed=True,
        s=0,
        snapshots={},
        w=None,
        check=lambda *args: (1, "ok", "ok"),
    )
    run = bench.Run.__new__(bench.Run)
    run.icde, run.options, run.static_totals = True, {}, None
    run.devices, run.log, run.previous = devices, [], set()
    run.session = SimpleNamespace(
        _backend=SimpleNamespace(metadata={"Gu": meta}),
        query=lambda *args: SimpleNamespace(values=None, backend_metrics=metrics),
        close=lambda: None,
    )
    row = run.query(g, op)
    assert row["required_input_mapping_complete"]
    assert [row["per_device"][d]["required_input_bytes"] for d in devices] == [64, 80]
    assert row["required_view_bytes"] == row["new_input_bytes"] == 144
    assert (
        row["reused_input_bytes"]
        == row["estimated_new"]
        == row["new_view_input_bytes"]
        == 0
    )
    assert row["retained"] == {0: 152, 1: 160}

    run.warmup, run.log = run.log, []
    del ranks[1]["shared_array_hits"]
    partial = run.query(g, op, 1)
    assert partial["per_device"][0]["new_input_bytes"] == 64
    assert partial["per_device"][1]["new_input_bytes"] is None
    assert not partial["required_input_mapping_complete"]
    assert partial["required_view_bytes"] is None
    assert partial["new_input_bytes"] is partial["reused_input_bytes"] is None
    ranks[1]["shared_array_hits"] = 0
    run.query(g, op, 2)
    run.items, run.setup, run.transport = [], 0, "fixture"
    result = run.finish()
    assert result["warmup_mapping_complete"] and result["revisit_mapping_complete"]
    assert not result["query_mapping_complete"]
    assert result["totals"]["new_graph_input_bytes"] is None
    assert result["totals"]["revisit_preparation_bytes"] == 144
    assert result["totals"]["revisit_resident_required_input_bytes"] == 0


def test_recycled_addresses_are_not_resident_inputs(bench):
    """Replay the same allocation address across generation and release boundaries."""
    from easygraph.gpu._free_memory import InputStorage

    def snapshot(generation):
        counters = dict(
            abi_version=1,
            transfer_cache_limit=0,
            transfer_cache_bytes=0,
            shared_device_cache_budget_bytes=100,
        )
        row = dict(
            device_id=0,
            managed_resident_bytes=24,
            owners=[
                dict(
                    kind="view",
                    owner_id="B",
                    graph_id="edges",
                    generation=1,
                    algorithm="bfs",
                )
            ],
            allocations=[dict(allocation_id="slot", bytes=24, owners=["B"])],
        )
        if generation is not None:
            row["allocations"][0]["allocation_generation"] = generation
        return dict(per_device=[row], managed_resident_bytes=24), counters

    empty = dict(
        per_device=[
            dict(device_id=0, managed_resident_bytes=0, owners=[], allocations=[])
        ],
        managed_resident_bytes=0,
    )
    meta = {"id": "edges", "generation": 1}
    storage = InputStorage(empty)
    g = SimpleNamespace(
        name="G", s=0, snapshots={}, w=None, check=lambda *args: (1, "ok", "ok")
    )
    run = bench.Run.__new__(bench.Run)
    run.icde, run.options, run.static_totals = True, {}, None
    run.devices, run.log, run.previous = (0,), [], set()
    run.session = SimpleNamespace(_backend=SimpleNamespace(metadata={"Gu": meta}))

    def query(generation, release=False):
        state, counters = snapshot(generation)
        management = dict(
            before_retention=state,
            after_retention=state,
            actions=[],
            retention_policy="closure",
            control_counts={},
        )
        receipt = dict(released_bytes=24, after_inventory=empty) if release else None
        if receipt:
            storage.released(empty)
        storage.record(management, meta, "bfs")
        metrics = dict(
            resource_management=management,
            private_output_adopted=True,
            devices_used=[0],
            native_dynamic_patch=dict(
                route="lease_sparse",
                release=receipt,
                after_counters={0: counters},
                per_device_delta={0: {}},
            ),
        )
        run.session.query = lambda *args: SimpleNamespace(
            values=None, backend_metrics=metrics
        )
        row = run.query(g, "bfs")
        assert (
            row["new_input_bytes"]
            == row["estimated_new"]
            == row["new_view_input_bytes"]
        )
        assert row["reused_input_bytes"] == row["estimated_reused"]
        return row["new_input_bytes"], row["reused_input_bytes"]

    assert query(1) == (24, 0)
    assert query(1) == (0, 24)
    assert query(2) == (24, 0)
    assert query(None) == (24, 0)
    assert query(None, release=True) == (24, 0)
