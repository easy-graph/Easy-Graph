"""CPU-only checks for ordered placement and device result ownership."""

from dataclasses import replace

import numpy as np
import pytest

import easygraph as eg

from easygraph.gpu import _cooperative
from easygraph.gpu import _planner
from easygraph.gpu import _tuning


def _inventory(*sizes):
    cards = tuple(
        eg.gpu.Device(
            i,
            "GPU",
            str(i),
            "",
            (8, 0),
            64,
            size,
            free_bytes=size,
            supported=True,
            utilization=0,
            compute_processes=0,
        )
        for i, size in enumerate(sizes)
    )
    return eg.gpu.Inventory(cards, (), len(cards), "fixture", None, True)


@pytest.fixture(scope="module")
def sparse_graph():
    n = 1 << 20
    return eg.gpu.from_csr(np.arange(n + 1, dtype="i4"), np.arange(n, dtype="i4"))


@pytest.mark.parametrize("size", [8, 9, 10])
def test_ordered_subsets_start_at_a_capable_result_owner(
    sparse_graph, size, monkeypatch
):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", ",".join(map(str, range(size))))
    sizes = [4 << 30] + [12 << 30] * (size - 1)
    if size == 10:
        # Only the first eligible owner fits. Later cards can still work.
        sizes[2:] = [4 << 30] * (size - 2)
    with eg.gpu.use(devices=tuple(range(size))):
        _cooperative.current().record_inventory(_inventory(*sizes))
        plan = eg.gpu.recommend(
            sparse_graph, "sssp", sources=range(1024), output="cupy", count=3
        )
        assert plan.devices == (1, 2, 3)
        assert all(c.devices[0] != 0 for c in plan.candidates)


@pytest.mark.parametrize("op", ["sssp", "bellman_ford"])
def test_device_paths_split_rows_above_host_matrix_limit(sparse_graph, op):
    inv = _inventory(12 << 30, 12 << 30)
    inv = replace(inv, devices=(replace(inv.devices[0], sm_count=128), inv.devices[1]))
    options = dict(snapshot=inv, sources=range(300), weight=None, count=2)
    (device,) = eg.gpu.recommend(sparse_graph, op, output="cupy", **options).candidates
    (host,) = eg.gpu.recommend(sparse_graph, op, output="array", **options).candidates
    assert device.work_share == pytest.approx((200 / 300, 100 / 300))
    assert not host.work_share and device.compute_score < host.compute_score


def test_wide_path_search_prices_the_same_stripes_as_isolated_groups(sparse_graph):
    inv = _inventory(*([12 << 30] * 9))
    cards = tuple(
        replace(d, sm_count=128, clock_mhz=2400 if d.id == 0 else 1800)
        for d in inv.devices
    )

    def best(pool):
        return eg.gpu.recommend(
            sparse_graph,
            "sssp",
            snapshot=replace(inv, devices=pool),
            sources=range(300),
            weight=None,
            count=3,
            output="cupy",
        ).candidates[0]

    # Two kinds of triples. The faster worker also has to deliver more rows.
    assert best(cards) == min(best(cards[:3]), best(cards[1:4]), key=lambda c: c.score)


def test_closeness_gather_needs_both_local_and_complete_vectors():
    # A portable profile needs only the number of selected positions, so
    # the 3 GiB result can be priced without materializing repeated labels.
    profile = eg.gpu.graph_profile(eg.gpu.from_csr([0, 1, 2], [1, 0]))
    query = dict(sources=range(3 << 27), output="cupy")
    small = _inventory(4 << 30, 4 << 30)
    plan = eg.gpu.recommend(profile, "closeness", snapshot=small, **query)
    assert plan.count == 1 and all(len(c.devices) == 1 for c in plan.candidates)
    with pytest.raises(RuntimeError, match="VRAM"):
        eg.gpu.recommend(profile, "closeness", snapshot=small, count=2, **query)
    # Card 0 fits the complete vector alone, but cannot own the gather.
    room = _inventory(4 << 30, 6 << 30)
    (pair,) = eg.gpu.recommend(
        profile, "closeness", snapshot=room, count=2, **query
    ).candidates
    assert pair.devices == (1, 0) and pair.memory_per_device >= 9 << 29


@pytest.mark.parametrize("weight", [None, "weight"])
def test_bitset_closeness_detaches_the_result_even_on_one_device(weight):
    profile = eg.gpu.GraphProfile(2048, 8192, 8192, True, 4, 4, 0, 4 / 2047, 2, 4096)
    options = dict(sources=range(1 << 28), snapshot=_inventory(4 << 30), weight=weight)
    # The 2 GiB scores are a slice of a buffer with a trailing hop counter.
    assert eg.gpu.recommend(profile, "closeness", output="array", **options).devices
    assert not eg.gpu.recommend(profile, "closeness", output="cupy", **options).devices


@pytest.mark.parametrize("output", ["array", "cupy"])
def test_closeness_checks_each_shard_on_its_own_card(output):
    graph = eg.gpu.from_csr([0, 1, 2], [1, 0])
    sources = (0, 1, 0) * 1000
    jobs = [("closeness", dict(sources=sources))]

    def fleet(worker, owner):
        inv = _inventory(worker, owner)
        return replace(
            inv, devices=(inv.devices[0], replace(inv.devices[1], sm_count=128))
        )

    def plan(inv, **placement):
        return graph.run(
            jobs, output=output, dry_run=True, snapshot=inv, keep="none", **placement
        )

    peak = plan(fleet(2 << 30, 2 << 30), count=2).steps[0].memory_per_device
    # The faster card keeps 2000 local rows, versus 1000 on the worker.
    # Only a CuPy result also needs all 3000 rows on the owner.
    worker = peak - 8 * (1000 + (len(sources) if output == "cupy" else 0))
    for placement in (dict(count=2), dict(devices=(1, 0))):
        (step,) = plan(fleet(worker, peak), **placement).steps
        assert step.devices == (1, 0) and step.memory_per_device == peak
        for inv in (fleet(worker - 1, peak), fleet(worker, peak - 1)):
            with pytest.raises(
                (RuntimeError, ValueError), match="VRAM|Insufficient free"
            ):
                plan(inv, **placement)
    if output == "cupy":
        assert plan(fleet(peak, peak - 1), count=2).devices == (0, 1)
        with pytest.raises(ValueError, match="GPU 1"):
            plan(fleet(peak, peak - 1), devices=(1, 0))


def test_tune_checks_the_worker_workspace_before_launch(sparse_graph, monkeypatch):
    from easygraph.gpu import _pipeline

    inv = _inventory(4 << 30, 12 << 30)
    options = dict(sources=range(1024), output="cupy")
    (pair,) = eg.gpu.recommend(
        sparse_graph, "sssp", snapshot=inv, count=2, **options
    ).candidates
    peak = pair.memory_per_device
    worker = peak - (8 << 30)

    def stop_before_launch(*args, **kwargs):
        assert _cooperative.current().requested == (1, 0)
        raise RuntimeError("reached calibration launch")

    monkeypatch.setattr(_pipeline, "run", stop_before_launch)
    for fresh, message in (
        (_inventory(worker, peak), "reached calibration launch"),
        (_inventory(worker - 1, peak), "No feasible devices"),
        (_inventory(worker, peak - 1), "No feasible devices"),
    ):
        # Only the refreshed reading sees the reduction in free memory.
        readings = iter((inv, fresh, fresh))
        monkeypatch.setattr(_tuning, "mygpu", readings.__next__)
        with pytest.raises(RuntimeError, match=message):
            eg.gpu.tune(sparse_graph, "sssp", counts=(2,), **options)


@pytest.mark.parametrize("op", ["sssp", "bellman_ford"])
def test_full_distance_matrix_is_live_even_when_discarded(sparse_graph, op):
    g = sparse_graph
    params = dict(sources=range(1024), weight=None)
    payload = len(g) * 1024 * np.dtype("float64").itemsize
    for devices in ((0,), (0, 1)):
        inv = _inventory(*([4 << 30] * len(devices)))
        args = dict(output="cupy", snapshot=inv)
        plan = eg.gpu.recommend(g, op, **params, **args)
        assert not plan.candidates and not plan.devices
        assert not eg.gpu.recommend(g, op, sources=iter(range(1024)), **args).devices
        assert eg.gpu.recommend(g, op, sources=[0] * 1024, **args).devices
        with pytest.raises(RuntimeError, match="VRAM"):
            eg.gpu.recommend(g, op, count=len(devices), **params, **args)
        with pytest.raises(RuntimeError, match="cupy"):
            g.run([(op, params)], dry_run=True, keep="none", **args)
        with pytest.raises(ValueError, match="Insufficient free memory"):
            g.run([(op, params)], devices=devices, dry_run=True, keep="none", **args)
        host = g.run([(op, params)], devices=devices, dry_run=True, snapshot=inv)
        assert host.steps[0].devices == devices
        assert host.retained_array_bytes == payload > host.steps[0].memory_per_device


def test_asymmetric_owner_and_worker_limits(sparse_graph):
    g = sparse_graph
    params = dict(sources=range(1024))
    jobs = [("sssp", params)]
    args = dict(output="cupy", dry_run=True)
    inv = _inventory(4 << 30, 12 << 30)
    plan = g.run(jobs, count=2, snapshot=inv, keep="none", **args)
    (step,) = plan.steps
    assert plan.devices == (1, 0) and plan.retained_array_bytes == 0
    assert step.array_bytes == 8 << 30
    peak = step.memory_per_device
    scratch = peak - step.array_bytes
    pinned = g.run(jobs, devices=(1, 0), snapshot=inv, **args)
    assert pinned.steps[0].memory_per_device == peak
    # Four 4 MiB distance rows can be widened together on a producer.
    for group in ((1,), (1, 0)):
        host = g.run(jobs, devices=group, snapshot=inv, dry_run=True)
        gpu = g.run(jobs, devices=group, snapshot=inv, **args)
        assert gpu.steps[0].memory_per_device >= (
            host.steps[0].memory_per_device + step.array_bytes + 4 * 8 * len(g)
        )
    with pytest.raises(ValueError, match="GPU 0"):
        g.run(jobs, devices=(0, 1), snapshot=inv, **args)
    with pytest.raises(ValueError, match="GPU 1"):
        g.run(jobs, devices=(1, 0), snapshot=inv, cycles=2, **args)
    last = g.run(jobs, devices=(1, 0), snapshot=inv, cycles=2, keep="last", **args)
    assert last.retained_array_bytes == step.array_bytes

    def rank(worker, owner, **options):
        return _planner._rank(
            eg.gpu.graph_profile(g),
            "sssp",
            params,
            _inventory(worker, owner),
            dense="cupy",
            count=2,
            **options,
        )

    for options in ({}, dict(measured={(0, 1): 0.1, (1, 0): 2.0})):
        assert rank(scratch, peak, **options).devices == (1, 0)
        with pytest.raises(RuntimeError, match="VRAM"):
            rank(scratch - 1, peak, **options)
        with pytest.raises(RuntimeError, match="VRAM"):
            rank(scratch, peak - 1, **options)

    # Fewer sources than cards route through a host matrix and a final upload.
    few = [("bellman_ford", dict(sources=(2, 0)))]
    group = dict(snapshot=_inventory(*([4 << 30] * 3)), devices=(2, 0, 1))
    host = g.run(few, dry_run=True, **group)
    gpu = g.run(few, **args, **group)
    assert gpu.steps[0].memory_per_device == host.steps[0].memory_per_device + 16 * len(
        g
    )


def test_dispatch_rechecks_output_and_current_free_memory(sparse_graph, monkeypatch):
    params = dict(sources=tuple(range(1024)), weight=None)
    monkeypatch.setattr(_cooperative, "perf_counter", lambda: 1.0)
    with eg.gpu.use(count=2, cache_bytes=0):
        config = _cooperative.current()
        config.devices = (0, 1)
        state = config.state(sparse_graph)
        config.record_inventory(_inventory(4 << 30, 12 << 30))
        token = _cooperative._array_output.set("cupy")
        try:
            chosen, _ = config.choose(state, "sssp", params)
            assert chosen == (1, 0)
            config.record_inventory(_inventory(4 << 30, 4 << 30))
            with pytest.raises(RuntimeError, match="VRAM"):
                config.choose(state, "sssp", params)
            _cooperative._array_output.set(True)
            chosen, _ = config.choose(state, "sssp", params)
            assert chosen == (0, 1)
        finally:
            _cooperative._array_output.reset(token)


def test_distinct_sources_before_lookup_and_unchanged_closeness_order(monkeypatch):
    inv = _inventory(4 << 30, 4 << 30)
    monkeypatch.setattr(_planner, "mygpu", lambda: inv)
    g = eg.Graph()
    g.add_edge("a", ("b", 2))
    g.add_node(0)
    labels = (("b", 2), 0, ("b", 2), "a")
    for op in ("sssp", "bellman_ford", "closeness"):
        ordered = labels if op == "closeness" else labels[:2] + labels[-1:]
        key = _tuning._key(g, op, dict(sources=ordered), True)
        _tuning._remember(g, key, inv, g._mutation_generation, {(1,): 2.5})
        result = eg.gpu.recommend(g, op, sources=iter(labels), output="array")
        assert result.devices == (1,)
        assert any(c.measured_ms == 2.5 for c in result.candidates)
        preview = eg.gpu.run(
            g,
            [(op, dict(sources=iter(labels)))],
            output="array",
            dry_run=True,
            snapshot=inv,
        )
        columns = 1 if op == "closeness" else len(g)
        assert preview.steps[0].array_bytes == 8 * len(ordered) * columns
    single = eg.gpu.recommend(g, "sssp", snapshot=inv)
    assert eg.gpu.recommend(g, "sssp", sources=[0] * 1024, snapshot=inv) == single
    assert eg.gpu.recommend(
        single.graph, "sssp", sources=iter(labels), snapshot=inv
    ).devices
    for op in ("sssp", "bellman_ford", "dijkstra", "bfs"):
        with pytest.raises(ValueError, match="Source node 'lost'"):
            eg.gpu.recommend(g, op, source="lost")
        if op in ("sssp", "bellman_ford"):
            with pytest.raises(ValueError, match="Source node 'lost'"):
                eg.gpu.recommend(g, op, sources=iter([0, "lost"]))


def test_recommendation_can_narrow_a_fixed_execution_scope(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")

    def unexpected():
        pytest.fail("re-read a current inventory")

    monkeypatch.setattr(_cooperative, "mygpu", unexpected)
    monkeypatch.setattr(_planner, "mygpu", unexpected)
    now = 1.0
    monkeypatch.setattr(_cooperative, "perf_counter", lambda: now)
    graph = eg.path_graph(5)
    inventory = _inventory(4 << 30, 4 << 30)
    _tuning._remember(
        graph,
        _tuning._key(graph, "wcc", {}, False),
        inventory,
        graph._mutation_generation,
        {(0, 1): 0.1, (1, 0): 1.0},
    )
    with eg.gpu.use(devices=iter((1, 0))):
        config = _cooperative.current()
        config.record_inventory(inventory)
        config.devices = config.requested
        assert eg.gpu.recommend(graph, "bfs", source=0).devices == (1,)
        for op in ("bfs", "wcc"):
            assert eg.gpu.recommend(graph, op, count=2).devices == (1, 0)
            plan = eg.gpu.run(graph, op, source=0, dry_run=True)
            assert plan.devices == plan.steps[0].devices == (1, 0)
            chosen, _ = config.choose(config.state(graph), op, {})
            assert chosen == plan.devices
        now += 4.0
        monkeypatch.setattr(_planner, "mygpu", lambda: _inventory(4 << 30))
        assert eg.gpu.recommend(graph, "bfs", source=0).devices == (0,)


def test_cupy_preview_requires_a_deliverable_result(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    g = eg.path_graph(5)
    inv = _inventory(4 << 30)
    work = [("closeness", dict(n_workers=2))]
    for jobs, snapshot in ((work, inv), ("closeness", _inventory())):
        with pytest.raises(RuntimeError, match="cupy"):
            eg.gpu.run(g, jobs, output="cupy", snapshot=snapshot, dry_run=True)
        host = eg.gpu.run(g, jobs, output="array", snapshot=snapshot, dry_run=True)
        assert not host.devices and host.retained_array_bytes == 40
    for output in ("cupy", "array"):
        plan = eg.gpu.recommend(
            g, "closeness", n_workers=2, output=output, snapshot=inv
        )
        assert not plan.candidates and "n_workers" in plan.reason
    monkeypatch.setattr(_cooperative, "mygpu", _inventory)
    for scope in ({}, dict(count=1), dict(devices=(1, 0))):
        unknown = eg.gpu.run(g, "closeness", output="cupy", dry_run=True, **scope)
        assert not unknown.device_results and "telemetry" in unknown.steps[0].reason
    for failed in (
        replace(inv, devices=(replace(inv.devices[0], verified=False),)),
        replace(inv, devices=(replace(inv.devices[0], capability=(5, 2)),)),
        replace(inv, cupy=False),
    ):
        monkeypatch.setattr(_planner, "mygpu", lambda: failed)
        assert not eg.gpu.recommend(g, "closeness").devices


def test_completed_native_inventory_is_detached_and_keeps_unknown_details():
    from easygraph.gpu._allocation_report import _native

    shared = dict(
        allocation_id="x",
        bytes=32,
        owners=["A", "B"],
        catalog_retained=False,
        catalog_external_references=0,
        inventoried_shared_references=0,
        untracked_shared_references=0,
        catalog_only_idle=False,
    )
    row = dict(
        device_id=1,
        managed_resident_bytes=32,
        allocations=[shared],
        owners=[
            dict(owner_id=k, kind="view", active_leases=0, device_id=1) for k in "AB"
        ],
    )
    other = dict(device_id=0, managed_resident_bytes=16)
    inventory = dict(per_device=[row, other], managed_resident_bytes=48)
    summary = _native(inventory, completed=True).to_dict()
    cache = dict(bytes=48, device_bytes={1: 32, 0: 16}, allocation_summary=summary)
    run = eg.gpu.Run((), 0.0, cache)
    shared["bytes"] = 0
    report = eg.gpu.memory_report(run)
    assert report.bytes == 48 and report.at_completion
    assert report.devices == (
        eg.gpu.DeviceMemory(1, 32, 1, 0, 32, 0, 32, 0),
        eg.gpu.DeviceMemory(0, 16),
    )
    cache["device_bytes"][0] += 1
    with pytest.raises(ValueError, match="recorded cache"):
        eg.gpu.memory_report(run)
    assert eg.gpu.memory_report(eg.gpu.Run((), 0.0, {})).bytes is None
