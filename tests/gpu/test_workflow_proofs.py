"""Offline checks for GPU workflows and native verification scripts."""

import json

from types import SimpleNamespace

import numpy as np
import pytest

from scripts.gpu import verify_lifecycle

import easygraph as eg


def test_traffic_requires_each_worker_even_on_a_cache_hit():
    delta = {0: {"weight_full_h2d_bytes": 2048}, 1: {"weight_full_h2d_bytes": 2048}}
    answer = SimpleNamespace(
        backend_metrics={
            "devices_used": (1, 0),
            "native_dynamic_patch": {"per_device_delta": delta},
        }
    )
    verify_lifecycle.require_bytes(verify_lifecycle.traffic(answer), full=2048)
    del delta[1]
    with pytest.raises(AssertionError):
        verify_lifecycle.traffic(answer)

    delta.update({0: {}, 1: {}})
    verify_lifecycle.require_bytes(verify_lifecycle.traffic(answer))
    delta.clear()
    with pytest.raises(AssertionError):
        verify_lifecycle.traffic(answer)


def test_offline_placement_matches_cpu_workflow(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    graph = eg.path_graph(12)
    path = tmp_path / "node.json"
    saved = json.dumps(eg.gpu.info().to_dict()).encode()
    path.write_bytes(saved)
    node = eg.gpu.read_snapshot(path)
    profile = tmp_path / "graph.json"
    profile.write_text(json.dumps(eg.gpu.graph_profile(graph).to_dict()))
    choice = eg.gpu.recommend(eg.gpu.read_profile(profile), "pagerank", snapshot=node)
    assert choice.offline and not choice.devices

    options = dict(source=0, output="array", max_slowdown=0.10)
    plan = eg.gpu.run(graph, "w1", dry_run=True, snapshot=node, **options)
    run = eg.gpu.run(graph, "w1", cycles=1, **options)
    assert plan.offline and plan.cycles == 2
    assert plan.retained_array_bytes == 2 * sum(s.value.nbytes for s in run.steps)
    assert [s.operation for s in plan.steps] == [s.operation for s in run.steps]
    assert all(s.backend == "default" and not s.devices for s in run.steps)
    assert run.last("sssp")[0, 11] == 11
    assert path.read_bytes() == saved


def test_streamed_weight_updates_release_results(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    graph = eg.gpu.from_edgelist([(0, 1, 2), (1, 2, 1), (0, 2, 9)], directed=True)
    seen = []

    def consume(step):
        if step.operation == "sssp":
            row = step.value[0]
            seen.append((row[2], row[np.isfinite(row)].max()))

    history = eg.gpu.run(
        graph,
        "q3",
        source=0,
        updates=[[], [(0, 2, 1)]],
        output="array",
        keep="none",
        on_step=consume,
    )
    assert seen == [(3, 3), (1, 2)]
    assert all(step.value is None for step in history.steps)
    with eg.gpu.use(retention="closure_refault", per_device_limit=512 << 20):
        assert sum(eg.pagerank(graph).values()) == pytest.approx(1)
        assert eg.bfs(graph, 0) == {0: 0, 1: 1, 2: 1}
        assert eg.gpu.cache_info()["retention"] == "closure_refault"
