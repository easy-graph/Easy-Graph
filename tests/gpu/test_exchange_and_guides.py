"""Offline checks for the GPU verification scripts."""

import pytest

from scripts.gpu import verify_exchange
from scripts.gpu import verify_guides


@pytest.mark.parametrize("devices", [(0, 1), (1, 0)])
def test_exchange_rejects_consistent_but_wrong_traffic(devices):
    # Two sources in the first partition contribute to the second.
    record = dict(
        devices_used=devices,
        iterations=3,
        halo_values_per_iteration=2,
        host_sparse_active=True,
        host_staging_bytes=96,
        host_sparse_send_values_by_rank=[2, 0],
        host_sparse_receive_values_by_rank=[0, 2],
        host_sparse_plan_cache_hit=False,
    )
    verify_exchange.check_packed(record, devices, (2, 0), 0)
    for expected in ((0, 2), (0, 0), (1, 1)):
        with pytest.raises(AssertionError):
            verify_exchange.check_packed(record, devices, expected, 0)
    with pytest.raises(AssertionError):
        verify_exchange.check_packed(record, devices, (2, 0), 1)
    record["host_sparse_plan_cache_hit"] = True
    verify_exchange.check_packed(record, devices, (2, 0), 1)
    with pytest.raises(AssertionError):
        verify_exchange.check_packed(record, devices, (2, 0), 0)
    record["host_sparse_receive_values_by_rank"] = [2, 0]
    with pytest.raises(AssertionError):
        verify_exchange.check_packed(record, devices, (2, 0), 1)


def test_independent_partitions_need_no_staging():
    record = dict(
        devices_used=(1, 0),
        iterations=3,
        halo_values_per_iteration=0,
        host_sparse_active=False,
        host_staging_bytes=0,
    )
    verify_exchange.check_packed(record, (1, 0), (0, 0), 0)
    record["host_staging_bytes"] = 48
    with pytest.raises(AssertionError):
        verify_exchange.check_packed(record, (1, 0), (0, 0), 0)


@pytest.fixture
def run_guide(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(verify_guides, "ROOT", tmp_path.parent)
    monkeypatch.setattr(verify_guides, "DOCS", tmp_path)

    def run(*blocks, name="zh-CN.md"):
        path = tmp_path / name
        text = "\n".join(f"```python\n{code}\n```" for code in blocks)
        path.write_text(text, encoding="utf-8")
        return verify_guides.chapter(path, False, None)

    return run


def test_networkx_example_runs_alone(run_guide):
    pytest.importorskip("networkx")
    assert (
        run_guide(
            """
import easygraph as eg
import networkx as nx

g = nx.DiGraph()
g.add_weighted_edges_from([("A", "B", 2), ("B", "C", 1), ("A", "C", 8)])
r = eg.gpu.run(g, "w1", source="A", cycles=1)
assert r.last("bfs")["C"] == 1
assert r.last("sssp")["A"]["C"] == 3
""",
            name="README.md",
        )
        == (1, 0)
    )


def test_q3_example_checks_updated_distance_and_original_weight(run_guide):
    example = """
import easygraph as eg

G = eg.DiGraph()
G.add_weighted_edges_from([("A", "B", 2), ("B", "C", 1), ("A", "C", 8)])
trial = eg.gpu.run(
    G.copy(), 'q3', source="A", updates=[[("A", "C", {weight})]]
)
assert G["A"]["C"]["weight"] == 8
assert trial.last("sssp")["A"]["C"] == 1, "wrong distance"
"""
    assert run_guide(example.format(weight=1)) == (1, 0)
    with pytest.raises(AssertionError, match="wrong distance"):
        run_guide(example.format(weight=2))


def test_guide_reads_csv_only(run_guide, tmp_path):
    assert (
        run_guide(
            """
import easygraph as eg
graph, ids = eg.gpu.from_edgelist("stops.csv", relabel="text")
assert ids == ("001", "1", "上海,站")
assert graph.run("sssp", source=0).last("sssp")[0, 2] == 3.5
"""
        )
        == (1, 0)
    )
    assert not (tmp_path / "stops-graph.npz").exists()


def test_guide_saves_csv_then_reads_its_own_archive(run_guide):
    assert (
        run_guide(
            """
import easygraph as eg
graph, ids = eg.gpu.from_edgelist("stops.csv", relabel="text")
graph.update_weights([(0, 2, 1)])
graph.save_npz(
    'stops-graph.npz', ids=ids
)
""",
            """
saved, names = eg.gpu.from_npz("stops-graph.npz", return_ids=True)
assert names == ids
assert saved.run("sssp", source=0).last("sssp")[0, 2] == 1
""",
        )
        == (2, 0)
    )


def test_guide_reads_archive_only_in_order(run_guide):
    assert (
        run_guide(
            """
import easygraph as eg
node = eg.gpu.read_snapshot("node.json")
assert not node.devices
graph, labels = eg.gpu.from_npz("stops-graph.npz", return_ids=True)
assert labels == ("001", "1", "上海,站")
""",
            """
run = graph.run(["bfs", "sssp"], source=labels.index("001"))
assert run.last("bfs")[2] == 1
assert run.last("sssp")[0, 2] == 3.5
""",
        )
        == (2, 0)
    )
