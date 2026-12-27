"""A local edge table follows EasyGraph's normal compact graph semantics."""

import gzip

import numpy as np
import pytest

import easygraph as eg


@pytest.fixture
def sample(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "graph.csv.gz"
    with gzip.open(path, "wt") as f:
        f.write(
            "source,target,weight\n-7,42,2\n42,1000,1\n-7,1000,7\n"
            "8,9007199254740993,4\n1000,42,0\n"
        )
    return eg.gpu.from_edgelist(path, relabel=True)


def test_file_plan_and_w1_share_graph_and_original_source(sample, tmp_path):
    graph, ids = sample
    assert ids.tolist() == [-7, 8, 42, 1000, 9007199254740993]
    assert len(graph) == graph.number_of_edges() == 5
    source = ids.tolist().index(-7)
    plan = graph.run("w1", source=source, dry_run=True)
    assert plan.cycles == 2 and not plan.devices
    assert plan.retained_array_bytes == 2 * len(graph) * (8 + 4 + 4 + 8)
    result = graph.run("w1", source=source)
    expected = ["pr", "wcc", "bfs", "sssp"]
    assert [s.operation for s in plan.steps] == expected
    assert [s.operation for s in result.steps] == expected * 2
    np.testing.assert_array_equal(result.last("wcc"), [0, 1, 0, 0, 1])
    np.testing.assert_array_equal(result.last("bfs"), [0, -1, 1, 1, -1])
    np.testing.assert_array_equal(result.last("sssp"), [[0, np.inf, 2, 3, np.inf]])
    for first, second in zip(result.steps[:4], result.steps[4:]):
        np.testing.assert_array_equal(first.value, second.value)
    assert list(tmp_path.iterdir()) == [tmp_path / "graph.csv.gz"]


def test_archive_maps_representatives_and_preserves_int64_ids(sample, tmp_path):
    graph, ids = sample
    path = tmp_path / "graph.npz"
    graph.save_npz(path, ids=ids)
    restored, labels = eg.gpu.from_npz(path, return_ids=True)
    assert labels.dtype == np.int64
    assert labels.tolist() == ids.tolist()
    result = restored.run(
        ["wcc", "scc", "bfs", "sssp", "kcore", "pagerank"],
        source=labels.tolist().index(42),
    )
    assert [s.operation for s in result.steps] == [
        "wcc",
        "scc",
        "bfs",
        "sssp",
        "kcore",
        "pr",
    ]
    assert labels[result.last("wcc")].tolist() == [-7, 8, -7, -7, 8]
    assert labels[result.last("scc")].tolist() == [-7, 8, 42, 42, 9007199254740993]
    np.testing.assert_array_equal(result.last("bfs"), [-1, -1, 0, 1, -1])
    np.testing.assert_array_equal(result.last("sssp"), [[np.inf, np.inf, 0, 1, np.inf]])


def test_include_isolates_and_duplicate_policy(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    table = tmp_path / "g.txt"
    table.write_text("0 1 4\n1 0 2\n")
    with pytest.raises(ValueError, match="Duplicate"):
        eg.gpu.from_edgelist(table, directed=False, num_nodes=6)
    graph = eg.gpu.from_edgelist(table, directed=False, num_nodes=6, duplicates="last")
    assert len(graph) == 6 and graph.number_of_edges() == 1
    result = graph.run(["sssp", "wcc"], source=0)
    np.testing.assert_array_equal(
        result.last("sssp"), [[0, 2, np.inf, np.inf, np.inf, np.inf]]
    )
    np.testing.assert_array_equal(result.last("wcc"), [0, 0, 2, 3, 4, 5])


@pytest.mark.parametrize(
    "options",
    [
        dict(source=5),
        dict(source=2**63 + 1),
        dict(source=0, devices=(1, 1)),
        dict(source=0, count=0),
    ],
)
def test_invalid_request_fails_before_work(sample, options):
    graph, _ = sample
    with pytest.raises(ValueError):
        graph.run("w1", dry_run=True, **options)
