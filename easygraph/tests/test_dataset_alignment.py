import json

import numpy as np
import pytest
import scipy.sparse as sp

from easygraph._optional import HAS_TORCH
from easygraph.datasets import AmazonPhotoDataset
from easygraph.datasets import CoauthorCSDataset
from easygraph.datasets import FlickrDataset


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.delattr("requests.get")


def test_flickr_masks_select_the_right_nodes(tmp_path):
    raw = tmp_path / "flickr"
    raw.mkdir()
    adj = sp.csr_matrix([[0, 0, 1], [0, 0, 0], [1, 0, 0]])
    sp.save_npz(raw / "adj_full.npz", adj)
    np.save(raw / "feats.npy", np.eye(3))
    (raw / "class_map.json").write_text(json.dumps({0: 2, 1: 0, 2: 1}))
    (raw / "role.json").write_text(json.dumps({"tr": [1], "va": [2], "te": [0]}))

    graph = FlickrDataset(raw_dir=tmp_path)[0]
    nodes = np.asarray(list(graph))
    assert nodes[graph.graph["train_mask"]].tolist() == [1]
    assert nodes[graph.graph["val_mask"]].tolist() == [2]
    assert nodes[graph.graph["test_mask"]].tolist() == [0]
    assert not graph[1] and graph.has_edge(0, 2)
    if HAS_TORCH:
        assert graph.A.indices().tolist() == [[0, 2], [2, 0]]


def write_npz(path):
    path.parent.mkdir()
    np.savez(
        path,
        adj_data=[1, 1],
        adj_indices=[1, 0],
        adj_indptr=[0, 1, 2],
        adj_shape=(2, 2),
        attr_data=np.array([3, 4], dtype=np.float32),
        attr_indices=[1, 0],
        attr_indptr=[0, 1, 2],
        attr_shape=(2, 3),
        labels=[1, 0],
    )


@pytest.mark.skipif(not HAS_TORCH, reason="GNN benchmark features require PyTorch")
def test_gnn_benchmark_reports_undirected_edges(tmp_path, capsys):
    from easygraph.datasets import AmazonCoBuyComputerDataset

    write_npz(tmp_path / "amazon_co_buy_computer" / "amazon_co_buy_computer.npz")
    graph = AmazonCoBuyComputerDataset(raw_dir=tmp_path)[0]
    assert graph.number_of_edges() == 1
    assert f"NumEdges: {graph.number_of_edges()}\n" in capsys.readouterr().out


@pytest.mark.parametrize(
    "dataset, path",
    [
        (CoauthorCSDataset, "coauthor_cs/coauthor_cs.npz"),
        (AmazonPhotoDataset, "amazon_photo/amazon_co_buy_photo.npz"),
    ],
)
def test_sparse_node_features_are_independently_writable(tmp_path, dataset, path):
    write_npz(tmp_path / path)
    graph = dataset(raw_dir=tmp_path, verbose=False)[0]
    first = graph.nodes[0]["feat"]
    assert type(first) is np.ndarray and first.dtype == np.float32
    np.testing.assert_array_equal(first, [0, 3, 0])
    first[0] = 99
    np.testing.assert_array_equal(graph.nodes[1]["feat"], [4, 0, 0])
