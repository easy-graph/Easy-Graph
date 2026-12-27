"""Small, offline fixtures for the public dataset loaders."""

import gzip
import json

from itertools import islice
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest
import requests

from scipy.sparse import isspmatrix_csr

import easygraph as eg

from easygraph._optional import HAS_TORCH
from easygraph.datasets import ArxivHEPTHDataset
from easygraph.datasets import FacebookEgoNetDataset
from easygraph.datasets import GitHubUsersDataset
from easygraph.datasets import arxiv
from easygraph.datasets import graph_dataset_base
from easygraph.datasets.dynamic import Email_Enron
from easygraph.datasets.dynamic import Email_Eu
from easygraph.datasets.dynamic import Hospital_Lyon
from easygraph.datasets.dynamic import load_dataset
from easygraph.datasets.dynamic import load_dynamic_hypergraph_dataset
from easygraph.datasets.hypergraph import cat_edge_Cooking
from easygraph.utils.exception import EasyGraphError


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("Unexpected HTTP request")

    monkeypatch.setattr(requests, "get", unexpected)


def test_arxiv_iteration_stops_before_another_transform(tmp_path):
    raw = tmp_path / "cit-HepTh"
    raw.mkdir()
    (raw / "cit-HepTh.txt").write_text("3 7\n")
    seen = []

    def transform(graph):
        seen.append(graph)
        return len(seen)

    dataset = ArxivHEPTHDataset(tmp_path, verbose=False, transform=transform)
    assert list(islice(dataset, 2)) == [1]
    for idx in (-1, 1):
        with pytest.raises(IndexError):
            dataset[idx]
    assert dataset[0] == 2 and seen[0] is seen[1]


def test_arxiv_failed_download_does_not_poison_cache(tmp_path, monkeypatch):
    text = tmp_path / "cit-HepTh" / "cit-HepTh.txt"
    broken = gzip.compress(b"1 2\n")[:-4]
    downloads = iter(
        [broken, gzip.compress(b"# citations\n3 7\n"), broken, gzip.compress(b"8 9\n")]
    )

    def download(url, path):
        Path(path).write_bytes(next(downloads))

    monkeypatch.setattr(arxiv, "download", download)
    with pytest.raises(EOFError):
        ArxivHEPTHDataset(tmp_path)
    assert not text.exists()

    # Recover from the empty file left by older loaders.
    text.parent.mkdir(exist_ok=True)
    text.touch()
    graph = ArxivHEPTHDataset(tmp_path)[0]
    assert graph.has_edge(3, 7) and not graph.has_edge(7, 3)
    with pytest.raises(EOFError):
        ArxivHEPTHDataset(tmp_path, force_reload=True)
    assert ArxivHEPTHDataset(tmp_path)[0].has_edge(3, 7)
    assert set(ArxivHEPTHDataset(tmp_path, force_reload=True)[0]) == {8, 9}


def test_local_dynamic_and_static_hyperedges(tmp_path):
    path = tmp_path / "local.json"
    data = {
        "node-data": {"2": {"role": "b"}, "1": {"role": "a"}, "3": {}},
        "edge-dict": {"9": [1, 2], "10": [1, 2, 3], "13": ["1", "2"]},
        "edge-data": {
            "9": {"timestamp": "t1", "label": 4},
            "10": {"timestamp": "filtered"},
            "13": {"timestamp": "t2", "label": 5},
        },
    }
    path.write_text(json.dumps(data))
    if not HAS_TORCH:
        with pytest.raises(ImportError, match="PyTorch"):
            load_dynamic_hypergraph_dataset("local", True, tmp_path, 1)
        return
    graph, times = load_dynamic_hypergraph_dataset("local", True, tmp_path, 1)
    assert times == graph.group_names == ["t1", "t2"]
    assert graph.num_e == graph.num_groups == 2
    assert graph.v_property[0]["role"] == "a"
    assert graph.deg_v == [2, 2, 0]
    for time, label in zip(times, [4, 5]):
        members, _, properties = graph.e_of_group(time)
        assert members == [(0, 1)]
        assert properties == [{"timestamp": time, "label": label}]

    data["edge-dict"]["20"] = [40]
    data["edge-data"] = {"20": {"w_e": 2.5}}
    path.write_text(json.dumps(data))
    with pytest.warns(UserWarning, match="40"):
        graph, times = load_dynamic_hypergraph_dataset("local", True, tmp_path, 0)
    assert times == [] and graph.e_of_group("main") == ([(3,)], [2.5], [{}])
    assert graph.v_property[3]["name"] == "40"


def test_hospital_remote_matches_legacy_file(tmp_path, monkeypatch):
    if not HAS_TORCH:
        with pytest.raises(ImportError, match="PyTorch"):
            load_dynamic_hypergraph_dataset("hospital_lyon")
        return
    data = {
        "node-data": {"10": {"role": "patient"}, "20": {}, "40": {"name": "A"}},
        "edge-dict": {"visit": [10, "20"]},
        "edge-data": {"visit": {"timestamp": 0, "label": "visit"}},
    }
    legacy = tmp_path / "hospital_lyon.json"
    legacy.write_text(json.dumps(data))
    dataset = Hospital_Lyon(raw_dir=tmp_path / "raw", save_dir=tmp_path)
    calls = []

    def request(url):
        calls.append(url)
        if url == load_dataset.dataset_index_url:
            return {"hospital_lyon": {"url": "sample", "is_dynamic": True}}
        return data

    monkeypatch.setattr(load_dataset, "request_json_from_url", request)
    graph, times = load_dynamic_hypergraph_dataset("Hospital_Lyon")
    assert calls == [load_dataset.dataset_index_url, "sample"]
    assert times == [0]
    assert graph.e == dataset[0].e == ([(0, 1)], [1.0], [data["edge-data"]["visit"]])
    assert graph.v_property == dataset[0].v_property
    assert [attrs["name"] for attrs in graph.v_property] == ["10", "20", "A"]
    assert graph.v_property[0]["role"] == "patient"
    assert graph.v_property[2]["id"] == "40"
    assert data == dataset.load_data == json.loads(legacy.read_text())


@pytest.mark.parametrize("dataset", [Email_Enron, Email_Eu, Hospital_Lyon])
def test_dynamic_cache_refresh(dataset, tmp_path, monkeypatch):
    raw, saved = tmp_path / "raw", tmp_path / "saved"
    saved.mkdir()
    calls = []

    def request(url):
        calls.append(url)
        data = {
            "node-data": {"1": {}, "2": {}},
            "edge-dict": {"1": ["1", "2"]},
            "edge-data": {"1": {"timestamp": len(calls)}},
        }
        return SimpleNamespace(ok=True, json=lambda: data)

    monkeypatch.setattr(requests, "get", request)
    options = dict(raw_dir=raw, save_dir=saved, verbose=False)
    if not HAS_TORCH:
        with pytest.raises(ImportError, match="PyTorch"):
            dataset(**options)
        assert not calls and not raw.exists()
        return
    first = dataset(**options)
    assert len(calls) == 1 and first[0].group_names == [1]
    assert first[0].ndata["hyperedge_feature"].tolist() == [1]
    assert dataset(**options)[0].group_names == [1] and len(calls) == 1
    legacy = saved / (first.name + ".json")
    legacy.write_text(json.dumps(first.load_data))
    fresh = dataset(**options, force_reload=True, transform=lambda g: g.group_names)
    assert fresh[0] == [2] and len(calls) == 2
    assert list(islice(fresh, 2)) == [[2]]
    with pytest.raises(IndexError):
        fresh[-1]
    assert dataset(**options)[0].group_names == [2] and len(calls) == 2
    assert json.loads(legacy.read_text()) == first.load_data


def test_cooking_labels_are_per_hyperedge(tmp_path, monkeypatch):
    files = {
        "hyperedges.txt": "1  2\n3\t1\n",
        "hyperedge-labels.txt": "2\n1\n",
        "node-labels.txt": "a\nb\nc\n",
        "hyperedge-label-identities.txt": "first\nsecond\n",
    }

    def request(url):
        return SimpleNamespace(ok=True, text=files[url.split("?")[0].split("/")[-1]])

    with monkeypatch.context() as patch:
        patch.setattr(requests, "get", request)
        dataset = cat_edge_Cooking()
    assert dataset["num_vertices"] == 3
    assert dataset["num_edges"] == dataset["num_classes"] == 2
    assert dataset["edge_list"] == [(0, 1), (2, 0)]
    assert dataset["labels"] == dataset.edge_labels == [1, 0]
    assert dataset.label_names[dataset.edge_labels[0]] == "second"
    for name, content in files.items():
        (tmp_path / name).write_text(content)
    assert cat_edge_Cooking(tmp_path).node_names == ["a", "b", "c"]
    (tmp_path / "hyperedge-labels.txt").write_text("1\n")
    with pytest.raises(EasyGraphError):
        cat_edge_Cooking(tmp_path)


def test_facebook_egos_and_friends(tmp_path):
    raw = tmp_path / "facebook" / "facebook"
    raw.mkdir(parents=True)
    (raw / "0.edges").write_text("1 2\n")
    (raw / "0.feat").write_text("1 0 1\n2 1 0\n3 1 1\n")
    (raw / "2.feat").write_text("0 0 0\n")
    (raw / "17.feat").touch()
    dataset = FacebookEgoNetDataset(tmp_path)
    graph = dataset[0]
    it = iter(dataset)
    assert next(it) is graph
    with pytest.raises(StopIteration):
        next(it)
    assert not graph.is_directed()
    assert set(graph) == {0, 1, 2, 3, 17}
    assert graph.number_of_edges() == 4
    assert set(graph.neighbors(0)) == {1, 2, 3}
    assert graph.has_edge(1, 2) and not list(graph.neighbors(17))


def test_github_mutual_links_and_sparse_features(tmp_path, monkeypatch):
    raw = tmp_path / "musae_git"
    raw.mkdir()
    note = raw / "notes"
    note.write_text("keep")

    def download(url, path):
        with ZipFile(path, "w") as archive:
            archive.writestr(
                "git_web_ml/musae_git_edges.csv", "id_1,id_2\n10,20\n20,7\n7,20\n"
            )
            archive.writestr(
                "git_web_ml/musae_git_target.csv", "id,ml_target\n20,0\n10,1\n99,1\n"
            )
            archive.writestr(
                "git_web_ml/musae_git_features.json",
                json.dumps({"20": [2], "10": [0, 2], "31": [4004, 4004]}),
            )

    monkeypatch.setattr(graph_dataset_base, "download", download)
    dataset = GitHubUsersDataset(tmp_path)
    graph = dataset[0]
    it = iter(dataset)
    assert next(it) is graph
    with pytest.raises(StopIteration):
        next(it)
    assert isinstance(graph, eg.DiGraph)
    assert list(graph) == [10, 20, 7, 31, 99]
    assert set(graph.successors(20)) == {10, 7}
    assert list(graph.successors(10)) == [20] and graph.number_of_edges() == 4
    assert [attrs["label"] for attrs in graph.nodes.values()] == [1, 0, -1, -1, 1]
    assert graph.nodes[10]["feat"].dtype == np.float32
    assert graph.nodes[10]["feat"].tolist() == [0, 2]
    features = dataset.get_features()
    assert isspmatrix_csr(features) and features.shape == (5, 4005)
    assert features.nnz == 4 and features[3, 4004] == 1
    np.testing.assert_array_equal(features[:2, :3].toarray(), [[1, 0, 1], [0, 0, 1]])

    def incomplete(url, path):
        with ZipFile(path, "w") as archive:
            archive.writestr("git_web_ml/musae_git_edges.csv", "id_1,id_2\n")

    monkeypatch.setattr(graph_dataset_base, "download", incomplete)
    with pytest.raises(ValueError):
        GitHubUsersDataset(tmp_path, force_reload=True)
    assert GitHubUsersDataset(tmp_path)[0].number_of_edges() == 4
    assert note.read_text() == "keep"
