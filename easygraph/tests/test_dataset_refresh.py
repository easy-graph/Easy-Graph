"""Offline refreshes through the public dataset constructors."""

import gzip
import os
import pickle
import tarfile

from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest
import scipy.sparse as sp

from easygraph._optional import HAS_TORCH
from easygraph.datasets import ArxivHEPTHDataset
from easygraph.datasets import CoraBinary
from easygraph.datasets import CoraGraphDataset
from easygraph.datasets import FacebookEgoNetDataset
from easygraph.datasets import GitHubUsersDataset
from easygraph.datasets import arxiv
from easygraph.datasets import graph_dataset_base
from easygraph.datasets.ppi import PPIDataset


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("Unexpected HTTP request")

    monkeypatch.setattr("requests.get", unexpected)


def serve_zip(monkeypatch, files):
    def download(url, path):
        with ZipFile(path, "w") as archive:
            for name, data in files.items():
                archive.writestr(name, data)

    monkeypatch.setattr(graph_dataset_base, "download", download)


@pytest.fixture
def github(monkeypatch):
    files = {
        "git_web_ml/musae_git_edges.csv": "id_1,id_2\n3,7\n",
        "git_web_ml/musae_git_target.csv": "id,ml_target\n7,1\n",
        "git_web_ml/musae_git_features.json": '{"7":[2,2],"3":[0,2],"4":[]}',
    }
    serve_zip(monkeypatch, files)
    return files


def test_partial_github_preserves_custom_inputs(tmp_path, github):
    root = tmp_path / "musae_git" / "git_web_ml"
    root.mkdir(parents=True)
    edges = root / "musae_git_edges.csv"
    labels = root / "musae_git_target.csv"
    edges.write_text("id_1,id_2\n8,9\n")
    labels.write_text("id,ml_target\n8,0\n")
    with pytest.raises(ValueError, match="musae_git_"):
        GitHubUsersDataset(tmp_path)
    assert edges.read_text() == "id_1,id_2\n8,9\n"
    assert labels.read_text() == "id,ml_target\n8,0\n"
    assert not (root / "musae_git_features.json").exists()

    # Matching inputs still allow automatic repair of the missing file.
    for path in (edges, labels):
        path.write_bytes(github["git_web_ml/" + path.name].encode())
    assert GitHubUsersDataset(tmp_path)[0].has_edge(3, 7)


@pytest.mark.parametrize("failure", ["json", "feature", "csv", "replace", "direct"])
def test_github_failed_refresh_keeps_previous_graph(
    tmp_path, github, monkeypatch, failure
):
    dataset = GitHubUsersDataset(tmp_path, force_reload=True)
    raw = tmp_path / "musae_git"
    paths = [raw / name for name in github] + [tmp_path / "musae_git.zip"]
    previous = [path.read_bytes() for path in paths]
    github["git_web_ml/musae_git_edges.csv"] = "id_1,id_2\n8,9\n"
    github["git_web_ml/musae_git_target.csv"] = "id,ml_target\n8,0\n"
    github["git_web_ml/musae_git_features.json"] = '{"8":[1]}'
    if failure in ("json", "feature", "csv"):
        if failure == "json":
            github["git_web_ml/musae_git_features.json"] = "{"
        elif failure == "feature":
            github["git_web_ml/musae_git_features.json"] = '{"8":[1,-1]}'
        else:
            github["git_web_ml/musae_git_edges.csv"] = "bad header\n"
        with pytest.raises(ValueError):
            GitHubUsersDataset(tmp_path, force_reload=True)
    else:
        replace = os.replace
        writes = 0

        def fail_second(source, target):
            nonlocal writes
            writes += 1
            if writes == 2:
                raise OSError("second replace failed")
            replace(source, target)

        monkeypatch.setattr(os, "replace", fail_second)
        with pytest.raises(OSError, match="second replace"):
            if failure == "direct":
                dataset.download()
            else:
                GitHubUsersDataset(tmp_path, force_reload=True)
        assert dataset[0].has_edge(3, 7)
    assert [path.read_bytes() for path in paths] == previous
    assert GitHubUsersDataset(tmp_path)[0].has_edge(3, 7)


def test_arxiv_bad_record_keeps_previous_graph(tmp_path, monkeypatch):
    streams = iter([gzip.compress(b"3 7\n"), gzip.compress(b"8 9\n10\n")])

    def download(url, path):
        Path(path).write_bytes(next(streams))

    monkeypatch.setattr(arxiv, "download", download)
    ArxivHEPTHDataset(tmp_path)
    archive = tmp_path / "cit-HepTh.txt.gz"
    previous = archive.read_bytes()
    with pytest.raises(ValueError):
        ArxivHEPTHDataset(tmp_path, force_reload=True)
    assert archive.read_bytes() == previous
    assert ArxivHEPTHDataset(tmp_path)[0].edges == [(3, 7, {})]


@pytest.mark.parametrize("partial", [False, True])
def test_cora_binary_stale_marker(tmp_path, monkeypatch, partial):
    (tmp_path / "cora_binary_dgl_graph.bin").touch()
    files = {
        "labels.txt": "graph 0\n1\n0\n",
        "graphs.txt": "graph 0\n0 1\n",
        "pmpds.pkl": pickle.dumps([None]),
    }
    if partial:
        root = tmp_path / "cora_binary"
        root.mkdir()
        (root / "labels.txt").write_bytes(files["labels.txt"].encode())
    serve_zip(monkeypatch, files)
    graph, _, labels = CoraBinary(tmp_path)[0]
    assert graph.has_edge(0, 1) and labels.tolist() == [1, 0]


@pytest.mark.skipif(not HAS_TORCH, reason="Citation masks require PyTorch")
def test_citation_stale_markers_and_missing_test_index(tmp_path, monkeypatch):
    for suffix in ("bin", "pkl"):
        (tmp_path / f"cora_v2_dgl_graph.{suffix}").touch()
    # One training node, the fixed 500 validation nodes and one test node.
    data = {
        "x": sp.csr_matrix([[1]]),
        "y": np.array([[1, 0]]),
        "allx": sp.csr_matrix((501, 1)),
        "ally": np.zeros((501, 2)),
        "tx": sp.csr_matrix([[1]]),
        "ty": np.array([[0, 1]]),
        "graph": {0: [501]},
    }
    root = tmp_path / "cora_v2"
    root.mkdir()
    files = {f"ind.cora_v2.{key}": pickle.dumps(obj) for key, obj in data.items()}
    for name, content in files.items():
        (root / name).write_bytes(content)
    files["ind.cora_v2.test.index"] = "501\n"
    serve_zip(monkeypatch, files)
    graph = CoraGraphDataset(tmp_path)[0]
    assert graph.has_edge(0, 501) and graph.ndata["test_mask"][501]


def test_ppi_stale_markers_use_staged_split(tmp_path, monkeypatch):
    for suffix in ("eg_graph.bin", "eg_graph_list.bin", "info.pkl"):
        (tmp_path / ("valid_" + suffix)).touch()
    graph = '{"nodes":[{"id":0},{"id":1}],"links":[],"multigraph":false}'
    files = {"valid_graph.json": graph}
    arrays = {"graph_id": [21, 22], "feats": [[3], [4]], "labels": [[0], [1]]}
    for key, data in arrays.items():
        buf = BytesIO()
        np.save(buf, data)
        files[f"valid_{key}.npy"] = buf.getvalue()
    serve_zip(monkeypatch, files)
    if not HAS_TORCH:
        with pytest.raises(ImportError, match="PyTorch"):
            PPIDataset("valid", tmp_path)
        assert not (tmp_path / "ppi").exists()
        return
    dataset = PPIDataset("valid", tmp_path)
    assert dataset[1].ndata["feat"].tolist() == [[4]]


def test_user_processing_error_is_not_retried(tmp_path):
    calls = []

    class LocalDataset(graph_dataset_base.EasyGraphDataset):
        def has_cache(self):
            return True

        def process(self):
            calls.append(self.name)
            raise FileNotFoundError("missing user input")

    with pytest.raises(FileNotFoundError, match="missing user input"):
        LocalDataset("local", raw_dir=tmp_path)
    assert calls == ["local"]


def test_github_features_survive_in_place_transform(tmp_path, github):
    def change(graph):
        assert graph.nodes[3]["feat"].dtype == np.float32
        graph.nodes[3]["feat"][0] = 1
        graph.remove_node(7)
        graph.add_node(1000)
        return graph

    dataset = GitHubUsersDataset(tmp_path, transform=change)
    assert set(dataset[0]) == {3, 4, 1000}
    np.testing.assert_array_equal(
        dataset.get_features().toarray(), [[1, 0, 1], [0, 0, 1], [0, 0, 0]]
    )


def serve_facebook(monkeypatch, files):
    def download(url, path):
        with tarfile.open(path, "w:gz") as archive:
            for name, data in files.items():
                info = tarfile.TarInfo("facebook/" + name)
                info.size = len(data)
                archive.addfile(info, BytesIO(data))

    monkeypatch.setattr(graph_dataset_base, "download", download)


def test_facebook_local_edges_imply_ego_links(tmp_path):
    root = tmp_path / "facebook" / "facebook"
    root.mkdir(parents=True)
    (root / "0.edges").write_text("1 2\n")
    graph = FacebookEgoNetDataset(tmp_path)[0]
    assert graph.has_edge(1, 2) and set(graph.neighbors(0)) == {1, 2}


def test_facebook_incomplete_archive_and_non_numeric_file(tmp_path, monkeypatch):
    root = tmp_path / "facebook" / "facebook"
    root.mkdir(parents=True)
    (root / "notes.feat").write_text("keep")
    files = {"0.edges": b"1 2\n", "0.feat": b"1 0\n2 1\n", "8.edges": b""}
    serve_facebook(monkeypatch, files)
    with pytest.raises(ValueError):
        FacebookEgoNetDataset(tmp_path)
    assert [p.name for p in root.iterdir()] == ["notes.feat"]
    files["8.feat"] = b""
    assert set(FacebookEgoNetDataset(tmp_path)[0]) == {0, 1, 2, 8}


def test_facebook_refresh_only_uses_current_egos(tmp_path, monkeypatch):
    note = tmp_path / "facebook" / "facebook" / "99.feat"
    with monkeypatch.context() as patch:
        serve_facebook(patch, {"0.edges": b"1 2\n", "0.feat": b"1 0\n2 1\n"})
        assert set(FacebookEgoNetDataset(tmp_path)[0]) == {0, 1, 2}
        note.write_text("100 1\n")
        serve_facebook(patch, {"8.edges": b"", "8.feat": b"9 0\n"})
        replace = os.replace

        def fail_archive(source, target):
            if Path(target) == tmp_path / "facebook.tar.gz":
                raise OSError("archive replace failed")
            replace(source, target)

        with monkeypatch.context() as failure:
            failure.setattr(os, "replace", fail_archive)
            with pytest.raises(OSError, match="archive replace"):
                FacebookEgoNetDataset(tmp_path, force_reload=True)
        assert set(FacebookEgoNetDataset(tmp_path)[0]) == {0, 1, 2}
        assert not (note.parent / "8.feat").exists()
        graph = FacebookEgoNetDataset(tmp_path, force_reload=True)[0]
    assert set(graph) == {8, 9} and graph.has_edge(8, 9)
    assert set(FacebookEgoNetDataset(tmp_path)[0]) == {8, 9}
    assert note.read_text() == "100 1\n"
