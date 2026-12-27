import gzip
import pickle
import shutil

from concurrent.futures import ThreadPoolExecutor
from functools import partial
from itertools import islice
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace

import numpy as np
import pytest
import requests
import scipy.io
import scipy.sparse as sp

import easygraph as eg

from easygraph._optional import HAS_TORCH


def _single_graph(dataset):
    graph = dataset[0]
    assert len(dataset) == 1
    assert list(islice(dataset, 2)) == [graph]
    for index in (-1, 1):
        with pytest.raises(IndexError):
            dataset[index]
    return graph


def test_karate_membership(tmp_path, monkeypatch):
    # Officer's faction in Zachary's original 1-based member IDs.
    officers = {10, 15, 16, 19, 21, *range(23, 35)}
    members = list(range(1, 35))
    clubs = ["Officer" if v in officers else "Mr. Hi" for v in members]
    graph = eg.get_graph_karateclub()
    assert list(graph) == members
    assert graph.number_of_edges() == 78
    assert [graph.nodes[v]["club"] for v in members] == clubs

    if HAS_TORCH:
        import torch

        blocked = tmp_path / "file"
        blocked.touch()
        raw_dir = str(blocked / "data")
        monkeypatch.setenv("EG_DOWNLOAD_DIR", raw_dir)
        dataset = eg.KarateClubDataset()
        assert dataset.name == "karate_club"
        assert dataset.raw_dir == dataset.save_dir == raw_dir
        graph = _single_graph(dataset)
        labels = graph.ndata["label"]
        assert labels.dtype == torch.int64
        assert labels.tolist() == [int(v in officers) for v in members]
        for i, v in enumerate(members):
            assert graph.node_index[v] == i
            assert graph.nodes[v]["club"] == clubs[i]
            label = graph.nodes[v]["label"]
            assert label.dtype == torch.int64 and label.ndim == 0
            assert label.item() == labels[i].item()
        monkeypatch.setenv("EG_DOWNLOAD_DIR", str(tmp_path / "unused"))
        assert eg.KarateClubDataset(transform=len)[0] == 34
        assert list(tmp_path.iterdir()) == [blocked]


@pytest.mark.parametrize("count", [0, 1, 2, 3, 4])
@pytest.mark.parametrize("trailer", ["", "\ngraph 2\n"])
def test_cora_binary_last_graph(tmp_path, count, trailer):
    root = tmp_path / "cora_binary"
    root.mkdir()
    # The last graph has an isolated node, even when there are no edges.
    last = [(0, 2), (3, 4), (5, 6), (7, 8)][:count]
    edges = "".join(f"\n{u} {v}" for u, v in last)
    (root / "graphs.txt").write_text("graph 0\n0 2\n1 2\ngraph 1" + edges + trailer)
    labels = [1, 0] * count + [1]
    (root / "labels.txt").write_text(
        "graph 0\n0\n1\n0\ngraph 1\n" + "\n".join(map(str, labels)) + trailer
    )
    targets = [[0, 1, 0], labels]
    matrices = [
        sp.diags(np.arange(1, len(y) + 1), dtype=float, format="coo") for y in targets
    ]
    (root / "pmpds.pkl").write_bytes(pickle.dumps(matrices))

    dataset = eg.CoraBinary(raw_dir=str(tmp_path), verbose=False)
    assert len(dataset) == 2
    for i, expected in enumerate(([(0, 2), (1, 2)], last)):
        graph, matrix, target = dataset[i]
        assert not graph.is_directed()
        n = len(targets[i])
        assert graph.node_index == {v: v for v in range(n)}
        assert {tuple(sorted((u, v))) for u, v, _ in graph.edges} == set(expected)
        if HAS_TORCH:
            assert graph.A.shape == (n, n)
            assert set(zip(*graph.A.indices().tolist())) == set(expected) | {
                (v, u) for u, v in expected
            }
        np.testing.assert_array_equal(matrix.toarray(), matrices[i].toarray())
        assert target.tolist() == targets[i]


@pytest.mark.parametrize(
    "dataset_type,name",
    [
        (eg.CoraGraphDataset, "cora_v2"),
        (eg.CiteseerGraphDataset, "citeseer"),
        (eg.PubmedGraphDataset, "pubmed"),
        (partial(eg.CitationGraphDataset, "CiteSeer"), "citeseer"),
        (partial(eg.CitationGraphDataset, "PubMed"), "pubmed"),
    ],
)
@pytest.mark.parametrize("reverse", [False, True])
def test_citation_rows_and_direction(tmp_path, dataset_type, name, reverse):
    root = tmp_path / name
    root.mkdir()
    # Two training rows, 500 validation rows and two shuffled test rows.
    last = 504 if name == "citeseer" else 503
    test = [last, 502]
    ids = np.arange(last + 1)
    dtype = np.int32 if name == "pubmed" else np.float32
    features = np.column_stack((ids + 1, 1023 - ids)).astype(dtype)
    labels = np.eye(3)[ids % 3]
    data = {
        "x": sp.csr_matrix(features[:2]),
        "y": labels[:2],
        "allx": sp.csr_matrix(features[:502]),
        "ally": labels[:502],
        "tx": sp.csr_matrix(features[test]),
        "ty": labels[test],
        "graph": {2: [0, last], 0: [1], 1: [], last: [last], 3: []},
    }
    for key, value in data.items():
        (root / f"ind.{name}.{key}").write_bytes(pickle.dumps(value))
    (root / f"ind.{name}.test.index").write_text(f"{last}\n502\n")
    options = dict(raw_dir=str(tmp_path), verbose=False)
    if not reverse:
        options["reverse_edge"] = False
        (tmp_path / f"{name}_dgl_graph.bin").touch()
        (tmp_path / f"{name}_dgl_graph.pkl").touch()
    if not HAS_TORCH:
        with pytest.raises(ImportError, match="PyTorch"):
            dataset_type(**options)
        return

    import torch

    with np.errstate(divide="raise"):
        graph = _single_graph(dataset_type(**options))
    assert graph.is_directed()
    assert list(graph) == ids.tolist()
    edges = {(2, 0), (2, last), (0, 1), (last, last)}
    if reverse:
        edges |= {(0, 2), (last, 2), (1, 0)}
    assert {(u, v) for u, v, _ in graph.edges} == edges
    assert graph.A.shape == (len(ids), len(ids))
    assert set(zip(*graph.A.indices().tolist())) == edges
    if name == "citeseer":
        features[503] = 0
        labels[503] = 0
    assert graph.ndata["feat"].dtype == torch.float32
    assert graph.ndata["feat"].tolist() == (features / 1024).tolist()
    assert graph.ndata["label"].tolist() == labels.argmax(axis=1).tolist()
    for mask, positions in (
        ("train_mask", [0, 1]),
        ("val_mask", range(2, 502)),
        ("test_mask", test),
    ):
        assert graph.ndata[mask].dtype == torch.bool
        assert graph.ndata[mask].tolist() == np.isin(ids, list(positions)).tolist()


def test_blogcatalog_paths(tmp_path, monkeypatch):
    packaged = Path(eg.datasets.__file__).parent / "samples" / "blogcatalog.mat"
    local = tmp_path / "other" / "samples" / "blogcatalog.mat"
    local.parent.mkdir(parents=True)
    network = sp.csc_matrix([[0, 0, 1], [0, 0, 0], [1, 0, 0]])
    scipy.io.savemat(local, {"network": network})

    loadmat = scipy.io.loadmat

    def load_sample(path):
        assert Path(path).samefile(packaged)
        # Read the real MAT file but keep graph construction small.
        return {"network": loadmat(path)["network"].tocsr()[:4, :4]}

    with monkeypatch.context() as patch:
        patch.setattr(scipy.io, "loadmat", load_sample)
        for directory in (tmp_path, local.parent.parent):
            patch.chdir(directory)
            assert len(eg.get_graph_blogcatalog()) == 4
    assert not (tmp_path / "samples").exists()

    graph = eg.get_graph_blogcatalog(local)
    assert graph.has_edge("0", "2")
    assert list(graph.neighbors("1")) == [] and "1" in graph


def test_blogcatalog_legacy_path_with_stored_zero(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        eg.datasets.get_sample_graph, "__file__", str(tmp_path / "pkg" / "loader.py")
    )
    local = tmp_path / "samples" / "blogcatalog.mat"
    local.parent.mkdir()
    network = sp.csc_matrix(([0], ([0], [1])), shape=(2, 2))
    scipy.io.savemat(local, {"network": network})
    graph = eg.get_graph_blogcatalog()
    assert set(graph) == {"0", "1"}
    assert graph.number_of_edges() == 0


def _response(data):
    return SimpleNamespace(
        status_code=200, iter_content=lambda chunk_size: (data[:8], data[8:])
    )


@pytest.mark.parametrize(
    "name,loader", [("youtube", eg.get_graph_youtube), ("flickr", eg.get_graph_flickr)]
)
@pytest.mark.parametrize("existing", ["none", "directory", "archive", "text"])
def test_link_samples(tmp_path, monkeypatch, name, loader, existing):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "samples" / f"{name}-links.txt"
    archive = path.with_suffix(".txt.gz")
    compressed = gzip.compress(b"01 2\n2 3\n")
    if existing != "none":
        path.parent.mkdir()
    if existing in ("archive", "text"):
        archive.write_bytes(compressed)
    if existing == "text":
        path.write_bytes(b"user data\n")

    calls = []

    def get(url, **kwargs):
        calls.append(url)
        return _response(compressed)

    monkeypatch.setattr(requests, "get", get)
    graph = loader()
    url = f"http://socialnetworks.mpi-sws.mpg.de/data/{name}-links.txt.gz"
    assert calls == ([] if existing in ("archive", "text") else [url])
    assert archive.read_bytes() == compressed
    if existing == "text":
        assert path.read_bytes() == b"user data\n"
        assert graph.edges == [("user", "data", {})]
    else:
        assert path.read_bytes() == b"01 2\n2 3\n"
        assert graph.edges == [("01", "2", {}), ("2", "3", {})]


@pytest.mark.parametrize(
    "content,error",
    [
        (gzip.compress(b"1 2\n")[:-4], EOFError),
        (b"", gzip.BadGzipFile),
        (gzip.compress(b""), gzip.BadGzipFile),
    ],
    ids=["truncated", "zero-bytes", "empty-payload"],
)
def test_bad_archive_keeps_user_file(tmp_path, monkeypatch, content, error):
    monkeypatch.chdir(tmp_path)
    archive = tmp_path / "samples" / "youtube-links.txt.gz"
    archive.parent.mkdir()
    archive.write_bytes(content)
    with pytest.raises(error):
        eg.get_graph_youtube()
    assert archive.read_bytes() == content
    assert list(archive.parent.iterdir()) == [archive]


def test_empty_download_leaves_no_cache(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(requests, "get", lambda *args, **kwargs: _response(b""))
    with pytest.raises(gzip.BadGzipFile):
        eg.get_graph_flickr()
    assert not list((tmp_path / "samples").iterdir())


@pytest.mark.parametrize("existing_archive", [True, False])
def test_concurrent_link_samples(tmp_path, monkeypatch, existing_archive):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "samples" / "youtube-links.txt"
    archive = path.with_suffix(".txt.gz")
    compressed = gzip.compress(b"01 2\n")
    if existing_archive:
        archive.parent.mkdir()
        archive.write_bytes(compressed)
    monkeypatch.setattr(requests, "get", lambda *args, **kwargs: _response(compressed))
    ready = Barrier(2, timeout=10)
    copy = shutil.copyfileobj

    def extract(src, dst):
        copy(src, dst)
        ready.wait()

    monkeypatch.setattr(shutil, "copyfileobj", extract)
    with ThreadPoolExecutor(max_workers=2) as pool:
        calls = [pool.submit(eg.get_graph_youtube) for _ in range(2)]
        for call in calls:
            assert call.result().edges == [("01", "2", {})]
    assert archive.read_bytes() == compressed
    assert path.read_bytes() == b"01 2\n"
    assert set(path.parent.iterdir()) == {path, archive}
