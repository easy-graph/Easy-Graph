from io import BytesIO
from zipfile import ZipFile

import numpy as np
import pytest
import scipy.sparse as sp

from easygraph.datasets import RedditDataset
from easygraph.datasets import graph_dataset_base


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def unexpected_request(*args, **kwargs):
        pytest.fail("Unexpected HTTP request")

    monkeypatch.setattr("requests.get", unexpected_request)


def write_reddit_zip(path, label):
    data, graph = BytesIO(), BytesIO()
    np.savez(data, feature=[[3], [4]], label=[0, label], node_types=[1, 3])
    sp.save_npz(graph, sp.csr_matrix([[0, 1], [1, 0]]))
    with ZipFile(path, "w") as archive:
        archive.writestr("reddit_data.npz", data.getvalue())
        archive.writestr("reddit_graph.npz", graph.getvalue())


@pytest.mark.parametrize(
    "partial, force_reload",
    [(False, False), (True, False), (True, True)],
    ids=["zip-only", "partial", "partial-forced"],
)
def test_reddit_recovers_local_zip(tmp_path, partial, force_reload):
    write_reddit_zip(tmp_path / "reddit.zip", label=1)
    raw = tmp_path / "reddit"
    if partial:
        raw.mkdir()
        np.savez(
            raw / "reddit_data.npz", feature=[[0], [0]], label=[0, 0], node_types=[2, 2]
        )

    graph = RedditDataset(raw_dir=tmp_path, force_reload=force_reload, verbose=False)[0]
    assert graph.has_edge(0, 1)
    assert graph.nodes[1]["label"] == 1
    assert graph.nodes[1]["test_mask"]


def test_reddit_incomplete_zip_and_refresh(tmp_path, monkeypatch):
    raw = tmp_path / "reddit"
    raw.mkdir()
    data = raw / "reddit_data.npz"
    data.write_bytes(b"original")
    with ZipFile(tmp_path / "reddit.zip", "w") as archive:
        archive.writestr(data.name, b"partial")

    def download(url, path):
        assert data.read_bytes() == b"original"
        write_reddit_zip(path, label=1)

    monkeypatch.setattr(graph_dataset_base, "download", download)
    assert RedditDataset(raw_dir=tmp_path)[0].nodes[1]["label"] == 1

    def refresh(url, path):
        write_reddit_zip(path, label=2)

    monkeypatch.setattr(graph_dataset_base, "download", refresh)
    assert RedditDataset(raw_dir=tmp_path, force_reload=True)[0].nodes[1]["label"] == 2
