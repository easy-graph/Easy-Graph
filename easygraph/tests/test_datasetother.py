import gzip

from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

import easygraph as eg

from easygraph.datasets import RedditDataset
from easygraph.datasets import RoadNetCADataset
from easygraph.datasets import TwitterEgoDataset
from easygraph.datasets import WebGoogleDataset
from easygraph.datasets import WikiTopCatsDataset
from easygraph.datasets import roadnet
from easygraph.datasets import twitter_ego
from easygraph.datasets import web_google
from easygraph.datasets import wiki_topcats


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def unexpected_request(*args, **kwargs):
        pytest.fail("Unexpected dataset download")

    monkeypatch.setattr("requests.get", unexpected_request)


def single_graph(dataset_type, root):
    dataset = dataset_type(raw_dir=root, verbose=False)
    assert len(dataset) == 1
    graph = dataset[0]
    assert dataset[0] is graph
    it = iter(dataset)
    assert next(it) is graph
    with pytest.raises(StopIteration):
        next(it)

    seen = []

    def transform(g):
        seen.append(g)
        return len(seen)

    transformed = dataset_type(raw_dir=root, verbose=False, transform=transform)
    assert transformed[0] == 1
    assert transformed[0] == 2
    with pytest.raises(IndexError):
        transformed[1]
    with pytest.raises(IndexError):
        transformed[-1]
    assert len(seen) == 2 and seen[0] is seen[1]
    assert type(seen[0]) is type(graph)
    return graph


def test_reddit_edges_features_and_splits(tmp_path):
    raw = tmp_path / "reddit"
    raw.mkdir()
    features = np.arange(12, dtype=np.float32).reshape(6, 2)
    labels = [2, 0, 3, 1, 2, 1]
    split = [1, 2, 3, 1, 2, 3]
    np.savez(raw / "reddit_data.npz", feature=features, label=labels, node_types=split)
    # Cross a batch boundary with repeated edges, then a loop and a stored zero.
    rows = [0] * 65536 + [1, 1, 2, 3, 5]
    cols = [4] * 65536 + [1, 2, 1, 4, 0]
    values = np.ones(len(rows))
    values[-1] = 0
    adj = sp.coo_matrix((values, (rows, cols)), shape=(6, 6))
    sp.save_npz(raw / "reddit_graph.npz", adj)

    graph = single_graph(RedditDataset, tmp_path)
    assert type(graph) is eg.Graph
    assert list(graph) == [0, 4, 1, 2, 3, 5]
    assert [(u, v) for u, v, _ in graph.edges] == [(0, 4), (4, 3), (1, 1), (1, 2)]
    assert not graph[5]
    dataset = RedditDataset(self_loop=True, raw_dir=tmp_path, verbose=False)
    assert dataset.num_classes == 4
    looped = dataset[0]
    assert looped.number_of_edges() == 9
    assert list(looped) == list(graph)
    for i, data in looped.nodes.items():
        assert looped.has_edge(i, i)
        np.testing.assert_array_equal(data["feat"], features[i])
        assert data["feat"].dtype == features.dtype
        assert data["label"] == labels[i]
        masks = (data["train_mask"], data["val_mask"], data["test_mask"])
        assert masks == tuple(split[i] == k for k in (1, 2, 3))
    assert looped.degree()[0] == 3
    looped[0][4]["weight"] = 2
    assert looped.degree()[0] == 4


def test_wiki_members_names_and_refresh(tmp_path, monkeypatch):
    files = {
        "wiki-topcats.txt.gz": b"9 7\n7 1\n1 3\n",
        "wiki-topcats-categories.txt.gz": b"Art; 9 7\nSpace science; 1 7 9\n",
        "wiki-topcats-page-names.txt.gz": b"7 Seven\n1 First article\n9\tPage nine\n",
    }
    for name, data in files.items():
        (tmp_path / name).write_bytes(gzip.compress(data))
    (tmp_path / "wiki-topcats.txt").write_text("9 7\n")
    graph = single_graph(WikiTopCatsDataset, tmp_path)
    assert type(graph) is eg.DiGraph
    assert list(graph) == [9, 7, 1, 3]
    assert graph.nodes[9] == {"name": "Page nine", "label": ["Art", "Space science"]}
    assert graph.nodes[7] == {"name": "Seven", "label": ["Art", "Space science"]}
    assert graph.nodes[1] == {"name": "First article", "label": ["Space science"]}
    assert graph.nodes[3] == {"name": "", "label": []}

    def download(url, path):
        name = url.rsplit("/", 1)[-1]
        content = gzip.compress(files[name])
        if interrupted and name == "wiki-topcats-page-names.txt.gz":
            content = content[:-4]
        Path(path).write_bytes(content)

    monkeypatch.setattr(wiki_topcats, "download", download)
    files["wiki-topcats.txt.gz"] = b"1 9\n"
    files["wiki-topcats-page-names.txt.gz"] = b"9 New title\n"
    files["wiki-topcats-categories.txt.gz"] = b"New; 9\n"
    interrupted = True
    with pytest.raises(EOFError):
        WikiTopCatsDataset(raw_dir=tmp_path, force_reload=True)
    previous = WikiTopCatsDataset(raw_dir=tmp_path)[0]
    assert previous.edges == graph.edges and previous.nodes == graph.nodes
    interrupted = False
    refreshed = WikiTopCatsDataset(raw_dir=tmp_path, force_reload=True)[0]
    assert refreshed.edges == [(1, 9, {})]
    assert refreshed.nodes[9] == {"name": "New title", "label": ["New"]}


def test_wiki_missing_file_and_unindexed_titles(tmp_path, monkeypatch):
    (tmp_path / "wiki_topcats").mkdir()
    (tmp_path / "wiki-topcats.txt.gz").write_bytes(gzip.compress(b"1 0\n"))
    names = gzip.compress(b"First page\n2001 in film\n")
    (tmp_path / "wiki-topcats-page-names.txt.gz").write_bytes(names)

    def download(url, path):
        assert url.endswith("/wiki-topcats-categories.txt.gz")
        Path(path).write_bytes(gzip.compress(b"Cinema; 1\n"))

    monkeypatch.setattr(wiki_topcats, "download", download)
    graph = WikiTopCatsDataset(raw_dir=tmp_path)[0]
    assert graph.nodes[1] == {"name": "2001 in film", "label": ["Cinema"]}
    assert graph.nodes[0] == {"name": "First page", "label": []}


def test_twitter_direction_and_interrupted_download(tmp_path, monkeypatch):
    monkeypatch.setenv("EG_DOWNLOAD_DIR", str(tmp_path))
    raw = tmp_path / "twitter_ego"
    raw.mkdir()
    (raw / "twitter_combined.txt").write_text("9 2\n")
    contents = gzip.compress(b"9 2\n2 3\n3 2\n")
    archive = raw / "twitter_combined.txt.gz"

    def truncated(url, path):
        Path(path).write_bytes(contents[:-4])

    monkeypatch.setattr(twitter_ego, "download", truncated)
    with pytest.raises(EOFError):
        TwitterEgoDataset()
    assert not archive.exists()
    archive.write_bytes(contents)
    graph = single_graph(TwitterEgoDataset, tmp_path)
    assert type(graph) is eg.Graph
    assert graph.number_of_edges() == 2 and graph.has_edge(2, 9)
    directed = TwitterEgoDataset(directed=True)[0]
    assert type(directed) is eg.DiGraph
    assert directed.edges == [(9, 2, {}), (2, 3, {}), (3, 2, {})]
    assert not directed.has_edge(2, 9)


@pytest.mark.parametrize(
    "module, dataset, name, graph_type",
    [
        (roadnet, RoadNetCADataset, "roadNet-CA", eg.Graph),
        (web_google, WebGoogleDataset, "web-Google", eg.DiGraph),
    ],
)
def test_snap_recovery_and_refresh(
    tmp_path, monkeypatch, module, dataset, name, graph_type
):
    extracted = tmp_path / name / (name + ".txt")
    archive = tmp_path / (name + ".txt.gz")
    original = b"# FromNodeId ToNodeId\n5 1\n\n1 3\n"
    complete = gzip.compress(original)
    responses = iter(
        [b"bad header", complete[:-4], complete, complete[:-4], gzip.compress(b"8 4\n")]
    )

    def download(url, path):
        Path(path).write_bytes(next(responses))

    monkeypatch.setattr(module, "download", download)
    for error in (gzip.BadGzipFile, EOFError):
        with pytest.raises(error):
            dataset(raw_dir=tmp_path)
        assert not extracted.exists() and not archive.exists()
    graph = single_graph(dataset, tmp_path)
    assert type(graph) is graph_type
    assert list(graph) == [5, 1, 3]
    assert graph.number_of_edges() == 2
    assert graph.has_edge(1, 5) == (graph_type is eg.Graph)
    extracted.write_bytes(b"5 1\n")
    assert dataset(raw_dir=tmp_path)[0].edges == graph.edges
    with pytest.raises(EOFError):
        dataset(raw_dir=tmp_path, force_reload=True)
    assert extracted.read_bytes() == original
    assert archive.read_bytes() == complete
    refreshed = dataset(raw_dir=tmp_path, force_reload=True)[0]
    assert refreshed.edges == [(8, 4, {})]
    assert extracted.read_bytes() == b"8 4\n"
