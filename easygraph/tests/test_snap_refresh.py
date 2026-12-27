import gzip
import os

from pathlib import Path

import pytest

from easygraph.datasets import roadnet
from easygraph.datasets import twitter_ego
from easygraph.datasets import web_google
from easygraph.datasets import wiki_topcats


EDGES = "wiki-topcats.txt.gz"
CATEGORIES = "wiki-topcats-categories.txt.gz"
NAMES = "wiki-topcats-page-names.txt.gz"
WIKI = {EDGES: b"0 1\n", CATEGORIES: b"Art; 0\n", NAMES: b"0 Old\n1 Page\n"}
EXTRACTED = [
    (roadnet, roadnet.RoadNetCADataset, "roadNet-CA"),
    (web_google, web_google.WebGoogleDataset, "web-Google"),
]


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("Unexpected dataset download")

    monkeypatch.setattr("requests.get", unexpected)


def write_wiki(root, files):
    for name, data in files.items():
        (root / name).write_bytes(gzip.compress(data))


def test_wiki_numeric_first_title_keeps_line_numbers(tmp_path):
    files = dict(WIKI)
    files[EDGES] = b"0 1\n1 2\n2 3\n3 2001\n"
    files[NAMES] = b"2001 in film\nFirst page\n\nLast page\n"
    write_wiki(tmp_path, files)
    nodes = wiki_topcats.WikiTopCatsDataset(tmp_path)[0].nodes
    assert nodes[0]["name"] == "2001 in film"
    assert nodes[1]["name"] == "First page"
    assert nodes[2]["name"] == ""
    assert nodes[3]["name"] == "Last page"
    assert nodes[2001]["name"] == ""


@pytest.mark.parametrize("module, dataset, name", EXTRACTED)
@pytest.mark.parametrize("multiple", [False, True], ids=["equal-size", "concatenated"])
def test_archive_overrides_stale_text(tmp_path, module, dataset, name, multiple):
    text = tmp_path / name / (name + ".txt")
    text.parent.mkdir()
    text.write_bytes(b"1 2\n" if multiple else b"8 9\n")
    archive = gzip.compress(b"1 2\n")
    if multiple:
        archive += gzip.compress(b"2 3\n")
    (tmp_path / (name + ".txt.gz")).write_bytes(archive)

    graph = dataset(tmp_path)[0]
    assert list(graph) == ([1, 2, 3] if multiple else [1, 2])
    assert graph.has_edge(1, 2)
    assert graph.has_edge(2, 3) == multiple
    assert text.read_bytes() == gzip.decompress(archive)


@pytest.mark.parametrize("module, dataset, name", EXTRACTED)
def test_invalid_edge_refresh_preserves_both_files(
    tmp_path, monkeypatch, module, dataset, name
):
    text = tmp_path / name / (name + ".txt")
    text.parent.mkdir()
    text.write_bytes(b"1 2\n")
    archive = tmp_path / (name + ".txt.gz")
    original = gzip.compress(text.read_bytes())
    archive.write_bytes(original)

    def download(url, path):
        Path(path).write_bytes(gzip.compress(b"# header\n"))

    monkeypatch.setattr(module, "download", download)
    with pytest.raises(ValueError):
        dataset(tmp_path, force_reload=True)
    assert text.read_bytes() == b"1 2\n"
    assert archive.read_bytes() == original
    assert dataset(tmp_path)[0].has_edge(1, 2)


@pytest.mark.parametrize("failure", ["category", "replace"])
def test_wiki_failed_refresh_keeps_entire_snapshot(tmp_path, monkeypatch, failure):
    write_wiki(tmp_path, WIKI)
    old = {name: (tmp_path / name).read_bytes() for name in WIKI}
    new = {EDGES: b"2 3\n", CATEGORIES: b"New; 2\n", NAMES: b"2 Two\n3 Three\n"}

    def download(url, path):
        Path(path).write_bytes(gzip.compress(new[url.rsplit("/", 1)[-1]]))

    replace = os.replace

    def fail_names(src, dst):
        if Path(dst) == tmp_path / NAMES:
            raise OSError("cannot publish page names")
        replace(src, dst)

    with monkeypatch.context() as patch:
        patch.setattr(wiki_topcats, "download", download)
        if failure == "category":
            new[CATEGORIES] = b"Art; invalid\n"
        else:
            patch.setattr(os, "replace", fail_names)
        with pytest.raises(ValueError if failure == "category" else OSError):
            wiki_topcats.WikiTopCatsDataset(tmp_path, force_reload=True)

    assert {name: (tmp_path / name).read_bytes() for name in WIKI} == old
    graph = wiki_topcats.WikiTopCatsDataset(tmp_path)[0]
    assert graph.edges == [(0, 1, {})]
    assert graph.nodes[0] == {"name": "Old", "label": ["Art"]}


def test_twitter_replaces_truncated_cache_without_partial_edges(tmp_path, monkeypatch):
    raw = tmp_path / "twitter_ego"
    raw.mkdir()
    archive = raw / "twitter_combined.txt.gz"
    truncated = gzip.compress(b"8 9\n" * 65536)[:-4]
    archive.write_bytes(truncated)
    responses = iter([b"", b"1 2\n", b"3 4\nbad\n"])

    def download(url, path):
        Path(path).write_bytes(gzip.compress(next(responses)))

    monkeypatch.setattr(twitter_ego, "download", download)
    with pytest.raises(gzip.BadGzipFile):
        twitter_ego.TwitterEgoDataset(tmp_path)
    assert archive.read_bytes() == truncated
    assert twitter_ego.TwitterEgoDataset(tmp_path)[0].edges == [(1, 2, {})]
    with pytest.raises(ValueError):
        twitter_ego.TwitterEgoDataset(tmp_path, force_reload=True)
    assert twitter_ego.TwitterEgoDataset(tmp_path)[0].edges == [(1, 2, {})]


@pytest.mark.parametrize(
    "name, bad_data",
    [(EDGES, b""), (NAMES, b""), (CATEGORIES, b""), (CATEGORIES, b"Old; 0\nBad; x\n")],
)
def test_wiki_repairs_only_bad_file(tmp_path, monkeypatch, name, bad_data):
    write_wiki(tmp_path, WIKI)
    (tmp_path / name).write_bytes(gzip.compress(bad_data))
    requests = []

    def download(url, path):
        requests.append(url.rsplit("/", 1)[-1])
        Path(path).write_bytes(gzip.compress(WIKI[name]))

    monkeypatch.setattr(wiki_topcats, "download", download)
    for _ in range(2):
        graph = wiki_topcats.WikiTopCatsDataset(tmp_path)[0]
        assert graph.nodes[0] == {"name": "Old", "label": ["Art"]}
    assert requests == [name]
