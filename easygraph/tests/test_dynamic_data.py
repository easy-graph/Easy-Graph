"""Offline checks for dataset identity, membership and cache recovery."""

import json

from types import SimpleNamespace

import pytest

from easygraph._optional import HAS_TORCH
from easygraph.datasets.dynamic import Email_Enron
from easygraph.datasets.dynamic import Email_Eu
from easygraph.datasets.dynamic import Hospital_Lyon
from easygraph.datasets.dynamic import load_dynamic_hypergraph_dataset
from easygraph.datasets.hypergraph import cat_edge_Cooking
from easygraph.utils.exception import EasyGraphError


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("Unexpected HTTP request")

    monkeypatch.setattr("requests.get", unexpected)


@pytest.fixture
def events():
    if not HAS_TORCH:
        pytest.skip("Hypergraph datasets require PyTorch")
    return {
        "node-data": {"1": {}, "2": {}},
        "edge-dict": {"a": [1], "b": [2]},
        "edge-data": {"a": {"timestamp": 0}, "b": {"timestamp": 1}},
    }


@pytest.mark.parametrize(
    "dataset, filename",
    [
        (Email_Eu, "email-eu.json"),
        (Email_Enron, "email-enron.json"),
        (Hospital_Lyon, "hospital_lyon.json"),
    ],
)
def test_broken_raw_cache_uses_legacy_copy(tmp_path, events, dataset, filename):
    raw, saved = tmp_path / "raw", tmp_path / "saved"
    raw.mkdir()
    saved.mkdir()
    (raw / filename).write_text("{")
    (saved / filename).write_text(json.dumps(events))
    graph = dataset(raw_dir=raw, save_dir=saved, verbose=False)[0]
    assert graph.e_of_group(0)[0] == [(0,)]
    assert graph.deg_v_of_group(1) == [0, 1]


def test_unreadable_copies_refresh_only_raw_cache(tmp_path, events, monkeypatch):
    raw = tmp_path / "email-eu.json"
    legacy = tmp_path / "saved" / raw.name
    legacy.parent.mkdir()
    raw.write_bytes(b"\xff")
    legacy.write_text("{")
    response = SimpleNamespace(ok=True, json=lambda: events)
    monkeypatch.setattr("requests.get", lambda url: response)
    graph = Email_Eu(raw_dir=tmp_path, save_dir=legacy.parent, verbose=False)[0]
    assert graph.group_names == [0, 1]
    assert json.loads(raw.read_text()) == events
    assert legacy.read_text() == "{"


@pytest.mark.parametrize(
    "nodes, expected",
    [
        ({"1": {}, "2": {}}, [{"name": "1"}, {"name": "2"}]),
        (
            {"1": {"name": "Ada"}, "0": {}},
            [{"name": "0"}, {"name": "Ada", "id": "1"}],
        ),
        (
            {"20": {}, "10": {"name": "Ada", "id": "badge"}},
            [{"name": "20"}, {"name": "Ada", "id": "badge", "original_id": "10"}],
        ),
    ],
)
def test_hospital_names_in_vertex_order(tmp_path, events, nodes, expected):
    events["node-data"] = nodes
    first, second = nodes
    events["edge-dict"] = {"a": [first], "b": [second]}
    (tmp_path / "hospital_lyon.json").write_text(json.dumps(events))
    dataset = Hospital_Lyon(
        raw_dir=tmp_path, transform=lambda g: [v["name"] for v in g.v_property]
    )
    assert dataset[0] == [v["name"] for v in expected]
    assert dataset.load_data == events
    graph, _ = load_dynamic_hypergraph_dataset("hospital_lyon", True, tmp_path)
    assert graph.v_property == expected


def test_null_timestamp_does_not_create_a_group(tmp_path, events):
    events["edge-data"]["a"]["timestamp"] = None
    (tmp_path / "local.json").write_text(json.dumps(events))
    with pytest.raises(EasyGraphError, match="timestamp.*'a'"):
        load_dynamic_hypergraph_dataset("local", True, tmp_path)


def test_order_counts_distinct_node_ids(tmp_path, events):
    events["edge-dict"] = {"a": [1, "1", 1], "b": [1, "2"]}
    (tmp_path / "local.json").write_text(json.dumps(events))
    graph, times = load_dynamic_hypergraph_dataset("local", True, tmp_path, max_order=0)
    assert graph.e[0] == [(0,)]
    assert times == [0]


@pytest.mark.parametrize(
    "edge, label", [("10 20", "1"), ("0 2", "2"), ("1 3", "0"), ("1 3", "3")]
)
def test_cooking_rejects_ids_without_a_name(tmp_path, edge, label):
    (tmp_path / "hyperedges.txt").write_text(edge)
    (tmp_path / "hyperedge-labels.txt").write_text(label)
    (tmp_path / "node-labels.txt").write_text("a\nb\nc\n")
    (tmp_path / "hyperedge-label-identities.txt").write_text("first\nsecond\n")
    with pytest.raises(EasyGraphError, match="ID"):
        cat_edge_Cooking(tmp_path)
