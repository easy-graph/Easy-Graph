"""Placement explanations must correspond to the actual choice, even on re-use."""

from types import SimpleNamespace

import pytest

from easygraph import Graph
from easygraph.gpu import _cooperative
from easygraph.gpu import _decision
from easygraph.gpu import _planner
from easygraph.gpu._placement import PlacementHistory
from easygraph.gpu._planner import Candidate
from tests.gpu.test_gpuprofile import calibrate as calibrate
from tests.gpu.test_gpuprofile import inventory


class HashableList(list):
    def __hash__(self):
        return hash(tuple(self))


@pytest.mark.parametrize("node", [(0, 1), HashableList([0, 1])], ids=["tuple", "list"])
@pytest.mark.parametrize("scalar_first", [True, False])
def test_lcc_live_placement_keeps_scalar_tuning_separate(calibrate, scalar_first, node):
    graph = Graph()
    graph.add_nodes_from([0, 1, node])
    calibrate(graph, "lcc", None, nodes=node)
    config = _cooperative.Configuration(None, None)
    config.devices = (0, 1)
    state = config.state(graph)
    requests = [(node, (0, 1)), ([0, 1], (0,)), ([node], (0,))]
    if not scalar_first:
        requests.reverse()
    for nodes, devices in requests:
        params = {"nodes": nodes}
        assert config.choose(state, "lcc", params)[0] == devices
        assert params["nodes"] is nodes


def test_lcc_live_placement_counts_scalar_labels_as_one_row():
    graph = Graph()
    large = range(1 << 64)
    graph.add_nodes_from([0, 1, (0, 1), "ab", large])
    state = _cooperative.PreparedGraph(graph, None)
    cards = inventory()
    # Only a batch can add a two-device option to the two single-device choices.
    for nodes, options in [((0, 1), 2), ("ab", 2), (large, 2), ([0, 1], 3)]:
        devices, _ = state.placement.choose(
            "lcc", state, {"nodes": nodes}, (0, 1), inventory=cards, capture=True
        )
        assert devices == (0,)
        assert state.placement.detail["plan_options"] == options


def test_lcc_scalar_tuning_matches_recommendation_after_reload(calibrate, tmp_path):
    from easygraph import gpu

    graph = Graph()
    graph.add_edge(0, 1)
    path = tmp_path / "tuning.json"
    calibrate(graph, "lcc", path, nodes=1)
    other = graph.copy()
    assert gpu.load_tuning(other, path) == 1
    config = _cooperative.Configuration(None, None)
    config.devices = (0, 1)
    state = config.state(other)
    for value in (1.0, 1, 1.0):
        plan = gpu.recommend(other, "lcc", nodes=value)
        assert config.choose(state, "lcc", {"nodes": value})[0] == plan.devices


def test_measured_and_model_units_stay_separate():
    a = Candidate((0,), 1.04, "local", 2 << 30)
    b = Candidate((0, 1), 1, "NVLink", 1 << 30, exchange_score=0.728)
    # The 5% tie break may deliberately pick the slower, smaller option.
    result = SimpleNamespace(devices=a.devices, candidates=(b, a))
    fields = _decision.summarize(result)
    assert fields["plan_basis"] == "model"
    assert fields["plan_ratio_permille"] == 1040
    assert fields["plan_other_path"] == "NVLink"
    assert fields["plan_exchange_permille"] == 0
    assert fields["plan_other_exchange_permille"] == 728
    assert fields["plan_memory_bytes"] == 2 << 30
    c = Candidate((1,), 20, "local", 111, 3.0)
    d = Candidate((1, 0), 100, "host staging", 444, 0.75, 8.9)
    fields = _decision.summarize(
        SimpleNamespace(devices=d.devices, candidates=(a, b, d))
    )
    assert "plan_ratio_permille" not in fields
    fields = _decision.summarize(
        SimpleNamespace(devices=d.devices, candidates=(a, b, c, d))
    )
    assert fields["plan_ratio_permille"] == 250
    assert fields["plan_other_gpus"] == 1
    assert fields["plan_median_us"] == 750
    assert fields["plan_link_mbs"] == 8900
    assert fields["plan_options"] == 4
    assert fields["plan_basis"] == "tune"
    assert fields["plan_path"] == "host staging"
    assert fields["plan_other_path"] == "local"
    assert "plan_exchange_permille" not in fields


def test_exploration_does_not_publish_stale_estimates(monkeypatch):
    from easygraph.gpu import _tuning

    graph = SimpleNamespace(n=10000, compact=False, profile=object(), original=object())
    inv = object()
    result = SimpleNamespace(
        devices=(0,),
        reason="private",
        candidates=(
            Candidate((0,), 1, "local", 200),
            Candidate((0, 1), 1.23, "host staging", 300),
        ),
    )
    monkeypatch.setattr(_planner, "_rank", lambda *a, **k: result)
    monkeypatch.setattr(_tuning, "_lookup", lambda *a, **k: {})
    history = PlacementHistory()
    picks = []
    for n in range(9):
        ids, samples = history.choose(
            "pr", graph, {}, (0, 1), inventory=inv, capture=n not in (0, 8)
        )
        picks.append((ids, history.detail))
        history.observe(samples, ids, 0.004 if len(ids) == 1 else 0.002)
    assert picks[0][1] is None and picks[-1][1] is None
    assert picks[1][1]["plan_basis"] == "model"
    assert picks[3:6] == [((0, 1), {"plan_basis": "trial"})] * 3
    assert picks[6] == (
        (0, 1),
        dict(
            plan_basis="history",
            plan_median_us=2000,
            plan_other_gpus=1,
            plan_ratio_permille=500,
        ),
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("plan_link_mbs", -1),
        ("plan_path", "/home/hidden"),
        ("plan_options", True),
        ("plan_ratio_permille", 1 << 63),
        ("plan_exchange_permille", 1001),
        ("plan_basis", ["model"]),
        ("plan_other_path", "\x1b[32m"),
        ("plan_other_gpus", float("inf")),
        ("plan_reason", "private"),
    ],
)
def test_placement_details_exclude_invalid_and_unrelated_fields(field, value):
    details = {field: value, "reason": "private file", "plan_memory_bytes": 1 << 27}
    clean = _decision.clean(details)
    assert clean == {"plan_memory_bytes": 1 << 27}
    assert _decision.clean(clean) == clean
