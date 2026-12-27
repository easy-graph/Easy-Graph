"""CPU worker checks for generation-aware native view retention."""

import json

import pytest

from easygraph.gpu import Session
from easygraph.gpu._controller import StateSwitchSession
from easygraph.gpu._receipts import ManagedNativeSession
from easygraph.gpu._receipts import ReceiptRetentionController
from easygraph.gpu.io import write_partitioned_graph
from tests.gpu.test_dmaintain import Workers
from tests.gpu.test_dmaintain import components


def _second_generation(path):
    doc = json.loads(path.read_bytes())
    doc["graph"]["generation"] = 2
    path.write_text(json.dumps(doc))


@pytest.fixture
def snapshots(tmp_path):
    paths = {
        name: write_partitioned_graph(
            2, [(0, 1)], tmp_path / name, graph_id="X", weights=[weight]
        )
        for name, weight in (("first", 3), ("second", 7))
    }
    _second_generation(paths["second"])
    return paths


@pytest.mark.parametrize("factory", [Session.native, Session.native_static])
@pytest.mark.parametrize("retention", ["lru", "scratch_first"])
def test_reuse_last_queried_generation(factory, retention, snapshots):
    cpp = Workers()
    with factory(snapshots, cpp=cpp, budgets={0: 8}, retention=retention) as session:
        second = session.query("second", "sssp", {"source": 0})
        first = session.query("first", "sssp", {"source": 0})
        assert second.values.tolist() == [0, 7]
        assert first.values.tolist() == [0, 3]
        assert set(cpp.live) == {"0/X/1/sssp"}
        again = session.query("first", "sssp", {"source": 0})
        assert again.values.tolist() == [0, 3]
        resource = again.backend_metrics["resource_management"]
        assert resource["new_input_bytes"] == 0
        assert resource["reused_input_bytes"] == 8


@pytest.mark.parametrize("policy", ["lru", "scratch_first"])
def test_unrelated_query_evicts_less_recent_generation(policy, snapshots, tmp_path):
    cpp = Workers()
    snapshots["other"] = components(tmp_path / "other", name="Y")
    with Session.native(snapshots, cpp=cpp, budgets={0: 16}, policy=policy) as session:
        session.query("second", "sssp", {"source": 0})
        session.query("first", "sssp", {"source": 0})
        session.query("other", "wcc")
        assert set(cpp.live) == {"0/X/1/sssp", "0/Y/1/wcc"}


@pytest.mark.parametrize(
    "policy,kind,raw_size,denominator,score,releases",
    [
        ("gdsf", "owner_demand_per_capped_referenced_byte", 24, 20, 1 / 20, [8, 40]),
        ("closure", "request_demand_per_useful_released_byte", 8, 8, 1 / 8, [24]),
        ("closure_lru", "most_recent_owner_use_in_closure", 8, 8, 1, [8, 40]),
    ],
)
def test_shared_topology_scores_and_release_receipts(
    policy, kind, raw_size, denominator, score, releases, snapshots
):
    class SharedWorkers(Workers):
        def _inventory(self, devices):
            state = super()._inventory(devices)
            [row] = state["per_device"]
            buffers = row["allocations"]
            if buffers:
                for buffer in buffers:
                    if self.live[buffer["allocation_id"]]["generation"] == 2:
                        buffer["bytes"] = 24
                buffers.append(
                    dict(
                        buffers[0],
                        allocation_id="topology",
                        owners=list(self.live),
                        bytes=16,
                    )
                )
                total = sum(b["bytes"] for b in buffers)
                row["managed_resident_bytes"] = state["managed_resident_bytes"] = total
            return state

        def cpp_egmgpu_managed_evict(self, **options):
            before = self._inventory(self.devices)["managed_resident_bytes"]
            receipt = super().cpp_egmgpu_managed_evict(**options)
            receipt["released_bytes"] = before - receipt["after_bytes"]
            return receipt

    # The old view references 24 bytes but frees only 8 of the 20 needed.
    with Session.native(
        snapshots, cpp=SharedWorkers(), budgets={0: 28}, policy=policy
    ) as session:
        session.query("first", "sssp", {"source": 0})
        result = session.query("second", "sssp", {"source": 0})
    resource = result.backend_metrics["resource_management"]
    decision = resource["decisions"][0]
    old = next(c for c in decision["candidates"] if c["owner_ids"] == ["0/X/1/sssp"])
    assert decision["deficit_bytes"] == 20
    assert old["score_kind"] == decision["chosen"]["score_kind"] == kind
    assert old["raw_size_bytes"] == raw_size
    assert old["denominator_bytes"] == denominator
    assert old["demand_score"] == 1 / denominator
    assert old["score"] == score
    assert decision["chosen"] == resource["actions"][0]["chosen_by_device"]["0"]
    assert [a["receipt"]["released_bytes"] for a in resource["actions"]] == releases


@pytest.mark.parametrize(
    "retention,view,query,kept",
    [
        ("lru", {"generation": 1}, {}, "view"),
        ("lru", {}, {"generation": 1}, "view"),
        ("lru", {"generation": 1}, {"generation": 0}, "pool"),
        ("scratch_first", {"generation": 1}, {"generation": 0}, "view"),
    ],
)
def test_workspace_order_with_legacy_and_versioned_views(retention, view, query, kept):
    cpp = Workers()
    cpp.live = {
        "view": dict(
            owner_id="view",
            device_id=0,
            kind="view",
            graph_id="X",
            algorithm="pagerank",
            **view,
        ),
        "pool": dict(owner_id="pool", device_id=0, kind="workspace", algorithm="pr"),
    }
    controller = ReceiptRetentionController(cpp, [0], {0: 8}, retention)
    controller.finish_query("X", "pr", **query)
    assert set(cpp.live) == {kept}


@pytest.mark.parametrize("factory", [ManagedNativeSession, StateSwitchSession])
def test_legacy_bfs_receipts_use_the_registered_generation(factory, tmp_path):
    cpp = Workers()
    paths = {name: components(tmp_path / name) for name in ("a", "b")}
    _second_generation(paths["b"])
    session = factory(cpp, paths, budgets={0: 8})
    try:
        session.query("b", "bfs", {"source": 0})
        session.query("a", "bfs", {"source": 0})
        assert set(cpp.live) == {"0/g/1/bfs"}
    finally:
        session.close()
