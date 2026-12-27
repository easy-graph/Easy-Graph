"""CPU checks for native snapshot ownership and query boundaries."""

import json
import shutil

from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from easygraph.gpu import Session
from easygraph.gpu import StaleRequestError
from easygraph.gpu._core import CoreManagedSession
from easygraph.gpu._sequence import planned_query
from easygraph.gpu.io import write_partitioned_graph
from tests.gpu.test_capability_dispatch import _fake_managed
from tests.gpu.test_static_native_encoding import NativeDouble


@pytest.fixture(autouse=True)
def worker_environment(monkeypatch):
    for name in (
        "EGGPU_DYNAMIC_WEIGHT_ROUTE",
        "EGGPU_SSSP_WEIGHT_CERTIFICATION",
        "EGGPU_SINGLE_OWNER_SSSP",
        "EGGPU_WCC_OUTPUT_FINALIZER",
        "EGGPU_WCC_CANONICAL_CERTIFICATE",
        "EGGPU_NATIVE_BFS_OWNED_OUTPUT",
        "EGGPU_NATIVE_BFS_FUSED_OUTPUT",
        "EGGPU_NATIVE_BFS_WORKER_FP64_OUTPUT",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("EGGPU_NATIVE_SSSP_OWNED_OUTPUT", "0")
    monkeypatch.setenv("EGGPU_NATIVE_WCC_WORKER_FP64_OUTPUT", "0")
    monkeypatch.setenv("EGGPU_NATIVE_PR_OWNED_OUTPUT", "0")


class Workers(NativeDouble):
    """One private allocation per queried view on each participating worker."""

    def __init__(self):
        super().__init__()
        self.live = {}
        self.exports = 0
        self.evictions = 0
        self.partial = False

    def cpp_egmgpu_reset_allocation_observation(self, devices):
        assert list(devices) == self.devices

    def cpp_egmgpu_forget_host_snapshot(self, graph):
        return {}

    def _view(self, path, algorithm):
        graph = json.loads(path.read_bytes())["graph"]
        name, version = graph["id"], graph["generation"]
        for d in self.devices:
            key = f"{d}/{name}/{version}/{algorithm}"
            self.live[key] = dict(
                owner_id=key,
                kind="view",
                algorithm=algorithm,
                device_id=d,
                graph_id=name,
                generation=version,
                active_leases=0,
            )

    def cpp_egmgpu_partitioned_sssp(self, path, *args, **kwargs):
        result = super().cpp_egmgpu_partitioned_sssp(path, *args, **kwargs)
        self._view(path, "sssp")
        return result

    def cpp_egmgpu_partitioned_wcc(self, path, limit, devices, *, dense_output):
        self._view(path, "wcc")
        return dict(labels_dense=np.array([1, 1, 3, 3, 4]), devices_used=list(devices))

    def cpp_egmgpu_partitioned_bfs(self, path, source, *, devices, **options):
        assert source == 0
        self._view(path, "bfs")
        return dict(
            values_dense=np.array([0, 1, -1, -1, -1]), devices_used=list(devices)
        )

    def _inventory(self, devices):
        state = super().cpp_egmgpu_managed_state_inventory(devices=devices)
        for row in state["per_device"]:
            d = row["device_id"]
            row["counters"]["dynamic.releases"] = self.evictions + d
            row["catalog_idle_bytes"] = 0
            for key, owner in self.live.items():
                if owner["device_id"] != d:
                    continue
                row["owners"].append(dict(owner))
                row["allocations"].append(
                    dict(
                        allocation_id=key,
                        owners=[key],
                        device_id=d,
                        bytes=d + 8,
                        catalog_external_references=0,
                        inventoried_shared_references=0,
                        untracked_shared_references=0,
                        catalog_retained=False,
                        catalog_only_idle=False,
                    )
                )
                row["managed_resident_bytes"] += d + 8
            state["managed_resident_bytes"] += row["managed_resident_bytes"]
        return state

    def cpp_egmgpu_managed_state_inventory(self, *, devices):
        self.exports += 1
        return self._inventory(devices)

    def cpp_egmgpu_managed_evict(self, *, owner_ids, devices, **options):
        released = sum(8 + self.live.pop(key)["device_id"] for key in owner_ids)
        self.evictions += 1
        after = self._inventory(devices)
        if self.partial:
            del after["per_device"][0]["counters"]["dynamic.releases"]
        return dict(
            released_bytes=released,
            after_inventory=after,
            after_bytes=after["managed_resident_bytes"],
        )


def components(directory, name="g", devices=(0,)):
    return write_partitioned_graph(
        5,
        [(0, 1), (1, 0), (2, 3), (3, 2)],
        directory,
        directed=False,
        graph_id=name,
        devices=devices,
    )


def test_bfs_shares_topology_but_counts_each_logical_weight_version(tmp_path):
    cpp = Workers()
    graphs = {
        "topology": components(tmp_path / "base"),
        "g0": write_partitioned_graph(
            5,
            [(0, 1), (1, 0), (2, 3), (3, 2)],
            tmp_path / "weighted",
            weights=[2, 2, 1, 1],
            graph_id="weights",
        ),
    }
    with Session.native(graphs, cpp=cpp, budgets={0: 64}) as session:

        def query(snapshot):
            out = planned_query(
                session, "topology", "bfs", {"source": 0}, version=("g", snapshot)
            )
            np.testing.assert_array_equal(out.values, [0, 1, np.inf, np.inf, np.inf])
            assert set(cpp.live) == {"0/g/1/bfs"}
            return out.backend_metrics["resource_management"]["history_stats"]

        assert query("g0")["distinct_requests"] == 1
        session.commit_weights("g0", "g1", [(0, 0, 5)], tmp_path / "update")
        assert query("g1")["distinct_requests"] == 2
        assert query("g1")["distinct_requests"] == 2
        assert query("g0")["distinct_requests"] == 2


@pytest.mark.parametrize(
    "edges, weights",
    [
        ([(0, 1), (0, 2)], [2, 3]),
        ([(0, 1), (1, 2)], [2, 9]),
    ],
)
def test_file_commit_rejects_valid_replacement(tmp_path, edges, weights):
    base = write_partitioned_graph(
        4, [(0, 1), (1, 2)], tmp_path / "base", weights=[2, 3], graph_id="X"
    )
    other = write_partitioned_graph(
        4, edges, tmp_path / "other", weights=weights, graph_id="X"
    )
    cpp = Workers()

    def load(path, *, import_policy):
        # The CPU Dijkstra double reads files. Give it a private admitted copy.
        source = Path(path)
        return Path(shutil.copytree(source.parent, tmp_path / "owned")) / source.name

    cpp.cpp_egmgpu_load_partition_manifest = load
    with Session.native({"a": base}, cpp=cpp) as session:
        request = session.request("a", "sssp", {"source": 0})
        base.parent.rename(tmp_path / "old")
        other.parent.rename(base.parent)
        with pytest.raises(ValueError, match="changed"):
            session.commit_weights("a", "new", [(0, 0, 7)], tmp_path / "output")
        assert not (tmp_path / "output").exists()
        assert set(session._backend.graphs) == {"a"}
        np.testing.assert_array_equal(
            session.execute(request).values, [0, 2, 5, np.inf]
        )


@pytest.mark.parametrize("factory", [Session.native_static, Session.native])
def test_binding_conflict_precedes_runtime_and_aliases_survive_drop(tmp_path, factory):
    cpp = Workers()
    a = components(tmp_path / "a")
    b = components(tmp_path / "b")
    c = write_partitioned_graph(5, [(2, 1)], tmp_path / "c", graph_id="g")
    h = components(tmp_path / "h", name="h")
    b.write_bytes(b.read_bytes() + b" ")
    for other in (c, b):
        with pytest.raises(ValueError, match="generation"):
            factory({"a": a, "b": other}, cpp=cpp)
        assert cpp.starts == 0
    b.write_bytes(a.read_bytes())
    with factory({"a": a, "b": b, "h": h}, cpp=cpp) as session:
        first = session.query("a", "wcc")
        first.node_ids.shape = (1, 5)
        with pytest.raises(ValueError):
            first.node_ids.setflags(write=True)
        session.request("h", "pr", {"nstart": [1, 2, 3, 4, 5]})
        np.testing.assert_array_equal(session.query("h", "wcc").node_ids, np.arange(5))
        if factory == Session.native:
            with pytest.raises(ValueError, match="generation"):
                session.register_snapshot("conflict", c)
            session.register_snapshot("alias", a)
            request = session.request("a", "wcc")
            assert session.drop_snapshot("a")["aliases"] == ["b", "alias"]
            with pytest.raises(StaleRequestError):
                session.execute(request)
            assert "0/g/1/wcc" in cpp.live
        result = session.query("b", "wcc")
    np.testing.assert_array_equal(result.node_ids, np.arange(5))
    np.testing.assert_array_equal(
        result.node_ids[result.values.astype(int)], [0, 0, 2, 2, 4]
    )


@pytest.mark.parametrize("factory", [Session.native_static, Session.native])
def test_aliases_import_each_file_once_and_check_other_directories(tmp_path, factory):
    path = write_partitioned_graph(
        4, [(0, 1), (1, 2)], tmp_path / "base", weights=[2, 3], graph_id="X"
    )
    cpp = Workers()
    load = Mock(wraps=cpp.cpp_egmgpu_load_partition_manifest)
    cpp.cpp_egmgpu_load_partition_manifest = load
    with factory({"a": path, "b": str(path), "c": path}, cpp=cpp) as session:
        assert load.call_count == 1
        result = session.query("c", "sssp", {"source": 0})
        np.testing.assert_array_equal(result.values, [0, 2, 5, np.inf])

    other = shutil.copytree(path.parent, tmp_path / "other") / path.name
    weights = json.loads(other.read_bytes())["partitions"][0]["files"]["weights"]
    np.array([2, 4], dtype="<f8").tofile(other.parent / weights["path"])
    with pytest.raises(ValueError, match="payload identity"):
        factory({"a": path, "b": other}, cpp=cpp)
    assert cpp.starts == 1


def test_arena_result_metadata_cannot_change_source_lookup():
    adapter = Mock(last={})
    adapter.query.return_value = np.array([np.inf, 0.0, 1.0])
    session = _fake_managed(CoreManagedSession, [-8, 5, 13], adapter)
    first = session.query("g", "bfs", {"source": 5})
    first.node_ids.shape = (1, 3)
    for method in ("bfs", "sssp"):
        result = session.query("g", method, {"source": 5})
        np.testing.assert_array_equal(result.node_ids, [-8, 5, 13])
        np.testing.assert_array_equal(result.values, [np.inf, 0.0, 1.0])
        with pytest.raises(ValueError, match="Source absent"):
            session.query("g", method, {"source": 6})


@pytest.mark.parametrize("factory", [Session.native_static, Session.native])
@pytest.mark.parametrize("options", [{}, {"retention": "lru"}])
def test_one_shot_devices_and_public_budgets(tmp_path, factory, options):
    cpp = Workers()
    path = components(tmp_path / "g", devices=(1, 0))
    with factory(
        {"g": path}, cpp=cpp, devices=iter([1, 0]), budgets={0: 0, 1: 0}, **options
    ) as s:
        assert s.capabilities().logical_devices == (1, 0)
        for i in range(3):
            result = s.query("g", "wcc")
            np.testing.assert_array_equal(result.values, [0, 0, 2, 2, 4])
            resource = result.backend_metrics["resource_management"]
            assert resource["budgets"] == {0: 0, 1: 0}
            assert (
                not cpp.live
                and resource["after_retention"]["managed_resident_bytes"] == 0
            )
            assert resource["control_counts"]["recheck_exports"] == 1
            if i == 0:
                resource["budgets"][1] = 1024
            else:
                resource["budgets"].clear()


@pytest.mark.parametrize("factory", [Session.native_static, Session.native])
def test_start_error_after_workers_launch_allows_reopen(tmp_path, factory):
    class BrokenStart(Workers):
        def cpp_egmgpu_runtime_start(self, **options):
            super().cpp_egmgpu_runtime_start(**options)
            if self.starts == 1:
                raise RuntimeError("startup result")

    cpp = BrokenStart()
    graphs = {"g": components(tmp_path / "g")}
    with pytest.raises(RuntimeError, match="startup result"):
        factory(graphs, cpp=cpp)
    assert not cpp.running
    with factory(graphs, cpp=cpp) as session:
        with pytest.raises(RuntimeError, match="already owned"):
            factory(graphs, cpp=cpp)
        assert cpp.running and cpp.starts == 2
        np.testing.assert_array_equal(session.query("g", "wcc").values, [0, 0, 2, 2, 4])


def test_first_inventory_failure_releases_runtime(tmp_path, monkeypatch):
    cpp = Workers()
    path = components(tmp_path / "g")

    def fail(*, devices):
        assert cpp.running
        raise RuntimeError("first inventory")

    with monkeypatch.context() as patch:
        patch.setattr(cpp, "cpp_egmgpu_managed_state_inventory", fail)
        with pytest.raises(RuntimeError, match="first inventory"):
            Session.native_static(
                {"g": path}, cpp=cpp, budgets={0: 0}, devices=iter([0])
            )
    assert not cpp.running
    with Session.native_static({"g": path}, cpp=cpp, budgets={0: 0}, devices=iter([0])):
        assert cpp.starts == 2


def test_teardown_after_partial_open_and_cache_error(tmp_path, monkeypatch):
    cpp = Workers()
    path = components(tmp_path / "g")

    class Broken(Session):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            raise RuntimeError("facade")

    def fail(*, devices):
        raise RuntimeError("cache")

    with pytest.raises(RuntimeError, match="facade"):
        Broken.native({"g": path}, cpp=cpp)
    assert not cpp.running
    session = Session.native({"g": path}, cpp=cpp)
    result = session.query("g", "wcc")
    with monkeypatch.context() as patch:
        patch.setattr(cpp, "cpp_egmgpu_clear_partitioned_state", fail)
        patch.setattr(
            cpp,
            "cpp_egmgpu_forget_host_snapshot",
            Mock(side_effect=RuntimeError("forget")),
        )
        with pytest.raises(RuntimeError, match="cache"):
            session.close()
    assert session.closed and not cpp.running
    np.testing.assert_array_equal(result.values, [0, 0, 2, 2, 4])
    with Session.native_static({"g": path}, cpp=cpp):
        assert cpp.running


def test_cache_error_releases_prepared_rank_graph(tmp_path, monkeypatch):
    native = pytest.importorskip("cpp_easygraph")
    if not hasattr(
        getattr(native, "_EGMGPUMultiPartitionGraph", None), "_lifetime_probe"
    ):
        pytest.skip("Requires native host graph lifetime probes")

    # Use a real host snapshot. Model the strong reference held by the PR plan.
    prepared = []
    forgotten = []

    class RankWorkers(Workers):
        cpp_egmgpu_load_partition_manifest = staticmethod(
            native.cpp_egmgpu_load_partition_manifest
        )

        def cpp_egmgpu_partitioned_pagerank(self, graph, alpha, limit, tol, devices):
            prepared.append(graph)
            return dict(
                values_dense=np.array([0.5, 0.5]),
                devices_used=devices,
                converged=True,
                output_mode="copy",
                result_assembly="direct",
                pr_native_output_ownership=dict(
                    version="native_pr_host_ownership_v1",
                    requested="0",
                    eligible=False,
                    used=False,
                    reason="disabled",
                    producer="legacy_pr_materialization",
                    complete_vertices=2,
                    values_bytes=16,
                ),
            )

        def cpp_egmgpu_forget_host_snapshot(self, graph):
            forgotten.append(graph.graph_id)
            prepared.remove(graph)
            return {"pr": 1}

    path = write_partitioned_graph(2, [(0, 1), (1, 0)], tmp_path / "g", graph_id="g")
    cpp = RankWorkers()
    with monkeypatch.context() as patch:
        patch.setattr(
            cpp,
            "cpp_egmgpu_clear_partitioned_state",
            Mock(side_effect=RuntimeError("cache")),
        )
        with pytest.raises(RuntimeError, match="cache"):
            with Session.native({"g": path, "alias": path}, cpp=cpp) as session:
                result = session.query("alias", "pr")
                alive = prepared[0]._lifetime_probe()
                assert alive()
    assert session.closed and not cpp.running
    assert not alive()
    np.testing.assert_array_equal(result.values, [0.5, 0.5])
    with Session.native({"g": path}, cpp=cpp):
        assert cpp.running
    assert forgotten == ["g"]


@pytest.mark.parametrize(
    "budget, partial", [(False, False), (True, False), (True, True)]
)
def test_dynamic_counts_follow_final_device_receipts(tmp_path, budget, partial):
    cpp = Workers()
    cpp.partial = partial
    path = components(tmp_path / "g", devices=(1, 0))
    caps = {0: 0, 1: 0} if budget else None
    with Session.native(
        {"g": path}, cpp=cpp, devices=(1, 0), budgets=caps, inventory_mode="receipt"
    ) as s:
        before = cpp.exports
        metrics = s.query("g", "wcc").backend_metrics
        assert cpp.exports - before == 2 + int(partial)
        assert metrics["resource_management"]["budgets"] == caps
        patch = metrics["native_dynamic_patch"]
        for d in (0, 1):
            assert patch["after_counters"][d]["releases"] == d + int(budget)
            assert patch["per_device_delta"][d]["releases"] == int(budget)


@pytest.mark.parametrize("generation", [{}, {"generation": None}])
@pytest.mark.parametrize("budgets", [None, {0: 64}])
def test_legacy_view_bytes_require_an_unambiguous_version(
    tmp_path, generation, budgets
):
    class Legacy(Workers):
        def _view(self, path, algorithm):
            super()._view(path, algorithm)
            for owner in self.live.values():
                owner.pop("generation", None)
                owner.update(generation)

    path = components(tmp_path / "g")
    with Session.native(
        {"a": path, "b": path}, cpp=Legacy(), budgets=budgets
    ) as session:

        def counts(name):
            result = session.query(name, "wcc")
            resource = result.backend_metrics["resource_management"]
            return resource["new_input_bytes"], resource["reused_input_bytes"]

        assert counts("a") == (8, 0)
        assert counts("b") == (0, 8)
        second = components(tmp_path / "v2")
        doc = json.loads(second.read_bytes())
        doc["graph"]["generation"] = 2
        second.write_text(json.dumps(doc))
        session.register_snapshot("v2", second)
        assert counts("a") == (0, 0)
        with pytest.raises(RuntimeError, match="generation"):
            session.free_memory("a")


def test_only_the_parent_generation_is_retired(tmp_path):
    first, second = [
        write_partitioned_graph(
            4, [(0, 1), (1, 2)], tmp_path / name, weights=values, graph_id="X"
        )
        for name, values in (("a", [2, 3]), ("b", [1, 7]))
    ]
    doc = json.loads(second.read_bytes())
    doc["graph"]["generation"] = 2
    second.write_text(json.dumps(doc))
    cpp = Workers()
    with Session.native({"a": first, "b": second}, cpp=cpp) as s:
        s.query("a", "sssp", {"source": 0})
        old = s.query("b", "sssp", {"source": 0})
        s.commit_weights("a", "Y", [(0, 1, 9)], tmp_path / "output")
        result = s.query("Y", "sssp", {"source": 0})
        assert set(cpp.live) == {"0/X/2/sssp", "0/Y/2/sssp"}
        np.testing.assert_array_equal(result.values, [0, 2, 11, np.inf])
        np.testing.assert_array_equal(old.values, [0, 1, 8, np.inf])
        assert s.free_memory("b")["released_bytes"] == 8
        assert set(cpp.live) == {"0/Y/2/sssp"}
        again = s.query("b", "sssp", {"source": 0})
        np.testing.assert_array_equal(again.values, old.values)
        assert again.backend_metrics["resource_management"]["new_input_bytes"] == 8
    with Session.native_static(
        {"a": first, "b": second},
        cpp=Workers(),
        sssp_delta_rule="certified_bound_plus_one",
    ) as s:
        for name, delta in (("a", 10), ("b", 22), ("a", 10)):
            result = s.query(name, "sssp", {"source": 0})
            assert result.backend_metrics["static_sssp_requested_delta"] == delta
