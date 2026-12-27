"""Contract checks using an independently specified two-version allocation graph."""

from fractions import Fraction
from itertools import combinations
from types import SimpleNamespace

import pytest

from easygraph.gpu import retention_budgets
from easygraph.gpu._budgets import native_options
from easygraph.gpu._controller import StateSwitchController
from easygraph.gpu._controller import predict_release
from easygraph.gpu._controller import release_closure
from easygraph.gpu._native import _owned_output_enabled


def inventory():
    owners = [
        {
            "owner_id": key,
            "kind": kind,
            "graph_id": "graph" if version else "",
            "generation": version,
            "parent_owner_id": parent,
            "algorithm": "sssp",
            "device_id": 0,
            "active_leases": 0,
        }
        for key, kind, version, parent in [
            ("p", "view", 1, ""),
            ("q", "view", 2, ""),
            ("s", "workspace", 1, "p"),
            ("t", "workspace", 0, ""),
            ("c", "catalog", 0, ""),
        ]
    ]
    allocations = []
    for size, keys in ((106, "pqc"), (13, "p"), (15, "q"), (22, "s"), (29, "t")):
        catalog = "c" in keys
        ext = len(keys) - 1 if catalog else 0
        allocations.append(
            {
                "allocation_id": keys,
                "owners": list(keys),
                "device_id": 0,
                "bytes": size,
                "catalog_retained": catalog,
                "catalog_external_references": ext,
                "inventoried_shared_references": ext,
                "untracked_shared_references": 0,
                "catalog_only_idle": False,
            }
        )
    return {
        "device_id": 0,
        "owners": owners,
        "allocations": allocations,
        "managed_resident_bytes": 185,
    }


@pytest.mark.parametrize(
    "defect", [None, "missing", "flag", "idle", "unknown", "extra_catalog", "lease"]
)
def test_trim_only_idle_catalog_allocations_before_ranking(defect):
    row = inventory()
    idle = dict(
        row["allocations"][0],
        allocation_id="idle",
        owners=["c"],
        bytes=11,
        catalog_external_references=0,
        inventoried_shared_references=0,
        catalog_only_idle=True,
    )
    row["allocations"].append(idle)
    row["managed_resident_bytes"] += idle["bytes"]
    if defect == "missing":
        del idle["catalog_only_idle"]
    if defect == "flag":
        row["allocations"][0]["catalog_only_idle"] = True
    if defect == "idle":
        idle["catalog_only_idle"] = False
    if defect == "unknown":
        idle["untracked_shared_references"] = 1
    if defect == "extra_catalog":
        row["owners"].append(dict(row["owners"][-1], owner_id="other"))
        idle["owners"].append("other")
    if defect == "lease":
        idle["owners"].insert(0, "s")
        row["owners"][2]["active_leases"] = 1

    def snapshot(r):
        return dict(
            per_device=[r],
            devices=[0],
            managed_resident_bytes=r["managed_resident_bytes"],
        )

    actions = []

    def release(ids, devices):
        actions.append((ids, devices))
        return dict(after_inventory=snapshot(inventory()), released_bytes=11)

    ctl = StateSwitchController(None, [0], budgets={0: 185})
    ctl.inventory = lambda: snapshot(row)
    ctl.evict = release
    if defect:
        with pytest.raises(RuntimeError):
            ctl.finish_query("graph", "sssp")
        assert not actions
        return
    result = ctl.finish_query("graph", "sssp")
    assert actions == [([], [0])]
    assert not result["decisions"]
    chosen = result["actions"][0]["chosen_by_device"]["0"]
    assert chosen == dict(owner_ids=[], **predict_release(row, []))
    assert chosen["predicted_allocation_ids"] == ["idle"]


def test_actual_shared_capacity_and_active_child_protection():
    row = inventory()
    assert predict_release(row, ["p"])["predicted_freed_bytes"] == 35
    assert predict_release(row, ["q"])["predicted_freed_bytes"] == 15
    assert predict_release(row, ["p", "q"])["predicted_freed_bytes"] == 156
    # The inequality applies to closed holder groups. Intersect the
    # expanded sets so that an attached workspace shared by both counts.
    groups = {
        release_closure(row, s) for n in range(5) for s in combinations("pqst", n)
    }

    def capacity(s):
        return predict_release(row, s)["predicted_freed_bytes"]

    for left in groups:
        for right in groups:
            assert capacity(left) + capacity(right) <= capacity(
                left | right
            ) + capacity(left & right)
    row["owners"][2]["active_leases"] = 1
    assert release_closure(row, ["p"]) is None
    assert predict_release(row, ["q"])["predicted_freed_bytes"] == 15


def test_versioned_demand_and_workspace_signature_union():
    controller = StateSwitchController(
        None, (0,), graph_bindings={("graph", 1): "a", ("graph", 2): "b"}
    )
    row = inventory()

    def request(generation):
        controller.clock += 1
        controller.set_request("graph", "sssp", {"source": 0}, generation=generation)
        controller._begin_history({"per_device": [row]}, "graph", "sssp")

    request(1)
    request(1)
    request(2)

    def demand(group):
        return controller._demand(row, group, union=True)[0]

    # Two old requests plus one doubled current request. A dependent
    # workspace matches the same signatures, a worker pool matches both.
    assert demand("p") == demand("ps") == 2
    assert demand("q") == 2
    assert demand("t") == demand("pqst") == 4
    menu = controller.candidates(row, 140)
    assert any(item["predicted_freed_bytes"] == 156 for item in menu)
    assert all(item["denominator_bytes"] <= 140 for item in menu)
    for _ in range(32):
        request(2)
    assert demand("q") == 64
    assert demand("p") == 1


def test_asymmetric_per_gpu_inputs_and_fractional_bytes():
    pool = {"A": {0: 301, 1: 107}, "B": {0: 99, 1: 409}}
    assert retention_budgets(pool, 0) == {0: 301, 1: 409}
    assert retention_budgets(pool, 1) == {0: 400, 1: 516}
    assert retention_budgets(pool, Fraction(1, 4)) == {0: 325, 1: 435}
    assert native_options({}, {"beta": 0.25, "budget_inputs": pool}) == {
        "budgets": {0: 325, 1: 435},
        "policy": "closure",
    }
    with pytest.raises(ValueError):
        native_options({}, {"beta": 0.25, "budgets": {0: 300}})
    for fraction in (-0.01, 1.01, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            retention_budgets(pool, fraction)
    with pytest.raises(ValueError):
        retention_budgets({"A": {0: 1}, "B": {1: 3}})


def test_legacy_output_configuration_is_never_silently_overridden(monkeypatch):
    cpp = SimpleNamespace(_eggpu_result_abi=1)
    monkeypatch.delenv("EGGPU_NATIVE_SSSP_OWNED_OUTPUT", raising=False)
    assert _owned_output_enabled("auto", cpp, "sssp")
    assert not _owned_output_enabled("auto", object(), "sssp")
    assert not _owned_output_enabled("legacy", cpp, "sssp")
    monkeypatch.setenv("EGGPU_NATIVE_SSSP_OWNED_OUTPUT", "0")
    assert not _owned_output_enabled("auto", cpp, "sssp")
    with pytest.raises(ValueError, match="legacy"):
        _owned_output_enabled("owned", cpp, "sssp")


def test_zero_boundary_keeps_the_output_only():
    import numpy as np

    ctl = StateSwitchController(None, [1, 0], {"0": np.int64(0), 1: 7})
    assert ctl.budgets == {0: 0, 1: 7}
    row = inventory()
    decision = predict_release(row, release_closure(row, {"p", "q", "t"}))
    assert decision["predicted_freed_bytes"] == sum(
        a["bytes"] for a in row["allocations"]
    )
    for invalid in ({}, {0: -1}, {0: False}, {0: -0.1}, {0: 2.5}, {0: 1, "0": 2}):
        with pytest.raises(ValueError):
            StateSwitchController(None, [0], invalid)


@pytest.mark.parametrize(("distance", "expected"), [(1, 1.96875), (32, 1.0), (33, 1.0)])
def test_refault_survives_many_evicted_owners_and_expires(distance, expected):
    # More entries than the diagnostic sampler. The optional score must
    # preserve all reappearing identities within the last 32 requests.
    ctl = StateSwitchController(None, [0], policy="closure_refault")
    source = inventory()["owners"][0]
    owners = [dict(source, owner_id=str(i), generation=i) for i in range(300)]
    row = {
        "device_id": 0,
        "owners": owners,
        "allocations": [],
        "managed_resident_bytes": 0,
    }
    state = {"per_device": [row]}
    ctl.clock = 1
    ctl._remember_removed(state, {"per_device": []}, [0])
    assert len(ctl.ghosts) == len(owners)
    ctl.clock += distance
    ctl.set_request("graph", "sssp", generation=0)
    ctl._begin_history(state, "graph", "sssp")
    assert len(ctl._refaults) == (300 if distance <= 32 else 0)
    assert ctl._boost(owners[0]) == ctl._boost(owners[-1]) == expected
    assert ctl._demand(row, ["0", "1"], union=True)[0] == 3 * expected
    ctl.clock += 32
    ctl._begin_history(state, "graph", "sssp")
    assert not ctl.boosts and not ctl.ghosts


def test_refault_only_counts_the_largest_multiplier_per_request():
    row = inventory()
    ctl = StateSwitchController(None, [0], policy="closure_refault")
    ctl.clock = 5
    ctl.set_request("graph", "sssp", {"source": 3}, generation=1)
    ctl._begin_history({"per_device": [row]}, "graph", "sssp")
    for oid, multiplier in [("p", 1.25), ("s", 1.50), ("t", 1.125)]:
        owner = next(o for o in row["owners"] if o["owner_id"] == oid)
        ctl.boosts[ctl._semantic_key(owner)] = {
            "expires_call": 36,
            "multiplier": multiplier,
        }
    assert ctl._demand(row, "pst", union=True)[0] == 3
    # q has the same graph name but a different generation, no requests.
    assert ctl._demand(row, "pqst", union=True)[0] == 4
    for candidate in ctl.candidates(row, 80):
        weight, _ = ctl._demand(row, candidate["closure_owner_ids"], union=True)
        assert weight == candidate["estimated_reacquire_demand"]
        assert candidate["score"] == weight / min(
            80, candidate["predicted_freed_bytes"]
        )


def test_incremental_unions_match_physical_holder_sets():
    # One allocation shared by a view and its workspace, a cross-version
    # allocation with three holders and an idle catalog-only block. A view
    # can subsume a workspace removed first by a shorter prefix.
    row = inventory()
    template = row["allocations"][0]
    for key, size, holders in [
        ("xy", 31, "psqc"),
        ("local", 3, "psc"),
        ("idle", 9, "c"),
    ]:
        count = len(holders) - 1
        row["allocations"].append(
            {
                **template,
                "allocation_id": key,
                "bytes": size,
                "owners": list(holders),
                "catalog_external_references": count,
                "inventoried_shared_references": count,
                "catalog_only_idle": count == 0,
            }
        )
        row["managed_resident_bytes"] += size

    for protected in ("", "p", "s", "q", "t"):
        for d in row["owners"]:
            d["active_leases"] = int(d["owner_id"] == protected)
        for policy in ("closure", "closure_lru", "closure_refault", "gdsf"):
            controller = StateSwitchController(None, [0], policy=policy)
            for deficit in (1, 65, 200, 228):
                menu = controller.candidates(row, deficit)
                assert menu
                seen = set()
                for choice in menu:
                    key = tuple(choice["closure_owner_ids"])
                    assert protected not in key and key not in seen
                    seen.add(key)
                    expected = predict_release(row, choice["owner_ids"])
                    for field, value in expected.items():
                        assert choice[field] == value
                    assert "p" not in key or "s" not in choice["owner_ids"]
                    assert choice["last_use"] == 0
                    # Independent reference count. A shared block contributes
                    # only once when the remaining holder set is empty.
                    expected_bytes = sum(
                        a["bytes"]
                        for a in row["allocations"]
                        if set(a["owners"]) - set(key) <= {"c"}
                    )
                    assert choice["predicted_freed_bytes"] == expected_bytes


@pytest.mark.parametrize("defect", ["duplicate", "negative", "device", "total"])
def test_reject_inconsistent_physical_inventory_before_ranking(defect):
    row = inventory()
    if defect == "duplicate":
        row["allocations"][1]["allocation_id"] = row["allocations"][0]["allocation_id"]
    elif defect == "negative":
        row["allocations"][0]["bytes"] = -1
    elif defect == "device":
        row["allocations"][0]["device_id"] = 1
    else:
        row["managed_resident_bytes"] += 1
    ctl = StateSwitchController(None, [0], policy="closure")
    with pytest.raises(RuntimeError):
        ctl.candidates(row, 128)


def _private_views(count):
    base = inventory()
    owners = []
    allocations = []
    for i in range(count):
        name = f"v{i}"
        owners.append(
            {
                **base["owners"][0],
                "owner_id": name,
                "graph_id": name,
                "generation": 0,
            }
        )
        allocations.append(
            {
                **base["allocations"][1],
                "allocation_id": f"a{i}",
                "owners": [name],
                "bytes": 6 if i == 0 else 10,
            }
        )
    return {
        "device_id": 0,
        "owners": owners,
        "allocations": allocations,
        "managed_resident_bytes": sum(x["bytes"] for x in allocations),
    }


def test_minimum_loss_can_skip_a_cheaper_first_choice():
    row = _private_views(2)

    def first(policy):
        ctl = StateSwitchController(None, [0], policy=policy)
        ctl.clock = 1
        ctl.set_request("v1", "sssp")
        ctl._begin_history({"per_device": [row]}, "v1", "sssp")
        return ctl.candidates(row, 10)[0]

    # An unmatched six-byte holder costs one. Dropping it first will
    # still require the ten-byte holder, whose current demand is two.
    assert first("closure")["owner_ids"] == ["v0"]
    best = first("closure_search")
    assert best["owner_ids"] == ["v1"]
    assert best["predicted_allocation_ids"] == ["a1"]
    assert best["estimated_reacquire_demand"] == 2
    assert best["search"] == "exact" and best["feasible_subsets"] == 2


def test_search_cannot_trade_a_lease_for_capacity():
    ctl = StateSwitchController(None, [0], policy="closure_search")
    row = inventory()
    row["owners"][2]["active_leases"] = 1
    assert ctl.candidates(row, 0) == []
    assert ctl.candidates(row, 45) == []
    best = ctl.candidates(row, 44)[0]
    assert best["owner_ids"] == ["q", "t"]
    assert best["predicted_freed_bytes"] == 44
    assert best["predicted_allocation_ids"] == ["q", "t"]
    assert best["explored_subsets"] == 3


def test_search_limit_counts_only_removable_owners():
    row = _private_views(13)
    ctl = StateSwitchController(None, [0], policy="closure_search")
    ordinary = StateSwitchController(None, [0], policy="closure")
    fallback = ctl.candidates(row, 67)
    assert all(x.pop("search") == "closure_menu" for x in fallback)
    assert fallback == ordinary.candidates(row, 67)
    row["owners"][-1]["active_leases"] = 2
    best = ctl.candidates(row, 67)[0]
    assert best["search"] == "exact" and best["explored_subsets"] == 4095
    assert best["predicted_freed_bytes"] == 70
    assert best["estimated_reacquire_demand"] == 7
    assert "v12" not in best["owner_ids"]


@pytest.mark.parametrize("shared", [106, (1 << 55) + 1, (1 << 64) + 3])
def test_exact_search_counts_closed_groups_and_resolves_ties(shared):
    row = inventory()
    row["allocations"][0]["bytes"] = shared
    extra = _private_views(4)
    for field in ("owners", "allocations"):
        row[field].extend(extra[field])
    row["managed_resident_bytes"] = shared + 79 + extra["managed_resident_bytes"]
    ctl = StateSwitchController(None, [0], policy="closure_search")
    for version in (1, 1, 2):
        ctl.clock += 1
        ctl.set_request("graph", "sssp", {"source": 1}, generation=version)
        ctl._begin_history({"per_device": [row]}, "graph", "sssp")
    assert ctl.last_use == {"p": 2, "s": 2, "q": 3, "t": 3}

    # Enumerate all nonempty legal subsets independently. Removing p always
    # removes s. A workspace t alone affects both versions but does not add
    # demand a second time when p or q also matches that version.
    ids = sorted(o["owner_id"] for o in row["owners"] if o["kind"] != "catalog")
    choices = []
    for size in range(1, len(ids) + 1):
        for selected in combinations(ids, size):
            group = set(selected)
            if "p" in group and "s" not in group:
                continue
            released = sum(
                a["bytes"]
                for a in row["allocations"]
                if set(a["owners"]) - {"c"} <= group
            )
            loss = len(group.difference("pqst"))
            loss += 2 * bool(group.intersection("pst"))
            loss += 2 * bool(group.intersection("qt"))
            last = (
                3 if group.intersection("qt") else 2 if group.intersection("ps") else 0
            )
            rank = loss, last, released, tuple(k in group for k in reversed(ids))
            choices.append((rank, list(selected)))

    for need in (1, 10, 23, 61, shared, shared + 50, row["managed_resident_bytes"]):
        covers = [entry for entry in choices if entry[0][2] >= need]
        (loss, last, released, _), expected = min(covers)
        [chosen] = ctl.candidates(row, need)
        assert chosen["closure_owner_ids"] == expected
        assert chosen["predicted_freed_bytes"] == released
        assert chosen["estimated_reacquire_demand"] == loss
        assert chosen["last_use"] == last
        assert chosen["feasible_subsets"] == len(covers)
        assert chosen["explored_subsets"] == 255

    # A live workspace pins its parent and the shared catalog allocation.
    row["owners"][2]["active_leases"] = 1
    assert not ctl.candidates(row, shared)


def test_history_respects_aliases_and_overwrite_boundaries():
    ctl = StateSwitchController(
        None,
        [0],
        policy="closure_search",
        graph_bindings={("graph", 1): "same", ("graph", 2): "same"},
    )
    row = inventory()
    for i in range(1, 36):
        ctl.clock = i
        name = "graph" if i <= 2 else "other"
        ctl.set_request(name, "sssp", {"source": i % 2}, generation=i)
        ctl._begin_history({"per_device": [row]}, name, "sssp")
        # Re-evaluate after every completion, including expiry at position 32.
        count = max(0, min(2, i) - max(0, i - 32))
        # Once both requests expire, each of the three unmatched holders
        # contributes a single unit of initial demand.
        expected = count + int(i <= 2) if count else 3
        assert ctl._demand(row, "pqs", union=True)[0] == expected
        assert ctl._demand(row, "t", union=True)[0] == min(i, 32) + 1
        assert ctl.last_use["p"] == ctl.last_use["q"] == min(i, 2)
        assert ctl.last_use["t"] == i
