"""Check the native retention controller against an exhaustive CPU model.

Enumerate holder subsets only for small, generated inventories. Check both
the online algorithm and its distance from the minimum-demand feasible set.
No CUDA library, benchmark dataset or saved implementation output is needed.
"""

import argparse
import json
import math
import random

from collections import Counter
from itertools import combinations

from easygraph.gpu._controller import StateSwitchController
from easygraph.gpu._controller import _idle_prediction
from easygraph.gpu._controller import predict_release


def check(ok, evidence):
    if not ok:
        raise AssertionError(evidence)


def subsets(keys):
    for count in range(len(keys) + 1):
        for choice in combinations(keys, count):
            yield frozenset(choice)


def make_case(rng):
    """Physical blocks can be shared across versions and attach to workspaces."""
    dev = rng.randrange(3)
    views = rng.randint(1, 4)
    count = views + rng.randint(1, 4)
    owners = {}
    for i in range(count):
        holder = str(i)
        parent = ""
        graph = rng.choice(("A", "B"))
        fn = rng.choice(("bfs", "sssp", "pr"))
        gen = rng.randrange(3)
        if i >= views:
            if rng.randrange(3):
                parent = str(rng.randrange(views))
                view = owners[parent]
                graph, fn, gen = (
                    view[k] for k in ("graph_id", "algorithm", "generation")
                )
            else:
                graph, gen = "", 0
        owners[holder] = {
            "graph_id": graph,
            "generation": gen,
            "algorithm": fn,
            "kind": "view" if i < views else "workspace",
            "owner_id": holder,
            "parent_owner_id": parent,
            "partition_id": i,
            "device_id": dev,
            "active_leases": int(rng.random() < 0.16),
            "policy": rng.choice(("local", "recycled")),
        }
    blocks = {}
    for j in range(rng.randint(count, count * 3)):
        if j < count:
            holders = {str(j)}
            if rng.randrange(2):
                holders.add(str(rng.randrange(count)))
        else:
            holders = set(rng.sample(list(owners), rng.randint(0, min(4, count))))
        size = rng.choice(
            (1, 2, 4, 8, 16, 32, 64, 256, 1 << 33) if j % 5 == 0 else (1, 4, 12, 32, 81)
        )
        blocks[f"b{j}"] = (holders, size, not holders or bool(rng.randrange(2)))
    return owners, blocks, dev


def inventory(owners, blocks, dev):
    catalog = {"device_id": dev, "owner_id": "C", "active_leases": 0, "kind": "catalog"}
    allocations = []
    for key, (holders, size, retained) in blocks.items():
        allocations.append(
            {
                "allocation_id": key,
                "bytes": size,
                "device_id": dev,
                "owners": sorted(holders) + (["C"] if retained else []),
                "catalog_retained": retained,
                "catalog_external_references": len(holders) if retained else 0,
                "inventoried_shared_references": len(holders) if retained else 0,
                "untracked_shared_references": 0,
                "catalog_only_idle": not holders,
            }
        )
    return {
        "device_id": dev,
        "owners": list(owners.values()) + [catalog],
        "allocations": allocations,
        "managed_resident_bytes": sum(b[1] for b in blocks.values()),
    }


def matches(owner, signature):
    graph, version, fn, _ = signature
    return owner["algorithm"] == fn and (
        not owner["graph_id"]
        or (owner["graph_id"], owner["generation"]) == (graph, version)
    )


def play(rng, owners, row, policy):
    """Drive actual history and ghost handling with independently dated events."""
    ctl = StateSwitchController(None, [row["device_id"]], policy=policy)
    calls = rng.randint(36, 75)
    dead = {k: rng.randrange(1, 36) for k in owners if rng.randrange(2)}
    for k, owner in owners.items():
        parent = owner["parent_owner_id"]
        if parent in dead:
            dead[k] = max(dead.get(k, 0), dead[parent])
    requests, last = [], {}

    def snapshot(active):
        return {
            "per_device": [
                {
                    **row,
                    "owners": active,
                    "allocations": [],
                    "managed_resident_bytes": 0,
                }
            ]
        }

    for t in range(1, calls + 1):
        graph, gen = rng.choice(("A", "B", "C")), rng.randrange(3)
        fn = rng.choice(("pr", "sssp", "bfs"))
        param = rng.randrange(3)
        requests.append((graph, gen, fn, param))
        ctl.set_request(graph, fn, {"entry": param}, generation=gen)
        ctl.clock = t
        # Evict before the next request. Every child goes away by the
        # time its parent does. All evicted identities return on the last call.
        before = [
            o for k, o in owners.items() if calls - t >= dead.get(k, 0) or t == calls
        ]
        after = [
            o for k, o in owners.items() if calls - t > dead.get(k, -1) or t == calls
        ]
        ctl._begin_history(snapshot(before), graph, fn)
        if before != after:
            ctl._remember_removed(snapshot(before), snapshot(after), [row["device_id"]])
        ctl._last_live = {o["owner_id"] for o in after}
        last = {k: v for k, v in last.items() if k in ctl._last_live}
        ctl.last_use = {k: v for k, v in ctl.last_use.items() if k in ctl._last_live}
        for owner in after:
            if matches(owner, requests[-1]):
                last[owner["owner_id"]] = t
    check(len(ctl.history) == 32 and ctl.last_use == last, (last, ctl.last_use))
    check(ctl._refault_total == sum(age <= 32 for age in dead.values()), dead)
    boosts = {}
    for k, age in dead.items():
        if policy == "closure_refault" and age <= 32:
            boosts[k] = 1 + (32 - age) / 32
    return ctl, requests[-32:], last, boosts


def exhaustive(owners, blocks, requests, last, boosts):
    counts = Counter(requests)
    multipliers = {q: n * (2 if q == requests[-1] else 1) for q, n in counts.items()}
    compatible = {k: {q for q in counts if matches(o, q)} for k, o in owners.items()}

    def legal(group):
        return all(
            not o["active_leases"] for k, o in owners.items() if k in group
        ) and all(
            k in group for k, o in owners.items() if o["parent_owner_id"] in group
        )

    def describe(group):
        allocation_ids = sorted(a for a, (s, _, _) in blocks.items() if s <= group)
        signature_cost = {
            q: (
                m
                * max(
                    (boosts.get(k, 1.0) for k in group if q in compatible[k]), default=0
                )
            )
            for q, m in multipliers.items()
        }
        orphan = sum(boosts.get(k, 1.0) for k in group if not compatible[k])
        demand = sum(signature_cost.values()) + orphan
        # The independent generator assigns every holder a distinct partition.
        return {
            "owner_ids": sorted(
                k for k in group if owners[k]["parent_owner_id"] not in group
            ),
            "closure_owner_ids": sorted(group),
            "predicted_allocation_ids": allocation_ids,
            "predicted_freed_bytes": sum(blocks[a][1] for a in allocation_ids),
            "owner_referenced_bytes_sum": sum(
                len(s & group) * n for s, n, _ in blocks.values()
            ),
            "estimated_reacquire_demand": demand,
            "unknown_semantic_owners": sum(not compatible[k] for k in group),
            "last_use": max((last.get(k, 0) for k in group), default=0),
        }

    return {group: describe(group) for group in subsets(owners) if legal(group)}


def online(owners, blocks, oracle, deficit, policy):
    """Find minimal legal superset of each seed by set intersection."""
    seeds = [{k} for k in owners] + [s for s, _, _ in blocks.values() if s]
    choices = set()
    for seed in seeds:
        supersets = [group for group in oracle if group >= seed]
        if supersets:
            choices.add(frozenset.intersection(*supersets))
    keys = [group for group in choices if oracle[group]["predicted_freed_bytes"]]

    def by_seed(group):
        info = oracle[group]
        return (
            info["demand_score"],
            info["last_use"],
            info["estimated_reacquire_demand"],
            info["predicted_freed_bytes"],
            info["owner_ids"],
        )

    for info in oracle.values():
        useful = min(deficit, info["predicted_freed_bytes"])
        if not useful:
            continue
        ratio = info["estimated_reacquire_demand"] / useful
        info.update(
            denominator_bytes=useful,
            useful_freed_bytes=useful,
            demand_score=ratio,
            score=info["last_use"] if policy == "closure_lru" else ratio,
        )
    prefix = frozenset()
    menu = set(keys)
    for group in sorted(keys, key=by_seed):
        prefix |= group
        menu.add(prefix)
        if oracle[prefix]["predicted_freed_bytes"] >= deficit:
            break
    largest = frozenset().union(*choices)
    if oracle[largest]["predicted_freed_bytes"]:
        menu.add(largest)
    if policy == "closure_refault":
        return sorted(menu, key=by_seed)
    return sorted(
        menu,
        key=lambda g: (
            oracle[g]["score"],
            oracle[g]["last_use"],
            oracle[g]["predicted_freed_bytes"],
            oracle[g]["owner_ids"],
        ),
    )


def check_idle(row, blocks):
    idle = _idle_prediction(row)
    idle_ids = sorted(k for k, (holders, _, _) in blocks.items() if not holders)
    check(idle["predicted_allocation_ids"] == idle_ids, "idle membership")
    check(
        idle["predicted_freed_bytes"] == sum(blocks[k][1] for k in idle_ids),
        "idle catalog byte count",
    )
    check(
        idle == predict_release(row, []), "idle release differs from an empty request"
    )


def verify(seed, policy, stats):
    rng = random.Random(seed)
    owners, blocks, dev = make_case(rng)
    row = inventory(owners, blocks, dev)
    ctl, requests, last, boosts = play(rng, owners, row, policy)
    stats["snapshots"] += 1
    stats["history_events"] += ctl.clock
    stats["refaults"] += ctl._refault_total
    # The first pass releases unreferenced catalog blocks unconditionally.
    check_idle(row, blocks)
    scored = exhaustive(owners, blocks, requests, last, boosts)
    for requested in subsets(owners):
        possible = [x for x in scored if x >= requested]
        actual = predict_release(row, requested)
        stats["release_sets"] += 1
        if not possible:
            check(actual is None, ("lease", requested))
            stats["protected_sets"] += 1
            continue
        expected = scored[frozenset.intersection(*possible)]
        for key, value in actual.items():
            check(value == expected[key], (requested, key, value, expected[key]))
    blocks = {a: t for a, t in blocks.items() if t[0]}
    start = exhaustive(owners, blocks, requests, last, boosts)
    limit = sum(t[1] for t in blocks.values())
    capacity = max(x["predicted_freed_bytes"] for x in start.values())
    target = rng.choice(
        (
            1,
            limit,
            limit + 1,
            rng.randint(1, limit),
            rng.randint(1, max(1, capacity)),
            max(1, capacity // 2),
        )
    )
    removed = frozenset()
    need = target
    while need > 0:
        oracle = exhaustive(owners, blocks, requests, last, boosts)
        row = inventory(owners, blocks, dev)
        menu = ctl.candidates(row, need)
        check_idle(row, blocks)
        if policy == "closure_search":
            feasible = [
                key for key, r in oracle.items() if r["predicted_freed_bytes"] >= need
            ]

            def tie(group, oracle=oracle, owners=owners):
                r = oracle[group]
                return (
                    r["estimated_reacquire_demand"],
                    r["last_use"],
                    r["predicted_freed_bytes"],
                    tuple(k in group for k in sorted(owners, reverse=True)),
                )

            expected = [min(feasible, key=tie)] if feasible else []
            if expected:
                check(
                    len(menu) == 1 and menu[0]["search"] == "exact",
                    "unexpected search mode",
                )
                check(
                    menu[0]["feasible_subsets"] == len(feasible),
                    "feasible subset count",
                )
                check(menu[0]["explored_subsets"] <= 4095, "unbounded exploration")
                check(
                    menu[0]["score"]
                    == oracle[expected[0]]["estimated_reacquire_demand"] / need,
                    "cover score",
                )
        else:
            expected = online(owners, blocks, oracle, need, policy)
        check(len(menu) == len(expected), (need, expected, menu))
        for choice, group in zip(menu, expected):
            for key, value in oracle[group].items():
                check(choice[key] == value, (key, value, choice[key], group))
            stats["candidates"] += 1
        if not menu:
            check(
                max(x["predicted_freed_bytes"] for x in oracle.values())
                < (need if policy == "closure_search" else 1),
                "missing choice",
            )
            stats["infeasible"] += 1
            break
        drop = expected[0]
        removed |= drop
        freed = oracle[drop]["predicted_freed_bytes"]
        check(freed > 0, "nonpositive release")
        need -= freed
        stats["rounds"] += 1
        owners = {k: o for k, o in owners.items() if k not in drop}
        blocks = {
            key: (holders - drop, n, c)
            for key, (holders, n, c) in blocks.items()
            if not holders <= drop
        }
        check(
            target - need == start[removed]["predicted_freed_bytes"], "accounting drift"
        )
    possible = [
        v["estimated_reacquire_demand"]
        for v in start.values()
        if v["predicted_freed_bytes"] >= target
    ]
    check(bool(possible) == (need <= 0), "feasibility")
    if possible:
        optimum = min(possible)
        actual = start[removed]["estimated_reacquire_demand"]
        check(math.isfinite(actual) and actual >= optimum > 0, "loss comparison")
        if policy == "closure_search":
            check(actual == optimum, "suboptimal exact cover")
        stats["feasible"] += 1
        stats["minimum_demand"] += int(actual == optimum)
        stats["largest_demand_ratio"] = max(
            stats["largest_demand_ratio"], actual / optimum
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=int, default=128)
    parser.add_argument("--seed", type=int, default=31715)
    args = parser.parse_args()
    if args.cases <= 0:
        parser.error("--cases must be positive")
    for policy in ("closure", "closure_refault", "closure_lru", "closure_search"):
        counts = Counter()
        for seed in range(args.seed, args.seed + args.cases):
            try:
                verify(seed, policy, counts)
            except Exception as ex:
                raise AssertionError(f"{policy} seed={seed}: {ex}") from ex
        print(
            json.dumps(
                dict(seed=args.seed, policy=policy, **counts),
                allow_nan=False,
                sort_keys=True,
            )
        )


if __name__ == "__main__":
    main()
