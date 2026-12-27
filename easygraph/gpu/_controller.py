"""Joint view and workspace retention based on history and physical bytes.

Only Session.sequence may supply a bounded suffix of explicitly declared
jobs. It serves as a placement hint and never authorizes a new query.
The demand score is dimensionless and does not predict elapsed time.
Native receipts remain authoritative; any mismatch with allocation-closure
predictions aborts. Every policy exports a fresh full inventory per query.
"""
from __future__ import annotations

import hashlib
import json

from collections import Counter
from collections import OrderedDict
from collections import deque
from dataclasses import replace
from pathlib import Path
from time import perf_counter

from easygraph.gpu._native_options import POLICIES
from easygraph.gpu._receipts import ManagedNativeSession
from easygraph.gpu._receipts import ReceiptRetentionController
from easygraph.gpu._receipts import _state_signature
from easygraph.gpu._receipts import merge_release_receipt
from easygraph.gpu._retention import algorithm_name


HISTORY_WINDOW = 32
GHOST_CAPACITY = 256
CURRENT_MULTIPLIER = 2.0


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def validate_native_row(row):
    """Require the complete frozen ABI, including exact shared-ref accounting."""
    owners = {o["owner_id"]: o for o in row["owners"]}
    if len(owners) != len(row["owners"]):
        raise RuntimeError("Duplicate native owner")
    for owner in owners.values():
        if owner["kind"] not in ("view", "workspace", "catalog"):
            raise RuntimeError("Unsupported owner kind in closure contract")
        if int(owner["device_id"]) != int(row["device_id"]):
            raise RuntimeError("Owner is on a different device")
        if int(owner["active_leases"]) < 0:
            raise RuntimeError("Invalid native lease count")
        parent = owner.get("parent_owner_id", "")
        if parent and (
            parent not in owners
            or owners[parent]["kind"] != "view"
            or owner["kind"] != "workspace"
        ):
            raise RuntimeError("Unresolved per-view workspace parent")
    total = 0
    seen = set()
    owner_ids = set(owners)
    catalog_ids = {i for i, o in owners.items() if o["kind"] == "catalog"}
    for allocation in row["allocations"]:
        identity = allocation["allocation_id"]
        size = allocation["bytes"]
        if identity in seen or type(size) is not int or size < 0:
            raise RuntimeError(
                "Duplicate allocation or invalid size in native inventory"
            )
        if allocation.get("device_id", row["device_id"]) != row["device_id"]:
            raise RuntimeError("Allocation is on a different device")
        seen.add(identity)
        total += size
        refs = allocation["owners"]
        unique = set(refs)
        if len(refs) != len(unique) or not refs or not unique <= owner_ids:
            raise RuntimeError("Invalid allocation holder set")
        try:
            ext = int(allocation["catalog_external_references"])
            inventoried = int(allocation["inventoried_shared_references"])
            untracked = int(allocation["untracked_shared_references"])
            catalogued = bool(allocation["catalog_retained"])
            idle = bool(allocation["catalog_only_idle"])
        except KeyError as exc:
            raise RuntimeError("Unknown native shared-reference accounting") from exc
        if min(ext, inventoried, untracked) < 0 or untracked:
            raise RuntimeError("Untracked or invalid allocation references")
        if catalogued:
            if len(unique & catalog_ids) != 1 or ext != inventoried:
                raise RuntimeError(
                    "Catalog references do not match inventoried references"
                )
            if idle != (ext == 0):
                raise RuntimeError(
                    "Catalog idle flag contradicts native reference count"
                )
            # There is exactly one catalog owner and no duplicate holders.
            if (len(unique) == 1) != (ext == 0):
                raise RuntimeError(
                    "Catalog holders contradict external reference count"
                )
        elif not catalog_ids.isdisjoint(unique) or idle or ext:
            raise RuntimeError("Noncatalog allocation has catalog references")
    if total != row.get("managed_resident_bytes", total):
        raise RuntimeError("Allocation sizes disagree with the native footprint")
    return owners


def release_closure(row, requested):
    """Exact owner cascade of the frozen BFS/PR registries, or None if leased."""
    return _validated_closure(validate_native_row(row), requested)


def _validated_closure(owners, requested):
    requested = set(requested)
    if not requested <= set(owners):
        raise RuntimeError("Requested closure contains unknown owners")
    if any(owners[i]["kind"] == "catalog" for i in requested):
        raise RuntimeError(
            "Catalog lifetime is allocation-specific, not an owner action"
        )
    closure = set(requested)
    for owner in owners.values():
        if owner.get("parent_owner_id") in requested:
            closure.add(owner["owner_id"])
    if any(owners[i]["active_leases"] for i in closure):
        return None
    return frozenset(closure)


def predict_release(row, requested, *, release_idle=True):
    """Return exact predicted freed allocations under the complete-boundary ABI."""
    owners = validate_native_row(row)
    closure = _validated_closure(owners, requested)
    if closure is None:
        return None
    freed = []
    for allocation in row["allocations"]:
        holders = {i for i in allocation["owners"] if owners[i]["kind"] != "catalog"}
        if holders <= closure and (not allocation["catalog_retained"] or release_idle):
            freed.append(allocation)
    return {
        "closure_owner_ids": sorted(closure),
        "predicted_freed_bytes": sum(int(a["bytes"]) for a in freed),
        "predicted_allocation_ids": sorted(a["allocation_id"] for a in freed),
    }


def _idle_prediction(row):
    # _begin_history validates the whole inventory, including the
    # equivalence between catalog-only holders and the idle flag.
    # A receipt is validated before it can replace a row. No holder
    # changes while the session owns this query boundary.
    idle = [a for a in row["allocations"] if a["catalog_only_idle"]]
    return dict(
        closure_owner_ids=[],
        predicted_freed_bytes=sum(a["bytes"] for a in idle),
        predicted_allocation_ids=sorted(a["allocation_id"] for a in idle),
    )


def _request_roots(owners, closure):
    """A parent view already requests its per-view workspace's deletion."""
    return sorted(i for i in closure if owners[i].get("parent_owner_id") not in closure)


class _BoundaryModel:
    """One validated incidence index, discarded after the boundary changes."""

    def __init__(self, row, checked=None):
        self.row = row
        # Only reuse the inventory checked at this exact, session-locked
        # boundary. Public calls and fresh recheck rows validate on entry.
        if checked is not None and checked[0] is row:
            self.owners = checked[1]
        else:
            self.owners = validate_native_row(row)
        # Only used for this fixed inventory and query history. A new
        # inventory always constructs a new model after a physical release.
        self.history_matches = {}
        self.children = {}
        self.referenced = Counter()
        self.holder_sets = set()
        self.incident = {}
        self.idle = {}
        for oid, owner in self.owners.items():
            parent = owner.get("parent_owner_id")
            if parent:
                self.children.setdefault(parent, set()).add(oid)
        for allocation in row["allocations"]:
            holders = frozenset(
                i for i in allocation["owners"] if self.owners[i]["kind"] != "catalog"
            )
            self.holder_sets.add(holders)
            aid, size = allocation["allocation_id"], allocation["bytes"]
            if not holders:
                self.idle[aid] = size
            for oid in holders:
                self.incident.setdefault(oid, []).append((aid, len(holders), size))
                self.referenced[oid] += size

    def closure(self, requested):
        requested = frozenset(requested)
        if not requested <= self.owners.keys():
            raise RuntimeError("Unknown candidate owner")
        if any(self.owners[i]["kind"] == "catalog" for i in requested):
            raise RuntimeError("Catalog owner cannot be requested")
        closure = set(requested)
        for oid in requested:
            closure.update(self.children.get(oid, ()))
        if any(self.owners[i]["active_leases"] for i in closure):
            return None
        return frozenset(closure)


class _Removal:
    """One hypothetical removal inside a fixed inventory.

    A union of legal closures is closed. Add each owner once, and credit an
    allocation precisely when its last non-catalog holder joins the union.
    Prefixes share this running state. Every emitted receipt is a snapshot.
    """

    def __init__(self, model):
        self.model = model
        self.members = set()
        self.roots = set()
        self.remaining = {}
        self.freed = list(model.idle)
        self.capacity = sum(model.idle.values())
        self.referenced = 0
        self.last_use = 0
        self.weights = {}
        self.unknown = {}

    def extend(self, closure, last_use):
        new = set(closure) - self.members
        self.members.update(new)
        for oid in new:
            if self.model.owners[oid].get("parent_owner_id") not in self.members:
                self.roots.add(oid)
            self.roots.difference_update(self.model.children.get(oid, ()))
            self.referenced += self.model.referenced[oid]
            self.last_use = max(self.last_use, last_use.get(oid, 0))
            for aid, count, size in self.model.incident.get(oid, ()):
                if count > 1:
                    remaining = self.remaining.get(aid, count) - 1
                    self.remaining[aid] = remaining
                    if remaining:
                        continue
                self.capacity += size
                self.freed.append(aid)
        return new


class StateSwitchController(ReceiptRetentionController):
    """Fixed H=32 history, native owner closures, and bounded semantic ghosts.

    lru/scratch_first delegate to frozen v2 policy selection and actions.
    gdsf is a windowed frequency/size adaptation, without GreedyDual aging or
    measured recovery costs. It independently charges each removed owner and
    uses owner-referenced bytes. Closure policies charge each affected request
    signature once and divide by actual allocation release bytes.
    closure_lru uses the identical legal closure menu and release machinery as
    closure, ranking that menu by the most recent use among removed owners.
    The historical lru option remains owner-LRU and is not this strong control.
    closure_search solves the minimum-demand cover on small inventories and
    uses the standard closure menu above the removable owner limit.
    """

    def __init__(
        self,
        cpp,
        devices,
        budgets=None,
        *,
        policy="closure",
        inventory_mode="receipt",
        batch_devices=False,
        graph_bindings=None,
    ):
        if policy not in POLICIES:
            raise ValueError(f"Unknown state-switch policy: {policy}")
        super().__init__(
            cpp,
            list(devices),
            budgets,
            "scratch_first" if policy == "scratch_first" else "lru",
            inventory_mode=inventory_mode,
            batch_devices=batch_devices,
        )
        self.policy = policy
        # A single multi-device release may evict hundreds of views. Do not
        # silently truncate the H-call window used for revisit scoring.
        # Other policies collect only a bounded diagnostic sample.
        self._ghost_capacity = None if policy == "closure_refault" else GHOST_CAPACITY
        self.graph_bindings = dict(graph_bindings or {})
        self.history = deque(maxlen=HISTORY_WINDOW)
        self._holders = deque(maxlen=HISTORY_WINDOW)
        self.ghosts = OrderedDict()
        self.boosts = OrderedDict()
        self._frequencies = Counter()
        self._request_index = None
        self._current_request = None
        self._refaults = []
        self._refault_total = 0
        self._ghost_evictions = 0
        self._last_live = set()
        self._request_calls = 0
        self._upcoming = ()

    def _generation(self, graph, generation):
        if generation is not None:
            return int(generation)
        # Legacy workers omit the generation. Do not guess between two
        # live versions of a graph, even if they share their topology.
        if not graph:
            return 0
        versions = (
            key[1]
            for key in self.graph_bindings
            if isinstance(key, tuple) and key[0] == graph
        )
        first = next(versions, 0)
        return first if next(versions, None) is None else -1

    def _binding(self, graph_id, generation):
        graph = str(graph_id)
        key = (graph, self._generation(graph, generation))
        if key[1] == -1:
            return "unbound:ambiguous"
        if key in self.graph_bindings:
            return self.graph_bindings[key]
        return self.graph_bindings.get(graph, f"unbound:{key[1]}")

    def set_request(
        self, graph_id, algorithm, parameters=None, *, generation=None, logical=None
    ):
        """Optionally count a (graph name, version digest) on a shared physical view."""
        if logical is not None and (
            not isinstance(logical, tuple)
            or len(logical) != 2
            or not all(isinstance(part, str) and part for part in logical)
        ):
            raise ValueError("Expected a logical graph name and version digest")
        if self.policy in ("lru", "scratch_first"):
            return super().set_request(graph_id, algorithm, generation=generation)
        holder = (str(graph_id), self._binding(graph_id, generation))
        if logical is None:
            logical = holder
        request = (
            logical[0],
            algorithm_name(algorithm),
            _json(parameters or {}),
            logical[1],
        )
        self._pending_request = request, holder

    def _semantic_key(self, owner):
        graph = str(owner.get("graph_id", ""))
        generation = self._generation(graph, owner.get("generation"))
        return (
            int(owner["device_id"]),
            owner["kind"],
            algorithm_name(owner.get("algorithm")),
            graph,
            generation,
            int(owner.get("partition_id", -1)),
            str(owner.get("policy", "")),
            self._binding(graph, generation) if graph else "worker_pool",
        )

    def _matching_requests(self, owner):
        # A whole history scan for each owner can dominate small queries.
        # Build the index only under memory pressure, once per completion.
        if self._request_index is None:
            index = {}
            # Multiple weight versions can reuse one topology. Charge each
            # signature once per holder, including the pooled workspace.
            for request, (graph, binding) in zip(self.history, self._holders):
                algorithm = request[1]
                index.setdefault((algorithm, graph, binding), {})[request] = None
                index.setdefault((algorithm, None, None), {})[request] = None
            self._request_index = index
        algorithm = algorithm_name(owner.get("algorithm"))
        graph = str(owner.get("graph_id", ""))
        if owner["kind"] == "workspace" and not graph:
            return self._request_index.get((algorithm, None, None), ())
        binding = self._binding(graph, owner.get("generation"))
        return self._request_index.get((algorithm, graph, binding), ())

    def future_key(self, graph, generation, algorithm):
        op = "pr" if algorithm == "weighted_pr" else algorithm_name(algorithm)
        return str(graph), self._binding(graph, generation), op

    def _planned_order(self, menu, owners):
        # The legal removals, dependency expansion, released bytes and
        # request history still come from A-Retain. The known suffix is
        # advisory and never changes the order of query execution.
        next_graph, next_operator = {}, {}
        for distance, key in enumerate(self._upcoming, start=1):
            next_graph.setdefault(key, distance)
            next_operator.setdefault(key[2], distance)
        absent = len(self._upcoming) + 1
        reuse = {}
        for oid, o in owners.items():
            graph = o.get("graph_id", "")
            key = self.future_key(graph, o.get("generation"), o.get("algorithm"))
            if o["kind"] == "workspace" and not graph:
                reuse[oid] = next_operator.get(key[2], absent)
            else:
                reuse[oid] = next_graph.get(key, absent)
        for candidate in menu:
            first = min(reuse[i] for i in candidate["closure_owner_ids"])
            candidate["next_use"] = first if first < absent else None
            candidate["lookahead"] = len(self._upcoming)
            candidate["score_kind"] = "declared_next_use"
            candidate["score"] = 1.0 / first if first < absent else 0.0
        return sorted(
            menu,
            key=lambda c: (
                c["score"],
                c["demand_score"],
                c["last_use"],
                c["predicted_freed_bytes"],
                tuple(c["owner_ids"]),
            ),
        )

    def _begin_history(self, state, graph_id, algorithm):
        if self._pending_request is None:
            self.set_request(graph_id, algorithm)
        request, holder = self._pending_request
        self._pending_request = None
        if holder[0] != str(graph_id) or request[1] != algorithm:
            raise RuntimeError(
                "Pending current request does not match native completion"
            )
        self._current_request = request
        self.history.append(request)
        self._holders.append(holder)
        self._request_calls += 1
        self._frequencies = Counter(self.history)
        self._request_index = None
        self._refaults = []
        # Both dictionaries are ordered by last insertion or refresh.
        while self.ghosts:
            oldest = next(iter(self.ghosts.values()))
            if self.clock - oldest["evicted_call"] <= HISTORY_WINDOW:
                break
            self.ghosts.popitem(last=False)
        while self.boosts:
            oldest = next(iter(self.boosts.values()))
            if self.clock <= oldest["expires_call"]:
                break
            self.boosts.popitem(last=False)
        checked = {}
        seen_semantic = set()
        for row in state["per_device"]:
            owners = validate_native_row(row)
            checked[int(row["device_id"])] = row, owners
            for owner in owners.values():
                if owner["kind"] == "catalog":
                    continue
                key = self._semantic_key(owner)
                if key in seen_semantic:
                    raise RuntimeError("Ambiguous live semantic owner identity")
                seen_semantic.add(key)
                oid = owner["owner_id"]
                # Recency tracks the physical view or the pooled worker.
                _, kind, op, graph, _, _, _, binding = key
                if op == request[1] and (
                    (kind == "workspace" and not graph) or (graph, binding) == holder
                ):
                    self.last_use[oid] = self.clock
                if oid in self._last_live or key not in self.ghosts:
                    continue
                ghost = self.ghosts.pop(key)
                age = self.clock - ghost["evicted_call"]
                if not 1 <= age <= HISTORY_WINDOW:
                    continue
                multiplier = 1.0 + (HISTORY_WINDOW - age) / HISTORY_WINDOW
                self.boosts[key] = dict(
                    multiplier=multiplier, expires_call=self.clock + HISTORY_WINDOW - 1
                )
                self.boosts.move_to_end(key)
                if (
                    self._ghost_capacity is not None
                    and len(self.boosts) > self._ghost_capacity
                ):
                    self.boosts.popitem(last=False)
                self._refault_total += 1
                self._refaults.append(
                    dict(
                        semantic_key=list(key),
                        previous_owner_id=ghost["owner_id"],
                        rebuilt_owner_id=oid,
                        distance_calls=age,
                        multiplier=multiplier,
                    )
                )
        return checked

    def _boost(self, owner):
        if self.policy != "closure_refault":
            return 1.0
        return self.boosts.get(self._semantic_key(owner), {}).get("multiplier", 1.0)

    def _history_contribution(self, owner):
        """Signature costs and the prior used when this holder has no matches."""
        boost = self._boost(owner)
        hits = []
        for request in self._matching_requests(owner):
            current = CURRENT_MULTIPLIER if request == self._current_request else 1.0
            hits.append((request, self._frequencies[request] * current * boost))
        return hits, None if hits else self._semantic_key(owner), boost

    def _demand(self, row, closure, *, union, model=None, group=None):
        owners = (
            model.owners
            if model is not None
            else {o["owner_id"]: o for o in row["owners"]}
        )
        memo = model.history_matches if model is not None else {}
        request_weights = group.weights if group is not None else {}
        unknown = group.unknown if group is not None else {}
        separate = 0.0
        for oid in sorted(closure):
            if oid not in memo:
                memo[oid] = self._history_contribution(owners[oid])
            hits, semantic, boost = memo[oid]
            if not hits:
                unknown[semantic] = boost
                separate += boost
            elif union and self.policy != "closure_refault":
                # Equal signatures have identical demand without a revisit bonus.
                request_weights.update(hits)
            else:
                for request, demand in hits:
                    request_weights[request] = max(
                        request_weights.get(request, 0.0), demand
                    )
                    separate += demand
        amount = (
            sum(request_weights.values()) + sum(unknown.values()) if union else separate
        )
        return amount, {
            "affected_requests": [
                dict(
                    signature=list(q),
                    count=self._frequencies[q],
                    demand=request_weights[q],
                )
                for q in sorted(request_weights)
            ],
            "unknown_semantic_owners": len(unknown),
            "demand_unit": "estimated_future_reacquire_demand_dimensionless",
            "request_union": union,
        }

    def _record_group(self, group, closure, *, union, deficit):
        # The seed or prefix has already passed closure and lease checks.
        new = group.extend(closure, self.last_use)
        if not new:
            return None
        demand, details = self._demand(
            group.model.row, new, union=union, model=group.model, group=group
        )
        raw_size = group.capacity if union else group.referenced
        denominator = min(raw_size, deficit)
        if denominator <= 0:
            return None
        return dict(
            owner_ids=sorted(group.roots),
            closure_owner_ids=sorted(group.members),
            predicted_freed_bytes=group.capacity,
            predicted_allocation_ids=sorted(group.freed),
            estimated_reacquire_demand=demand,
            denominator_bytes=denominator,
            owner_referenced_bytes_sum=group.referenced,
            raw_size_bytes=raw_size,
            remaining_deficit_bytes=deficit,
            useful_freed_bytes=min(group.capacity, deficit),
            score=demand / denominator,
            last_use=group.last_use,
            **details,
        )

    @staticmethod
    def _sort_key(candidate):
        return (
            candidate["score"],
            candidate["last_use"],
            candidate["estimated_reacquire_demand"],
            candidate["predicted_freed_bytes"],
            tuple(candidate["owner_ids"]),
        )

    def candidates(self, row, deficit):
        return self._candidates(_BoundaryModel(row), deficit)

    def _candidates(self, model, deficit):
        owners = model.owners
        if self.policy == "closure_search":
            from ._allocation_search import cover

            if deficit <= 0:
                return []
            result = cover(self, model, deficit)
            if result is not None:
                if not result:
                    return []
                closure, demand, capacity, count, feasible = result
                chosen = self._record_group(
                    _Removal(model), closure, union=True, deficit=deficit
                )
                if (
                    not chosen
                    or chosen["estimated_reacquire_demand"] != demand
                    or chosen["predicted_freed_bytes"] != capacity
                ):
                    raise RuntimeError(
                        "Retention search and native holder model disagree"
                    )
                chosen.update(
                    search="exact",
                    explored_subsets=count,
                    feasible_subsets=feasible,
                    demand_score=chosen["score"],
                    score_kind="request_demand_per_useful_released_byte",
                )
                return [chosen]
        union = self.policy != "gdsf"
        seeds = {frozenset((i,)) for i, o in owners.items() if o["kind"] != "catalog"}
        if union:
            seeds.update(model.holder_sets)
        unique = {}
        legal_closures = set()
        for seed in seeds:
            if not seed:
                continue
            closure = model.closure(seed)
            if closure is None:
                continue
            if closure in legal_closures:
                continue
            legal_closures.add(closure)
            candidate = self._record_group(
                _Removal(model), closure, union=union, deficit=deficit
            )
            if candidate is not None:
                unique[tuple(candidate["closure_owner_ids"])] = candidate
        if union:
            # A bounded greedy prefix over the native holder-generated menu.
            # This is a candidate generator, not a claim of global optimality.
            prefix = _Removal(model)
            for item in sorted(unique.values(), key=self._sort_key):
                # A first seed that covers the deficit is already in the menu.
                if not prefix.members and item["predicted_freed_bytes"] >= deficit:
                    break
                candidate = self._record_group(
                    prefix, item["closure_owner_ids"], union=True, deficit=deficit
                )
                if candidate is not None:
                    unique[tuple(candidate["closure_owner_ids"])] = candidate
                if prefix.capacity >= deficit:
                    break
            # Include owners with zero individual release in the all-legal
            # fallback. Adding the rest to the existing prefix is sufficient.
            all_legal = set().union(*legal_closures)
            if (
                prefix.members != all_legal
                and frozenset(all_legal) not in legal_closures
            ):
                candidate = self._record_group(
                    prefix, all_legal, union=True, deficit=deficit
                )
                if candidate is not None:
                    unique[tuple(candidate["closure_owner_ids"])] = candidate
        # Generate exactly the same bounded menu for closure and closure_lru.
        # The common prefix construction runs before the ranking intervention;
        # a policy cannot gain a different legal release menu.
        menu = list(unique.values())
        for candidate in menu:
            candidate["demand_score"] = candidate["score"]
            candidate["score_kind"] = (
                "request_demand_per_useful_released_byte"
                if union
                else "owner_demand_per_capped_referenced_byte"
            )
            if self.policy == "closure_search":
                candidate["search"] = "closure_menu"
            if self.policy == "closure_lru":
                candidate["score"] = candidate["last_use"]
                candidate["score_kind"] = "most_recent_owner_use_in_closure"
        if self._upcoming and self.policy == "closure":
            return self._planned_order(menu, owners)
        if self.policy in ("closure", "closure_lru", "closure_search"):
            # Both treatments have the same tie breakers; only score changes.
            # Recency ties use bytes and stable identities, never frequency.
            return sorted(
                menu,
                key=lambda c: (
                    c["score"],
                    c["last_use"],
                    c["predicted_freed_bytes"],
                    tuple(c["owner_ids"]),
                ),
            )
        return sorted(menu, key=self._sort_key)

    def _remember_removed(self, before, after, selected):
        after_ids = {
            o["owner_id"] for row in after["per_device"] for o in row["owners"]
        }
        for row in before["per_device"]:
            if row["device_id"] not in selected:
                continue
            for owner in row["owners"]:
                if owner["kind"] == "catalog" or owner["owner_id"] in after_ids:
                    continue
                key = self._semantic_key(owner)
                self.ghosts[key] = dict(
                    owner_id=owner["owner_id"], evicted_call=self.clock
                )
                self.ghosts.move_to_end(key)
                if (
                    self._ghost_capacity is not None
                    and len(self.ghosts) > self._ghost_capacity
                ):
                    self.ghosts.popitem(last=False)
                    self._ghost_evictions += 1

    def _history_stats(self):
        return dict(
            window_calls=HISTORY_WINDOW,
            observed_calls=self._request_calls,
            retained_call_count=len(self.history),
            distinct_requests=len(self._frequencies),
            current_multiplier=CURRENT_MULTIPLIER,
            unknown_owner_prior=1.0,
            ghost_capacity=self._ghost_capacity,
            ghost_entries=len(self.ghosts),
            ghost_capacity_evictions=self._ghost_evictions,
            refault_total=self._refault_total,
            current_refaults=self._refaults,
            boost_entries=len(self.boosts),
            cost_model=(
                "declared_next_use_then_request_demand"
                if self._upcoming
                else "history_only_dimensionless_request_demand"
            ),
            declared_lookahead=len(self._upcoming),
            measured_recovery_seconds_used=False,
            ghost_scoring_enabled=self.policy == "closure_refault",
        )

    def finish_query(self, graph_id, algorithm):
        # Preserve exact frozen v2 actions for the two historical baselines.
        if self.policy in ("lru", "scratch_first"):
            result = super().finish_query(graph_id, algorithm)
            result.update(
                state_switch_policy=self.policy,
                decisions=[],
                history_stats={
                    "cost_model": "frozen_v2_owner_recency",
                    "measured_recovery_seconds_used": False,
                },
            )
            return result
        begin = perf_counter()
        self.clock += 1
        algorithm = algorithm_name(algorithm)
        state = initial = self.inventory()
        checked_rows = self._begin_history(state, graph_id, algorithm)
        actions, decisions = [], []
        counts = dict(
            full_inventory_exports=1,
            eviction_calls=0,
            receipt_device_rows=0,
            recheck_exports=0,
            skipped_empty_catalog_calls=0,
        )

        def apply(selected_candidates, reason):
            nonlocal state
            selected = sorted(selected_candidates)
            before = state
            rows = {int(r["device_id"]): r for r in before["per_device"]}
            requested = sorted(
                {i for c in selected_candidates.values() for i in c["owner_ids"]}
            )
            predicted = sum(
                c["predicted_freed_bytes"] for c in selected_candidates.values()
            )
            receipt = self.evict(requested, selected)
            merged = merge_release_receipt(before, receipt, selected, self.devices)
            merged_rows = {int(r["device_id"]): r for r in merged["per_device"]}
            deltas = {}
            for device in selected:
                candidate = selected_candidates[device]
                old_allocs = {a["allocation_id"] for a in rows[device]["allocations"]}
                new_allocs = {
                    a["allocation_id"] for a in merged_rows[device]["allocations"]
                }
                removed_allocs = old_allocs - new_allocs
                expected_allocs = set(candidate["predicted_allocation_ids"])
                old_owners = {
                    o["owner_id"]
                    for o in rows[device]["owners"]
                    if o["kind"] != "catalog"
                }
                new_owners = {
                    o["owner_id"]
                    for o in merged_rows[device]["owners"]
                    if o["kind"] != "catalog"
                }
                actual = (
                    rows[device]["managed_resident_bytes"]
                    - merged_rows[device]["managed_resident_bytes"]
                )
                difference = actual - candidate["predicted_freed_bytes"]
                deltas[str(device)] = difference
                if (
                    difference
                    or removed_allocs != expected_allocs
                    or old_owners - new_owners != set(candidate["closure_owner_ids"])
                ):
                    raise RuntimeError(
                        f"Closure prediction/receipt mismatch on device {device}:"
                        f" bytes_delta={difference},"
                        f" expected_allocs={sorted(expected_allocs)},"
                        f" actual_allocs={sorted(removed_allocs)}"
                    )
                row = merged_rows[device]
                checked_rows[device] = row, validate_native_row(row)
            if receipt["released_bytes"] != predicted:
                raise RuntimeError(
                    "Aggregate closure prediction differs from release receipt"
                )
            counts["eviction_calls"] += 1
            counts["receipt_device_rows"] += len(selected)
            if self.inventory_mode == "recheck":
                checked = self.inventory()
                counts["full_inventory_exports"] += 1
                counts["recheck_exports"] += 1
                if _state_signature(merged) != _state_signature(checked):
                    raise RuntimeError(
                        "Release receipt differs from fresh full inventory"
                    )
                merged = checked
            self._remember_removed(before, merged, selected)
            actions.append(
                dict(
                    reason=reason,
                    devices=selected,
                    owner_ids=requested,
                    receipt=receipt,
                    predicted_freed_bytes=predicted,
                    freed_bytes=receipt["released_bytes"],
                    prediction_error_bytes=receipt["released_bytes"] - predicted,
                    per_device_prediction_error_bytes=deltas,
                    chosen_by_device={
                        str(d): c for d, c in selected_candidates.items()
                    },
                )
            )
            state = merged

        if self.budgets is not None:
            groups = (
                [self.devices] if self.batch_devices else [[d] for d in self.devices]
            )
            for group in groups:
                rows = {int(r["device_id"]): r for r in state["per_device"]}
                over = [
                    d
                    for d in group
                    if rows[d]["managed_resident_bytes"] > self.budgets[d]
                ]
                trim = {}
                for device in over:
                    prediction = _idle_prediction(rows[device])
                    if prediction["predicted_freed_bytes"]:
                        trim[device] = dict(owner_ids=[], **prediction)
                    else:
                        counts["skipped_empty_catalog_calls"] += 1
                if trim:
                    apply(trim, "idle_catalog")
                while True:
                    rows = {int(r["device_id"]): r for r in state["per_device"]}
                    over = [
                        d
                        for d in group
                        if rows[d]["managed_resident_bytes"] > self.budgets[d]
                    ]
                    if not over:
                        break
                    choices = {}
                    for device in over:
                        deficit = (
                            rows[device]["managed_resident_bytes"]
                            - self.budgets[device]
                        )
                        model = _BoundaryModel(rows[device], checked_rows.get(device))
                        menu = self._candidates(model, deficit)
                        if not menu:
                            raise RuntimeError(
                                f"No legal owner release can satisfy device {device} "
                                f"retained budget {self.budgets[device]}"
                            )
                        choices[device] = menu[0]
                        decisions.append(
                            dict(
                                device=device,
                                call=self.clock,
                                deficit_bytes=deficit,
                                policy=self.policy,
                                chosen=menu[0],
                                candidates=menu,
                            )
                        )
                    apply(choices, self.policy)
            if any(
                r["managed_resident_bytes"] > self.budgets[r["device_id"]]
                for r in state["per_device"]
            ):
                raise RuntimeError("Final per-device retention budget violated")
        self._last_live = {
            o["owner_id"] for r in state["per_device"] for o in r["owners"]
        }
        self.last_use = {i: t for i, t in self.last_use.items() if i in self._last_live}
        return dict(
            before_retention=initial,
            after_retention=state,
            actions=actions,
            decisions=decisions,
            history_stats=self._history_stats(),
            controller_seconds=perf_counter() - begin,
            retention_policy=self.policy,
            state_switch_policy=self.policy,
            budgets=self.budgets,
            controller_version=(
                "declared_next_use_v1"
                if self._upcoming
                else "state_switch_v2_closure_lru"
            ),
            inventory_mode=self.inventory_mode,
            batch_devices=self.batch_devices,
            control_counts=counts,
            budget_scope=(
                "Completed-query retained native views, workspaces and catalog; not"
                " transient or total CUDA peak"
            ),
            accounting_contract=(
                "Fresh full inventory per query; exact native receipts and closure"
                " predictions; exclusive session lock"
            ),
        )


class StateSwitchSession(ManagedNativeSession):
    """Same frozen native query/output path, with an independent new controller."""

    def __init__(
        self,
        cpp,
        manifests,
        *,
        devices=(0,),
        budgets=None,
        policy="closure",
        inventory_mode="receipt",
        batch_devices=False,
    ):
        manifests = dict(manifests)
        bindings = {}
        for manifest in manifests.values():
            payload = Path(manifest).read_bytes()
            graph = json.loads(payload)["graph"]
            identity = (str(graph["id"]), int(graph.get("generation", 0)))
            digest = hashlib.sha256(payload).hexdigest()
            if identity in bindings and bindings[identity] != digest:
                raise ValueError(
                    "Different manifests share the same native graph identity"
                )
            bindings[identity] = digest
        controller = StateSwitchController(
            cpp,
            devices,
            budgets,
            policy=policy,
            inventory_mode=inventory_mode,
            batch_devices=batch_devices,
            graph_bindings=bindings,
        )
        super().__init__(
            cpp,
            manifests,
            devices=devices,
            budgets=budgets,
            retention="scratch_first" if policy == "scratch_first" else "lru",
            inventory_mode=inventory_mode,
            batch_devices=batch_devices,
        )
        self.controller = controller

    def capability_descriptor(self):
        descriptor = super().capability_descriptor()
        return replace(
            descriptor,
            control_routes=descriptor.control_routes
            + (
                "allocation_holder_closure",
                "bounded_history_request_demand",
                "optional_semantic_refault_ghosts",
            ),
            qualification=(
                "CPU closure/history semantics and each native GPU cohort must be"
                " reported separately"
            ),
        )
