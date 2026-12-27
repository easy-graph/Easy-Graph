"""Trace native version maintenance, reclamation and workflows on ICDE inputs.

The CLI takes a parent directory containing the extracted, published CSR
folders. Use --smoke for deterministic small, clearly marked fixtures.
All work is confined to the visible logical devices in this process. Use
CUDA_VISIBLE_DEVICES to choose an idle allocation before starting.

Times cover blocking calls and owning outputs. Input preparation, digest
checks and independent CPU verification are outside the request timings.
Each invocation creates a new JSON Lines file. A line is appended only
after all the checks for that run pass.

--icde uses dynamic FP64 inputs, current-request information only and
per-worker workspaces. q3seq warms v0 separately, then measures versions
1 through 20 (or 2 for the sensitivity prefix). q4 visits US, OR, IN and
UK in order for 128 requests, or 32 with --length 32. factorial commits
each of IN, UK and OR on every visit for eight rounds. Each visit runs
BFS, SSSP, WCC and weighted PageRank. The default stress traces remain
available by omitting --icde.

ICDE input totals include verified transient views. The estimated_new,
estimated_reused and new_view_input_bytes fields cover the boundary
inventory only. Missing input evidence leaves affected totals null.
"""

import argparse
import gc
import hashlib
import json
import os
import resource
import sys
import time

from contextlib import contextmanager
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from benchmark_idle import add_wait
from benchmark_idle import ready
from icde_checks import _chunks
from icde_checks import validate
from icde_checks import validate_w16
from icde_inputs import DATASETS
from icde_inputs import read_dataset

import easygraph as eg


# Explicit evaluation choices, not part of the Zenodo graph identities.
SOURCES = {
    "EP": 0,
    "LJ": 10009,
    "OR": 42983,
    "IN": 1194972,
    "UK": 15353974,
    "US": 18944626,
    "TW": 23934132,
}
GROUPS = {
    "factorial": ("IN", "UK", "OR"),
    "reclaim": ("EP", "IN"),
    "q3": ("EP", "IN"),
    "q3seq": ("IN",),
    "q4": ("US", "OR", "IN", "UK"),
    "w1-in": ("IN",),
    "w1-or": ("OR",),
    "w2": ("IN", "UK"),
    "ablation": ("IN", "UK"),
    "w3": ("IN", "UK", "OR"),
}
VISIT = ("bfs", "sssp", "wcc", "weighted_pr")
POLICIES = ("none", "lru", "closure_lru", "gdsf", "closure")


def dataset(root, name, *, preserve_fp64=False):
    """Load one digest-checked published graph or a distinct small fixture."""
    if root is None:
        seed = 131 + list(SOURCES).index(name)
        n = 2048 + 97 * (seed - 131)
        rng = np.random.default_rng(seed)
        degree = 16
        # A connected directed ring with additional sorted, unique arcs.
        offsets = np.arange(0, n * degree + 1, degree, dtype=np.int32)
        hops = np.r_[1, rng.choice(n - 2, size=degree - 1, replace=False) + 2]
        indices = ((np.arange(n)[:, None] + hops) % n).astype(np.int32)
        indices.sort(axis=1)
        cost = rng.integers(1, 17, n * degree, dtype=np.uint8)
        if preserve_fp64:
            cost = cost.astype("<f8")
            validate_w16(cost, len(cost))
        return (
            (offsets, indices.ravel(), cost),
            0,
            {"graph": name, "synthetic": True, "seed": seed},
        )
    candidates = [
        d
        for d in [root, root / name, *sorted(root.glob(name + "_*"))]
        if (d / "offsets.bin").is_file()
    ]
    if len(candidates) != 1:
        raise ValueError(f"Expected one {name} directory under {root}")
    arrays, metadata = read_dataset(candidates[0], preserve_fp64=preserve_fp64)
    if metadata["graph"] != name:
        raise ValueError(f"Directory for {name} contains {metadata['graph']}")
    if preserve_fp64:
        validate_w16(arrays[2], len(arrays[1]))
    return arrays, SOURCES[name], metadata


def rss():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak / (1024**2 if sys.platform == "darwin" else 1024))


def free():
    try:
        lines = Path("/proc/meminfo").read_text().splitlines()
        return round(
            int(
                next(
                    line.split()[1]
                    for line in lines
                    if line.startswith("MemAvailable:")
                )
            )
            / 2**20,
            2,
        )
    except (OSError, StopIteration, ValueError, IndexError):
        return None


def call(function, *args, **kw):
    t = time.perf_counter_ns()
    y = function(*args, **kw)
    return y, (time.perf_counter_ns() - t) * 1.0e-6


def require(condition, reason):
    if not condition:
        raise AssertionError(reason)


def dig(x):
    return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()


def live(inventory):
    seen = set()
    addresses = set()
    views = set()
    inputs = {}
    for row in inventory["per_device"]:
        owners = {v["owner_id"] for v in row["owners"] if v["kind"] == "view"}
        views.update(owners)
        for item in row["allocations"]:
            address = row["device_id"], item["allocation_id"]
            if address in addresses:
                raise AssertionError("duplicate physical allocation")
            addresses.add(address)
            key = (*address, item.get("allocation_generation"))
            seen.add(key)
            if owners.intersection(item["owners"]):
                inputs[key] = int(item["bytes"])
    return seen, views, inputs


def _remove_released(previous, receipt):
    # Dynamic retirement and drop can free an address before the next
    # inventory. Older workers have no allocation_generation to detect reuse.
    if receipt and receipt.get("after_inventory"):
        inventory = receipt["after_inventory"]
        devices = {row["device_id"] for row in inventory["per_device"]}
        remaining, _, _ = live(inventory)
        previous.difference_update(
            {k for k in previous if k[0] in devices and k not in remaining}
        )


def _fp64_columns(graph, devices):
    """The logical dtype is also FP64 for a byte-packed host base."""
    sizes = {}
    for i in range(graph.partition_count):
        part = graph.partition(i)
        storage = part.host_storage["weights_float64"]
        require("base_encoding" not in storage, "packed host weight base")
        require(storage["bytes"] == part.adjacency_count * 8, "FP64 column length")
        sizes[part.device_id] = storage["bytes"]
    require(
        set(sizes) == set(devices) and sum(sizes.values()) == graph.adjacency_count * 8,
        "FP64 partition coverage",
    )
    return sizes


@contextmanager
def _worker_settings(catalog_mib):
    """Configure the benchmark's native workers, restoring the caller's settings."""
    settings = {"EGMGPU_WORKSPACE_POLICY": "per_worker"}
    if catalog_mib is not None:
        settings["EGMGPU_SHARED_DEVICE_CACHE_BYTES"] = str(catalog_mib << 20)
    saved = {key: os.environ.get(key) for key in settings}
    try:
        os.environ.update(settings)
        yield
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _static_totals(inventory):
    # Static runs have no update wrapper. Reuse the inventory obtained
    # at the end of each request to compute actual transfers, including
    # zero-byte content hits. Never estimate traffic from graph size.
    return {
        row["device_id"]: {
            k[len("dynamic.") :]: int(v)
            for k, v in row["counters"].items()
            if k.startswith("dynamic.")
        }
        for row in inventory["per_device"]
    }


def _icde_devices(metrics, devices):
    """Keep measured edge and row-sum traffic separate from allocation changes."""
    patch = metrics["native_dynamic_patch"]
    counters = patch["after_counters"]
    delta = patch["per_device_delta"]
    require(set(delta) == set(counters) == set(devices), "missing worker counters")
    control = metrics["resource_management"]
    before = {d["device_id"]: d for d in control["before_retention"]["per_device"]}
    after = {d["device_id"]: d for d in control["after_retention"]["per_device"]}
    result = {}
    for device in devices:
        current = counters[device]
        require(current["abi_version"] == 1, "dynamic counter ABI")
        require(
            current["transfer_cache_limit"] == current["transfer_cache_bytes"] == 0,
            "weight transfer cache enabled",
        )
        require(
            not any(v for k, v in current.items() if k.startswith("transfer_")),
            "encoded transfer in FP64 run",
        )
        traffic = delta[device]
        # The native map creates event counters on first use.
        for prefix in ("", "rank_sum_"):
            full = traffic.get(prefix + "weight_full_h2d_bytes", 0)
            sparse = traffic.get(prefix + "patch_h2d_bytes", 0)
            require(full >= 0 and full % 8 == 0, "invalid FP64 upload")
            require(
                0 <= sparse == 12 * traffic.get(prefix + "patch_positions", 0),
                "expected an int32 position and FP64 weight per patch",
            )
            require(
                traffic.get(prefix + "cow_d2d_bytes", 0) >= 0, "negative D2D traffic"
            )
        require(
            0
            <= traffic.get("weight_reload_overlay_bytes", 0)
            <= traffic.get("patch_h2d_bytes", 0),
            "overlay reload must already be included in patch traffic",
        )
        start, views, _ = live({"per_device": [before[device]]})
        end, kept, _ = live({"per_device": [after[device]]})
        actions = [a for a in control["actions"] if device in a["devices"]]
        choices = [d for d in control.get("decisions", ()) if d["device"] == device]
        # The legacy owner-LRU controller only reports actions. A batched
        # eviction may carry independent choices for several devices.
        result[device] = {
            "traffic": traffic,
            "catalog_budget_bytes": current["shared_device_cache_budget_bytes"],
            "transfer_cache_limit": current["transfer_cache_limit"],
            "transfer_cache_bytes": current["transfer_cache_bytes"],
            "before_bytes": before[device]["managed_resident_bytes"],
            "after_bytes": after[device]["managed_resident_bytes"],
            "present_views": len(views),
            "present_allocations": len(start),
            "removed_views": len(views - kept),
            "released_allocations": len(start - end),
            "action_reasons": [a["reason"] for a in actions],
            "idle_trims": sum(a["reason"] == "idle_catalog" for a in actions),
            "decisions": [
                dict(
                    policy=d["policy"],
                    deficit_bytes=d["deficit_bytes"],
                    candidates=len(d["candidates"]),
                    score_kind=d["chosen"]["score_kind"],
                    score=d["chosen"]["score"],
                    predicted_freed_bytes=d["chosen"]["predicted_freed_bytes"],
                    owner_referenced_bytes_sum=d["chosen"][
                        "owner_referenced_bytes_sum"
                    ],
                    denominator_bytes=d["chosen"]["denominator_bytes"],
                    estimated_reacquire_demand=d["chosen"][
                        "estimated_reacquire_demand"
                    ],
                    last_use=d["chosen"]["last_use"],
                )
                for d in choices
            ],
        }
    return result


def _record_transient_view(op, row, metrics, worker):
    """Recover a catalog-bypassed BFS/WCC view from this worker's native counters."""
    if op not in ("bfs", "wcc") or worker["catalog_budget_bytes"] != 0:
        return None
    # Both bindings report exactly the live view plus its workspace. Other
    # algorithms' workspaces can still be present during warm-up.
    ranks = [
        r
        for r in metrics.get("per_device") or ()
        if r.get("device_id") == row["device_id"]
    ]
    pools = [
        o
        for o in row["owners"]
        if o["kind"] == "workspace"
        and o.get("algorithm") == op
        and o.get("policy") == "per_worker"
    ]
    fallbacks = (row.get("counters") or {}).get(op + "_pool_active_fallbacks")
    if (
        len(ranks) != 1
        or len(pools) != 1
        or pools[0].get("active_leases") != 0
        or fallbacks != 0
    ):
        return None
    rank = ranks[0]
    resident = rank.get("resident_device_bytes")
    pool = pools[0]
    workspace = sum(
        a["bytes"] for a in row["allocations"] if pool["owner_id"] in a["owners"]
    )
    shared = rank.get("shared_array_new_bytes")
    # A miss with no shared hits makes every input allocation new, including
    # the private route arrays that shared_array_new_bytes alone would omit.
    if (
        rank.get("device_view_cache_hit") is not False
        or rank.get("shared_array_hits") != 0
        or rank.get("shared_array_retained_bytes") != 0
        or workspace != pool.get("referenced_bytes")
        or not all(type(n) is int for n in (resident, workspace, shared))
        or workspace <= 0
        or not 0 < shared <= resident - workspace
    ):
        return None
    worker["transient_view"] = dict(
        resident_device_bytes=resident,
        workspace_bytes=workspace,
        pool_active_fallbacks=fallbacks,
        shared_array_new_bytes=shared,
        shared_array_hits=rank["shared_array_hits"],
        shared_array_retained_bytes=rank["shared_array_retained_bytes"],
        device_view_cache_hit=rank["device_view_cache_hit"],
    )
    return resident - workspace


def summary(answer, run):
    metrics = answer.backend_metrics
    delta = metrics.get("native_dynamic_patch", {}).get("per_device_delta", {})
    fields = (
        "rank_sum_weight_full_h2d_bytes",
        "rank_sum_weight_full_uploads",
        "rank_sum_patch_packets",
        "rank_sum_patch_h2d_bytes",
        "rank_sum_cow_copies",
        "rank_sum_cow_d2d_bytes",
        "rank_sum_patch_positions",
        "rank_sum_lease_reuses",
        "weight_full_h2d_bytes",
        "patch_h2d_bytes",
        "patch_packets",
        "patch_logical_write_bytes",
        "cow_copies",
        "cow_d2d_bytes",
        "host_diff_bytes",
        "host_mirror_shared_bindings",
        "host_mirror_avoided_copy_bytes",
        "host_mirror_copy_bytes",
        "patch_positions",
        "host_overlay_materialized_bytes",
        "weight_reload_base_bytes",
        "weight_reload_overlay_bytes",
        "weight_reload_scratch_misses",
        "transfer_encoded_host_bytes",
        "transfer_saved_h2d_bytes",
        "transfer_packed_h2d_bytes",
        "transfer_pair_bytes",
        "transfer_paired_values",
        "transfer_packed_uploads",
        "transfer_cache_hits",
        "transfer_inexact_bypasses",
        "transfer_scratch_misses",
        "transfer_host_misses",
        "native_packet_base_mismatch_rejected",
        "lease_reuses",
        "lease_reused_bytes",
        "weight_cache_hits",
        "weight_full_uploads",
        "native_packet_exact_base_accepted",
    )
    if run.static_totals is not None:
        after = _static_totals(metrics["resource_management"]["after_retention"])
        before = run.static_totals
        require(after.keys() == before.keys() == set(run.devices), "counter devices")
        delta = {
            d: {k: end.get(k, 0) - before[d].get(k, 0) for k in fields}
            for d, end in after.items()
        }
        require(all(min(row.values()) >= 0 for row in delta.values()), "counter reset")
        run.static_totals = after
    traffic = {k: sum(int(row.get(k, 0)) for row in delta.values()) for k in fields}
    for key in ("digest_h2d_bytes", "digest_d2h_bytes", "digest_reused_bytes"):
        source = key + "_first_prepare"
        if source in metrics:
            traffic[key] = (
                0 if metrics.get("host_view_cache_hit") else int(metrics[source])
            )
    c = metrics["resource_management"]
    b = c["before_retention"]
    a = c["after_retention"]
    start, views, inputs = live(b)
    end, kept, _ = live(a)
    introduced = sum(v for k, v in inputs.items() if k not in run.previous)
    run.previous = end
    after = {
        int(d["device_id"]): int(d["managed_resident_bytes"]) for d in a["per_device"]
    }
    budgets = c.get("budgets")
    if budgets is not None:
        require(all(n <= budgets[k] for k, n in after.items()), (budgets, after))
    released = sum(r["receipt"]["released_bytes"] for r in c["actions"])
    require(
        b["managed_resident_bytes"] - a["managed_resident_bytes"] == released,
        c["retention_policy"],
    )
    extra = {}
    if run.icde:
        patch = metrics["native_dynamic_patch"]
        extra = {
            "per_device": _icde_devices(metrics, run.devices),
            "devices_used": metrics["devices_used"],
            "route": patch["route"],
            "retired_bytes": patch["release"]["released_bytes"]
            if patch["release"]
            else 0,
            "controller_policy": c["retention_policy"],
            "control_counts": c["control_counts"],
        }
    return {
        **extra,
        "new_view_input_bytes": introduced,
        "removed_views": len(views - kept),
        "released_allocations": len(start - end),
        "present_views": len(views),
        "kept_views": len(kept),
        "host_method": metrics.get("host_transpose_method"),
        "sssp_certification": metrics.get(
            "weight_certification_selected_route_this_call"
        ),
        "traffic": traffic,
        "weight_encoding": metrics.get("weight_encoding"),
        "wire_encoding": metrics.get("wire_encoding"),
        "bucket_rounds": metrics.get("bucket_rounds"),
        "owned": bool(metrics.get("private_output_adopted")),
        "retained": after,
        "budgets": budgets,
        "released": released,
        "evictions": len(c["actions"]),
        "controller_ms": round(c.get("controller_seconds", 0) * 1000, 5),
        "search_decisions": [
            {
                "device": decision["device"],
                "mode": decision["chosen"]["search"],
                "subsets": decision["chosen"].get("explored_subsets"),
                "feasible": decision["chosen"].get("feasible_subsets"),
                "loss": decision["chosen"]["estimated_reacquire_demand"],
                "deficit": decision["deficit_bytes"],
                "freed": decision["chosen"]["predicted_freed_bytes"],
            }
            for decision in c.get("decisions", ())
            if "search" in decision["chosen"]
        ],
        "history": c.get("history_stats", {}).get("retained_call_count"),
        "distinct_requests": c.get("history_stats", {}).get("distinct_requests"),
        "declared_lookahead": c.get("history_stats", {}).get("declared_lookahead", 0),
        "next_use": [
            d["chosen"]["next_use"]
            for d in c.get("decisions", ())
            if "next_use" in d["chosen"]
        ],
        "estimated_new": c.get("new_input_bytes"),
        "estimated_reused": c.get("reused_input_bytes"),
        "view_counters": {
            k: metrics[k]
            for k in (
                "host_staging_bytes",
                "input_h2d_bytes",
                "weight_h2d_bytes",
                "weight_device_bytes",
                "iterations",
                "new_input_bytes",
                "input_bytes",
                "input_copy_bytes",
                "view_h2d_bytes",
                "host_preparation_seconds",
                "device_preparation_seconds",
                "state_preparation_seconds",
                "host_plan_build_seconds",
                "host_plan_cache_hit",
                "host_output_allocation_seconds",
                "host_view_cache_hit",
                "digest_h2d_bytes_first_prepare",
                "digest_d2h_bytes_first_prepare",
                "digest_reused_bytes_first_prepare",
                "digest_peak_device_bytes_bound_first_prepare",
                "digest_batches_first_prepare",
                "host_rank_sum_column_bytes",
                "host_halo_index_bytes",
                "host_patch_shared_halo_bytes",
                "host_rank_sum_overlay_bytes",
                "host_rank_sum_changes_first_prepare",
                "host_incoming_weight_bytes",
                "host_upload_metadata_bytes",
                "host_patch_detached_weight_bytes",
                "host_incoming_overlay_bytes",
                "host_plan_shared_input_bytes",
                "host_plan_shared_metadata_bytes",
                "host_patch_shared_csr_bytes",
                "host_upload_plan_workers",
                "host_weight_block_index_bytes",
                "host_weight_block_read_bytes_first_prepare",
                "host_weight_overlay_encoded_bytes_first_prepare",
                "committed_weight_bytes_shared_this_call",
                "committed_weight_bytes_shared_first_prepare",
            )
            if k in metrics and type(metrics[k]) in (bool, int, float)
        },
    }


def _upper_positions(row, col, chosen):
    """Map logical edges to entries u <= v, with no full-size arc index."""
    if not len(chosen):
        return np.empty(0, dtype=np.int32)
    order = np.argsort(chosen)
    ranked = chosen[order]
    result = np.empty(len(order), dtype=np.int32)
    offset = cursor = 0
    for block, src in _chunks(row):
        slots = np.flatnonzero(src <= col[block])
        upper = offset + len(slots)
        end = ranked.searchsorted(upper)
        result[order[cursor:end]] = block.start + slots[ranked[cursor:end] - offset]
        if end == len(order):
            return result
        offset = upper
        cursor = end
    raise ValueError("Invalid undirected edge number")


def _reverse_positions(row, col, src, dst):
    """Binary-search the stored reverse arc for each sampled non-loop edge."""
    lo = row[dst].astype(np.int64)
    hi = row[dst + 1].astype(np.int64) - 1
    if np.any(lo > hi):
        raise ValueError("Missing reverse arc")
    while np.any(lo < hi):
        mid = (lo + hi) // 2
        before = (lo < hi) & (col[mid] < src)
        lo = np.where(before, mid + 1, lo)
        hi = np.where(before, hi, mid)
    if not np.array_equal(col[lo], src):
        raise ValueError("Missing reverse arc")
    return lo.astype(np.int32)


class Input:
    def __init__(self, name, devices, root, weighted=True, *, icde=False):
        self.name = name
        self.icde = icde
        data = dataset(root, name, preserve_fp64=True) if icde else dataset(root, name)
        (self.r, self.c, self.w), self.s, self.receipt = data
        self.n = len(self.r) - 1
        self.devices = devices
        self.seen = {}
        self.snapshots = {}
        self.directed = self.receipt.get("directed", True)
        g, self.graph_ms = call(
            eg.gpu.from_csr,
            self.r,
            self.c,
            self.w if weighted else None,
            directed=self.directed,
        )
        self.edge_count = g.number_of_edges()
        snap, self.prepare_ms = call(g.prepare, devices=devices, graph_id=name + "0")
        self.main = snap
        if weighted:
            if icde:
                from easygraph.gpu._budgets import _device_bytes

                require(
                    self.w.dtype == np.dtype("<f8"), "expected original FP64 weights"
                )
                self.receipt["fp64_bytes_by_device"] = _fp64_columns(
                    snap._native, devices
                )
                self.receipt["input_bytes_by_device"] = _device_bytes(snap)
            self.snapshots[name + "0"] = snap
            top, t = call(snap.topology, graph_id=name + "u")
            self.prepare_ms += t
        else:
            top = snap
        self.snapshots[name + "u"] = top
        print(
            "prepared",
            name,
            len(devices),
            round(self.graph_ms, 1),
            round(self.prepare_ms, 1),
            rss(),
            flush=True,
        )

    def edits(self, cycles=1, fraction=1e-4):
        k = max(1, round(self.edge_count * fraction)) if fraction else 0
        if cycles * k > self.edge_count:
            raise ValueError("Requested disjoint batches exceed the edge count")
        chosen = np.random.default_rng(247).choice(
            self.edge_count, cycles * k, replace=False
        )
        if not self.directed:
            chosen = _upper_positions(self.r, self.c, chosen)
        for cycle in range(cycles):
            positions = chosen[cycle * k : (cycle + 1) * k]
            source = self.r.searchsorted(positions.astype("i4"), side="right") - 1
            target = self.c[positions]
            value = self.w[positions].astype("i4") % 16 + 1
            edges = list(zip(source.tolist(), target.tolist(), value.tolist()))
            if not self.directed:
                nonloops = source != target
                reverse = _reverse_positions(
                    self.r, self.c, source[nonloops], target[nonloops]
                )
                positions = np.concatenate((positions, reverse))
                value = np.concatenate((value, value[nonloops]))
            yield positions, value, edges

    def check(self, op, x, w, version):
        require(
            x.shape == (self.n,)
            and x.dtype == np.float64
            and x.flags.owndata
            and not x.flags.writeable,
            (op, x.shape),
        )
        key = (op, version if op in ("weighted_pr", "sssp") else "fixed")
        sha = dig(x)
        # Reuse a numerical certificate only for byte-identical results on
        # the very same reference input and version.
        if (key, sha) in self.seen:
            return self.seen[key, sha]
        proof = validate(op, x, self.r, self.c, w, self.s)
        if op not in ("weighted_pr", "pr"):
            require(
                all(other == sha for (old, other) in self.seen if old == key),
                ("unequal results", key),
            )
        # Keep the raw byte digest for ownership/reuse checks and a second
        # identity in the same format as the independent CPU reference.
        dtype = "<i4" if op == "wcc" else "<f8"
        normalized = sha if x.dtype == np.dtype(dtype) else dig(x.astype(dtype))
        self.seen[key, sha] = proof, sha, normalized
        return self.seen[key, sha]


class Run:
    def __init__(self, items, *, static_sssp=None, **options):
        import cpp_easygraph as cpp

        self.log = []
        self.warmup = []
        self.icde = items[0].icde
        if self.icde:
            require(
                static_sssp is None and not options.get("transfer_cache_bytes"),
                "ICDE requires dynamic FP64 and a disabled weight transfer cache",
            )
            options["transfer_cache_bytes"] = 0
            options.setdefault("output_mode", "owned")
        self.previous = set()
        self.items = items
        self.options = options
        inputs = {k: v for i in items for k, v in i.snapshots.items()}
        self.devices = items[0].devices
        if options.get("beta") is not None:
            options["budget_inputs"] = {i.name: i.main for i in items}
        self.static_totals = None
        factory = eg.gpu.Session.native
        if static_sssp is not None:
            factory = eg.gpu.Session.native_static
            options["sssp_encoding"] = (
                "f64" if static_sssp == "f64" else "u8_exact_u32_exact"
            )
            options["sssp_delta_rule"] = (
                "certified_bound_plus_one" if static_sssp == "u8-bound" else "fixed16"
            )
        self.session, self.setup = call(
            factory, inputs, devices=self.devices, **options
        )
        if static_sssp is not None:
            try:
                initial, baseline = call(self.session.inventory)
                self.static_totals = _static_totals(initial)
                self.setup += baseline
            except BaseException:
                self.session.close()
                raise
        self.transport = cpp.cpp_egmgpu_runtime_status()["communication_backend"]

    def query(
        self,
        g,
        op,
        version=0,
        w=None,
        *,
        stream=None,
        rank_start="uniform",
        topology=None,
    ):
        unweighted = op in ("bfs", "pr", "wcc")
        name = (topology or g.name + "u") if unweighted else g.name + str(version)
        kw = (
            {"source": g.s}
            if op in ("bfs", "sssp")
            else {"tolerance_l1": 1e-6}
            if op in ("pr", "weighted_pr")
            else {}
        )
        if op == "wcc" and g.directed:
            kw["projection"] = "weak"
        if op == "weighted_pr" and rank_start == "resident":
            engine = self.session._backend
            if not hasattr(engine, "_rank_ticket"):
                engine._rank_ticket = engine.cpp._ResidentRank()
        if op == "weighted_pr" and rank_start == "previous" and version:
            kw["nstart"] = self._last_rank
        if stream is not None:
            y, ms = call(next, stream)
        elif self.static_totals is None and g.name + "0" in g.snapshots:
            from easygraph.gpu._sequence import planned_query

            y, ms = call(
                planned_query,
                self.session,
                name,
                op,
                kw,
                version=(g.name, g.name + str(version)),
            )
        else:
            y, ms = call(self.session.query, name, op, kw)
        if op == "weighted_pr" and rank_start == "previous":
            self._last_rank = y.values
        proof, sha, normalized = g.check(op, y.values, g.w if w is None else w, version)
        previous = self.previous
        _remove_released(
            previous, y.backend_metrics.get("native_dynamic_patch", {}).get("release")
        )
        rec = dict(
            graph=g.name,
            op=op,
            version=version,
            ms=ms,
            proof=proof,
            sha=sha,
            canonical_sha=normalized,
            **summary(y, self),
        )
        before = y.backend_metrics["resource_management"]["before_retention"]
        seen = set()
        transient = 0
        for row in before["per_device"]:
            device = row["device_id"]
            selected = {
                o["owner_id"]
                for o in row["owners"]
                if o["kind"] == "view"
                and o.get("graph_id") == self.session._backend.metadata[name]["id"]
                and o.get("generation", 0)
                == self.session._backend.metadata[name].get("generation", 0)
                and o.get("algorithm") == ("pr" if op == "weighted_pr" else op)
            }
            required = reused = 0
            for alloc in row["allocations"]:
                if selected.intersection(alloc["owners"]):
                    key = (
                        device,
                        alloc["allocation_id"],
                        alloc.get("allocation_generation"),
                    )
                    size = int(alloc["bytes"])
                    seen.add((key, size))
                    required += size
                    if key in previous:
                        reused += size
            if self.icde:
                worker = rec["per_device"][device]
                if not selected:
                    required = _record_transient_view(
                        op, row, y.backend_metrics, worker
                    )
                    if required is not None:
                        transient += required
                worker.update(
                    required_input_bytes=required,
                    reused_input_bytes=reused if required is not None else None,
                    new_input_bytes=required - reused if required is not None else None,
                )
        rec["required_view_bytes"] = sum(size for _, size in seen) + transient
        if self.icde:
            rows = rec["per_device"].values()
            complete = all(d["required_input_bytes"] is not None for d in rows)
            rec["required_input_mapping_complete"] = complete
            rec["new_input_bytes"] = (
                sum(d["new_input_bytes"] for d in rows) if complete else None
            )
            rec["reused_input_bytes"] = (
                sum(d["reused_input_bytes"] for d in rows) if complete else None
            )
            if not complete:
                rec["required_view_bytes"] = None
            else:
                # InputStorage sees only allocations still live at the boundary.
                require(
                    (rec["new_input_bytes"] - transient, rec["reused_input_bytes"])
                    == (rec["estimated_new"], rec["estimated_reused"]),
                    "benchmark and native allocation lifetimes disagree",
                )
            require(rec["declared_lookahead"] == 0, "unexpected request lookahead")
            traffic = rec["traffic"]
            if op == "sssp":
                require(
                    rec["weight_encoding"] == "f64"
                    and rec["view_counters"]["weight_device_bytes"] == g.w.nbytes,
                    "SSSP did not use the expected FP64 device column",
                )
            if op in ("bfs", "wcc"):
                require(
                    not any(
                        traffic[k]
                        for k in (
                            "patch_h2d_bytes",
                            "weight_full_h2d_bytes",
                            "cow_d2d_bytes",
                            "rank_sum_patch_h2d_bytes",
                            "rank_sum_weight_full_h2d_bytes",
                            "rank_sum_cow_d2d_bytes",
                        )
                    ),
                    "unexpected topology-only weight transfer",
                )
            elif op in ("sssp", "weighted_pr") and traffic[
                "weight_full_uploads"
            ] == len(self.devices):
                require(
                    traffic["weight_full_h2d_bytes"] == g.w.nbytes,
                    "full uploads differ from the FP64 payload",
                )
        require(
            rec["required_view_bytes"] is None or rec["required_view_bytes"] > 0,
            (
                name,
                op,
                [
                    (o["algorithm"], o["graph_id"])
                    for row in before["per_device"]
                    for o in row["owners"]
                    if o["kind"] == "view"
                ],
            ),
        )
        if op == "weighted_pr":
            m = y.backend_metrics
            rec["initial_rank_h2d_bytes"] = m.get("initial_rank_h2d_bytes", 0)
            rec["iterations"] = m["iterations"]
            rec["diff"] = m["residual"]
            expected = g.n * 8 if rank_start == "previous" and version else 0
            require(rec["initial_rank_h2d_bytes"] == expected, (version, expected))
            if op == "weighted_pr" and rank_start == "resident":
                size = rec["initial_rank_resident_bytes"] = m[
                    "initial_rank_resident_bytes"
                ]
                require(size in (0, g.n * 8 if version else 0), (size, version))
        if op == "weighted_pr" and rec["host_method"] == "exact_weight_patch":
            m = rec["view_counters"]
            require(
                m["host_patch_shared_csr_bytes"]
                == 4 * (len(g.c) + g.n + len(g.devices)),
                m,
            )
            require(m["host_patch_detached_weight_bytes"] <= len(g.w) * 8, m)
        require(
            rec["owned"] == (self.options.get("output_mode") != "legacy"),
            ("output", op),
        )
        self.log.append(rec)
        return rec

    def commit(self, g, cycle, edges):
        changes, encode = call(g.main.updates, edges)
        receipt, ms = call(
            self.session.commit_weights,
            g.name + str(cycle),
            g.name + str(cycle + 1),
            changes,
            storage="native_memory",
        )
        fields = (
            "requested_positions",
            "changed_positions",
            "copied_array_payload_bytes",
            "shared_topology_payload_bytes",
            "weight_bytes_hashed",
            "packet_payload_bytes",
            "host_storage_policy",
            "weight_hash_workers",
            "weight_overlay_bytes",
            "weight_overlay_base_bytes",
            "weight_overlay_changed_partitions",
            "commit_digest",
            "weight_overlay_identity_columns",
            "weight_overlay_identity_bytes",
            "weight_copy_workers",
            "apply_seconds",
            "clone_seconds",
            "weight_hash_seconds",
            "signature_seconds",
            "snapshot_sha256",
            "weight_sha256",
            "shared_unchanged_weight_payload_bytes",
        )
        data = {k: receipt[k] for k in fields if k in receipt}
        if self.icde:
            native = self.session._backend.graphs[g.name + str(cycle + 1)]
            data["fp64_bytes_by_device"] = _fp64_columns(native, self.devices)
            data["partitions"] = receipt["partitions"]
        require(
            receipt["changed_positions"] == len(changes), receipt["changed_positions"]
        )
        self.log.append(
            dict(
                graph=g.name,
                op="commit",
                version=cycle + 1,
                ms=ms + encode,
                encode_ms=encode,
                **data,
            )
        )

    def rebuild_files(self, g, cycle, weights, edges):
        """Repartition both projections and load fresh verified native arrays."""
        version = cycle + 1
        name = g.name + str(version)
        start = time.perf_counter_ns()
        with TemporaryDirectory(prefix="eg-icde-") as scratch:
            graph = eg.gpu.from_csr(g.r, g.c, weights, directed=g.directed)
            graph.update_weights(edges)
            paths = [
                graph.write_partitions(
                    Path(scratch) / projection,
                    devices=self.devices,
                    graph_id=key,
                    projection=projection,
                    weight_storage="float64",
                )
                for key, projection in ((name, "stored"), (name + "u", "topology"))
            ]
            prepared = time.perf_counter_ns()
            self.session.register_snapshot(name, paths[0])
            self.session.register_snapshot(name + "u", paths[1])
            imported = time.perf_counter_ns()
            # Registration has read and verified all arrays into native memory.
        elapsed = (time.perf_counter_ns() - start) * 1e-6
        native = self.session._backend.graphs[name]
        self.log.append(
            dict(
                graph=g.name,
                op="commit",
                version=version,
                ms=elapsed,
                kind="repartition_and_register",
                requested_edges=len(edges),
                build_write_ms=(prepared - start) * 1e-6,
                import_ms=(imported - prepared) * 1e-6,
                fp64_bytes_by_device=_fp64_columns(native, self.devices),
                weight_sha256=native.weight_signature,
            )
        )

    def drop(self, g, cycle, name):
        retired, ms = call(self.session.drop_snapshot, name)
        _remove_released(self.previous, retired.get("release"))
        expected = sum(len(item.snapshots) for item in self.items)
        if name == g.name + str(cycle):
            require(retired["remaining"] == expected, retired["remaining"])
        self.log.append(
            {
                "graph": g.name,
                "op": "drop",
                "snapshot": name,
                "version": cycle + 1,
                "ms": ms,
                "rss_mib": rss(),
                "available_gib": free(),
                "cached_plans_freed": retired["host_plans"],
            }
        )

    def finish(self):
        _, close = call(self.session.close)
        execution = sum(r["ms"] for r in self.log)
        extra = {}
        if self.icde:
            steps, maintenance = [], []
            for row in self.log:
                if row["op"] in ("clear_all", "drop", "free_memory"):
                    maintenance.append(dict(row, after_steps=len(steps)))
                else:
                    steps.append(row)
            self.log = steps
            totals = _icde_totals(steps, maintenance)
            extra = {
                "warmup_steps": self.warmup,
                "warmup_ms": sum(r["ms"] for r in self.warmup),
                "maintenance_steps": maintenance,
                "totals": totals,
                # Keep totals directly comparable with earlier JSONL runs.
                "warmup_mapping_complete": all(
                    r.get("required_input_mapping_complete") is True
                    for r in self.warmup
                ),
                "query_mapping_complete": totals["new_graph_input_bytes"] is not None,
                "revisit_mapping_complete": totals["revisit_required_input_bytes"]
                is not None,
            }
        return {
            **extra,
            "steps": self.log,
            "session_setup_ms": self.setup,
            "return_ms": execution,
            "close_ms": close,
            "native_total_ms": self.setup + execution + close,
            "build_graph_ms": sum(i.graph_ms for i in self.items),
            "prepare_inputs_ms": sum(i.prepare_ms for i in self.items),
            "transport": self.transport,
            "peak_mib": rss(),
            "free_after_gib": free(),
        }


def _icde_totals(steps, maintenance):
    """Report actual requests and traffic. Revisit keys span weight versions."""
    seen = set()
    queries = []
    for index, step in enumerate(steps):
        step["index"] = index
        if step["op"] == "commit":
            continue
        key = step["graph"], step["op"]
        step["revisit"] = key in seen
        seen.add(key)
        queries.append(step)
    revisits = [q for q in queries if q["revisit"]]
    traffic = {
        k: sum(q["traffic"].get(k, 0) for q in queries)
        for k in sorted(set().union(*(q["traffic"] for q in queries)))
    }
    workers = [d for q in queries for d in q["per_device"].values()]
    mapped = [q for q in revisits if q.get("required_input_mapping_complete") is True]
    complete = len(mapped) == len(revisits)
    return {
        "queries": len(queries),
        "revisit_queries": len(revisits),
        "update_count": len(steps) - len(queries),
        "query_ms": sum(q["ms"] for q in queries),
        "update_ms": sum(r["ms"] for r in steps if r["op"] == "commit"),
        "maintenance_ms": sum(r["ms"] for r in maintenance),
        "revisit_ms": sum(q["ms"] for q in revisits),
        "revisit_mapping_observations": len(mapped),
        "revisit_preparation_bytes": sum(q["new_input_bytes"] for q in mapped)
        if complete
        else None,
        "revisit_required_input_bytes": sum(q["required_view_bytes"] for q in mapped)
        if complete
        else None,
        "revisit_resident_required_input_bytes": sum(
            q["reused_input_bytes"] for q in mapped
        )
        if complete
        else None,
        "new_graph_input_bytes": (
            sum(q["new_input_bytes"] for q in queries)
            if all(q.get("required_input_mapping_complete") is True for q in queries)
            else None
        ),
        "logical_views_removed": sum(q["removed_views"] for q in queries),
        "physical_allocations_released": sum(
            q["released_allocations"] for q in queries
        ),
        "actual_released_bytes": sum(q["released"] for q in queries),
        "retired_bytes": sum(q["retired_bytes"] for q in queries),
        "controller_ms": sum(q["controller_ms"] for q in queries),
        "eviction_calls": sum(q["evictions"] for q in queries),
        "device_actions": sum(len(d["action_reasons"]) for d in workers),
        "device_decisions": sum(len(d["decisions"]) for d in workers),
        "idle_trims": sum(d["idle_trims"] for d in workers),
        "explicit_release_ms": sum(q.get("release_ms", 0) for q in queries),
        "traffic": traffic,
        "weight_h2d_bytes": traffic["weight_full_h2d_bytes"]
        + traffic["patch_h2d_bytes"],
    }


def _full_weight_bytes(traffic):
    """Check physical counters, then return the FP64 size of the uploaded base."""
    sent = traffic["weight_full_h2d_bytes"]
    packed = traffic["transfer_packed_h2d_bytes"]
    pairs = traffic["transfer_pair_bytes"]
    values = traffic["transfer_paired_values"]
    saved = traffic["transfer_saved_h2d_bytes"]
    # Some partitions can fall back to FP64. Each packed byte represents
    # one weight, or two 4-bit weights with possible padding per partition.
    raw = sent - packed
    require(0 <= pairs <= packed <= sent and raw % 8 == 0, traffic)
    require(pairs <= values <= 2 * pairs, traffic)
    logical = raw + 8 * (packed - pairs + values)
    require(sent + saved == logical, traffic)
    return logical


def actions(g, repeat, rho, old, route):
    run = Run([g], route=route)
    try:
        nbytes = len(g.w) * 8
        first = run.query(g, "sssp")
        require(_full_weight_bytes(first["traffic"]) == nbytes, first["traffic"])
        if old:
            run.session.retain_snapshot(g.name + "0")
        positions, value, edges = next(g.edits(1, rho))
        weights = g.w.copy()
        weights[positions] = value
        run.commit(g, 0, edges)
        bfs = run.query(g, "bfs", 1)
        x = run.query(g, "sssp", 1, weights)
        stable = run.query(g, "sssp", 1, weights)
        keys = ("weight_full_h2d_bytes", "patch_h2d_bytes", "cow_d2d_bytes")

        def check(row, expected):
            require(
                tuple(row["traffic"][k] for k in keys) == expected,
                (row["op"], row["traffic"], expected),
            )

        check(bfs, (0, 0, 0))
        check(stable, (0, 0, 0))
        check(
            x,
            (
                (nbytes, 0, 0)
                if route == "persistent_full"
                else (0, len(positions) * 12, nbytes if old else 0)
            ),
        )
        prior = run.query(g, "sssp", 0)
        require(prior["sha"] == first["sha"], "original graph changed")
        if old:
            check(prior, (0, 0, 0))
            run.session.release_snapshot(g.name + "0")
        return {
            **run.finish(),
            "trial": repeat,
            "rho": rho,
            "protect": old,
            "route": route,
        }
    finally:
        run.session.close()


def maintained(
    g,
    cycles,
    rho,
    route,
    rebuild=False,
    commit_digest="flat",
    rank_start="uniform",
    *,
    files=False,
):
    opts = {"policy": "closure"} if g.icde else {}
    run = Run([g], route=route, commit_digest=commit_digest, **opts)
    try:
        weights = g.w.copy()
        # Warm the same four views on v0 for every treatment.
        for op in VISIT:
            run.query(g, op, 0, rank_start=rank_start)
        if g.icde:
            run.warmup, run.log = run.log, []
        for i, (pos, v, edges) in enumerate(g.edits(cycles, rho)):
            if files:
                run.rebuild_files(g, i, weights, edges)
            else:
                run.commit(g, i, edges)
            weights[pos] = v
            for op in VISIT:
                if rebuild:
                    import cpp_easygraph as cpp

                    _, ms = call(
                        cpp.cpp_egmgpu_clear_partitioned_state, devices=run.devices
                    )
                    run.previous.clear()
                    require(
                        run.session.inventory()["managed_resident_bytes"] == 0,
                        "clear-all",
                    )
                    run.log.append(
                        {"graph": g.name, "op": "clear_all", "ms": ms, "version": i + 1}
                    )
                item = run.query(
                    g,
                    op,
                    i + 1,
                    weights,
                    rank_start=rank_start,
                    topology=g.name + str(i + 1) + "u" if files else None,
                )
                if op in ("bfs", "wcc"):
                    require(
                        item["traffic"]["patch_h2d_bytes"] == 0
                        and item["traffic"]["weight_full_h2d_bytes"] == 0,
                        op,
                    )
            old = g.name + str(i)
            if files:
                run.drop(g, i, old + "u" if i else g.name + "u")
            run.drop(g, i, old)
            print("maintenance", route, rebuild, i + 1, rss(), flush=True)
        return {
            **run.finish(),
            "route": route,
            "rho": rho,
            "cycles": cycles,
            "release_all": rebuild,
            "rank_start": rank_start,
            "commit_digest": None if files else commit_digest,
            "rebuild_scope": (
                "new_host_partitions_and_file_import_per_version_clear_state_per_query"
                if files
                else "keep_host_partitions_clear_state_per_query"
                if rebuild
                else None
            ),
        }
    finally:
        run.session.close()


def workflow(
    items,
    kind,
    route="lease_sparse",
    policy="closure",
    output="owned",
    beta=0.25,
    commit_digest="flat",
):
    opts = {"route": route, "policy": policy, "output_mode": output}
    if kind == "w2":
        opts["commit_digest"] = commit_digest
    if not kind.startswith("w1"):
        opts["beta"] = beta
    run = Run(items, **opts)
    try:
        g = items[0]
        weights = g.w.copy()
        edits = g.edits(2)
        for cycle in range(2):
            if kind.startswith("w1"):
                for op in ("pr", "wcc", "bfs", "sssp"):
                    run.query(g, op)
            elif kind == "w2":
                h = items[1]
                run.query(g, "bfs", cycle)
                pos, v, edges = next(edits)
                weights[pos] = v
                run.commit(g, cycle, edges)
                run.query(g, "sssp", cycle + 1, weights)
                run.query(h, "bfs")
                run.query(g, "sssp", cycle + 1, weights)
            elif kind == "w3":
                for a in items * 2:
                    run.query(a, "bfs")
                    run.query(a, "sssp")
            else:
                raise ValueError(kind)
        return {
            **run.finish(),
            "route": route,
            "policy": policy,
            "output": output,
            "beta": opts.get("beta"),
            "commit_digest": opts.get("commit_digest"),
        }
    finally:
        run.session.close()


def _q4_order(items, length, *, icde=False):
    if icde:
        for i in range(length):
            yield items[(i // len(VISIT)) % len(items)], VISIT[i % len(VISIT)]
        return
    pattern = (0, 1, 0, 2, 3, 1, 2, 3, 1, 3, 0, 2, 1, 0, 3, 2)
    for i in range(length):
        yield items[pattern[(i // 2) % len(pattern)]], ("bfs", "sssp")[i % 2]


def retention(
    items,
    length,
    policy,
    beta,
    static_sssp=None,
    *,
    lookahead=None,
    transfer_cache_mib=0,
):
    none = policy == "none"
    opts = {"policy": "closure" if none else policy}
    if not none:
        opts["beta"] = beta
    if transfer_cache_mib:
        opts["transfer_cache_bytes"] = transfer_cache_mib << 20
    run = Run(items, static_sssp=static_sssp, **opts)
    try:
        # Only the stress workload accepts a declared future request window.
        stream = None
        if lookahead is not None:
            tasks = (
                (g.name + ("u" if op == "bfs" else "0"), op, {"source": g.s})
                for g, op in _q4_order(items, length)
            )
            stream, startup = call(run.session.sequence, tasks, lookahead=lookahead)
            run.setup += startup
        for i, (g, op) in enumerate(_q4_order(items, length, icde=run.icde)):
            r = run.query(g, op, stream=stream)
            if stream is not None:
                require(
                    r["declared_lookahead"] == min(lookahead, length - i - 1),
                    "wrong declared request window",
                )
            if none:
                released, duration = call(run.session.free_memory)
                require(
                    run.session.inventory()["managed_resident_bytes"] == 0,
                    "release-after-each-query",
                )
                require(
                    released["released_bytes"] == sum(r["retained"].values()),
                    "released-all",
                )
                if run.icde:
                    for device, row in r["per_device"].items():
                        row.update(
                            explicit_release_bytes=released["per_device"][device][
                                "released_bytes"
                            ],
                            after_bytes=0,
                            removed_views=row["present_views"],
                            released_allocations=row["present_allocations"],
                        )
                r.update(
                    removed_views=r["present_views"],
                    kept_views=0,
                    released_allocations=len(run.previous),
                )
                run.previous.clear()
                r.update(
                    ms=r["ms"] + duration,
                    released=released["released_bytes"],
                    release_ms=duration,
                    retained={d: 0 for d in run.devices},
                )
            if i % 8 == 7:
                print("retention", i + 1, policy, beta, rss(), flush=True)
        if stream is not None:
            require(next(stream, None) is None, "trailing scheduled result")
        return {
            **run.finish(),
            "policy": policy,
            "declared_lookahead": lookahead,
            "transfer_cache_mib": transfer_cache_mib,
            "beta": None if none else beta,
            "requested_beta": beta,
            "static_sssp": static_sssp,
        }
    finally:
        run.session.close()


def reclaim(g, trial, clear):
    run = Run([g], route="lease_sparse")
    a, b = g.name + "0", g.name + "1"
    try:
        run.query(g, "sssp")
        run.session.retain_snapshot(a)
        pos, values, edits = next(g.edits(1, 0.001))
        weights = g.w.copy()
        weights[pos] = values
        run.commit(g, 0, edits)
        first = run.query(g, "sssp", 1, weights)
        run.session.release_snapshot(a)
        one = run.session.free_memory(a, dry_run=True)
        both = run.session.free_memory(a, b, dry_run=True)
        require(
            one["shared_kept_bytes"] > 0
            and one["reclaimable_bytes"] < both["reclaimable_bytes"],
            (one, both),
        )
        args = (a, b) if clear else (a,)
        result, duration = call(run.session.free_memory, *args)
        expected = both if clear else one
        require(
            result["released_bytes"] == expected["reclaimable_bytes"],
            (expected, result),
        )
        run.log.append(
            dict(graph=g.name, version=1, op="free_memory", ms=duration, **result)
        )
        run.previous = live(run.session.inventory())[0]
        revisit = run.query(g, "sssp", 1, weights)
        require(revisit["sha"] == first["sha"], "lost version")
        require(
            _full_weight_bytes(revisit["traffic"]) == (len(g.w) * 8 if clear else 0),
            ("G1 reload", revisit["traffic"]),
        )
        require(
            bool(revisit["new_view_input_bytes"]) == clear,
            "unexpected input allocation",
        )
        return {
            **run.finish(),
            "release_both": clear,
            "trial": trial,
            "release_one": one,
            "release_pair": both,
            "revisit_ms": revisit["ms"],
            "revisit_bytes": revisit["new_view_input_bytes"],
        }
    finally:
        run.session.close()


def factorial(items, route, policy, beta, commit_digest="flat"):
    """The stress trace updates IN only. The ICDE trace updates each graph."""
    g, h, k = items
    run = Run(
        items,
        route=route,
        policy=policy,
        beta=beta,
        output_mode="owned",
        commit_digest=commit_digest,
    )
    try:
        rounds = 8 if run.icde else 12
        updates = [
            (item, item.w.copy(), item.edits(rounds))
            for item in (items if run.icde else [g])
        ]
        for i in range(rounds):
            for item, weights, batches in updates:
                pos, values, edits = next(batches)
                if not run.icde:
                    run.query(g, "bfs", i)
                weights[pos] = values
                run.commit(item, i, edits)
                if run.icde:
                    for op in VISIT:
                        run.query(item, op, i + 1, weights)
                else:
                    run.query(g, "sssp", i + 1, weights)
                    run.query(h, "bfs")
                    run.query(h, "sssp")
                    run.query(g, "sssp", i + 1, weights)
                    run.query(k, "bfs")
                    run.query(k, "sssp")
                    run.query(g, "sssp", i + 1, weights)
                run.drop(item, i, item.name + str(i))
            print("factorial", i + 1, route, policy, rss(), flush=True)
        return {
            **run.finish(),
            "route": route,
            "policy": policy,
            "beta": beta,
            "rho": 1e-4,
            "cycles": rounds,
            "commit_digest": commit_digest,
        }
    finally:
        run.session.close()


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=sorted(GROUPS))
    parser.add_argument(
        "--icde",
        action="store_true",
        help="Use the ICDE request order and dynamic FP64 weights",
    )
    parser.add_argument(
        "--catalog-mib",
        type=int,
        help=(
            "ICDE per-device shared array ceiling. Use 512 for the historical cap. "
            "The default uses the runtime budget. Rebuild controls disable the catalog."
        ),
    )
    origin = parser.add_mutually_exclusive_group(required=True)
    origin.add_argument(
        "--data-root", type=Path, help="Parent directory of the extracted graph folders"
    )
    origin.add_argument(
        "--smoke", action="store_true", help="Use small synthetic inputs instead"
    )
    parser.add_argument("--output", type=Path, help="A new .jsonl file")
    parser.add_argument(
        "--check-inputs",
        action="store_true",
        help="Only check inputs, without a CUDA run",
    )
    parser.add_argument(
        "--counts",
        type=int,
        nargs="+",
        default=[1],
        help="Numbers of visible GPUs, starting at logical device 0",
    )
    parser.add_argument(
        "--graphs",
        choices=sorted(DATASETS),
        nargs="+",
        help="Override the Q3 / reclamation graph list",
    )
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument(
        "--commit-digest",
        choices=("flat", "overlay"),
        help="Memory snapshot identity for q3seq, w2, ablation or factorial",
    )
    parser.add_argument(
        "--static-sssp",
        choices=("f64", "u8", "u8-bound"),
        help=(
            "Use immutable inputs for q4. Compare FP64, exact bytes or exact bytes with"
            " B+1."
        ),
    )
    parser.add_argument(
        "--length", type=int, help="Q3 sequence updates (20) or Q4 requests (128)"
    )
    parser.add_argument(
        "--rho", type=float, help="Fraction of stored arcs modified per Q3 update"
    )
    parser.add_argument(
        "--rank-start",
        choices=["uniform", "previous", "resident"],
        default="uniform",
        help=(
            "q3seq only. Start uniformly, from a host vector, or from still-resident"
            " ranks."
        ),
    )
    parser.add_argument(
        "--treatments",
        nargs="+",
        choices=["patch", "full", "rebuild", "rebuild-files"],
        help=(
            "q3seq. rebuild clears partitioned state before every query. rebuild-files"
            " also regenerates and imports both file manifests per version."
        ),
    )
    parser.add_argument(
        "--policy",
        nargs="+",
        choices=(*POLICIES, "closure_refault", "closure_search"),
    )
    parser.add_argument("--beta", nargs="+", type=float)
    parser.add_argument(
        "--lookahead",
        type=int,
        help="Q4 only. Declare 0 to 32 future jobs to Session.sequence.",
    )
    parser.add_argument(
        "--transfer-cache-mib",
        type=int,
        default=0,
        help="Dynamic Q4 only. Host encoding limit per device, in MiB.",
    )
    add_wait(parser)
    args = parser.parse_args(argv)
    q3 = args.mode in {"q3", "q3seq"}
    if args.catalog_mib is not None and (
        not args.icde or not 0 <= args.catalog_mib < (1 << 43)
    ):
        parser.error("--catalog-mib requires --icde and a nonnegative byte limit")
    if args.treatments and "rebuild-files" in args.treatments and not args.icde:
        parser.error("rebuild-files requires --icde")
    if args.icde:
        if args.static_sssp is not None or args.transfer_cache_mib:
            parser.error("--icde requires dynamic FP64 with no transfer cache")
        if args.lookahead is not None or args.rank_start != "uniform":
            parser.error(
                "--icde uses current requests only and uniform PageRank starts"
            )
        if args.graphs and not set(args.graphs).issubset(GROUPS[args.mode]):
            parser.error("--icde requires the experiment's graph set")
        if args.mode == "q3seq":
            if args.rho is None:
                args.rho = 1e-4
            if args.rho not in (0, 1e-6, 1e-4, 1e-2):
                parser.error("--icde q3seq uses rho 0, 1e-6, 1e-4 or 0.01")
            if args.length is None:
                args.length = 20 if args.rho == 1e-4 else 2
            if args.length != 2 and (args.length != 20 or args.rho != 1e-4):
                parser.error(
                    "--icde q3seq uses 20 updates at rho 1e-4 or a two-update prefix"
                )
            if args.length == 2 and args.treatments is None:
                args.treatments = ["patch", "full"]
        if args.mode == "q4":
            if args.length not in (None, 32, 128):
                parser.error("--icde q4 requires 32 or 128 requests")
            if args.policy and not set(args.policy).issubset(POLICIES):
                parser.error("--icde q4 uses none, lru, closure_lru, gdsf or closure")
    if args.output is None and not args.check_inputs:
        parser.error("--output is required for benchmark runs")
    if args.output is not None and args.output.exists() and not args.check_inputs:
        parser.error("choose a new output path")
    if any(w < 1 for w in args.counts) or args.trials < 1:
        parser.error("GPU counts and trials must be positive")
    if args.graphs is not None and not (q3 or args.mode == "reclaim"):
        parser.error("this mode uses a fixed graph sequence")
    if args.rho is not None and (args.mode != "q3seq" or not 0 <= args.rho <= 1):
        parser.error("--rho applies to q3seq and must be in [0, 1]")
    if args.length is not None and (
        args.mode not in {"q3seq", "q4"} or args.length < 1
    ):
        parser.error("--length requires q3seq or q4 and a positive count")
    if (
        args.mode not in {"q3seq", "w2", "ablation", "factorial"}
        and args.commit_digest is not None
    ):
        parser.error("--commit-digest requires q3seq, w2, ablation or factorial")
    if args.mode != "q4" and args.static_sssp is not None:
        parser.error("--static-sssp applies to q4")
    if args.mode != "q3seq" and args.rank_start != "uniform":
        parser.error("--rank-start applies to q3seq")
    if args.mode != "q3seq" and args.treatments is not None:
        parser.error("--treatments applies to q3seq")
    if args.mode != "q4" and (args.policy is not None or args.beta is not None):
        parser.error("--policy and --beta apply to q4")
    if args.lookahead is not None:
        if args.mode != "q4" or not 0 <= args.lookahead <= 32:
            parser.error("--lookahead requires q4 and a number from 0 through 32")
        if args.policy and args.policy != ["closure"]:
            parser.error("--lookahead requires the closure policy")
        args.policy = ["closure"]
    if args.transfer_cache_mib and (
        args.mode != "q4"
        or args.static_sssp is not None
        or not 0 < args.transfer_cache_mib < (1 << 43)
    ):
        parser.error("--transfer-cache-mib requires dynamic q4 and a nonnegative limit")
    args.beta = args.beta or [0.25]
    if any(not 0 <= b <= 1 for b in args.beta):
        parser.error("--beta must be in [0, 1]")
    args.graphs = args.graphs or GROUPS[args.mode]
    args.treatments = args.treatments or ["patch", "full", "rebuild"]
    args.policy = args.policy or list(POLICIES)
    if not (args.icde and args.mode == "q4"):
        args.length = args.length or (128 if args.mode == "q4" else 20)
    for values in [args.counts, args.graphs, args.treatments, args.beta, args.policy]:
        if len(set(values)) != len(values):
            parser.error("duplicate entry in a list of benchmark settings")
    return args


def variants(args, items, trial):
    mode = args.mode
    g = items[0]
    if mode == "reclaim":
        for clear in (False, True) if trial % 2 == 0 else (True, False):
            yield reclaim(g, trial, clear)
    elif mode == "q3":
        for old, route in [
            (False, "lease_sparse"),
            (True, "lease_sparse"),
            (False, "persistent_full"),
        ]:
            yield actions(g, trial, 0.001, old, route)
    elif mode == "q3seq":
        for treatment in args.treatments:
            rebuild = treatment in ("rebuild", "rebuild-files")
            with _worker_settings(0) if args.icde and rebuild else nullcontext():
                result = maintained(
                    g,
                    args.length,
                    1e-4 if args.rho is None else args.rho,
                    "lease_sparse" if treatment == "patch" else "persistent_full",
                    rebuild,
                    args.commit_digest or "flat",
                    args.rank_start,
                    files=treatment == "rebuild-files",
                )
                result["treatment"] = treatment
                yield result
    elif mode == "q4":
        for beta in args.beta:
            length = args.length or (128 if beta == 0.25 else 32)
            for policy in args.policy:
                yield retention(
                    items,
                    length,
                    policy,
                    beta,
                    args.static_sssp,
                    lookahead=args.lookahead,
                    transfer_cache_mib=args.transfer_cache_mib,
                )
    elif mode == "factorial":
        for policy in ("closure_lru", "closure"):
            for route in ("persistent_full", "lease_sparse"):
                yield factorial(
                    items, route, policy, 0.25, args.commit_digest or "flat"
                )
    else:
        if mode == "ablation":
            for route in ("persistent_full", "lease_sparse"):
                for policy in ("closure_lru", "closure"):
                    yield workflow(
                        items,
                        "w2",
                        route,
                        policy,
                        "legacy",
                        commit_digest=args.commit_digest or "flat",
                    )
            mode = "w2"
        yield workflow(items, mode, commit_digest=args.commit_digest or "flat")


def main(argv=None):
    args = options(argv)
    if args.check_inputs:
        for name in args.graphs:
            arrays, source, receipt = dataset(
                args.data_root, name, preserve_fp64=args.icde
            )
            print(
                json.dumps(
                    dict(
                        receipt,
                        source=source,
                        vertices=len(arrays[0]) - 1,
                        arcs=len(arrays[1]),
                        weight_dtype=arrays[2].dtype.str,
                        weight_bytes=arrays[2].nbytes,
                    )
                )
            )
            del arrays
        return
    with _worker_settings(args.catalog_mib) if args.icde else nullcontext():
        _benchmark(args)


def _benchmark(args):
    info = ready(eg.gpu.info, max(args.counts), args.wait, prefix=True)
    hardware = [
        {
            "id": d.id,
            "model": d.name,
            "total_bytes": d.total_bytes,
            "capability": d.capability,
        }
        for d in info.devices
    ]
    groups = (
        [(name,) for name in args.graphs]
        if args.mode in ("q3", "q3seq", "reclaim")
        else [args.graphs]
    )
    with args.output.open("x", encoding="utf-8") as out:
        for width in args.counts:
            devices = tuple(range(width))
            for group in groups:
                items = [
                    Input(
                        name,
                        devices,
                        args.data_root,
                        weighted=not (args.mode in ("w2", "ablation") and i == 1),
                        icde=args.icde,
                    )
                    for i, name in enumerate(group)
                ]
                for trial in range(args.trials):
                    for index, record in enumerate(variants(args, items, trial)):
                        record.update(
                            key="-".join(
                                map(str, (args.mode, width, *group, trial, index))
                            ),
                            mode=args.mode,
                            icde=args.icde,
                            trial=trial,
                            width=width,
                            version=getattr(eg, "__version__", "unknown"),
                            synthetic=args.smoke,
                            driver=info.driver,
                            hardware=hardware[:width],
                            graphs=list(group),
                            graph_inputs=[(g.name, g.n, len(g.c), g.s) for g in items],
                            manifest=[g.receipt for g in items],
                            settings={
                                k: os.environ.get(k)
                                for k in (
                                    "EGGPU_COMM_BACKEND",
                                    "EGMGPU_WORKSPACE_POLICY",
                                    "EGMGPU_SHARED_DEVICE_CACHE_BYTES",
                                    "EGMGPU_PARTITION_STATE_CACHE_ENTRIES",
                                    "EGGPU_DENSE_WEIGHT_LEASE",
                                    "EGGPU_HOST_SPARSE_WEIGHTS",
                                    "EGGPU_PAGERANK_ROW_SUMS",
                                    "EGGPU_PAGERANK_SPARSE_HOST",
                                    "EGGPU_HOST_PLAN_THREADS",
                                    "EGGPU_SSSP_HOST_SCAN",
                                    "EGGPU_WCC_CERTIFICATE_SCAN",
                                    "EGGPU_WCC_LABEL_WIRE",
                                    "EGGPU_SSSP_ROUTES",
                                )
                            },
                        )
                        print(json.dumps(record, allow_nan=False), file=out, flush=True)
                        print(
                            record["key"],
                            len(record["steps"]),
                            "steps",
                            round(record["native_total_ms"], 2),
                            "ms",
                            flush=True,
                        )
                del items
                gc.collect()


if __name__ == "__main__":
    main()
