"""Immutable snapshots with native weight maintenance and cache-first lookup.

The same full native WPR/SSSP kernels run on P1/P2. Sparse maintenance is a real
CUDA scatter. Exact native packets can avoid host diffs and PR transposes.
Old semantic snapshots are host-backed. Only completed catalog-exclusive device
weights may be reused; live native view holders force COW.
"""
import copy
import errno
import hashlib
import json
import operator
import os
import shutil
import tempfile

from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np

from easygraph.gpu._bridge import _snapshot_key
from easygraph.gpu._controller import StateSwitchController
from easygraph.gpu._free_memory import _view_key
from easygraph.gpu._manifest_signatures import sha
from easygraph.gpu._manifest_signatures import sign
from easygraph.gpu._memory import PreparedInput
from easygraph.gpu._native import UnifiedNativeSession
from easygraph.gpu._native import verify_manifest as verify_admission
from easygraph.gpu._weight_admission import rewrite_weights


ROUTES = ("persistent_full", "lazy_sparse_cow", "lease_sparse")
RETIREMENT_POLICIES = ("lineage", "all_other_views")


def verify_manifest(path, document, *, raw=None):
    digest = verify_admission(path, document, raw=raw)
    if type(path) is PreparedInput:
        return digest
    topology, weight, view = sign(document)
    if (
        topology != document["graph"]["topology_sha256"]
        or weight != document["graph"].get("weight_sha256")
        or view != document["view"]["signature"]
    ):
        raise ValueError("Manifest content signatures disagree")
    return digest


def stage_weights(base_path, new_name, updates, directory, *, base_sha256=None):
    """CPU staging only. Validate every absolute set before writing any payload."""
    begin = perf_counter()
    base_path = Path(base_path).resolve()
    raw = base_path.read_bytes()
    if base_sha256 is not None and hashlib.sha256(raw).hexdigest() != base_sha256:
        raise ValueError("Base snapshot manifest changed since registration")
    doc = json.loads(raw.decode("utf-8"))
    verify_manifest(base_path, doc, raw=raw)
    if not doc["graph"]["weighted"]:
        raise ValueError("Weight commits require weighted base")
    if (
        not isinstance(new_name, str)
        or not new_name
        or new_name in (".", "..")
        or Path(new_name).name != new_name
    ):
        raise ValueError("Invalid snapshot name")
    parts = {p["partition_id"]: p for p in doc["partitions"]}
    prepared = {}
    seen = set()
    for item in updates:
        if len(item) != 3:
            raise ValueError("Require partition, position, absolute value")
        p, pos, value = item
        if isinstance(p, (bool, np.bool_)) or isinstance(pos, (bool, np.bool_)):
            raise ValueError("Integer positions required")
        try:
            p = operator.index(p)
            pos = operator.index(pos)
        except TypeError as e:
            raise ValueError("Integer positions required") from e
        if p not in parts or pos < 0 or pos >= parts[p]["files"]["weights"]["count"]:
            raise ValueError("Patch position outside partition")
        if (p, pos) in seen:
            raise ValueError("Duplicate absolute-set position")
        value = float(value)
        if not np.isfinite(value) or value < 0:
            raise ValueError("Finite nonnegative weights required")
        seen.add((p, pos))
        prepared.setdefault(p, []).append((pos, value))
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / new_name
    if target.exists():
        raise FileExistsError("Snapshot directory already exists")
    stage = Path(tempfile.mkdtemp(prefix=".stage-" + new_name + "-", dir=directory))
    written = 0
    copied = 0
    try:
        doc["graph"]["id"] = new_name
        doc["graph"]["generation"] = int(doc["graph"].get("generation", 0)) + 1
        for part in doc["partitions"]:
            p = part["partition_id"]
            for name, spec in part["files"].items():
                original = base_path.parent / spec["path"]
                destination = stage / f"p{p}.{name}.bin"
                if name == "weights" and p in prepared:
                    written += rewrite_weights(original, destination, spec, prepared[p])
                else:
                    try:
                        os.link(original, destination)
                    except OSError as exc:
                        if exc.errno != errno.EXDEV:
                            raise
                        shutil.copyfile(original, destination)
                        copied += destination.stat().st_size
                spec["path"] = destination.name
        topology, weight, view = sign(doc)
        if topology != doc["graph"]["topology_sha256"]:
            raise AssertionError("Weight commit changed topology")
        doc["graph"]["weight_sha256"] = weight
        doc["view"]["signature"] = view
        manifest = stage / "manifest.json"
        payload = (json.dumps(doc, indent=2) + "\n").encode("utf-8")
        manifest.write_bytes(payload)
        digest = verify_manifest(manifest, doc, raw=payload)
        stage.rename(target)
    except BaseException:
        if stage.exists():
            shutil.rmtree(stage)
        raise
    return target / "manifest.json", dict(
        kind="absolute_weight_commit",
        snapshot_sha256=digest,
        positions=len(seen),
        semantic_value_bytes=8 * len(seen),
        host_weight_payload_written_bytes=written,
        host_cross_filesystem_copy_bytes=copied,
        host_payload_written_bytes=written + copied,
        host_stage_seconds=perf_counter() - begin,
        manifest=str(target / "manifest.json"),
        topology_sha256=topology,
        weight_sha256=weight,
        gpu_maintenance="lazy on next full native query",
    )


def _dynamic_totals(inventory):
    out = {}
    for row in inventory.get("per_device", ()):
        out[int(row["device_id"])] = {
            k[len("dynamic.") :]: int(v)
            for k, v in (row.get("counters") or {}).items()
            if k.startswith("dynamic.")
        }
    return out


class DynamicNativeSession(UnifiedNativeSession):
    capabilities = UnifiedNativeSession.capabilities | frozenset(
        {
            "fixed_topology_absolute_weight_commit",
            "native_memory_absolute_weight_commit",
            "native_cuda_sparse_weight_patch",
            "catalog_exclusive_weight_lease",
        }
    )

    def __init__(
        self,
        cpp,
        manifests,
        *,
        devices=(0,),
        route="persistent_full",
        retirement_policy="lineage",
        commit_digest="flat",
        transfer_cache_bytes=0,
        **options,
    ):
        if route not in ROUTES:
            raise ValueError("Invalid dynamic route")
        if retirement_policy not in RETIREMENT_POLICIES:
            raise ValueError("Invalid snapshot retirement policy")
        if commit_digest not in ("flat", "overlay"):
            raise ValueError("Expected commit_digest='flat' or 'overlay'")
        if (
            type(transfer_cache_bytes) is not int
            or not 0 <= transfer_cache_bytes < 2**63
        ):
            raise ValueError(
                "transfer_cache_bytes must be a nonnegative integer below 2**63"
            )
        if transfer_cache_bytes and route == "persistent_full":
            raise ValueError("Use a sparse route with transfer_cache_bytes")
        transfer = getattr(cpp, "cpp_egmgpu_set_weight_transfer_cache", None)
        if transfer_cache_bytes and not callable(transfer):
            raise RuntimeError("The native extension lacks the weight transfer cache")
        self.transfer_cache_bytes = transfer_cache_bytes
        self.commit_digest = commit_digest
        self.retirement_policy = retirement_policy
        self._snapshot_lineage = {}
        self._writing_registry = False
        self.route = route
        self._retained_snapshots = set()
        self._retired_names = set()
        self._retired_ids = set()
        self._legacy_route_active = False
        self._options = options
        try:
            super().__init__(cpp, manifests, devices=devices, **options)
            # Configure only the workers this session owns. Keep old extensions usable
            # without changing an already active session on a failed second open.
            setter = getattr(cpp, "cpp_egmgpu_set_weight_route", None)
            if callable(setter):
                setter(self.devices, route)
            else:
                self._route_before = os.environ.get("EGGPU_DYNAMIC_WEIGHT_ROUTE")
                os.environ["EGGPU_DYNAMIC_WEIGHT_ROUTE"] = route
                self._legacy_route_active = True
            if transfer_cache_bytes:
                transfer(self.devices, transfer_cache_bytes)
            # Admission has checked that each (graph ID, generation) has one digest.
            # Only exact aliases share a root before the first commit.
            roots = {}
            for name, meta in self.metadata.items():
                self._snapshot_lineage[name] = roots.setdefault(
                    _snapshot_key(meta), name
                )
            state = self.resource_inventory()
            if any(
                row["counters"].get("dynamic.abi_version") != 1
                for row in state["per_device"]
            ):
                raise RuntimeError("DSO lacks dynamic CUDA weight ABI")
        except BaseException:
            if hasattr(self, "closed") and not self.closed:
                self.close()
            raise

    def capability_descriptor(self):
        base = super().capability_descriptor()
        return replace(
            base,
            mutations=(
                "fixed-topology absolute weight commits into new immutable snapshots"
            ),
            control_routes=base.control_routes
            + (
                "commit_weights",
                "register_snapshot",
                "drop_snapshot",
                self.route,
                "retirement:" + self.retirement_policy,
            ),
            limitations=base.limitations
            + ("Topology changes require a separately constructed snapshot manifest",),
        )

    def _restore_environment(self):
        if not self._legacy_route_active:
            return
        self._legacy_route_active = False
        if self._route_before is None:
            os.environ.pop("EGGPU_DYNAMIC_WEIGHT_ROUTE", None)
        else:
            os.environ["EGGPU_DYNAMIC_WEIGHT_ROUTE"] = self._route_before

    @contextmanager
    def _registry_write(self):
        # Both locks are reentrant. Even the native commit can run Python while
        # consuming updates, so keep the checked bindings stable through publication.
        with self._lock:
            if self._writing_registry:
                raise RuntimeError(
                    "Cannot reenter snapshot registration, commit, drop or close"
                )
            self._writing_registry = True
            try:
                yield
            finally:
                self._writing_registry = False

    def register_snapshot(self, name, manifest_path, *, _expected_digest=None):
        with self._registry_write():
            if self.closed:
                raise RuntimeError("Session closed")
            if name in self._retired_names:
                raise ValueError("Snapshot name has been retired")
            result = super().register_snapshot(
                name, manifest_path, _expected_digest=_expected_digest
            )
            if name not in self._snapshot_lineage:
                identity = _snapshot_key(self.metadata[name])
                self._snapshot_lineage[name] = next(
                    (
                        root
                        for old, root in self._snapshot_lineage.items()
                        if _snapshot_key(self.metadata[old]) == identity
                    ),
                    name,
                )
            return result

    def _registered_host_payload(self):
        return dict(
            snapshots=len(self.graphs),
            array_payload_bytes=sum(
                spec["byte_size"]
                for document in self._manifest_documents.values()
                for part in document["partitions"]
                for spec in part["files"].values()
            ),
            scope=(
                "Named immutable native snapshots retained for old-name queries; sum of"
                " array payload sizes only. Excludes host plans, labels, packets,"
                " allocator capacity and RSS. Lineage retirement concerns GPU views;"
                " host registry is O(RB) unless old versions are dropped or the session"
                " closes."
            ),
        )

    def _commit_native_memory(self, base_name, new_name, updates):
        begin = perf_counter()
        base = self.graphs[base_name]
        generation = _snapshot_key(self.metadata[base_name])[1] + 1
        fn = self.cpp.cpp_egmgpu_commit_weights_memory
        receipt = dict(
            fn(base, new_name, updates, commit_digest="overlay")
            if self.commit_digest == "overlay"
            else fn(base, new_name, updates)
        )
        native = receipt.pop("graph")
        if (
            receipt["generation"] != generation
            or receipt.get("graph_id", new_name) != new_name
            or getattr(native, "generation", generation) != generation
            or getattr(native, "graph_id", new_name) != new_name
        ):
            raise ValueError(
                "Native commit returned a different graph ID or generation"
            )
        document = copy.deepcopy(self._manifest_documents[base_name])
        document["snapshot_storage"] = "native_memory"
        document["graph"]["id"] = new_name
        document["graph"]["generation"] = receipt["generation"]
        by_part = {item["partition_id"]: item for item in receipt["partitions"]}
        for part in document["partitions"]:
            row = by_part[part["partition_id"]]
            if (
                row["device_id"] != part["device_id"]
                or row["weight_count"] != part["adjacency_count"]
            ):
                raise AssertionError("Native commit changed placement or geometry")
            weights = part["files"]["weights"]
            weights["sha256"] = row["weight_sha256"]
            weights.pop("digest_scheme", None)
            weights.pop("storage_dtype", None)
            if row.get("digest_scheme", "flat") != "flat":
                weights["digest_scheme"] = row["digest_scheme"]
            for spec in part["files"].values():
                spec["path"] = None
                spec["storage"] = "native_memory"
        topology, weight, view = sign(document)
        if topology != self.metadata[base_name]["topology_sha256"] or (
            topology,
            weight,
            view,
        ) != (
            receipt["topology_sha256"],
            receipt["weight_sha256"],
            receipt["view_signature"],
        ):
            raise AssertionError("Native/Python content signatures disagree")
        document["graph"]["weight_sha256"] = weight
        document["view"]["signature"] = view
        identity = dict(
            kind="native_memory_snapshot_v1",
            base_snapshot_sha256=self.snapshot_hashes[base_name],
            document=document,
        )
        digest = hashlib.sha256(
            json.dumps(
                identity, sort_keys=True, separators=(",", ":"), ensure_ascii=True
            ).encode("ascii")
        ).hexdigest()
        # All validations precede semantic publication. Node identity and placement
        # remain immutable, so the existing read-only node domain can be retained.
        self.graphs[new_name] = native
        self.metadata[new_name] = document["graph"]
        self.nodes[new_name] = self.nodes[base_name]
        self._manifest_documents[new_name] = document
        self._manifest_paths[new_name] = None
        self._domains[new_name] = self._domains[base_name]
        self.snapshot_hashes[new_name] = digest
        self._snapshot_lineage[new_name] = self._snapshot_lineage[base_name]
        if isinstance(self.controller, StateSwitchController):
            self.controller.graph_bindings[
                (new_name, int(receipt["generation"]))
            ] = digest
        receipt.update(
            kind="native_memory_absolute_weight_commit",
            positions=receipt["requested_positions"],
            semantic_value_bytes=8 * receipt["requested_positions"],
            snapshot_storage="native_memory",
            snapshot_sha256=digest,
            snapshot_identity_kind="native_memory_snapshot_v1",
            base_snapshot_sha256=self.snapshot_hashes[base_name],
            snapshot_lineage=self._snapshot_lineage[new_name],
            manifest=None,
            host_weight_payload_written_bytes=0,
            host_payload_written_bytes=0,
            host_cross_filesystem_copy_bytes=0,
            host_stage_seconds=0.0,
            registered_host_payload=self._registered_host_payload(),
            commit_seconds=perf_counter() - begin,
            gpu_maintenance="lazy on next full native query",
        )
        return receipt

    def commit_weights(
        self, base_name, new_name, updates, manifest_directory=None, *, storage="files"
    ):
        begin = perf_counter()
        with self._registry_write():
            if self.closed:
                raise RuntimeError("Session closed")
            if base_name not in self.graphs:
                raise ValueError("Unknown registered base snapshot")
            if new_name in self.graphs or new_name in self._retired_names:
                raise ValueError("New name already registered or retired")
            if (
                not isinstance(new_name, str)
                or not new_name
                or new_name in (".", "..")
                or Path(new_name).name != new_name
            ):
                raise ValueError("Invalid snapshot name")
            if storage not in ("files", "native_memory"):
                raise ValueError("Unknown commit storage")
            identity = (new_name, _snapshot_key(self.metadata[base_name])[1] + 1)
            if identity in self._retired_ids or any(
                identity == _snapshot_key(meta) for meta in self.metadata.values()
            ):
                raise ValueError("Native snapshot identity already registered")
            if storage == "native_memory":
                return self._commit_native_memory(base_name, new_name, updates)
            if manifest_directory is None or self._manifest_paths[base_name] is None:
                raise ValueError(
                    "File commit requires an on-disk base and output directory"
                )
            path, receipt = stage_weights(
                self._manifest_paths[base_name],
                new_name,
                updates,
                manifest_directory,
                base_sha256=self.snapshot_hashes[base_name],
            )
            # Atomic host publication: no native query sees a partially registered name.
            try:
                super().register_snapshot(
                    new_name, path, _expected_digest=receipt["snapshot_sha256"]
                )
            except BaseException:
                shutil.rmtree(path.parent)
                raise
            self._snapshot_lineage[new_name] = self._snapshot_lineage[base_name]
            receipt["snapshot_lineage"] = self._snapshot_lineage[new_name]
            receipt["registered_host_payload"] = self._registered_host_payload()
            receipt["commit_seconds"] = perf_counter() - begin
            return receipt

    def drop_snapshot(self, name):
        """Retire one name without deleting files or invalidating published output."""
        with self._registry_write():
            if self.closed or name not in self.graphs:
                raise ValueError("Unknown live snapshot")
            if name in self._retained_snapshots:
                raise RuntimeError(
                    "Release explicit snapshot retention before dropping it"
                )
            forget = getattr(self.cpp, "cpp_egmgpu_forget_host_snapshot", None)
            if not callable(forget):
                raise RuntimeError(
                    "The installed native extension cannot retire host plans"
                )
            graph = _snapshot_key(self.metadata[name])
            aliases = [
                key
                for key in self.graphs
                if key != name and _snapshot_key(self.metadata[key]) == graph
            ]
            released = None
            plans = {}
            if not aliases:
                inventory = self.resource_inventory()
                owners = [o for row in inventory["per_device"] for o in row["owners"]]
                views = [
                    o["owner_id"]
                    for o in owners
                    if o["kind"] == "view"
                    and _view_key(o, self.metadata, targets=(graph,)) == graph
                ]
                if any(
                    o.get("active_leases", 0)
                    and (o["owner_id"] in views or o.get("parent_owner_id") in views)
                    for o in owners
                ):
                    raise RuntimeError("A reader still holds this snapshot")
                if views:
                    released = self.release(
                        views, release_idle=False, release_workspaces=False
                    )
                    after = (released or {}).get(
                        "after_inventory"
                    ) or self.resource_inventory()
                    if any(
                        o["owner_id"] in views
                        for row in after["per_device"]
                        for o in row["owners"]
                    ):
                        raise RuntimeError(
                            "Native snapshot views are still live after release"
                        )
                plans = dict(forget(self.graphs[name]))
                self._retired_ids.add(graph)
                if isinstance(self.controller, StateSwitchController):
                    self.controller.graph_bindings.pop(graph, None)
            self._retired_names.add(name)
            for store in (
                self.graphs,
                self.metadata,
                self.nodes,
                self._domains,
                self._manifest_documents,
                self._manifest_paths,
                self.snapshot_hashes,
                self._snapshot_lineage,
            ):
                del store[name]
            return dict(
                snapshot=name,
                remaining=len(self.graphs),
                aliases=aliases,
                host_plans=plans,
                release=released,
                registered_host_payload=self._registered_host_payload(),
            )

    def retain_snapshot(self, name):
        """Protect existing views from this wrapper's proactive release (no raw pointer).
        """
        with self._lock:
            if self.closed or name not in self.graphs:
                raise ValueError("Unknown live snapshot")
            if self.controller.budgets is not None:
                raise ValueError(
                    "Explicit retention qualification requires no automatic byte budget"
                )
            self._retained_snapshots.add(name)
            return dict(
                snapshot=name,
                kind="manager_retention_request",
                reader_scope=(
                    "Existing native registry view; completed calls only. Not a"
                    " concurrent kernel lease."
                ),
            )

    def release_snapshot(self, name):
        with self._lock:
            self._retained_snapshots.discard(name)

    def query(self, graph_id, algorithm, parameters=None, *, logical=None):
        begin = perf_counter()
        with self._lock:
            if self.closed:
                raise RuntimeError("Session closed")
            lineage = self._snapshot_lineage[graph_id]
            if (
                self._legacy_route_active
                and os.environ.get("EGGPU_DYNAMIC_WEIGHT_ROUTE") != self.route
            ):
                raise RuntimeError("Dynamic route changed during active session")
            self.cpp.cpp_egmgpu_reset_allocation_observation(self.devices)
            before = self.resource_inventory()
            release = None
            # Every route receives exactly the same semantic-retirement permission.
            # The difference is full upload vs COW scatter vs exclusive lease scatter.
            protected = {
                _snapshot_key(self.metadata[name]) for name in self._retained_snapshots
            }
            protected.add(_snapshot_key(self.metadata[graph_id]))
            retireable = {
                _snapshot_key(self.metadata[name])
                for name in self.graphs
                if self.retirement_policy == "all_other_views"
                or self._snapshot_lineage[name] == lineage
            }
            retireable.difference_update(protected)
            pinned = {
                o.get("parent_owner_id")
                for row in before["per_device"]
                for o in row["owners"]
                if o.get("active_leases", 0)
            }
            owner_ids = [
                o["owner_id"]
                for row in before["per_device"]
                for o in row["owners"]
                if o["kind"] == "view"
                and not o.get("active_leases", 0)
                and o["owner_id"] not in pinned
                and _view_key(o, self.metadata) in retireable
            ]
            if owner_ids:
                release = self.release(
                    owner_ids, release_idle=False, release_workspaces=False
                )
            # Ordinary requests still use the original three-argument query.
            if logical is None:
                result = super().query(graph_id, algorithm, parameters)
            else:
                result = super().query(graph_id, algorithm, parameters, logical=logical)
            # The controller has already merged or rechecked all release receipts under this lock.
            resource = result.backend_metrics.get("resource_management", {})
            after = resource.get("after_retention")
            left = _dynamic_totals(before)
            right = _dynamic_totals(after) if after else {}
            initial = resource.get("before_retention")
            observed = (
                _dynamic_totals(initial) if initial and initial is not after else {}
            )
            if right.keys() != left.keys() or any(
                not (left[d].keys() | observed.get(d, {}).keys()) <= right[d].keys()
                for d in left
            ):
                right = _dynamic_totals(self.resource_inventory())
            delta = {
                d: {
                    k: right[d].get(k, 0) - left.get(d, {}).get(k, 0)
                    for k in right[d]
                    if k
                    not in (
                        "abi_version",
                        "host_mirror_live_bytes",
                        "host_mirror_shared_bytes",
                        "transfer_cache_limit",
                        "transfer_cache_bytes",
                        "peak_packet_device_bytes",
                        "rank_sum_peak_packet_device_bytes",
                        "shared_device_cache_budget_bytes",
                    )
                }
                for d in right
            }
            result.backend_metrics["native_dynamic_patch"] = dict(
                route=self.route,
                retirement_policy=self.retirement_policy,
                snapshot_lineage=lineage,
                per_device_delta=delta,
                after_counters=right,
                release=release,
                scope=(
                    "Actual native contiguous weight arrays; full WPR and SSSP kernels."
                    " Source strengths recomputed in original row order for changed"
                    " rows or during full preparation. No cross-device shared"
                    " allocation or shared-indirect execution."
                ),
                host_diff_scope=(
                    "Compare until the dense threshold is crossed unless a native SSSP"
                    " or PageRank packet matches the exact base. All work is charged"
                    " inside the query."
                ),
                device_patch_scope=(
                    "Sparse CUDA scatter and actual H2D/D2D bytes; retained inventory"
                    " excludes transient packet allocation"
                ),
                snapshot_scope=(
                    "Old host snapshots remain readable; unrelated graph families use"
                    " the ordinary retention budget; released same-family GPU views may"
                    " require rebuilding"
                ),
            )
            return replace(result, seconds=perf_counter() - begin)

    def close(self):
        with self._registry_write():
            if self.closed:
                return
            try:
                self.closed_host_registry = self._registered_host_payload()
            finally:
                try:
                    super().close()
                finally:
                    if self.closed:
                        self._restore_environment()
                        for store in (
                            self._snapshot_lineage,
                            self._retained_snapshots,
                            self._retired_names,
                            self._retired_ids,
                        ):
                            store.clear()
