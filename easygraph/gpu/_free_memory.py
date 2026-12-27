"""Release idle cached GPU allocations without dropping host graph versions."""

from ._bridge import _snapshot_key
from ._controller import predict_release
from ._receipts import merge_release_receipt


def _view_key(owner, metadata, *, targets=()):
    graph = owner.get("graph_id")
    if owner.get("generation") is not None:
        return graph, int(owner["generation"])
    # A legacy owner without a generation is safe only for an unambiguous ID.
    versions = {_snapshot_key(m) for m in metadata.values() if m["id"] == graph}
    if len(versions) > 1 and not versions.isdisjoint(targets):
        raise RuntimeError("Native view lacks the requested snapshot generation")
    return versions.pop() if len(versions) == 1 else None


def _resident_ids(inventory):
    return {
        (row["device_id"], item["allocation_id"], item.get("allocation_generation"))
        for row in inventory.get("per_device", ())
        for item in row["allocations"]
    }


class InputStorage:
    """Partition current view storage by residency at the previous query.

    Allocation identity survives renaming a view or patching weights. A
    reused allocation need not hold the same values. Only a fresh physical
    allocation counts as new. Device traffic is measured separately.
    """

    def __init__(self, inventory):
        # The sole runtime owner registers and drops snapshots in this same dict.
        from ._bridge import _native_runtime_owner

        self._metadata = getattr(_native_runtime_owner, "metadata", {})
        self._previous = _resident_ids(inventory)

    def released(self, inventory):
        # Older workers may reuse a freed address without a generation tag.
        devices = {row["device_id"] for row in inventory["per_device"]}
        live = _resident_ids(inventory)
        self._previous = {
            key for key in self._previous if key[0] not in devices or key in live
        }

    def record(self, resource, meta, algorithm):
        before = resource.get("before_retention")
        after = resource.get("after_retention")
        if not before or not after:
            # An on-demand static inventory has no reliable query boundary.
            return
        snapshot = _snapshot_key(meta)
        new = reused = 0
        for row in before["per_device"]:
            views = {
                owner["owner_id"]
                for owner in row["owners"]
                if owner["kind"] == "view"
                and owner.get("algorithm") == algorithm
                and owner.get("graph_id") == snapshot[0]
                and _view_key(owner, self._metadata) == snapshot
            }
            for item in row["allocations"]:
                if views.isdisjoint(item["owners"]):
                    continue
                key = (
                    row["device_id"],
                    item["allocation_id"],
                    item.get("allocation_generation"),
                )
                if key in self._previous:
                    reused += int(item["bytes"])
                else:
                    new += int(item["bytes"])
        self._previous = _resident_ids(after)
        resource.update(new_input_bytes=new, reused_input_bytes=reused)


def free_memory(backend, snapshots, dry_run):
    if type(dry_run) is not bool:
        raise TypeError("dry_run must be a boolean")
    if any(not isinstance(name, str) for name in snapshots):
        raise TypeError("Pass snapshot names individually")
    if len(set(snapshots)) != len(snapshots):
        raise ValueError("Duplicate snapshot name")
    if not set(snapshots).issubset(backend.metadata):
        raise ValueError("Unknown live snapshot")
    targets = {_snapshot_key(backend.metadata[name]) for name in snapshots}
    protected = {
        _snapshot_key(backend.metadata[name])
        for name in getattr(backend, "_retained_snapshots", ())
    }
    if protected and (not targets or targets.intersection(protected)):
        raise RuntimeError("Release explicit snapshot retention first")

    # Session holds the request lock from the first inventory through the
    # receipt check. A reader or a protected view blocks the whole request.
    state = backend.resource_inventory()
    requested = []
    records = {}
    predicted = {}
    for row in state["per_device"]:
        device = int(row["device_id"])
        owners = [
            o["owner_id"]
            for o in row["owners"]
            if (
                (
                    o["kind"] == "view"
                    and (
                        not targets
                        or _view_key(o, backend.metadata, targets=targets) in targets
                    )
                )
                or (not targets and o["kind"] == "workspace")
            )
        ]
        plan = predict_release(row, owners)
        if plan is None:
            raise RuntimeError("A reader still holds the requested state")
        requested.extend(owners)
        predicted[device] = set(plan["predicted_allocation_ids"])
        closure = set(plan["closure_owner_ids"])
        referenced = idle = shared = 0
        for allocation in row["allocations"]:
            size = int(allocation["bytes"])
            if closure.intersection(allocation["owners"]):
                referenced += size
                if allocation["allocation_id"] not in predicted[device]:
                    shared += size
            elif allocation["catalog_only_idle"]:
                idle += size
        records[device] = {
            "referenced_bytes": referenced,
            "shared_kept_bytes": shared,
            "already_idle_bytes": idle,
            "reclaimable_bytes": int(plan["predicted_freed_bytes"]),
            "before_bytes": int(row["managed_resident_bytes"]),
        }
    report = {
        key: sum(item[key] for item in records.values())
        for key in next(iter(records.values()))
    }
    report.update(dry_run=dry_run, per_device=records)
    if dry_run:
        return report

    receipt = backend.release(
        requested, release_idle=True, release_workspaces=not targets
    )
    after = merge_release_receipt(state, receipt, backend.devices, backend.devices)
    remaining = {int(d["device_id"]): d for d in after["per_device"]}
    for row in state["per_device"]:
        device = int(row["device_id"])
        new = remaining[device]
        before_ids = {a["allocation_id"] for a in row["allocations"]}
        after_ids = {a["allocation_id"] for a in new["allocations"]}
        delta = row["managed_resident_bytes"] - new["managed_resident_bytes"]
        if (
            before_ids - after_ids != predicted[device]
            or after_ids - before_ids
            or delta != records[device]["reclaimable_bytes"]
        ):
            raise RuntimeError("Released allocations differ from the native inventory")
        records[device].update(
            released_bytes=delta, after_bytes=new["managed_resident_bytes"]
        )
    report.update(
        released_bytes=receipt["released_bytes"], after_bytes=receipt["after_bytes"]
    )
    return report
