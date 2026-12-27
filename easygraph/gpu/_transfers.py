"""Native transfer counters for completed graph operations."""

_TRANSFER_COUNTERS = (
    "initial_rank_h2d_bytes",
    "initial_rank_resident_bytes",
    "rank_sum_weight_full_h2d_bytes",
    "rank_sum_patch_h2d_bytes",
    "rank_sum_cow_d2d_bytes",
    "digest_h2d_bytes",
    "digest_d2h_bytes",
    "digest_reused_bytes",
    "transfer_saved_h2d_bytes",
    "transfer_packed_h2d_bytes",
    "transfer_pair_bytes",
    "transfer_paired_values",
    "transfer_cache_hits",
    "transfer_packed_uploads",
    "transfer_encoded_host_bytes",
)
_DELTA_COUNTERS = (
    "patch_h2d_bytes",
    "weight_full_h2d_bytes",
    "cow_d2d_bytes",
    *_TRANSFER_COUNTERS,
)


def _exchange(operation, devices, metrics):
    """Native graph payloads only, excluding control messages and final output."""
    if len(devices) < 2:
        return {}
    backend = metrics.get("communication_backend")
    if "host_staging_bytes" in metrics and "peer_to_peer_bytes" in metrics:
        # PageRank's scalar reduction can use NCCL independently of the halo.
        if metrics.get("nccl_halo_active"):
            if metrics.get("nccl_halo_remote_logical_bytes") is not None:
                return {
                    "collective_delivery_bytes": int(
                        metrics["nccl_halo_remote_logical_bytes"]
                    )
                }
            return {}
        # No exchange counter is inferred from a scalar collective.
        payload = {}
        staged, peer = metrics["host_staging_bytes"], metrics["peer_to_peer_bytes"]
        if staged is not None and (staged or backend == "host_staging"):
            payload["staged_payload_bytes"] = int(staged)
        if peer is not None and (peer or backend == "peer_to_peer"):
            payload["peer_payload_bytes"] = int(peer)
        return payload
    if backend not in ("host_staging", "peer_to_peer"):
        return {}
    host = backend == "host_staging"
    if metrics.get("payload_transfer_bytes") is not None:
        # BFS and SSSP report payload and control messages separately.
        count = metrics["payload_transfer_bytes"]
    elif operation == "wcc" and metrics.get("physical_transfer_bytes") is not None:
        count = metrics["physical_transfer_bytes"]
    else:
        return {}
    key = "staged_payload_bytes" if host else "peer_payload_bytes"
    payload = {key: int(count)}
    if operation == "wcc" and metrics.get("wire_saved_bytes") is not None:
        payload["wcc_copy_saved_bytes"] = int(metrics["wire_saved_bytes"]) * (
            2 if host else 1
        )
    return payload


def _digest_traffic(metrics):
    """Count SHA input and output once, when a derived column is built."""
    result = {}
    for key in ("digest_h2d_bytes", "digest_d2h_bytes", "digest_reused_bytes"):
        stored = key + "_first_prepare"
        if metrics.get(stored) is not None:
            result[key] = (
                0 if metrics.get("host_view_cache_hit") else int(metrics[stored])
            )
    return result


def _transfer_stats(patch):
    """Sum reported worker deltas, keeping the host gauge separate from traffic."""
    result = {}
    for row in patch["per_device_delta"].values():
        for key in _DELTA_COUNTERS:
            value = row.get(key)
            if value is not None:
                result[key] = result.get(key, 0) + int(value)
    key = "transfer_cache_bytes"
    for row in patch.get("after_counters", {}).values():
        value = row.get(key)
        if value is not None:
            result[key] = result.get(key, 0) + int(value)
    return result
