"""One bounded pass over immutable FP64 bytes for identity and value checks.

This is not a trusted-admission cache. Every call hashes the complete payload;
error reporting remains with the caller so byte-identity failures take priority.
The native importer still owns and structurally validates its later read; the
existing immutable-file contract remains. Structural import is not a second SHA.
"""

import hashlib

from pathlib import Path

import numpy as np


# Keep the previous validation's 2**18-element chunk boundary and error order.
_WEIGHT_CHUNK_BYTES = (1 << 18) * 8


def stored_bytes(name, spec):
    """Return file size, keeping the decoded byte_size for host budgets."""
    if "storage_dtype" not in spec:
        return spec["byte_size"]
    if (
        name != "weights"
        or spec["dtype"] != "float64"
        or spec["storage_dtype"] != "uint8"
    ):
        raise ValueError("Unsupported partition column encoding")
    return spec["count"]


def scan_weight_payload(path, *, certify=False, packed=False):
    digest = hashlib.sha256()
    error = None
    maximum = 0
    count = 0
    with Path(path).open("rb") as stream:
        chunk = _WEIGHT_CHUNK_BYTES // 8 if packed else _WEIGHT_CHUNK_BYTES
        for payload in iter(lambda: stream.read(chunk), b""):
            if packed:
                block = np.frombuffer(payload, dtype="u1")
                digest.update(block.astype("<f8"))
                if certify:
                    maximum = max(maximum, int(block.max(initial=0)))
                    count += len(block)
                continue
            digest.update(payload)
            if error is not None:
                continue
            if len(payload) % 8:
                # A changed/truncated file must fail identity before a value
                # interpretation is attempted. Normal admitted sizes are / 8.
                error = "Snapshot payload identity mismatch"
                continue
            block = np.frombuffer(payload, dtype="<f8")
            if not np.all(np.isfinite(block)) or np.any(block < 0):
                error = "Weights must be finite nonnegative f64"
                continue
            if certify:
                if np.any(block > 255) or np.any(block != np.floor(block)):
                    error = (
                        "Static compact SSSP requires exact integer weights in [0,255]"
                    )
                    continue
                maximum = max(maximum, int(block.max(initial=0)))
                count += len(block)
    return digest.hexdigest(), error, maximum, count


def rewrite_weights(original, destination, spec, edits):
    """Apply absolute updates in bounded blocks. Preserve exact byte files."""
    import math

    packed = spec.get("storage_dtype") == "uint8"
    keep = packed and all(
        0 <= value <= 255 and value.is_integer() and math.copysign(1.0, value) > 0
        for _, value in edits
    )
    # stage_weights already validated distinct positions and nonnegative
    # finite Python floats. No allocation scales with untouched positions.
    edits.sort(key=lambda item: item[0])
    offset = 0
    digest, prior = hashlib.sha256(), hashlib.sha256()
    block_size = _WEIGHT_CHUNK_BYTES // 8
    with Path(original).open("rb") as source, Path(destination).open("xb") as out:
        for start in range(0, spec["count"], block_size):
            length = min(block_size, spec["count"] - start)
            chunk = np.fromfile(source, dtype="u1" if packed else "<f8", count=length)
            if len(chunk) != length:
                raise ValueError("Snapshot payload identity mismatch")
            values = chunk.astype("<f8") if packed else chunk
            prior.update(values)
            while offset < len(edits) and edits[offset][0] < start + length:
                pos, value = edits[offset]
                values[pos - start] = value
                if keep:
                    chunk[pos - start] = int(value)
                offset += 1
            digest.update(values)
            out.write(memoryview(chunk if keep else values))
        if (
            source.read(1)
            or offset != len(edits)
            or prior.hexdigest() != spec["sha256"]
        ):
            raise ValueError("Snapshot payload identity mismatch")
        written = out.tell()
    spec["sha256"] = digest.hexdigest()
    if not keep:
        spec.pop("storage_dtype", None)
    return written
