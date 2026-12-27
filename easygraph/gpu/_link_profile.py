"""Opt-in exchange of completed transfer measurements between local processes."""

import hashlib
import json
import math
import os

from pathlib import Path
from tempfile import NamedTemporaryFile
from time import time

from ._offline import _rate


_FORMAT = "easygraph-links/1"
_MAX_BYTES = 1 << 20


def _token(key):
    # Do not put UUIDs, PCI addresses or CPU masks in the exchange file.
    return hashlib.sha256(json.dumps(key, separators=(",", ":")).encode()).hexdigest()


def validate_probe(size, repeats):
    if (
        type(size) is not int
        or not 1024 <= size <= 64 << 20
        or type(repeats) is not int
        or not 1 <= repeats <= 100
    ):
        raise ValueError(
            "Use 1 KiB to 64 MiB per transfer and 1 to 100 timed repetitions"
        )


def save(path, host, pairs, size, repeats):
    data = {
        "format": _FORMAT,
        "measured_at": time(),
        "bytes": size,
        "repeats": repeats,
        "host": {_token(k): v for k, v in host.items()},
        "pairs": {_token(k): v for k, v in pairs.items()},
    }
    payload = json.dumps(data, indent=2, allow_nan=False).encode() + b"\n"
    if len(payload) > _MAX_BYTES:
        raise ValueError("Transfer profile exceeds 1 MiB")
    path = Path(path)
    # Keep a previous valid measurement intact on a failed write.
    with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        try:
            temp.write(payload)
            temp.close()
            os.replace(temp.name, path)
        finally:
            if os.path.exists(temp.name):
                os.unlink(temp.name)


def _valid_rate(value):
    # Snapshots allow missing measurements. A profile entry must have a rate.
    try:
        return _rate(value) is not None
    except ValueError:
        return False


def read(path, max_age):
    if type(max_age) not in (int, float) or not 0 < max_age < math.inf:
        raise ValueError("max_age must be a positive number of seconds")
    with open(path, "rb") as stream:
        payload = stream.read(_MAX_BYTES + 1)
    if len(payload) > _MAX_BYTES:
        raise ValueError("Transfer profile exceeds 1 MiB")
    try:
        data = json.loads(payload)
    except (ValueError, RecursionError) as exc:
        raise ValueError("Invalid transfer profile JSON") from exc
    if not isinstance(data, dict) or data.get("format") != _FORMAT:
        raise ValueError("Expected an EasyGraph link profile")
    created = data.get("measured_at")
    now = time()
    if (
        type(created) not in (int, float)
        or not 0 < created <= now
        or now - created > max_age
    ):
        raise ValueError(
            "Expired or invalid transfer profile timestamp. Benchmark again."
        )
    host, pairs = data.get("host"), data.get("pairs")
    if not (
        isinstance(host, dict)
        and isinstance(pairs, dict)
        and all(
            isinstance(x, list) and len(x) == 2 and all(map(_valid_rate, x))
            for x in host.values()
        )
        and all(map(_valid_rate, pairs.values()))
    ):
        raise ValueError("Invalid transfer rates")
    validate_probe(data.get("bytes"), data.get("repeats"))
    return host, pairs


def select(path, max_age, host_keys, pair_keys):
    hosts, pairs = read(path, max_age)

    def matches(keys, table):
        return {k: table[_token(k)] for k in keys if _token(k) in table}

    host, pair = matches(host_keys, hosts), matches(pair_keys, pairs)
    if not host and not pair:
        raise ValueError(
            "No matching GPUs, topology, driver and CPU affinity. Benchmark again."
        )
    return host, pair
