"""Per-device graph input budgets, independent of free memory and query order."""

import json

from collections.abc import Mapping
from fractions import Fraction
from numbers import Integral
from numbers import Real
from pathlib import Path


def _device_bytes(value):
    if isinstance(value, Mapping):
        return dict(value)
    # Each input is one logical graph. Count one complete input projection
    # per graph, never every representation and version prepared later.
    from ._memory import PreparedInput

    document = (
        value.document
        if type(value) is PreparedInput
        else json.loads(Path(value).read_bytes())
    )
    totals = {}
    for part in document["partitions"]:
        device = part["device_id"]
        size = 0
        for key, spec in part["files"].items():
            # Labels and the importer's ownership maps are host metadata.
            if key in ("offsets", "indices", "weights"):
                amount = spec["byte_size"]
                if type(amount) is not int or amount < 0:
                    raise ValueError("Invalid input byte count")
                size += amount
        totals[device] = totals.get(device, 0) + size
    return totals


def _fraction(beta):
    if isinstance(beta, bool) or not isinstance(beta, Real) or not 0 <= beta <= 1:
        raise ValueError("beta must be a number in [0, 1]")
    return Fraction(str(beta))


def retention_budgets(inputs, beta=0.25):
    """Interpolate between the largest graph and all graphs on each device.

    Pass one partition manifest per logical graph, or measured footprint
    mappings such as {"G": {0: 300, 1: 200}, "H": {0: 100, 1: 400}}.
    Manifests count stored CSR offsets, indices and optional weights in bytes.
    For a different memory representation pass measured byte counts instead.
    Budgets cover retained views, workspaces and the catalog after each query.
    They do not cap transient allocations or process VRAM. Fractional bytes
    round down. This helper never opens CUDA or loads graph payloads.
    """
    fraction = _fraction(beta)
    if not isinstance(inputs, Mapping) or not inputs:
        raise ValueError("Provide one footprint or manifest per logical graph")
    rows = []
    for value in inputs.values():
        amounts = _device_bytes(value)
        if not amounts or any(
            isinstance(x, bool) or not isinstance(x, Integral) or x < 0
            for pair in amounts.items()
            for x in pair
        ):
            raise ValueError(
                "Device IDs and input byte counts must be nonnegative integers"
            )
        if rows and amounts.keys() != rows[0].keys():
            raise ValueError("Each input must describe the same devices")
        rows.append({int(d): int(n) for d, n in amounts.items()})
    budgets = {}
    for device in sorted(rows[0]):
        sizes = [row[device] for row in rows]
        largest = max(sizes)
        if largest == 0:
            raise ValueError(
                "At least one positive input footprint is required per device"
            )
        budgets[device] = largest + int(fraction * (sum(sizes) - largest))
    return budgets


def native_options(manifests, options):
    """Resolve a fresh options dictionary before allocating the native runtime."""
    options = dict(options)
    inputs = options.pop("budget_inputs", None)
    beta = options.pop("beta", None)
    if inputs is not None and beta is None:
        raise ValueError("budget_inputs requires beta")
    if beta is not None:
        if options.get("budgets") is not None:
            raise ValueError("Specify either beta or explicit budgets")
        options["budgets"] = retention_budgets(
            manifests if inputs is None else inputs, beta
        )
    if options.get("budgets") is not None and "retention" not in options:
        options.setdefault("policy", "closure")
    return options
