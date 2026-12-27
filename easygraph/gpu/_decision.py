"""Public, bounded fields for one placement decision.

Keep labels, paths, tuning keys and free-form messages out of the live view.
Cost and elapsed time are different units. Only compare like with like.
"""

import math


_BASES = ("model", "tune", "history", "trial", "workflow", "reuse")
_ROUTES = (
    "local",
    "host staging",
    "PCIe peer",
    "cross-bridge peer",
    "NVLink",
    "NVSwitch",
)
_NUMERIC = (
    "plan_options",
    "plan_memory_bytes",
    "plan_link_mbs",
    "plan_median_us",
    "plan_other_gpus",
    "plan_ratio_permille",
)


def clean(item):
    out = {}
    for key, choices in (
        ("plan_basis", _BASES),
        ("plan_path", _ROUTES),
        ("plan_other_path", _ROUTES),
    ):
        value = item.get(key)
        if type(value) is str and value in choices:
            out[key] = value
    for key in _NUMERIC:
        value = item.get(key)
        if type(value) is int and 0 <= value < 1 << 63:
            out[key] = value
    for key in ("plan_exchange_permille", "plan_other_exchange_permille"):
        value = item.get(key)
        if type(value) is int and 0 <= value <= 1000:
            out[key] = value
    return out


def _compare(info, best, other, width):
    if other > 0 and best >= 0 and math.isfinite(best) and math.isfinite(other):
        ratio = 1000 * best / other
        if math.isfinite(ratio):
            info.update(plan_other_gpus=width, plan_ratio_permille=round(ratio))


def recent(timings, selected):
    info = dict(plan_basis="history", plan_median_us=round(timings[selected] * 1e6))
    # This pair is the one the session tried on real requests.
    for ids, value in timings.items():
        if len(ids) != len(selected):
            _compare(info, timings[selected], value, len(ids))
            break
    return clean(info)


def summarize(plan):
    """Describe the actual winner after applying the width preference."""
    chosen = next((c for c in plan.candidates if c.devices == plan.devices), None)
    if chosen is None:
        return {}
    timed = chosen.measured_ms is not None
    info = dict(
        plan_basis="tune" if timed else "model",
        plan_options=len(plan.candidates),
        plan_path=chosen.path,
        plan_memory_bytes=int(chosen.memory_per_device),
    )
    if chosen.transfer_gbs is not None:
        info.update(plan_link_mbs=round(chosen.transfer_gbs * 1000))
    if timed:
        info.update(plan_median_us=round(chosen.measured_ms * 1000))
    value = (lambda c: c.measured_ms) if timed else (lambda c: c.score)
    other = min(
        (
            c
            for c in plan.candidates
            if len(c.devices) != len(chosen.devices)
            and (c.measured_ms is not None) == timed
        ),
        key=value,
        default=None,
    )
    if other is not None:
        _compare(info, value(chosen), value(other), len(other.devices))
        if "plan_other_gpus" in info:
            info.update(plan_other_path=other.path)
            if not timed and chosen.score > 0 and other.score > 0:
                info["plan_exchange_permille"] = round(
                    1000 * chosen.exchange_score / chosen.score
                )
                info["plan_other_exchange_permille"] = round(
                    1000 * other.exchange_score / other.score
                )
    return clean(info)
