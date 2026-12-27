"""R8 shared descriptors and aligned maintenance packets."""
from dataclasses import dataclass

import numpy as np

from easygraph.gpu._arena.round8_host.host_authority import IndexCache


def locate(layout, src, dst):
    """Use the same sparse lookup policy without retaining an index."""
    return IndexCache(0).locate(layout, src, dst)


@dataclass
class Packet:
    data: np.ndarray
    fields: dict
    arrays: dict

    @property
    def nbytes(self):
        return self.data.nbytes


def insertion_description(layout, src, dst, index=None):
    """Before[i] old entries precede inserted item i in new sorted CSR order."""
    order = np.lexsort((dst, src))
    src = src[order]
    dst = dst[order]
    before, present = (
        index.locate(layout, src, dst)
        if index is not None
        else locate(layout, src, dst)
    )
    if present.any():
        raise ValueError("Insertion descriptor includes an existing edge")
    return dict(
        before=np.ascontiguousarray(before, np.int32),
        values=np.ascontiguousarray(dst, np.int32),
        rows=np.ascontiguousarray(src, np.int32),
    )


def make_packet(old_out, old_in, state, delta, kinds, *, index=None, certificate=None):
    arrays = {}
    new = delta.new
    has_insertions = bool(np.any(new))
    for direction, layout, src, dst in (
        ("out", old_out, delta.src, delta.dst),
        ("in", old_in, delta.dst, delta.src),
    ):
        relevant = (
            {"out_row", "out_col"} if direction == "out" else {"row", "col", "weight"}
        )
        if has_insertions and any(kind in relevant for kind, attr in kinds):
            desc = (
                (
                    certificate.out_description
                    if direction == "out"
                    else certificate.in_description
                )
                if certificate is not None
                else insertion_description(layout, src[new], dst[new], index=index)
            )
            for name, value in desc.items():
                arrays[direction + "_" + name] = value
    for kind, direction, src, dst in (
        ("weight", "incoming", delta.dst, delta.src),
        ("out_weight", "outgoing", delta.src, delta.dst),
    ):
        if (kind, "message_count") not in kinds or not len(delta.ids):
            continue
        positions = getattr(certificate, direction + "_positions", None)
        if positions is None:
            lookup = index.locate if index is not None else locate
            positions, present = lookup(getattr(state, direction), src, dst)
            if not present.all():
                raise AssertionError("Updated weights missing from new layout")
        arrays[kind + "_positions"] = positions
    if "weight_positions" in arrays or "out_weight_positions" in arrays:
        arrays["weight_values"] = delta.values
    for attr, name, value in (
        (None, "degree", state.degree),
        ("message_count", "sum", state.sums),
    ):
        if (
            ("source_sum", attr) in kinds
            and (attr is not None or has_insertions)
            and len(delta.changed_rows)
        ):
            arrays[name + "_positions"] = np.ascontiguousarray(
                delta.changed_rows, np.int32
            )
            arrays[name + "_values"] = np.ascontiguousarray(
                value[delta.changed_rows], np.float64
            )
    fields = {}
    size = 0
    for name, value in arrays.items():
        size = (size + 7) // 8 * 8
        value = np.ascontiguousarray(value)
        arrays[name] = value
        fields[name] = dict(offset=size, shape=value.shape, dtype=value.dtype.str)
        size += value.nbytes
    data = np.zeros(size, np.uint8)
    for name, value in arrays.items():
        offset = fields[name]["offset"]
        data[offset : offset + value.nbytes] = value.view(np.uint8)
    return Packet(data, fields, arrays)


def advance_cpu(old, description):
    """Independent executable definition used to qualify insertion descriptors."""
    before = description["before"]
    m = len(old)
    target = np.arange(m) + np.searchsorted(before, np.arange(m), side="right")
    out = np.empty(m + len(before), old.dtype)
    out[target] = old
    out[before + np.arange(len(before))] = description["values"]
    return out, target
