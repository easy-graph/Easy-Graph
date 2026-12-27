"""Pack and expand retained graph slots at a synchronized request boundary."""
from itertools import chain

import cupy as cp

from easygraph.gpu._arena.gpu_runtime import Arena
from easygraph.gpu._arena.gpu_runtime import Slot


def growth_bytes(arena, shapes):
    return sum(
        max(0, Arena.capacity(shape, dtype) - arena.slots[key].capacity)
        for key, (shape, dtype) in shapes.items()
    )


def grow_many(arena, shapes, reserve_bytes=0):
    needed = growth_bytes(arena, shapes)
    if arena.live + needed + reserve_bytes > arena.budget:
        raise MemoryError("Retained state growth and transfer log exceed arena budget")

    def view(shape, dtype, offset):
        return cp.ndarray(
            shape,
            dtype=dtype,
            memptr=cp.cuda.memory.MemoryPointer(arena.memory, offset),
        )

    if not needed and (not reserve_bytes or arena.largest_free() >= reserve_bytes):
        views = []
        for key, (shape, dtype) in shapes.items():
            slot = arena.slots[key]
            if (slot.array.shape, slot.array.dtype) != (shape, dtype):
                views.append((slot, view(shape, dtype, slot.offset)))
        for slot, array in views:
            slot.array = array
        return dict(
            growth_capacity_bytes=0, packed_growth_d2d_bytes=0, compaction_d2d_bytes=0
        )

    # Prepare both passes and every final view before overwriting any live data.
    scratch = arena.slots["@native_bfs_output"]
    slots = arena.slots.copy()
    packed = cursor = max(
        slot.offset + slot.capacity
        for key, slot in slots.items()
        if str(key).startswith("@")
    )
    compact = []
    expand = []
    affected = set()
    for key, slot in sorted(arena.slots.items(), key=lambda pair: pair[1].offset):
        if str(key).startswith("@"):
            continue
        if slot.offset < packed:
            raise ValueError("Overlapping arena slots or non-prefix workspace")
        shape, dtype = shapes.get(key, (slot.array.shape, slot.array.dtype))
        capacity = (
            max(slot.capacity, Arena.capacity(shape, dtype))
            if key in shapes
            else slot.capacity
        )
        if slot.offset != packed:
            compact.append((slot.offset, packed, slot.capacity))
        if cursor != packed:
            expand.append((packed, cursor, slot.capacity))
        if slot.offset != packed or cursor != packed:
            affected.add(key)
        if (
            slot.offset != cursor
            or capacity != slot.capacity
            or (slot.array.shape, slot.array.dtype) != (shape, dtype)
        ):
            slots[key] = Slot(cursor, capacity, view(shape, dtype, cursor))
        packed += slot.capacity
        cursor += capacity
    if cursor != arena.live + needed:
        raise ValueError("Arena slot capacities disagree with live bytes")
    free = [(cursor, arena.budget - cursor)] if cursor < arena.budget else []
    peak = max(arena.peak, cursor)
    compacted = 2 * sum(size for _, _, size in compact)
    moved = 2 * sum(size for _, _, size in expand)
    stream = cp.cuda.get_current_stream().ptr
    cp.cuda.runtime.deviceSynchronize()
    try:
        # Stage overlapping copies, moving left from the front and right from the back.
        for source, target, size in chain(compact, reversed(expand)):
            for offset in range(0, size, scratch.capacity):
                count = min(scratch.capacity, size - offset)
                start = offset if target < source else size - offset - count
                cp.cuda.runtime.memcpyAsync(
                    scratch.array.data.ptr,
                    arena.memory.ptr + source + start,
                    count,
                    3,
                    stream,
                )
                cp.cuda.runtime.memcpyAsync(
                    arena.memory.ptr + target + start,
                    scratch.array.data.ptr,
                    count,
                    3,
                    stream,
                )
        cp.cuda.runtime.deviceSynchronize()
    except BaseException:
        # Old extents still own the bytes, but copies may have damaged other
        # graphs. The session must drop all their affected owners before reuse.
        arena._failed_moves.update(affected)
        cp.cuda.runtime.deviceSynchronize()
        raise
    arena.slots, arena.live, arena.peak, arena.free = slots, cursor, peak, free
    if compacted:
        arena.compactions += 1
        arena.compaction_bytes += compacted
    return dict(
        growth_capacity_bytes=needed,
        packed_growth_d2d_bytes=moved,
        compaction_d2d_bytes=compacted,
    )
