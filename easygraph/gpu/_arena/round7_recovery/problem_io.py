"""Portable, CPU-only reconstruction of a captured physical recovery problem.

Packet callbacks are frozen over the complete (at most 128) eligible menu.
Relocation is reconstructed from the actual physical slot offsets/capacities,
using the R6 growth rule. A capture is diagnostic and never timed as service.
"""
from dataclasses import asdict
from itertools import combinations

from easygraph.gpu._arena.round6_recovery.planner_v2 import Component
from easygraph.gpu._arena.round6_recovery.planner_v2 import CostModel
from easygraph.gpu._arena.round6_recovery.planner_v2 import Problem
from easygraph.gpu._arena.round6_recovery.planner_v2 import Query
from easygraph.gpu._arena.round6_recovery.planner_v2 import arena_relocation


def encode(problem, arena_slots, **metadata):
    names = tuple(sorted(problem.eligible_names))
    packet = []
    for size in range(len(names) + 1):
        for selected in combinations(names, size):
            value = (
                0
                if not selected or problem.packet_bytes is None
                else problem.packet_bytes(frozenset(selected))
            )
            packet.append(dict(selected=list(selected), payload_bytes=int(value)))
    record = dict(
        schema="recovery_problem_v1",
        metadata=metadata,
        components=[asdict(c) for c in problem.components],
        queries=[asdict(q) for q in problem.queries],
        resident_names=sorted(problem.resident_names),
        eligible_names=sorted(problem.eligible_names),
        stale_names=sorted(
            problem.eligible_names
            if problem.stale_names is None
            else problem.stale_names
        ),
        budget_bytes=problem.budget_bytes,
        fixed_bytes=problem.fixed_bytes,
        packet_alignment=problem.packet_alignment,
        cost_model=None if problem.cost_model is None else asdict(problem.cost_model),
        packet_table=packet,
        physical_slots=arena_slots,
    )
    restored = decode(record)
    for row in packet:
        selected = frozenset(row["selected"])
        assert restored.packet_bytes(selected) == row["payload_bytes"]
        # Every subset of current residents would be exponential in graph count.
        # Exact validation for actual evaluated retained sets is done by caller.
        assert restored.growth_d2d_bytes(
            selected, problem.resident_names
        ) == problem.growth_d2d_bytes(selected, problem.resident_names)
    return record


def decode(record):
    if record["schema"] != "recovery_problem_v1":
        raise ValueError("Unknown problem schema")
    components = tuple(Component(**c) for c in record["components"])
    table = {
        frozenset(p["selected"]): p["payload_bytes"] for p in record["packet_table"]
    }
    slots = record["physical_slots"]
    fixed = record["fixed_bytes"]

    def packet(selected):
        return table[frozenset(selected)]

    layout = ((aid, slot["offset"], slot["capacity"]) for aid, slot in slots.items())
    relocation = arena_relocation(
        components,
        layout,
        fixed,
        record["budget_bytes"],
        packet,
        record["packet_alignment"],
    )
    return Problem(
        components,
        frozenset(record["resident_names"]),
        frozenset(record["eligible_names"]),
        tuple(
            Query(tuple(q["required"]), q["transient_bytes"], q["label"])
            for q in record["queries"]
        ),
        record["budget_bytes"],
        fixed_bytes=fixed,
        packet_bytes=packet,
        packet_alignment=record["packet_alignment"],
        cost_model=None
        if record["cost_model"] is None
        else CostModel(**record["cost_model"]),
        stale_names=frozenset(record["stale_names"]),
        growth_d2d_bytes=relocation,
    )
