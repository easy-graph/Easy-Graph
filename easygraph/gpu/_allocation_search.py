"""Exact native allocation retention for small per-device inventories.

A bit represents a removable owner, including an independent workspace.
Each allocation is released by every superset of its non-catalog holders.
Optimize estimated history loss at one completed request boundary.
"""

import numpy as np


OWNER_LIMIT = 12


def cover(controller, model, deficit):
    """Return a winning closure, an empty infeasible result, or None over the limit."""
    legal = {}
    for key, owner in model.owners.items():
        if owner["kind"] == "catalog":
            continue
        closure = model.closure((key,))
        if closure is not None:
            legal[key] = closure
            if len(legal) > OWNER_LIMIT:
                return None

    if not legal:
        return ()

    # Every member of a legal closure is also individually removable.
    keys = sorted(legal)
    bits = {k: 1 << i for i, k in enumerate(keys)}
    size = 1 << len(keys)
    # Small sets benefit from the scalar loop. A vector transform operates
    # on all subset scores at once for the larger inventories.
    if len(keys) >= 8:
        footprint = sum(a["bytes"] for a in model.row["allocations"])
        if deficit > footprint:
            return ()
        table = np.zeros((3, size), dtype=np.int64 if footprint < 1 << 63 else object)
        capacity = table[0]
    else:
        table = None
        capacity = [0] * size
    for block in model.row["allocations"]:
        holders = 0
        for k in block["owners"]:
            if model.owners[k]["kind"] == "catalog":
                continue
            if k not in bits:
                break
            holders |= bits[k]
        else:
            capacity[holders] += block["bytes"]
    if table is not None:
        return _wide(controller, model, legal, keys, bits, deficit, table)

    # Subset zeta transform. A block is credited once, irrespective of
    # how many of its holders are part of the selected action.
    for bit in bits.values():
        for start in range(bit, size, bit * 2):
            for mask in range(start, start + bit):
                capacity[mask] += capacity[mask - bit]
    if capacity[-1] < deficit:
        return ()

    dependencies = []
    tokens = {}
    cost = []
    demand_bits = []
    for k in keys:
        dependencies.append(sum(bits[x] for x in legal[k]))
        # This policy uses unboosted history. A given request always has
        # the same cost, even if several components match it.
        entry = controller._history_contribution(model.owners[k])
        model.history_matches[k] = entry
        hits, missing, boost = entry
        terms = hits if hits else [(missing, boost)]
        affected = 0
        for signature, value in terms:
            if signature not in tokens:
                tokens[signature] = 1 << len(cost)
                cost.append(value)
            affected |= tokens[signature]
        demand_bits.append(affected)

    required = [0] * size
    signatures = [0] * size
    recency = [0] * size
    weights = {0: 0.0}
    winner = None
    answer = 0
    feasible = 0
    for mask in range(1, size):
        prior = mask & (mask - 1)
        i = (mask ^ prior).bit_length() - 1
        required[mask] = required[prior] | dependencies[i]
        signatures[mask] = signatures[prior] | demand_bits[i]
        recency[mask] = max(recency[prior], controller.last_use.get(keys[i], 0))
        if required[mask] != mask or capacity[mask] < deficit:
            continue
        feasible += 1
        selected = signatures[mask]
        if selected not in weights:
            value = 0.0
            rest = selected
            while rest:
                bit = rest & -rest
                value += cost[bit.bit_length() - 1]
                rest ^= bit
            weights[selected] = value
        rank = (weights[selected], recency[mask], capacity[mask], mask)
        if winner is None or rank < winner:
            winner = rank
            answer = mask
    if winner is None:
        raise RuntimeError("Inconsistent legal release bound")
    return (
        [k for k in keys if bits[k] & answer],
        winner[0],
        winner[2],
        size - 1,
        feasible,
    )


def _wide(controller, model, legal, keys, bits, deficit, table):
    size = table.shape[1]
    capacity, invalid, saved = table
    touches = {}
    weights = {}
    for k in keys:
        # A parent contributes one violation unless we release every child.
        if len(legal[k]) > 1:
            invalid[bits[k]] += 1
            invalid[sum(bits[x] for x in legal[k])] -= 1
        entry = controller._history_contribution(model.owners[k])
        model.history_matches[k] = entry
        hits, missing, boost = entry
        for signature, value in hits or [(missing, boost)]:
            # This policy uses integral counts with no refault bonus.
            touches[signature] = touches.get(signature, 0) | bits[k]
            weights[signature] = int(value)

    # A signature survives when all its matching holders remain. The sum
    # over the complement credits each unaffected request exactly once.
    for sig, mask in touches.items():
        saved[mask] += weights[sig]

    # Fold all three tables from exact membership into subset sums.
    width = 1
    while width < size:
        parts = table.reshape(-1, 2, width)
        parts[:, 1, :] += parts[:, 0, :]
        width *= 2

    if capacity[-1] < deficit:
        return ()
    valid = (capacity >= deficit) & (invalid == 0)
    valid[0] = False
    feasible = np.flatnonzero(valid)
    amounts = saved[::-1][feasible]
    max_saved = amounts.max()
    shortlist = feasible[amounts == max_saved]
    # Minimize the newest affected timestamp. Remove ties in a batch,
    # or stop if all remaining choices touch at least one owner of this age.
    if len(shortlist) > 1:
        by_time = {}
        for i, k in enumerate(keys):
            t = controller.last_use.get(k, 0)
            by_time[t] = by_time.get(t, 0) | (1 << i)
        for t in sorted(by_time, reverse=True):
            earlier = shortlist[(shortlist & by_time[t]) == 0]
            if not len(earlier):
                break
            shortlist = earlier
            if len(shortlist) == 1:
                break
    # Masks remain in ascending order, so argmin resolves final ties by ID.
    winner = int(shortlist[capacity[shortlist].argmin()])
    return (
        [k for k in keys if bits[k] & winner],
        float(saved[-1] - max_saved),
        int(capacity[winner]),
        size - 1,
        len(feasible),
    )
