"""Portable CPU search for the optional 9–16 device placement filters.

Keep the same scalar input contract as the host extension. Only the small
device-index tables are reusable. Prices, topology and eligibility belong
to the current request. The ordinary planner scores every surviving group.
"""

import sys

from functools import lru_cache
from itertools import chain
from itertools import combinations
from math import comb

import numpy as np


@lru_cache(maxsize=48)
def _indices(n, width):
    """Bounded by C(16, 8) = 12,870 rows. No IDs or device data are cached."""
    if not 2 < width < n <= 16:
        raise ValueError("invalid placement dimensions")
    rows = chain.from_iterable(combinations(range(n), width))
    table = np.fromiter(rows, np.uint8, count=comb(n, width) * width)
    table = table.reshape(-1, width)
    table.flags.writeable = False
    return table


def _keep(*columns):
    # Sort cheapest first, including all tie breakers. A later point cannot
    # dominate an earlier point. Remove everything covered by each winner.
    active = [x for x in columns if x.max() != x.min()]
    if not active:
        return [0]
    if len(active) == 1:
        return [active[0].argmin()]
    if active[0].size >= 384:
        # The first minimum wins all exact ties. Every other survivor
        # must improve at least one of the remaining costs.
        i = active[0].argmin()
        keep = active[1] < active[1][i]
        for x in active[2:]:
            keep |= x < x[i]
        keep[i] = True
        rows = np.flatnonzero(keep)
        if len(rows) == 1:
            return rows
        order = rows[np.lexsort(tuple(x[rows] for x in reversed(active)))]
    else:
        order = np.lexsort(tuple(reversed(active)))
    result = []
    while order.size:
        i = order[0]
        result.append(i)
        order = order[1:]
        better = active[1][order] < active[1][i]
        for x in active[2:]:
            better |= x[order] < x[i]
        order = order[better]
    return result


def _masks(groups, *columns, basis=None):
    if basis is None:
        kept = _keep(*columns)
    else:
        # The occupancy model is not monotone across SM counts. Compare
        # only equal bottlenecks, and keep weighted stripes separate.
        kept = []
        for key in np.unique(basis):
            rows = np.flatnonzero(basis == key)
            kept.extend(rows[_keep(*(x[rows] for x in columns))])
    return groups[sorted(kept)].tolist()


def _sum(values, compensated=True):
    total = values[:, 0].copy()
    if not compensated:
        for x in values.T[1:]:
            total += x
        return total
    # Same positive-term compensation as the native merge costs and
    # Python 3.12+ work splitting. A last-bit tie may move a whole row.
    correction = np.zeros_like(total)
    for x in values.T[1:]:
        t = total + x
        correction += np.where(total >= x, (total - t) + x, (x - t) + total)
        total = t
    return total + correction


def _stripes(count, rates, sms):
    width = rates.shape[1]
    live = min(width, count)
    boundaries = np.arange(live + 1, dtype=np.int64) * count // live
    use = (count > width) & (rates[:, 0] >= 1.10 * rates[:, -1]) & (sms.min(axis=1) > 0)
    all_split = use.all()
    if not all_split:
        shares = np.zeros_like(rates, dtype=np.int64)
        shares[:, :live] = np.diff(boundaries)
        if not use.any():
            return shares, use
    selected = rates if all_split else rates[use]
    total = _sum(selected, sys.version_info >= (3, 12))
    sizes = np.maximum(1, (count * selected / total[:, None]).astype(np.int64))
    delta = count - sizes.sum(axis=1)
    for step in (1, -1):
        remaining = step * delta
        for _ in range(max(0, remaining.max())):
            rows = np.flatnonzero(remaining > 0)
            jobs = sizes[rows]
            if step == 1:
                choice = ((jobs + 1) / selected[rows]).argmin(axis=1)
            else:
                delay = np.where(jobs > 1, jobs / selected[rows], -1.0)
                choice = delay.argmax(axis=1)
            sizes[rows, choice] += step
            remaining[rows] -= 1
    if all_split:
        return sizes, use
    shares[use] = sizes
    return shares, use


def _centrality(ids, rows, model):
    # _centrality_model supplies the coefficients for a bitset, independent
    # grid waves or resident rows. No graph-dependent constants live here.
    mode, depth, factor, *rest = model
    waves = (rows + depth - 1) // depth
    if mode == 0:
        return factor * waves * rest[0] * rest[1]
    if mode == 1:
        return waves * factor + rest[0] * (
            rows * rest[1] + np.sqrt(rows.astype(float) * waves) * rest[2]
        )
    slots = np.asarray(rest)[ids]
    rounds = np.maximum(waves, rows / slots)
    work = factor * (0.72 * rounds + 0.28 * np.maximum(1.0, rows / (0.5 * slots)))
    return np.where(rows, work, 0.0)


def _paths(ids, sizes, sms, split, model, delay, extra):
    basis = sms.min(axis=1).astype(np.int64)
    traffic = np.zeros(len(ids))
    if model is None or not split.any():
        return basis, traffic
    cards = ids[split].astype(np.int64)
    rows = sizes[split]
    # Price each distinct (row count, SM count, device) only once.
    codes = (rows << 24) | (basis[split, None] << 4) | cards
    keys, index = np.unique(codes.ravel(), return_inverse=True)
    costs = np.asarray(
        [model(k & 15, k >> 24, (k >> 4) & 0xFFFFF) for k in keys.tolist()]
    )
    index = index.reshape(rows.shape)
    worst = costs.sum(axis=1)[index].argmax(axis=1)
    delay[split], extra[split] = costs[index[np.arange(len(rows)), worst]].T
    basis[split] = -1
    traffic[split] = rows.max(axis=1)
    return basis, traffic


def _reduce(values, op=np.maximum):
    """One bottleneck per subset. Local bit i refers to row i, never GPU i."""
    result = np.empty(1 << len(values), dtype=values.dtype)
    result[0] = values.max() if op is np.minimum else values.min()
    for i, v in enumerate(values):
        end = 1 << i
        op(result[:end], v, out=result[end : 2 * end])
    return result


def _weak(matrix):
    # Adding a participant changes only its incident links. Each previous
    # subset has one new neighbor. The bound is O(2**n) comparisons.
    result = np.full(1 << len(matrix), matrix.max(), dtype=matrix.dtype)
    for i in range(1, len(matrix)):
        end = 1 << i
        incident = _reduce(matrix[i, :i], np.minimum)
        incident[0] = result[0]
        np.minimum(result[:end], incident, out=result[end : 2 * end])
    return result


def _spokes(costs, rates=None, staged=None):
    # Visit every subset containing a root, sharing sums for common prefixes.
    # Prices are positive. Compensate the sum before breaking a tie by rate.
    n = len(costs)
    size = 1 << n
    best = np.full(size, np.inf)
    chosen = np.zeros(size, dtype=np.uint8)
    speed = np.zeros(size)
    host = np.zeros(size, dtype=bool)
    total = np.empty(size // 2)
    correction = np.empty_like(total)
    slowest = np.empty(size // 2, dtype=np.uint8)
    masks = np.arange(size)
    for root, row in enumerate(costs):
        end = 1
        total[0] = correction[0] = 0.0
        slowest[0] = root
        for i, value in enumerate(row):
            if i == root:
                continue
            a, b = slice(end), slice(end, 2 * end)
            prefix = total[a]
            t = total[b]
            np.add(prefix, value, out=t)
            correction[b] = correction[a] + np.where(
                prefix >= value, (prefix - t) + value, (value - t) + prefix
            )
            if rates is not None:
                rate = rates[root]
                slowest[b] = np.where(rate[slowest[a]] <= rate[i], slowest[a], i)
            end *= 2
        price = total + correction
        members = masks.reshape(-1, 2, 1 << root)[:, 1, :].ravel()
        old = best[members]
        use = price < old
        if rates is not None:
            slow = rates[root, slowest]
            use |= (price == old) & (slow > speed[members])
            speed[members[use]] = slow[use]
            host[members[use]] = staged[root, slowest[use]]
        chosen[members[use]] = root
        best[members[use]] = price[use]
    return best, chosen, speed, host


@lru_cache(maxsize=48)
def _groups(n, width):
    result = (1 << _indices(n, width).astype(np.int32)).sum(axis=1)
    result.flags.writeable = False
    return result


def _choices(n, first, last, *columns):
    result = [[] for _ in range(n + 1)]
    for width in range(first, last + 1):
        groups = _groups(n, width)
        result[width] = _masks(groups, *(x[groups] for x in columns))
    return result


def _prefix_cut(
    ids, masks, kind, count, rate, units, useful, model, host, extra, link, other
):
    # At a fixed width every stripe must finish its assigned rows. Even
    # fractional rows with no rounding would take count / sum(rates).
    # Drop a group only when the first real split beats this relaxation
    # and also covers every host, link and slot cost.
    from ._operations import shard_counts

    width = ids.shape[1]
    rates = tuple(rate[:width].tolist())
    split = count > width and rates[0] >= 1.10 * rates[-1] and units[:width].min() > 0
    if kind == 2:
        if split:
            jobs = shard_counts(count, width, rates)
            ref = max((j / count) / s for j, s in zip(jobs, useful))
        else:
            parallel = count / ((count + width - 1) // width)
            ref = 1.0 / max(0.01, useful[:width].min() * parallel)
        possible = _totals(useful)[masks]
        limit = 1.0 / np.maximum(0.01, possible)
    else:
        jobs = shard_counts(count, width, rates if split else None)
        ref = (_centrality(ids[:1], np.asarray([jobs]), model) / useful[:width]).max()
        mode, depth, factor, *rest = model
        if mode == 0:
            work = factor * rest[0] * rest[1] / depth
        elif mode == 1:
            work = factor / depth + rest[0] * (rest[1] + rest[2] / depth**0.5)
        else:
            resident = np.asarray(rest)
            per_row = np.maximum(1.0 / depth, 1.0 / resident)
            work = factor * (0.72 * per_row + 0.56 / resident)
        if np.any(work <= 0):
            return slice(None)
        limit = count / _totals(useful / work)[masks]
    keep = limit <= ref * (1.0 + 1.0e-12)
    if kind == 3:
        if not np.all(other == other[0]):
            keep |= extra <= extra[0] * (1.0 + 1.0e-12)
    else:
        keep |= extra < extra[0]
    keep |= (host < host[0]) | (link < link[0])
    keep[0] = True
    return keep


def _totals(weights):
    result = np.empty(1 << len(weights))
    result[0] = 0.0
    for i, v in enumerate(weights):
        end = 1 << i
        np.add(result[:end], v, out=result[end : 2 * end])
    return result


def _forest(first, last, cards, links, delay, host, extra):
    """Keep the first cheapest star for each set of device thresholds."""
    n = len(cards)
    # Use the native visitation order for ties. Thresholds, roots and
    # neighbors are local to this inventory and follow the same device order.
    pools = {(1 << n) - 1}
    for minimum in (
        (-x[0] for x in cards),
        (x[1] for x in cards),
        (x[2] for x in cards),
    ):
        scores = tuple(minimum)
        levels = {
            sum(1 << i for i, value in enumerate(scores) if value <= bound)
            for bound in set(scores)
        }
        if len(levels) > 1:
            pools = {pool & level for pool in pools for level in levels if pool & level}
    bits = 1 << np.arange(n, dtype=np.int32)
    allowed = (np.asarray(sorted(pools))[:, None] & bits) != 0
    rows, root = np.nonzero(allowed & (allowed.sum(axis=1) >= first)[:, None])
    price = links[root].copy()
    position = np.arange(len(rows))
    price[~allowed[rows]] = np.inf
    price[position, root] = np.inf
    order = np.argsort(price, kind="stable")
    mask = bits[root].copy()
    total = np.zeros(len(rows))
    correction = np.zeros(len(rows))
    result = [[] for _ in range(n + 1)]
    for width in range(2, last + 1):
        neighbor = order[:, width - 2]
        value = price[position, neighbor]
        ok = np.isfinite(value)
        mask |= bits[neighbor]
        # A pool with no remaining neighbor cannot yield larger groups.
        x = np.where(ok, value, 0.0)
        t = total + x
        correction += np.where(total >= x, (total - t) + x, (x - t) + total)
        total = t
        if width >= first:
            ids = mask[ok]
            result[width] = _masks(
                ids, delay[ids], host[ids], extra[ids], (total + correction)[ok]
            )
    return result


def _equivalent(cards):
    # For independent rows equal-capacity neighbors can exchange all
    # their assignments. Keep a prefix of each run, cheapest host first.
    # Do not reorder across runs: the stripe boundaries depend on order.
    duplicate = 0
    order = list(range(len(cards)))
    start = 0
    for end in range(1, len(cards) + 1):
        if end < len(cards) and cards[start][5] == cards[end][5]:
            duplicate |= 1 << end
        else:
            if end > start + 1:
                order[start:end] = sorted(order[start:end], key=lambda i: cards[i][1])
            start = end
    return duplicate, np.asarray(order, dtype=np.int32)


def teams(first, last, kind, cards, links, items, estimates):
    n = len(cards)
    useful, penalty, secondary, rate, units, _ = np.asarray(cards, dtype=float).T
    host = _reduce(penalty)
    extra = _reduce(secondary)
    delay = _reduce(-useful)
    if kind <= 2:
        matrix = np.asarray(links).reshape(n, n)
        if kind == 1:
            return _forest(first, last, cards, matrix, delay, host, extra)
        traffic = -_weak(-matrix)
        if kind == 0:
            return _choices(n, first, last, delay, host, extra, traffic)
    else:
        traffic = np.zeros(1 << n)
    if kind == 3:
        extra = _totals(secondary)
    duplicate, order = _equivalent(cards) if kind >= 3 else (0, None)
    occupancy = _reduce(units, np.minimum) if kind == 5 else None
    result = [[] for _ in range(n + 1)]
    for width in range(first, last + 1):
        count, model = estimates(width) if kind >= 3 else (items, None)
        ids = _indices(n, width)
        index = _groups(n, width)
        if duplicate:
            keep = (index & ~(index << 1) & duplicate) == 0
            ids = order[ids[keep]]
            index = (1 << ids).sum(axis=1)
        if len(index) >= 400 and kind != 5 and count >= width:
            keep = _prefix_cut(
                ids,
                index,
                kind,
                count,
                rate,
                units,
                useful,
                model,
                host[index],
                extra[index],
                traffic[index],
                secondary,
            )
            index = index[keep]
            ids = ids[keep]
        time, other, link = delay[index], extra[index], traffic[index]
        if kind == 5 and model is None:
            result[width] = _masks(
                index, time, host[index], other, basis=occupancy[index]
            )
            continue
        basis = None
        available = useful[ids]
        rows, split = _stripes(count, rate[ids], units[ids])
        if kind == 2:
            if split.all():
                time = ((rows / count) / available).max(axis=1)
            else:
                parallel = count / ((count + width - 1) // width)
                time = 1.0 / np.maximum(0.01, -time * parallel)
                time[split] = ((rows[split] / count) / available[split]).max(axis=1)
        elif kind == 5:
            basis, link = _paths(ids, rows, units[ids], split, model, time, other)
        else:
            time = (_centrality(ids, rows, model) / available).max(axis=1)
            if kind == 3:
                other = _sum(secondary[ids])
        result[width] = _masks(index, time, host[index], other, link, basis=basis)
    return result


def startup(first, last, component, cards, links):
    n = len(cards)
    useful, penalty, cache, upload, initial, labels = np.asarray(cards, dtype=float).T
    data = np.asarray(links).reshape(n, n, 3)
    speed, price, host = data.transpose(2, 0, 1)
    extra = _reduce(cache)
    if component:
        np.fill_diagonal(speed, np.inf)
        floor, owner, rate, via_host = _spokes(price, speed, host)
    else:
        pairs = list(combinations(range(n), 2))
        pairs.sort(key=lambda p: (speed[p], *sorted(labels[list(p)])))
        a, b = np.asarray(pairs).T
        index = np.zeros((n, n), dtype=np.int32)
        index[a, b] = index[b, a] = np.arange(len(pairs))
        edge = _weak(index)
        key = a[edge], b[edge]
        rate, via_host = speed[key], host[key]
        owner = _reduce(np.arange(n), np.minimum)
        extra /= _reduce(upload, np.minimum)
        floor = via_host / _reduce(useful)
    launch = initial[owner] * (1.0 + via_host)
    return _choices(
        n, first, last, _reduce(-useful), _reduce(penalty), extra, -rate, floor, launch
    )
