"""Find groups with a strong weakest link on a visible set of up to 64 GPUs."""

from functools import lru_cache
from itertools import combinations
from math import fsum
from operator import itemgetter
from typing import Callable
from typing import NamedTuple


try:
    _size = int.bit_count
except AttributeError:  # Python 3.8 and 3.9

    def _size(value):
        return bin(value).count("1")


def _clique(rows, pool, size):
    """First qualifying group in device order. Each bit is a local ordinal."""
    if size == 1:
        return pool & -pool
    if _size(pool) < size:
        return 0
    if size >= 4:
        # Every independent set can supply at most one GPU. A greedy coloring
        # gives an upper bound before branching on a dense, multipartite host.
        rest = pool
        for _ in range(size - 1):
            independent = rest
            while independent:
                item = independent & -independent
                rest ^= item
                independent = (independent ^ item) & ~rows[item.bit_length() - 1]
            if not rest:
                return 0
    while _size(pool) >= size:
        item = pool & -pool
        pool ^= item
        available = pool & rows[item.bit_length() - 1]
        if _size(available) >= size - 1:
            match = _clique(rows, available, size - 1)
            if match:
                return item | match
    return 0


# Cache only integer masks or stable ordering, never measured bandwidth,
# availability, graph or device objects. Keep the exact search for larger hosts.
_small_clique = lru_cache(maxsize=512)(_clique)


def _first(rows, pool, width):
    if len(rows) <= 16:
        return _small_clique(rows, pool, width)
    return _clique(rows, pool, width)


@lru_cache(maxsize=128)
def _stars(ids, orders, width):
    result = {}
    for k, order in zip(ids, orders):
        group = {k, *order[: width - 1]}
        result[tuple(d for d in ids if d in group)] = None
    return tuple(result)


def _highest(levels, eligible):
    """Largest attainable threshold. The first level always fits."""
    low, high = 0, len(levels)
    while low + 1 < high:
        mid = (low + high) // 2
        if eligible(levels[mid]):
            low = mid
        else:
            high = mid
    return levels[low]


class LinkGroups:
    """Reuse threshold matrices across requested widths of one eligible set."""

    def __init__(self, ids, routes):
        self.ids = tuple(ids)
        if not 2 <= len(self.ids) <= 64:
            raise ValueError("Expected 2 to 64 eligible GPUs")
        self.pool = (1 << len(self.ids)) - 1
        self.edges = tuple(
            (i, j, routes[(a, b) if a < b else (b, a)][1])
            for (i, a), (j, b) in combinations(enumerate(self.ids), 2)
        )
        self.levels = sorted({rate for _, _, rate in self.edges})
        self.cache = {}
        self.nearest = None
        self.additions = None

    def stars(self, width):
        if self.nearest is None:
            # Each edge contributes both directions. Insertion follows the
            # original device order, including ties at the same link rate.
            rows = {k: {} for k in self.ids}
            for i, j, speed in self.edges:
                a, b = self.ids[i], self.ids[j]
                rows[a][b] = rows[b][a] = speed
            self.nearest = tuple(
                tuple(sorted(row, key=row.__getitem__, reverse=True))
                for row in rows.values()
            )
        if len(self.ids) <= 16:
            return _stars(self.ids, self.nearest, width)
        return _stars.__wrapped__(self.ids, self.nearest, width)

    def _matrix(self, rate):
        if rate not in self.cache:
            rows = [0] * len(self.ids)
            for a, b, bandwidth in self.edges:
                if bandwidth >= rate:
                    rows[a] |= 1 << b
                    rows[b] |= 1 << a
            self.cache[rate] = tuple(rows)
        return self.cache[rate]

    def best(self, width, *priorities):
        """Maximize minimum bandwidth, then each minimum device property."""
        pool = self.pool
        if not 2 <= width <= len(self.ids):
            raise ValueError("Invalid device group width")
        if len(self.ids) > 32 and width > 4:
            raise ValueError(
                "Exact link search on larger hosts is limited to four GPUs"
            )
        if width == len(self.ids):
            return self.ids
        if not priorities and len(self.levels) == 1:
            return self.ids[:width]
        rate = _highest(self.levels, lambda x: _first(self._matrix(x), pool, width))
        rows = self._matrix(rate)
        for scores in priorities:

            def restrict(floor, pool=pool, scores=scores):
                return pool & sum(
                    1 << i for i, d in enumerate(self.ids) if scores[d] >= floor
                )

            values = sorted(
                {scores[d] for i, d in enumerate(self.ids) if pool & (1 << i)}
            )
            floor = _highest(values, lambda x: _first(rows, restrict(x), width))
            pool = restrict(floor)
        chosen = _first(rows, pool, width)
        return tuple(d for i, d in enumerate(self.ids) if chosen & (1 << i))


class RouteTable:
    """Summarize the same route pairs for many groups in a single ranking."""

    def __init__(self, ids, routes, staged_bytes=None):
        if staged_bytes is not None:
            # A WCC merge needs only root spokes. Store a zero cost and
            # infinite rate on the diagonal so every row uses the same keys.
            self.costs = {d: {d: 0.0} for d in ids}
            self.rates = {d: {d: float("inf")} for d in ids}
            self.path = {d: {} for d in ids}
            for (a, b), link in routes.items():
                path, rate, _ = link
                cost = (staged_bytes if path == "host staging" else 4.0) / rate
                self.costs[a][b] = self.costs[b][a] = cost
                self.rates[a][b] = self.rates[b][a] = rate
                self.path[a][b] = self.path[b][a] = link
            return
        # Sort from slowest to fastest. A link's bit is present in exactly
        # one start mask and one end mask, regardless of the logical IDs.
        self.source = dict.fromkeys(ids, 0)
        self.target = dict.fromkeys(ids, 0)
        self.unknown = 0
        self.links = []
        for pair in sorted(routes, key=lambda p: (routes[p][1], p)):
            a, b = pair
            bit = 1 << len(self.links)
            self.source[a] |= bit
            self.target[b] |= bit
            self.links.append(routes[pair])
            if not routes[pair][2]:
                self.unknown |= bit

    def fabric(self, subset):
        starts = ends = 0
        for d in subset:
            starts |= self.source[d]
            ends |= self.target[d]
        both = starts & ends
        path, rate, _ = self.links[(both & -both).bit_length() - 1]
        return path, rate, not (both & self.unknown)

    def component(self, subset, fixed=False):
        take = itemgetter(*subset)
        root = subset[0]
        best = fsum(take(self.costs[root]))
        if not fixed:
            for d in subset[1:]:
                cost = fsum(take(self.costs[d]))
                if cost < best or (
                    cost == best
                    and min(take(self.rates[d])) > min(take(self.rates[root]))
                ):
                    root, best = d, cost
        order = (root,) + tuple(d for d in subset if d != root)
        links = [self.path[root][d] for d in order[1:]]
        path, rate, _ = min(links, key=itemgetter(1))
        return order, path, rate, all(x[2] for x in links), best


class TeamWork(NamedTuple):
    """Scalar inputs and local cost models for one placement request."""

    items: int
    spill: bool
    uploads: int
    operation: str
    estimates: Callable
    million_nodes: float
    limit: int
    startup: Callable


def _uploads(ids, host, speeds, caches, op, staged, routes, fixed, spec, startup):
    n = len(ids)
    first = fixed or 3
    last = fixed or min(n - 1, spec.limit)
    component = op == "wcc"
    labels = {k: i for i, k in enumerate(sorted(ids))}
    devices = []
    for k in ids:
        pressure, upload, initial = spec.startup(k)
        if component:
            pressure = -min(caches[k], 1.0e100) if spec.spill else 0.0
        devices.append(
            (speeds[k], host.get(k, 0.0), pressure, upload, initial, labels[k])
        )
    links = [(0.0, 0.0, False)] * (n * n)
    for i, a in enumerate(ids):
        for j, b in enumerate(ids[:i]):
            path, rate, _ = routes[(a, b) if a < b else (b, a)]
            via_host = path == "host staging"
            cost = (staged if via_host else 4.0) / rate if component else 0.0
            links[i * n + j] = links[j * n + i] = rate, cost, via_host
    masks = startup(first, last, component, devices, links)
    return {
        width: [
            tuple(k for j, k in enumerate(ids) if mask & (1 << j))
            for mask in masks[width]
        ]
        for width in range(first, last + 1)
    }


def _frontier(
    ids, capacities, host, speeds, slots, caches, op, staged, routes, fixed, spec
):
    # The portable CPU implementation consumes the same compact tables as
    # the optional extension. Neither implementation touches a GPU.
    from ._prepared_graph import _native

    native = _native()
    count = spec.items
    if op in ("pr", "wcc") and spec.uploads:
        start = getattr(native, "_graph_startup", None)
        if start is None:
            from ._portable_groups import startup as start
        return _uploads(
            ids, host, speeds, caches, op, staged, routes, fixed, spec, start
        )
    teams = getattr(native, "_graph_teams", None)
    if op in ("metric", "rows"):
        if not 0 < count <= 1 << 37:
            return None
        if count > 1 << 29:
            # The host extension uses 29 bits for a source count.
            teams = None
    kind = 1 if op == "wcc" else 2 if op == "metric" else 0
    if op == "rows":
        kind = (
            3 if spec.operation == "bc" else 4 if spec.operation == "closeness" else 5
        )
    records = []
    classes = {}
    for k in ids:
        speed, _, units, _, _ = capacities[k]
        if not (1.0e-9 <= speed <= 1.0e9 and 0 <= (units or 0) < (1 << 20)):
            return None
        secondary = 0.0
        if op == "wcc" and spec.spill:
            secondary = -min(1.0e100, caches[k])
        elif op == "kcore" and spec.uploads:
            secondary = -slots[k]
        elif kind == 3:
            secondary = 0.8 * spec.million_nodes / slots[k]
        elif kind in (4, 5):
            secondary = -slots[k]
        label = classes.setdefault(capacities[k], len(classes))
        records.append(
            (speeds[k], host.get(k, 0.0), secondary, speed, units or 0, label)
        )
    n = len(ids)
    links = [0.0] * (n * n)
    for i, a in enumerate(ids if kind <= 2 else ()):
        for j, b in enumerate(ids[:i]):
            path, rate, _ = routes[(a, b) if a < b else (b, a)]
            if kind == 1:
                price = (staged if path == "host staging" else 4.0) / rate
            else:
                price = -rate
            links[i * n + j] = links[j * n + i] = price
    first, last = fixed or 3, fixed or min(n - 1, spec.limit)
    if teams is None:
        from ._portable_groups import teams as portable

        batch = portable(
            first, last, kind, records, links, count, lambda w: spec.estimates(ids, w)
        )
    answer = {}
    for width in range(first, last + 1):
        if teams is None:
            masks = batch[width]
        else:
            total, evaluate = (
                spec.estimates(ids, width)
                if kind >= 3
                else (count if kind == 2 else 0, None)
            )
            masks = teams(width, kind, records, links, total, evaluate)
        answer[width] = [
            tuple(k for j, k in enumerate(ids) if (1 << j) & mask) for mask in masks
        ]
    return answer


def _representatives(
    groups, routes, op, staged, capacities, speeds, slots, caches, host, fixed, spec
):
    ids = groups.ids
    if (
        op != "wcc"
        and not host
        and not (op == "pr" and spec.uploads)
        and len({capacities[k] for k in ids}) == 1
    ):
        return {}
    found = _frontier(
        ids, capacities, host, speeds, slots, caches, op, staged, routes, fixed, spec
    )
    if found is not None:
        return found
    # Inputs outside the packed scalar range can still use Python integers
    # and the regular score function.
    # Only 9–16 eligible GPUs reach this code. Each width is consumed once.
    widths = (fixed,) if fixed else range(3, min(len(ids), spec.limit + 1))
    return {w: combinations(ids, w) for w in widths}


def expand(choices, width, ordered, wide, routes, details):
    """Only extend the original candidate list. Preserve its order for ties."""
    seen = set()
    for team in choices:
        seen.add(team)
        yield team
    key = tuple(ordered)
    groups = wide[key]
    if groups.additions is None:
        groups.additions = _representatives(groups, routes, *details)
    for team in groups.additions.get(width, ()):
        if team not in seen:
            yield team
            seen.add(team)
