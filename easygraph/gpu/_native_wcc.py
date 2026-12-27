"""Price the row ranges and label exchanges of partitioned native WCC."""

import os

from bisect import bisect_right
from itertools import accumulate
from itertools import chain
from itertools import combinations

import numpy as np

from ._frozen_run import FrozenGraph
from ._planner import _pair
from ._planner import _speed
from ._planner import _subsets


_MAX_ARCS = (1 << 31) - 1


class Layout:
    """One graph in one placement decision. Never retain graph data across runs."""

    def __init__(self, graph, partition, *, replicas=None):
        self.graph = graph
        self.partition = partition
        self.replicas = replicas
        self.offsets = graph._row if getattr(graph, "_compact_csr", False) else None
        self.columns = None
        self.sizes = {}

    def _ranges(self, p, width, symmetric, small):
        from .io import _partition_cuts

        if self.offsets is None:
            # Match PreparedGraph's label order, including isolates and loops.
            adj = self.graph.adj
            degrees = (len(adj[u]) for u in self.graph.nodes)
            self.offsets = np.fromiter(
                chain((0,), degrees), dtype=np.int64, count=p.nodes + 1
            )
            np.cumsum(self.offsets, out=self.offsets)
        if small and self.columns is None:
            if p.compact:
                self.columns = list(map(int, self.graph._col))
            else:
                order = {u: i for i, u in enumerate(self.graph.nodes)}
                self.columns = [order[v] for u in order for v in self.graph.adj[u]]
            if symmetric:
                # The old extension freezes the deduplicated weak CSR and
                # balances work again. Build it only for bounded inputs.
                rows = [set() for _ in range(p.nodes)]
                for u, (a, b) in enumerate(zip(self.offsets, self.offsets[1:])):
                    for v in self.columns[a:b]:
                        rows[u].add(v)
                        rows[v].add(u)
                self.offsets = list(accumulate(map(len, rows), initial=0))
                self.columns = list(chain.from_iterable(rows))
        cuts = _partition_cuts(self.offsets, width, self.partition)
        arcs = [
            int(self.offsets[b]) - int(self.offsets[a]) for a, b in zip(cuts, cuts[1:])
        ]
        return cuts, arcs

    def _routes(self, cuts, payload):
        """Each remote vertex occurs once per receiving partition."""
        halos, crossing = [], []
        sends = [0] * (len(cuts) - 1)
        traffic = {}
        for i, (a, b) in enumerate(zip(cuts, cuts[1:])):
            columns = self.columns[self.offsets[a] : self.offsets[b]]
            remote = [v for v in columns if not a <= v < b]
            crossing.append(len(remote))
            targets = set(remote)
            halos.append(len(targets))
            for v in targets:
                j = bisect_right(cuts, v) - 1
                sends[j] += 1
                pair = min(i, j), max(i, j)
                traffic[pair] = traffic.get(pair, 0) + payload
        return halos, sends, crossing, traffic

    def _estimate(self, p, width):
        """Quote the peak resident view plus workspace for this placement."""
        frozen = isinstance(self.graph, FrozenGraph)
        if width > 1 and p.directed and not frozen and self.replicas is None:
            from ._native_run import _native

            self.replicas = getattr(_native(), "_eggpu_weak_replicas", False)
        replicas = width > 1 and p.directed and (frozen or self.replicas)
        symmetric = width > 1 and p.directed and not replicas
        if symmetric and p.arcs > _MAX_ARCS:
            raise ValueError("Weak projection requires fewer than 2^31 input arcs")
        small = max(p.nodes, p.arcs) <= 4096
        wire = 8 if os.environ.get("EGGPU_WCC_LABEL_WIRE") == "u64" else 4
        # The reply reuses the same route buffers in reverse.
        payload = wire * (2 if replicas else 1)
        traffic = None
        if width == 1:
            owned, arcs, halos, crossing = [p.nodes], [p.arcs], [0], [0]
        elif frozen:
            native = self.graph.snapshot._native
            parts = [native.partition(i) for i in range(width)]
            owned = [part.owned_vertex_count for part in parts]
            arcs = [part.adjacency_count for part in parts]
            halos = [part.halo_vertex_count for part in parts]
            crossing = [part.cut_edge_count for part in parts]
        elif symmetric and not small and self.partition == "work":
            # Weak rows can move every cut. Nearest-prefix balancing
            # deviates by at most one row across the two ends of a range.
            target = (p.nodes + 2 * p.arcs + width - 1) // width
            work = target + min(p.nodes, p.arcs) + 1
            owned = [min(p.nodes - width + 1, work)] * width
            arcs = [min(2 * p.arcs, work - 1, _MAX_ARCS)] * width
            crossing = [min(p.arcs, arcs[0])] * width
            halos = [min(p.nodes - 1, crossing[0])] * width
        else:
            cuts, arcs = self._ranges(p, width, symmetric, small)
            owned = [b - a for a, b in zip(cuts, cuts[1:])]
            if small:
                halos, sends, crossing, traffic = self._routes(cuts, payload)
            else:
                if symmetric:
                    # Every reverse arc could land here. Only actual counts,
                    # not a loose upper bound, can rule out int32 offsets.
                    arcs = [
                        min(m + p.arcs, n * p.nodes, _MAX_ARCS)
                        for n, m in zip(owned, arcs)
                    ]
                crossing = [min(m, p.arcs if p.directed else p.arcs - m) for m in arcs]
                halos = [min(m, p.nodes - n) for n, m in zip(owned, crossing)]

        adaptive = os.environ.get("EGGPU_WCC_ADAPTIVE_FOREST") != "0"
        boundary = os.environ.get("EGMGPU_WCC_BOUNDARY_REPRESENTATION")
        peak = 0
        for i, (n, m, h, cut) in enumerate(zip(owned, arcs, halos, crossing)):
            if traffic is None:
                # Each peer can request up to n distinct IDs from this owner.
                sent = sum(min(n, count) for j, count in enumerate(halos) if j != i)
                if not replicas:
                    sent = min(sent, cut)  # Every request has a reverse arc.
            else:
                sent = sends[i]
            # CSR, changed flag, global IDs and labels, optional owners,
            # forest parents, then one index and one buffer slot per route ID.
            local = min(p.nodes, n + h)
            size = 4 * (n + m + 2) + (16 if adaptive else 20) * local
            size += 4 * (local if replicas else n)
            size += (4 + wire) * min(h + sent, (width - 1) * p.nodes)
            if not replicas:
                if boundary == "coo":
                    size += 8 * cut
                elif boundary is None and adaptive:
                    # Automatic COO only stores cuts up to one eighth of the rows.
                    if cut <= n // 8 or (traffic is None and not frozen):
                        size += 8 * min(cut, n // 8)
            peak = max(peak, size)
        self.sizes[width] = int(1.2 * ((192 << 20) + peak))
        return owned, arcs, payload * sum(halos), traffic

    def memory(self, p, width):
        if width not in self.sizes:
            self._estimate(p, width)
        return self.sizes[width]

    def prices(self, p, eligible, count, ceiling):
        inventory, rows = eligible
        cards = {d.id: d for d, _, _, _ in rows}
        speed = {d.id: _speed(d, "wcc") * fraction for d, fraction, _, _ in rows}
        free = {d.id: available for d, _, available, _ in rows}
        links = {tuple(sorted((x.source, x.target))): x for x in inventory.links}
        routes = {
            (a, b): _pair(cards[a], cards[b], links.get((a, b)))
            for a, b in combinations(sorted(cards), 2)
        }
        direct = {pair: route[1] for pair, route in routes.items()}
        staged = {
            (a, b): (
                rate if path == "host staging" else _pair(cards[a], cards[b], None)[1]
            )
            / 2
            for (a, b), (path, rate, _) in routes.items()
        }
        ordered = sorted(cards, key=lambda k: (-speed[k], k))
        widths = (count,) if count else range(1, min(len(cards), ceiling) + 1)
        prices, wide = [], {}
        for width in widths:
            if width > len(cards) or p.arcs > width * _MAX_ARCS:
                continue
            try:
                owned, arcs, volume, traffic = self._estimate(p, width)
            except ValueError:
                # An int32 work range or the old weak projection cannot fit.
                if p.arcs <= _MAX_ARCS:
                    raise
                continue
            if max(arcs) > _MAX_ARCS:
                continue
            need = self.sizes[width]
            feasible = [k for k in ordered if free[k] >= need]
            if len(feasible) < width:
                continue
            # Workers process and return their own ranges concurrently.
            loads = [(0.28 * n + 0.016 * m) / 1e6 for n, m in zip(owned, arcs)]
            for group in _subsets(feasible, width, routes, wide):
                ids = tuple(sorted(group))
                cost = max(load / speed[k] for load, k in zip(loads, ids))
                cost += 0.19 * (width - 1)
                if volume:
                    pairs = tuple(combinations(ids, 2))
                    # One backend for the group. Staging pays both host copies.
                    host = any(routes[pair][0] == "host staging" for pair in pairs)
                    rates = staged if host else direct
                    if traffic is None:
                        cost += volume / (1e6 * min(rates[pair] for pair in pairs))
                    else:
                        cost += sum(
                            amount / (1e6 * rates[ids[i], ids[j]])
                            for (i, j), amount in traffic.items()
                        )
                prices.append((ids, cost))
        return prices
