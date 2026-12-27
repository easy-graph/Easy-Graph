"""Bounded per-request retention of device allocations shared by graph views."""

from bisect import bisect_right
from collections import Counter
from collections import OrderedDict
from collections import deque
from contextlib import contextmanager
from contextvars import ContextVar
from threading import RLock
from threading import get_ident

import numpy as np


_working = ContextVar("easygraph_gpu_inflight", default=None)


_plan = ContextVar("easygraph_gpu_planned_reuse", default=None)


_HISTORY = 32
_SIGNATURE_BITS = 2 * _HISTORY
_BASE_MASK = (1 << _SIGNATURE_BITS) - 1
_REENTRY = "Cannot re-enter the device cache during inspection or eviction"
# Multiplying one history word by this factor repeats it in disjoint
# 64-bit lanes. The union of holder masks still takes the maximum bonus.
_REPEATS = tuple(
    ((1 << (_SIGNATURE_BITS * copies)) - 1) // _BASE_MASK
    for copies in range(1, _HISTORY + 1)
)

if hasattr(int, "bit_count"):
    _popcount = int.bit_count
else:  # Python 3.8 and 3.9

    def _popcount(mask):
        return bin(mask).count("1")


class _Revisits:
    """Remember only eviction identities, never a graph or a GPU allocation."""

    def __init__(self):
        self.clock = self.refaults = 0
        self.removed = OrderedDict()
        self.bonus = OrderedDict()

    def evict(self, key):
        self.removed[key] = self.clock
        self.removed.move_to_end(key)
        self.bonus.pop(key, None)

    def complete(self, members):
        self.clock += 1
        while (
            self.removed and self.clock - next(iter(self.removed.values())) > _HISTORY
        ):
            self.removed.popitem(last=False)
        while self.bonus and next(iter(self.bonus.values()))[0] < self.clock:
            self.bonus.popitem(last=False)
        for key in members:
            previous = self.removed.pop(key, None)
            if previous is not None:
                age = self.clock - previous
                self.refaults += 1
                if age < _HISTORY:
                    self.bonus[key] = (self.clock + _HISTORY - 1, _HISTORY - age)
                    self.bonus.move_to_end(key)

    def reset(self, graph_key, weights):
        for records in (self.removed, self.bonus):
            for key in tuple(records):
                if key[0] is graph_key and (weights is None or key[1] in weights):
                    del records[key]

    def apply(self, demand):
        """Apply the maximum multiplier over holders of a shared signature.

        The low 64 bits encode the 32 occurrences plus the latest signature's
        extra votes. Each subsequent 64-bit layer adds 1/32 of a vote. OR
        across owners takes the maximum bonus for every occurrence. This
        keeps candidate and prefix union costs incremental and deterministic.
        """
        unmatched = {}
        for key, (_, units) in self.bonus.items():
            if key not in demand:
                unmatched[key] = units / _HISTORY
                continue
            demand[key] *= _REPEATS[units]
        return unmatched


class _FutureUses:
    """Known logical reuse for explicit sequences. Keep no graph or label alive."""

    def __init__(self, jobs, cycles):
        self.length = len(jobs)
        self.stop = self.length * cycles
        self.keys = {}
        self.indices = {}
        self.position = -1
        for i, job in enumerate(jobs):
            if job is None:
                continue
            _, graph, op, _, params = job
            gid = id(graph)
            for kind in (None, op):
                self.indices.setdefault((gid, kind), []).append(i)
            if (
                op in ("sssp", "bellman_ford", "dijkstra")
                and params.get("weight") is not None
            ):
                self.indices.setdefault((gid, "weighted_path"), []).append(i)

    def distance(self, ident):
        key, _, _, view = ident
        gid = self.keys.get(key)
        if gid is None:
            return None
        name = view[0] if isinstance(view, tuple) and view else view
        kind = None
        if isinstance(name, str):
            if name.startswith("rank."):
                kind = "pr"
            elif name.startswith("wcc."):
                kind = "wcc"
            elif name.startswith("forward.weights"):
                kind = "weighted_path"
        matches = self.indices.get((gid, kind))
        if not matches:
            return None
        cycle, offset = divmod(self.position, self.length)
        i = bisect_right(matches, offset)
        at = cycle * self.length + (
            matches[i] if i < len(matches) else self.length + matches[0]
        )
        return at - self.position if at < self.stop else None

    def costs(self, keys, entries):
        # Compare (transfer bytes + a fixed preparation allowance) divided
        # by distance to the next use. One common denominator cancels in
        # every comparison at this boundary. Ties stay exact when a prefix
        # releases a multiple of the bytes at the same cost per byte.
        from math import gcd

        due = {k: self.distance(k) for k in keys}
        if not any(due.values()):
            return {}
        scale = 1
        for step in due.values():
            if step and scale % step:
                scale *= step // gcd(scale, step)
                if scale.bit_length() > 128:
                    # A long and irregular plan can have many relatively
                    # prime distances. Keep only per-entry denominators.
                    from fractions import Fraction

                    return {
                        k: Fraction(
                            int(sum(entries[k][1].values())) + (16 << 20), int(d)
                        )
                        if d
                        else 0
                        for k, d in due.items()
                    }
        return {
            k: (int(sum(entries[k][1].values())) + (16 << 20)) * (scale // d)
            if d
            else 0
            for k, d in due.items()
        }


class _CostPerByte:
    """Order future-transfer costs without rounding or dividing."""

    __slots__ = ("cost", "size")

    def __init__(self, cost, size):
        self.cost = cost
        self.size = int(size)

    def __eq__(self, other):
        return self.cost * other.size == other.cost * self.size

    def __lt__(self, other):
        return self.cost * other.size < other.cost * self.size


def _patch_batches(pending):
    """Expose the accumulated int32 positions only while the reader owns them."""
    if len(pending) == 2:
        return [pending[0], np.frombuffer(pending[1], dtype=np.int32)]
    return pending


class DeviceViews:
    """Budget retained CuPy allocations, including aliased slices, across graphs."""

    def __init__(self, capacity):
        self.capacity = capacity
        self.per_device_limit = None
        self.automatic_limits = {}
        self.policy = "demand"
        self.device_bytes = Counter()
        self.released_bytes = 0
        self.prepared_bytes = 0
        self.reused_bytes = 0
        self.active = Counter()
        self._retiring = set()
        self.history = deque(maxlen=_HISTORY)
        self._revisits = None
        self.entries = OrderedDict()
        self._idle_report = None
        self._inspector = None
        self._deferred = deque()
        self.references = {}
        self.pending = {}
        self.patches = self.patched_elements = self.patch_bytes = 0
        self.bytes = 0
        self.hits = self.misses = self.evictions = 0
        self.lock = RLock()

    @contextmanager
    def plan(self, jobs, cycles):
        hints = _FutureUses(jobs, cycles)
        token = _plan.set((self, hints))
        try:
            yield hints
        finally:
            _plan.reset(token)

    def bind(self, key, graph):
        plan = _plan.get()
        if plan is not None and plan[0] is self:
            plan[1].keys[key] = id(graph)

    @contextmanager
    def request(self, signature=None, *, record=True):
        """Protect the current request until its owning host result is ready."""
        if self._inspector is not None:
            self.check_reentry()
        used = set()
        token = _working.set((self, used))
        try:
            yield None if record else used
            if not record:
                # Preparing an input protects the same allocations, without
                # teaching retention that a query has been executed.
                return
            with self.lock:
                owners = frozenset(
                    used.difference(self._retiring) if self._retiring else used
                )
                if self.policy == "closure_refault":
                    if self._revisits is None:
                        self._revisits = _Revisits()
                    self._revisits.complete(owners)
                self.history.append(
                    (owners if signature is None else signature, owners)
                )
        finally:
            _working.reset(token)
            with self.lock:
                active = self.active
                for ident in used:
                    readers = active[ident]
                    if readers == 1:
                        # Remove the last reader without storing a zero count.
                        active.pop(ident)
                        if self._retiring and ident in self._retiring:
                            self._drop(ident)
                    else:
                        assert readers > 1
                        active[ident] = readers - 1
                self._trim()

    def _mark(self, ident):
        current = _working.get()
        if current is None or current[0] is not self:
            return False
        used = current[1]
        if ident not in used:
            active = self.active
            try:
                used.add(ident)
                active[ident] = active.get(ident, 0) + 1
            except BaseException:
                # Only successfully registered readers may be released.
                used.discard(ident)
                raise
        return True

    def prefer_forward(self, graph_key, devices):
        """Reuse a resident CSR before allocating another copy on a peer."""
        with self.lock:
            if self.per_device_limit is None:
                for device in devices:
                    if (graph_key, None, device, "forward.i32") in self.entries:
                        return device
                return devices[0]

            # Spread independent graph layouts across the available capacity.
            def cost(device):
                present = any(
                    (graph_key, None, device, key) in self.entries
                    for key in ("forward.i32", "forward.delta")
                )
                return not present, self.device_bytes[device]

            return min(devices, key=cost)

    def fits(self, devices, size):
        """Admit an optional replica only with spare per-card and total space."""
        with self.lock:
            if self.bytes + size * len(devices) > self.capacity:
                return False
            for d in devices:
                limit = self.per_device_limit
                if limit is None:
                    limit = self.automatic_limits.get(d, self.capacity)
                if self.device_bytes[d] + size > limit:
                    return False
            return True

    def missing(self, graph_key, weight, devices, key):
        """Non-owning snapshot for staging. A later get still checks for hits."""
        with self.lock:
            return tuple(
                d
                for d in devices
                if (graph_key, weight, d, key) not in self.entries
                or (self._retiring and (graph_key, weight, d, key) in self._retiring)
            )

    def borrow_forward(self, graph_key, device, *, weight=None):
        """Borrow the requested CSR columns together, without staging or patching."""
        topology = (graph_key, None, device, "forward.i32")
        keys = [topology]
        if weight is not None:
            keys.append((graph_key, weight, device, ("forward.weights", "u1", None)))
        with self.lock:
            if self._inspector is not None:
                raise RuntimeError(_REENTRY)
            if self._retiring and not self._retiring.isdisjoint(keys):
                return None
            if any(k not in self.entries or k in self.pending for k in keys):
                return None
            row, col = self.entries[topology][0]
            cost = self.entries[keys[1]][0] if weight is not None else None
            for ident in keys:
                self._mark(ident)
                self.entries.move_to_end(ident)
                self.hits += 1
                self.reused_bytes += sum(self.entries[ident][1].values())
            return row, col, cost

    def borrow_compiled(self, graph_key, device, *, reverse, weighted, patch=None):
        """Reuse a compatible compiled workflow without relabeling a cache miss."""
        with self.lock:
            if self._inspector is not None:
                raise RuntimeError(_REENTRY)
            for weight in ("weight",) if weighted else (None, "weight"):
                for incoming in (True,) if reverse else (False, True):
                    ident = (graph_key, weight, device, ("compiled.csr", incoming))
                    if ident not in self.entries or (
                        self._retiring and ident in self._retiring
                    ):
                        continue
                    entry, allocations = self.entries[ident]
                    # Topology-only kernels never read the weight column.
                    # Apply coalesced edits just before its next reader.
                    if weighted and ident in self.pending:
                        if patch is None:
                            continue
                        changes = self.pending.pop(ident)
                        try:
                            count, payload = patch(entry, _patch_batches(changes))
                        except BaseException:
                            self._drop(ident)
                            raise
                        replicas = len(device) if isinstance(device, tuple) else 1
                        self.patches += replicas
                        self.patched_elements += count * replicas
                        self.patch_bytes += payload * replicas
                    self._mark(ident)
                    self.entries.move_to_end(ident)
                    self.hits += 1
                    self.reused_bytes += sum(allocations.values())
                    return entry
        return None

    def retire_topology(self, graph_key, key):
        """Retire a rejected input after the last active reader completes."""
        self.check_reentry()
        with self.inspection():
            for ident in list(self.entries):
                if ident[0] is not graph_key or ident[1] is not None or ident[3] != key:
                    continue
                if self.active[ident]:
                    self._retiring.add(ident)
                else:
                    self._drop(ident)

    def borrow_topology(self, graph_key, device, key):
        """Borrow an existing immutable layout without causing another upload."""
        # A compact weighted PageRank view also owns immutable incoming
        # endpoints. A pending cost patch never changes their order. Do not
        # expose the weights through a topology-only lookup.
        rank = isinstance(key, tuple) and key and key[0] == "rank.byte"
        ident = (graph_key, "weight" if rank else None, device, key)
        with self.lock:
            if self._inspector is not None:
                raise RuntimeError(_REENTRY)
            if ident in self._retiring:
                return None
            entry = self.entries.get(ident)
            if entry is None:
                return None
            self._mark(ident)
            self.entries.move_to_end(ident)
            self.hits += 1
            if rank:
                endpoints = entry[0].offsets, entry[0].sources
                self.reused_bytes += sum(x.nbytes for x in endpoints)
                return endpoints
            self.reused_bytes += sum(entry[1].values())
            return entry[0]

    def _history_masks(self):
        # Use one bit per completed request. All occurrences of the latest
        # signature have double weight. A shared index and a value column
        # serving the same request incur that loss only once (Eqs. 14-15).
        demand = {}
        signatures = {}
        if self.history:
            latest = self.history[-1][0]
            for i, (signature, members) in enumerate(self.history):
                bit = 1 << i
                if signature == latest:
                    bit |= bit << len(self.history)
                signatures[signature] = signatures.get(signature, 0) | bit
            for signature, members in self.history:
                for key in members:
                    demand[key] = demand.get(key, 0) | signatures[signature]

        revisits = self._revisits if self.policy == "closure_refault" else None
        extra = revisits.apply(demand) if revisits else {}
        return demand, extra

    def _victims(self, device, deficit, boundary=None):
        # A view can be removed without releasing any bytes if another view
        # still holds the same allocation. Include complete owner groups.
        def present(key):
            owner = key[2]
            return (
                device is None
                or owner == device
                or (isinstance(owner, tuple) and device in owner)
            )

        if self.policy == "lru":
            for key in self.entries:
                if present(key) and key not in self.active:
                    return (key,)
            return ()
        live = [key for key in self.entries if present(key)]
        idle = [key for key in live if key not in self.active]
        if not idle:
            return ()
        refs = self.references
        if len(idle) == 1:
            key = idle[0]
            if any(
                size and refs[a] == 1 and (device is None or a[0] == device)
                for a, size in self.entries[key][1].items()
            ):
                return (key,)
            return ()

        # Allocation identities include the device. Only aliases need an
        # owner set for this decision. Count private bytes once per view.
        owners, sizes, groups, private = {}, {}, {}, {}
        for key in live:
            unique = 0
            for addr, size in self.entries[key][1].items():
                # A pair has one lifetime. Only bytes on the constrained
                # device count towards that device's deficit.
                if device is not None and addr[0] != device:
                    continue
                if refs[addr] == 1:
                    unique += size
                else:
                    owners.setdefault(addr, set()).add(key)
                    sizes[addr] = size
            private[key] = unique
        # The paper policies seed individual entries and complete holder
        # sets only. Other modes also consider the whole graph on a device.
        if self.policy not in ("closure", "closure_refault"):
            for key in idle:
                groups.setdefault((key[0], key[2]), set()).add(key)
        seeds = {}
        for members in (*owners.values(), *groups.values()):
            if len(members) > 1 and self.active.keys().isdisjoint(members):
                seeds[frozenset(members)] = None

        plan = _plan.get() if self.policy == "planned" else None
        forecast = {}
        if plan is not None and plan[0] is self:
            forecast = plan[1].costs(idle, self.entries)
        if forecast:
            demand, extra = {}, {}
        elif boundary is None:
            demand, extra = self._history_masks()
        else:
            # No requests can complete between device trims under the lock.
            # Dropping a view clears its own bonus only. Remaining demand
            # is valid until this boundary ends, even for the global limit.
            if not boundary:
                boundary.append(self._history_masks())
            demand, extra = boundary[0]
        order = {key: i for i, key in enumerate(live)}

        def loss_for(key):
            if forecast:
                return forecast[key]
            unseen = int(key not in demand)
            # Optional transfer-aware extension. A forward CSR is shared by
            # traversals, connectivity, unweighted rank and centralities.
            # The prior is applied once per holder, never per alias.
            if self.policy in ("adaptive", "planned") and key[3] in (
                "forward.i32",
                "forward.delta",
            ):
                return unseen + 6
            return unseen + extra.get(key, 0) if extra else unseen

        def score(freed, mask, unseen, recent, size):
            if forecast:
                return _CostPerByte(unseen, min(deficit, freed)), recent, size
            if mask > _BASE_MASK:
                unseen += _popcount(mask >> _SIGNATURE_BITS) / _HISTORY
                mask &= _BASE_MASK
            loss = _popcount(mask) + unseen
            if self.policy in ("adaptive", "planned"):
                # Charge for bytes to prepare again, with a small floor
                # for launch/setup work. Do not reward over-eviction.
                loss *= freed + (16 << 20)
            return loss / min(deficit, freed), recent, size

        ranked = []
        for key in idle:
            freed = private[key]
            if freed:
                rank = score(freed, demand.get(key, 0), loss_for(key), order[key], 1)
                ranked.append((rank, (key,), freed))
        for members in seeds:
            addresses = set()
            freed = mask = unseen = 0
            for key in members:
                mask |= demand.get(key, 0)
                unseen += loss_for(key)
                freed += private[key]
                addresses.update(self.entries[key][1])
            freed += sum(
                sizes[a] for a in addresses if a in owners and owners[a] <= members
            )
            if freed:
                recent = max(order[k] for k in members)
                ranked.append(
                    (score(freed, mask, unseen, recent, len(members)), members, freed)
                )
        if not ranked:
            return ()
        ranked.sort(key=lambda item: item[0])
        best, victim, first = ranked[0]
        if first >= deficit or len(ranked) == 1:
            return victim
        # Evaluate prefix unions of legal seeds. Incrementally count holders
        # so an alias releases capacity only on its last reference. After the
        # deficit is covered, no superset can score better (Eq. 17).
        prefix = set()
        counts = Counter()
        freed = mask = unseen = recent = 0
        for _, members, _ in ranked:
            additions = members - prefix if len(members) > 1 else members
            for key in additions:
                if key in prefix:
                    continue
                prefix.add(key)
                mask |= demand.get(key, 0)
                unseen += loss_for(key)
                recent = max(recent, order[key])
                freed += private[key]
                if owners:
                    for addr in self.entries[key][1]:
                        if addr in owners:
                            counts[addr] += 1
                            if counts[addr] == refs[addr]:
                                freed += sizes[addr]
            rank = score(freed, mask, unseen, recent, len(prefix))
            if rank < best:
                best, victim = rank, frozenset(prefix)
            if freed >= deficit:
                break
        # Every releasable allocation has a positive all-owner seed. If
        # the prefix remains short, adding the rest of the legal entries
        # cannot increase capacity or reduce the lost demand.
        return victim

    def _trim(self):
        if (
            self.per_device_limit is None
            and not self.automatic_limits
            and self.bytes <= self.capacity
        ):
            return
        # A release cannot put another device over budget. Skip limits
        # that already fit, including the common all-resident case.
        limit = self.per_device_limit
        if limit is None:
            limits = [
                (d, cap)
                for d, cap in self.automatic_limits.items()
                if self.device_bytes[d] > cap
            ]
        else:
            limits = [
                (d, limit) for d, used in self.device_bytes.items() if used > limit
            ]
        if self.bytes > self.capacity:
            limits.append((None, self.capacity))
        if not limits:
            return
        # Keep the selected holders live through the last drop on every card.
        self.check_reentry()
        with self.inspection():
            self._evict(limits)

    def _evict(self, limits):
        boundary = []
        for device, limit in limits:
            while True:
                used = self.bytes if device is None else self.device_bytes[device]
                if used <= limit:
                    break
                victims = self._victims(device, used - limit, boundary)
                if not victims:
                    # Concurrent requests may own all remaining live views.
                    # Their own synchronous boundaries will retry reclamation.
                    break
                before = self.bytes
                for ident in victims:
                    self.evictions += 1
                    if self._revisits is not None:
                        self._revisits.evict(ident)
                    self._drop(ident)
                self.released_bytes += before - self.bytes
                if self._deferred:
                    # Dead views may already cover the remaining deficit.
                    self._drain_releases()
                    boundary.clear()

    def _limit(self, device):
        if self.per_device_limit is not None:
            return self.per_device_limit
        return self.automatic_limits.get(device, self.capacity)

    def _allocations(self, value, device):
        if isinstance(value, (list, tuple, dict)):
            parts = value.values() if isinstance(value, dict) else value
            result = {}
            for part in parts:
                allocs = self._allocations(part, device)
                if allocs is None:
                    return None
                result.update(allocs)
            return result
        if isinstance(value, (str, int, float, bool, type(None), np.generic)):
            return {}
        if isinstance(device, tuple):
            parts = value._device_allocations
            if len(parts) != len(device) or len(set(device)) != len(device):
                raise ValueError("Expected one allocation per distinct CUDA device")
            return {(d, p): size for d, (p, size) in zip(device, parts)}
        allocation = getattr(value, "_device_allocation", None)
        if allocation is not None:
            ptr, size = allocation
            return {(device, ptr): size}
        mem = getattr(getattr(value, "data", None), "mem", None)
        if mem is None:
            return None
        return {(device, mem.ptr): mem.size}

    def get(self, graph_key, weight, device, key, build, patch=None, retain=True):
        ident = (graph_key, weight, device, key)
        with self.lock:
            if self._inspector is not None:
                raise RuntimeError(_REENTRY)
            if ident in self.entries and not (
                self._retiring and ident in self._retiring
            ):
                dirty = self.pending.get(ident)
                if dirty is not None:
                    if patch is None:
                        self._drop(ident)
                    else:
                        # Defer transfers until the owning device is selected.
                        # Coalesce repeated edits to the same edge.
                        try:
                            positions = np.unique(np.concatenate(_patch_batches(dirty)))
                            target = self.entries[ident][0]
                            payload_bytes = patch(target, positions)
                        except BaseException:
                            self._drop(ident)
                            raise
                        del self.pending[ident]
                        self.patches += 1
                        self.patched_elements += len(positions)
                        self.patch_bytes += (
                            positions.nbytes + len(positions) * target.dtype.itemsize
                            if payload_bytes is None
                            else payload_bytes
                        )
                if ident in self.entries:
                    self.hits += 1
                    self.reused_bytes += sum(self.entries[ident][1].values())
                    self._mark(ident)
                    self.entries.move_to_end(ident)
                    return self.entries[ident][0]
            self.misses += 1
        value = build()
        allocations = self._allocations(value, device)
        if not allocations:
            return value
        with self.lock:
            self.prepared_bytes += sum(
                size
                for addr, size in allocations.items()
                if addr not in self.references
            )
            required = sum(allocations.values())
            if not retain or required > self.capacity:
                return value
            if isinstance(device, tuple):
                if any(size > self._limit(d) for (d, _), size in allocations.items()):
                    return value
            elif required > self._limit(device):
                return value
            if ident in self.entries:
                # An active reader still owns the retired allocation.
                if ident in self._retiring:
                    return value
                self._mark(ident)
                return self.entries[ident][0]
            self._idle_report = None
            self.entries[ident] = (value, allocations)
            for addr, size in allocations.items():
                count = self.references.get(addr, 0)
                if count == 0:
                    self.bytes += size
                    self.device_bytes[addr[0]] += size
                self.references[addr] = count + 1
            if not self._mark(ident):
                self._trim()
        return value

    def check_reentry(self):
        # Before taking the lock, distinguish recursion from another thread.
        if self._inspector == get_ident():
            raise RuntimeError(_REENTRY)

    @contextmanager
    def inspection(self):
        # Only graph finalizers can wait. A topology edit must never be
        # acknowledged while its old layout can still be borrowed.
        with self.lock:
            if self._inspector is not None:
                yield
                return
            self._inspector = get_ident()
            try:
                yield
            finally:
                try:
                    self._drain_releases()
                finally:
                    self._inspector = None

    def _drain_releases(self):
        # A drop can enqueue another graph. Keep the current key until
        # cleanup succeeds. An allocation failure during finalization must
        # not mask the executor error. The next inspection will retry it.
        while self._deferred:
            try:
                self._discard(self._deferred[0], None)
            except MemoryError:
                return
            self._deferred.popleft()

    def release(self, graph_key):
        """Queue a dead graph even if GC runs during an inventory walk."""
        with self.inspection():
            self._deferred.append(graph_key)

    def stats(self, *, allocations=False):
        with self.inspection():
            revisits = self._revisits
            result = dict(
                compressed_views=sum(
                    key[3] == "forward.delta" and len(item[0]) == 4
                    for key, item in self.entries.items()
                ),
                bytes=self.bytes,
                capacity=self.capacity,
                per_device_limit=self.per_device_limit,
                automatic_limits=dict(self.automatic_limits),
                device_bytes=dict(self.device_bytes),
                prepared_bytes=self.prepared_bytes,
                released_bytes=self.released_bytes,
                reused_bytes=self.reused_bytes,
                retention=self.policy,
                views=len(self.entries),
                hits=self.hits,
                misses=self.misses,
                evictions=self.evictions,
                weight_patches=self.patches,
                patched_elements=self.patched_elements,
                patch_bytes=self.patch_bytes,
            )
            if self.policy in ("closure", "closure_refault"):
                limits = self.automatic_limits
                if self.per_device_limit is not None:
                    limits = dict.fromkeys(self.device_bytes, self.per_device_limit)
                excess = sum(
                    max(0, self.device_bytes[d] - size) for d, size in limits.items()
                )
                result["over_budget_bytes"] = max(excess, self.bytes - self.capacity)
                if self.policy == "closure_refault":
                    result.update(
                        refaults=revisits.refaults if revisits else 0,
                        remembered_views=len(revisits.removed) if revisits else 0,
                        boosted_views=len(revisits.bonus) if revisits else 0,
                    )
            if allocations and self.device_bytes:
                # Hits and in-place patches preserve allocation ownership.
                # Active readers require a live snapshot.
                report = None if self.active else self._idle_report
                if report is None:
                    from ._allocation_report import _cooperative

                    report = _cooperative(self, completed=True)
                    if not self.active:
                        self._idle_report = report
                result["allocation_summary"] = report.to_dict()
            return result

    def _drop(self, ident):
        self._retiring.discard(ident)
        self.pending.pop(ident, None)
        self._idle_report = None
        _, allocations = self.entries.pop(ident)
        for addr, size in allocations.items():
            self.references[addr] -= 1
            if self.references[addr] == 0:
                del self.references[addr]
                self.bytes -= size
                self.device_bytes[addr[0]] -= size

    def _forget(self, graph_key, weights):
        if self._revisits is not None:
            self._revisits.reset(graph_key, weights)
        # Keep the last 32 *completion* positions even after a graph goes
        # away. When only weights change, topology-only demand survives.
        history = deque(maxlen=_HISTORY)
        for signature, keys in self.history:
            kept = frozenset(
                k
                for k in keys
                if k[0] is not graph_key
                or (weights is not None and k[1] not in weights)
            )
            history.append((signature if kept else None, kept))
        self.history = history

    def _queue_patch(self, ident, dirty, limit):
        # Share the first int32 batch across views. If topology-only reads
        # intervene, append subsequent batches to one private buffer per view.
        pending = self.pending.get(ident)
        if pending is None:
            if dirty.size > limit:
                return False
            self.pending[ident] = [dirty]
        else:
            if len(pending) == 1:
                pending.append(bytearray())
            first, tail = pending
            if first.size + len(tail) // 4 + dirty.size > limit:
                return False
            positions = np.ascontiguousarray(dirty, dtype=np.int32)
            tail.extend(memoryview(positions).cast("B"))
        return True

    def invalidate_weights(self, graph_key, weights, changes, *, byte_rank=False):
        self.check_reentry()
        with self.inspection():
            if self.policy in ("closure", "closure_refault"):
                self._forget(graph_key, weights)
            for ident, (target, _) in tuple(self.entries.items()):
                key, weight, _, view = ident
                if key is not graph_key or weight not in weights:
                    continue
                dirty = changes.get(weight)
                if (
                    byte_rank
                    and weight in changes
                    and isinstance(view, tuple)
                    and view[0] == "compiled.csr"
                    and hasattr(target, "_update_shape")
                ):
                    nodes, edges = target._update_shape
                    # A full refresh is encoded by an empty list. Stop
                    # collecting positions once a byte column is cheaper.
                    if ident in self.pending and not self.pending[ident]:
                        continue
                    limit = min(nodes, 1 << 20, (edges - 1) // 5)
                    if dirty is None or not self._queue_patch(ident, dirty, limit):
                        self.pending[ident] = []
                    continue
                if (
                    dirty is not None
                    and isinstance(view, tuple)
                    and byte_rank
                    and view[0] == "rank.byte"
                    and target.costs is not None
                ):
                    # Bound the number of host rows to rescan. A projected
                    # FP64 factor table is rebuilt, since one strength update
                    # changes every outgoing probability for that source.
                    limit = min(16384, target.factors.size // 16)
                    if self._queue_patch(ident, dirty, limit):
                        continue
                if (
                    dirty is not None
                    and isinstance(view, tuple)
                    and view[0] == "forward.weights"
                ):
                    # A complete upload is cheaper beyond this crossover point.
                    limit = (target.nbytes - 1) // (4 + target.dtype.itemsize)
                    if self._queue_patch(ident, dirty, min(1 << 20, limit)):
                        continue
                self._drop(ident)

    def discard(self, graph_key, weights=None):
        self.check_reentry()
        with self.inspection():
            self._discard(graph_key, weights)

    def _discard(self, graph_key, weights):
        # A new topology can reuse the same (device, view name). Never
        # transfer demand from incompatible versions of that layout.
        if self.policy in ("closure", "closure_refault"):
            self._forget(graph_key, weights)
        elif weights is None:
            self.history = deque(
                (
                    (signature, keys)
                    for signature, keys in self.history
                    if all(k[0] is not graph_key for k in keys)
                ),
                maxlen=self.history.maxlen,
            )
        for ident in list(self.entries):
            if ident[0] is graph_key and (weights is None or ident[1] in weights):
                self._drop(ident)
