"""Replay the cooperative cache against a small allocation-level reference.

This checks the online policy, not the minimum-loss offline solution. The
reference re-counts live addresses after each candidate removal and prices
each distinct request signature with rational arithmetic. No GPU is needed.
"""

import argparse
import json
import random

from collections import Counter
from collections import defaultdict
from fractions import Fraction
from itertools import accumulate
from types import SimpleNamespace

from easygraph.gpu._cooperative import _request_key
from easygraph.gpu._retained_views import DeviceViews


def require(ok, description):
    if not ok:
        raise AssertionError(description)


def owners(live, columns):
    pairs = defaultdict(set)
    for key in live:
        for address in columns[key]:
            pairs[address].add(key)
    return pairs


def choose(live, columns, size, protected, deficit, recent, boost):
    blocks = owners(live, columns)
    idle = set(live) - protected
    candidates = dict.fromkeys(frozenset([k]) for k in live if k in idle)
    candidates.update(
        (frozenset(keys), None) for keys in blocks.values() if keys <= idle
    )
    matches = defaultdict(set)
    for signature, used in recent:
        matches[signature].update(used)
    count = Counter(signature for signature, _ in recent)
    count[recent[-1][0]] *= 2

    def evaluate(group):
        remaining = owners([x for x in live if x not in group], columns)
        freed = sum(size[b] for b in blocks.keys() - remaining.keys())
        if not freed:
            return None
        unseen = set(group)
        units = 0
        for signature, frequency in count.items():
            hit = matches[signature] & group
            if hit:
                units += frequency * max(boost.get(x, 32) for x in hit)
                unseen.difference_update(hit)
        units += sum(boost.get(x, 32) for x in unseen)
        price = Fraction(units, 32 * min(freed, deficit))
        tie = max(live.index(x) for x in group), len(group)
        return price, tie

    seeds = [key for key in candidates if evaluate(key) is not None]
    if not seeds:
        return ()
    # Include all prefixes, even after one is sufficient. A larger union
    # can only lose demand after its useful release has reached the cap.
    seeds.sort(key=evaluate)
    groups = seeds + list(accumulate(seeds, frozenset.union))
    return min(groups, key=evaluate)


def exercise(seed, policy, counts, width=None):
    rng = random.Random(seed)
    cache = DeviceViews(1 << 30)
    cache.policy = policy
    labels = (-1, -2, 0, 1, 2**61 - 1)
    state = SimpleNamespace(
        key=object(), generation=0, index={label: i for i, label in enumerate(labels)}
    )
    devices = (
        range(rng.choice((1, 2, 2, 3)))
        if width is None
        else rng.sample(range(2 * width + 1), width)
    )
    size = {
        (d, i): rng.choice((8, 16, 48, 64, 120, 256))
        for d in devices
        for i in range(1, 6)
    }
    # Numeric addresses deliberately overlap across devices.
    columns = {
        (state.key, None, d, k): [
            (d, i) for i in rng.sample(range(1, 6), rng.randint(1, 3))
        ]
        for d in devices
        for k in range(rng.randint(2, 5))
    }
    keys = list(columns)
    by_device = {d: [key for key in keys if key[2] == d] for d in devices}
    live, history, removed, bonus = [], [], {}, {}
    total = Counter()
    revisit = policy == "closure_refault"

    def access(key):
        if key in live:
            total["hits"] += 1
            live.remove(key)
        else:
            total["misses"] += 1
        live.append(key)
        buffers = [
            SimpleNamespace(_device_allocation=(b[1], size[b])) for b in columns[key]
        ]
        cache.get(*key, lambda: buffers)

    def check_boundary(protected):
        for d in (*devices, None):
            limit = cache.capacity if d is None else cache.automatic_limits[d]
            while True:
                selected = [k for k in live if d is None or k[2] == d]
                before = owners(selected, columns)
                deficit = sum(size[b] for b in before) - limit
                if deficit <= 0:
                    break
                group = choose(
                    selected,
                    columns,
                    size,
                    protected,
                    deficit,
                    history[-32:],
                    {
                        k: units
                        for k, (expiry, units) in bonus.items()
                        if expiry >= step
                    },
                )
                if not group:
                    require(bool(protected), "infeasible even without readers")
                    counts["protected_deficits"] += 1
                    break
                counts["decisions"] += 1
                if len(group) > 1:
                    counts["joint_removals"] += 1
                for key in group:
                    live.remove(key)
                    removed[key] = step
                    bonus.pop(key, None)
                    total["evictions"] += 1
                gone = before.keys() - owners(live, columns).keys()
                total["released_bytes"] += sum(size[b] for b in gone)

        actual = owners(live, columns)
        require(set(cache.active) == protected, "live leases")
        require(live == list(cache.entries), ("retained entries", step))
        require(
            cache.references == {b: len(v) for b, v in actual.items()},
            "reference counts",
        )
        require(cache.bytes == sum(size[b] for b in actual), "physical footprint")
        for device in devices:
            used = sum(size[b] for b in actual if b[0] == device)
            require(cache.device_bytes[device] == used, "per-device footprint")
        stats = cache.stats()
        for field in ("hits", "misses", "evictions", "released_bytes"):
            require(stats[field] == total[field], (field, stats[field], total[field]))
        if revisit:
            require(stats["refaults"] == total["refaults"], "refaults")
            require(
                stats["boosted_views"] == sum(e >= step for e, _ in bonus.values()),
                "boosts",
            )
            require(
                stats["remembered_views"]
                == sum(step - t <= 32 for t in removed.values()),
                "ghosts",
            )
        counts["boundaries"] += 1

    for step in range(1, 65):
        # Allow the new data to enter, then enforce the selected budgets
        # at completion and again when the overlapping reader releases it.
        cache.automatic_limits = {}
        cache.capacity = 1 << 30
        source = rng.choice(labels)
        if width is None:
            visits = rng.sample(keys, rng.randint(1, min(len(keys), 4)))
            held = rng.sample(keys, rng.randrange(3))
        else:
            # One request can touch a shared input and a private view on
            # every device, even if their local byte limits differ.
            visits = []
            for d in rng.sample(devices, width):
                visits.extend(rng.sample(by_device[d], rng.randint(1, 2)))
            held = rng.sample(keys, rng.randrange(width + 1))
        with cache.request(record=False):
            for key in held:
                access(key)
            with cache.request(_request_key(state, "bfs", {"source": source})):
                for key in visits:
                    access(key)
                cache.capacity = rng.choice((0, 192, 384, 512, 4096))
                if width is not None:
                    cache.capacity *= width
                cache.automatic_limits = {
                    d: rng.choice((64, 128, 256, 512, 4096)) for d in devices
                }
            history.append((source, set(visits)))
            if revisit:
                for key in visits:
                    last = removed.pop(key, None)
                    if last is not None and step - last <= 32:
                        total["refaults"] += 1
                        if step - last < 32:
                            bonus[key] = (step + 31, 64 - (step - last))
            check_boundary(set(held))
        check_boundary(set())
    counts.update(total)
    counts["requests"] += len(history)
    counts["cases"] += 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=int, default=64)
    parser.add_argument("--seed", type=int, default=9538)
    parser.add_argument(
        "--devices",
        type=int,
        choices=range(1, 9),
        help="Replay each request on this many logical devices, in shuffled order",
    )
    args = parser.parse_args()
    if args.cases < 1:
        parser.error("--cases must be positive")
    for policy in ("closure", "closure_refault"):
        counts = Counter()
        if args.devices is not None:
            counts["devices"] = args.devices
        for seed in range(args.seed, args.seed + args.cases):
            try:
                exercise(seed, policy, counts, args.devices)
            except Exception as error:
                raise AssertionError(
                    f"{policy} seed {seed} devices {args.devices}"
                ) from error
        print(json.dumps(dict(policy=policy, seed=args.seed, **counts), sort_keys=True))


if __name__ == "__main__":
    main()
