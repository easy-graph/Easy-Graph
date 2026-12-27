"""Check cooperative A-Retain against an independent request-by-request model."""

from random import Random
from types import SimpleNamespace

import pytest

import easygraph as eg

from easygraph.gpu import _cooperative
from easygraph.gpu._retained_views import DeviceViews
from easygraph.gpu._retained_views import _Revisits


def view(addr, size):
    return SimpleNamespace(
        data=SimpleNamespace(mem=SimpleNamespace(ptr=addr, size=size))
    )


def _cache():
    cache = DeviceViews(4096)
    cache.policy = "closure_refault"
    return cache


@pytest.mark.parametrize(
    "age,observed,boosted", [(1, 1, 1), (31, 1, 1), (32, 1, 0), (33, 0, 0)]
)
def test_revisit_is_timed_in_successful_requests_and_expires(age, observed, boosted):
    cache = _cache()
    key = object()

    def query():
        with cache.request("rank"):
            cache.get(key, None, 0, "rows", lambda: view(42, 512))

    query()
    cache.capacity = 0
    cache._trim()
    assert cache.stats()["remembered_views"] == 1
    cache.capacity = 512
    for _ in range(age - 1):
        with cache.request("other"):
            pass
    with pytest.raises(RuntimeError), cache.request("failed"):
        raise RuntimeError()
    query()
    result = cache.stats()
    assert result["refaults"] == observed and result["boosted_views"] == boosted
    assert result["remembered_views"] == 0
    for _ in range(32):
        query()
    assert cache.stats()["boosted_views"] == 0


def test_payload_edits_keep_only_reusable_indices_and_no_ghost_allocations():
    cache = _cache()
    key = object()

    def access():
        with cache.request("read"):
            cache.get(key, None, 0, "csr", lambda: view(1, 64))
            cache.get(key, "weight", 0, "cost", lambda: view(2, 32))

    access()
    cache.capacity = 0
    cache._trim()
    cache.invalidate_weights(key, {"weight"}, {})
    assert cache.stats()["remembered_views"] == 1
    assert cache.history[-1][1] == frozenset({(key, None, 0, "csr")})
    cache.capacity = 96
    access()
    assert cache.stats()["refaults"] == 1
    cache.discard(key)
    access()
    assert cache.stats()["boosted_views"] == 0
    assert cache.stats()["refaults"] == 1


@pytest.mark.parametrize("policy,winner", [("closure", "b"), ("closure_refault", "a")])
def test_revisit_changes_choice_and_does_not_free_active_aliases(policy, winner):
    with eg.gpu.use(cache_bytes=128, per_device_limit=96, retention=policy):
        c = _cooperative.current().cache
        key = object()

        # A twice including a quick revisit, B twice including latest.
        # Keep B as a third hit but no longer the latest. A then wins only
        # if its multiplier exceeds 1.5.
        def run(label):
            with c.request(label):
                c.get(key, None, 0, label, lambda: view(ord(label), 64))

        run("a")
        c.per_device_limit = 0
        c._trim()
        c.per_device_limit = 128
        run("a")
        for _ in range(3):
            run("b")
        with c.request("other"):
            pass
        c.per_device_limit = 96
        c._trim()
        assert [k[-1] for k in c.entries] == [winner]
        with c.request("protect"):
            c.get(key, None, 0, winner, lambda: None)
            c.get(key, None, 0, "alias", lambda: view(ord(winner), 64))
            c.get(key, None, 1, "copy", lambda: view(ord(winner), 64))
            c.per_device_limit = 0
            c._trim()
            assert eg.gpu.cache_info()["over_budget_bytes"] == 128
            assert c.bytes == 128 and len(c.entries) == 3
        assert eg.gpu.cache_info()["over_budget_bytes"] == 0
        assert c.bytes == 0 and not c.entries


def test_shared_signature_gets_maximum_bonus_not_sum():
    # Compare the loss induced by arbitrary groups to an explicit sum over
    # the latest 32 requests. The same holder can serve multiple signatures.
    rng = Random(9090)
    for _ in range(100):
        keys = list(range(8))
        history = [
            (rng.randrange(6), set(rng.sample(keys, rng.randrange(4))))
            for _ in range(rng.randrange(1, 33))
        ]
        revisits = _Revisits()
        factors = {key: rng.randrange(32) for key in keys}
        revisits.bonus.update({key: (1, n) for key, n in factors.items() if n})
        demand = {}
        for i, (signature, _) in enumerate(history):
            matches = set().union(*(m for sig, m in history if sig == signature))
            bits = 1 << i
            if signature == history[-1][0]:
                bits |= 1 << (i + len(history))
            for key in matches:
                demand[key] = demand.get(key, 0) | bits
        unmatched = revisits.apply(demand)
        for _ in range(6):
            group = set(rng.sample(keys, rng.randrange(1, 9)))
            raw = 0
            for k in group:
                raw |= demand.get(k, 0)
            amount = (
                format(raw & (2**64 - 1), "b").count("1")
                + format(raw >> 64, "b").count("1") / 32
            )
            amount += sum(1 + unmatched.get(k, 0) for k in group if k not in demand)
            expected = 0
            unknown = group.copy()
            for sig, _ in history:
                affected = (
                    set().union(*(m for other, m in history if sig == other)) & group
                )
                unknown -= affected
                boost = max((1 + factors[k] / 32 for k in affected), default=0)
                expected += boost * (2 if sig == history[-1][0] else 1)
            expected += sum(1 + factors[k] / 32 for k in unknown)
            assert expected == amount


@pytest.mark.parametrize("policy", ["closure", "closure_refault", "demand"])
def test_distinct_sources_keep_separate_demand_when_python_hashes_match(policy):
    # Both Python integers hash to -2. A repeat of the latest signature
    # earns two votes. Four uses of the other one must still win.
    state = SimpleNamespace(key=object(), generation=0, index={-1: 0, -2: 1})
    cache = _cache()
    cache.policy = policy
    for source in (-1, -1, -1, -1, -2):
        request = _cooperative._request_key(state, "bfs", {"source": source})
        with cache.request(request):
            cache.get(state.key, None, 0, source, lambda i=source: view(100 + i, 64))
    cache.per_device_limit = 64
    cache._trim()
    assert list(cache.entries) == [(state.key, None, 0, -1)]
    assert cache.released_bytes == 64


def test_request_history_preserves_node_identity_without_retaining_labels():
    import gc

    from weakref import ref

    class Label:
        def __hash__(self):
            return 0

    a, b = Label(), Label()
    state = SimpleNamespace(key=object(), generation=0, index={a: 0, b: 1})
    make = _cooperative._request_key
    request = make(state, "sssp", {"sources": [a, b], "weight": "w"})
    assert request == make(state, "sssp", {"weight": "w", "sources": (a, b)})
    assert request != make(state, "sssp", {"sources": [b, a], "weight": "w"})
    assert request != make(state, "sssp", {"sources": [a, b], "weight": "other"})
    state.generation += 1
    assert request != make(state, "sssp", {"sources": [a, b], "weight": "w"})
    first, second = ref(a), ref(b)
    del a, b, state
    gc.collect()
    assert first() is second() is None


@pytest.mark.parametrize("length", [1, 256, 257, 8192, 8193, 16387])
def test_selection_order_and_repetitions_across_chunk_boundaries(length):
    import numpy as np

    from easygraph.gpu._compact import _RangeIndex

    state = SimpleNamespace(
        key=object(), generation=0, compact=True, index=_RangeIndex(length + 2)
    )

    def request(labels):
        return _cooperative._request_key(state, "bc", {"sources": labels})

    a = np.repeat(np.arange(length, dtype="i8"), 2)[::2]
    b = np.arange(length, dtype=">u4")[::-1]
    expected = request(a)
    assert expected == request(a.tolist()) == request(tuple(a))
    assert expected == request(b[::-1])
    changed = a.copy()
    changed[-1] = 0 if length > 1 else 1
    assert expected != request(changed)
    assert expected != request(a[:-1])
    if length > 1:
        assert expected != request(b)


def test_planned_tie_uses_recency_for_equal_alias_groups():
    # Both buffers are priced at (64 + 16 MiB) * (1/3 + 1/5 + 1/7).
    # Vary the keys so the hash table visits the three holders in
    # different orders. Rounding in one group must not change the tie.
    graphs = [0, 1, 2]
    jobs = [None] * 7
    for position, g in zip([2, 4, 6], graphs):
        jobs[position] = (0, g, "bfs", 0, {})
    for layout in range(32):
        cache = DeviceViews(128)
        cache.policy = "planned"
        with cache.plan(jobs, 1):
            for g in graphs:
                cache.bind(g, g)
            with cache.request(record=False):
                for addr in (1, 2):
                    for g in graphs:
                        key = 10 * layout + 3 * addr + g
                        cache.get(g, None, 0, key, lambda ptr=addr: view(ptr, 64))
                cache.capacity = 64
            assert cache.references == {(0, 2): 3}
            assert cache.released_bytes == 64


def test_planned_tie_is_unchanged_across_equally_priced_device_prefixes():
    # Three identical groups of owners benefit equally from being retained.
    # Even if all bytes are requested, the first legal step should prefer
    # the oldest group, not a larger prefix due to a rounding error.
    graphs = [0, 1, 2]
    jobs = [None] * 7
    for position, g in zip([2, 4, 6], graphs):
        jobs[position] = (0, g, "bfs", 0, {})
    for size in (1, 3, 4, 8, 64, 128, 511, 4096, 1 << 31):
        cache = DeviceViews(3 * size)
        cache.policy = "planned"
        with cache.plan(jobs, 1):
            for g in graphs:
                cache.bind(g, g)
            for d in (25, 16, 0):
                for g in graphs:
                    cache.get(g, None, d, "index", lambda: view(1, size))
            removed = cache._victims(None, 3 * size)
            assert len(removed) == 3 and {key[2] for key in removed} == {25}


def test_planned_tie_with_sparse_and_distant_revisits():
    # One shared allocation per device. Sum of reciprocal prime distances
    # has a denominator above 128 bits. There is no reason to drop both.
    steps = (
        89,
        97,
        101,
        103,
        107,
        109,
        113,
        127,
        131,
        137,
        139,
        149,
        151,
        157,
        163,
        167,
        173,
        179,
        181,
        191,
        193,
        197,
    )
    jobs = [None] * steps[-1]
    for d in steps:
        jobs[d - 1] = (0, d, "bfs", 0, {})
    cache = DeviceViews(128)
    cache.policy = "planned"
    with cache.plan(jobs, 1):
        for g in steps:
            cache.bind(g, g)
        for device in (7, 3):
            for g in steps:
                cache.get(g, None, device, "index", lambda: view(1, 64))
        first = cache._victims(None, 128)
        assert len(first) == len(steps)
        assert {key[2] for key in first} == {7}
