"""CPU checks of the arena's host snapshots, transfer packets and PR admission."""
import os
import subprocess
import sys

from pathlib import Path


# Import the real arena in isolation so the CuPy stub cannot escape this test.
HOST = """
import math
import sys
import types
import numpy as np

def no_cuda(*args, **kwargs):
    raise AssertionError('Unexpected CUDA call')

cp = types.ModuleType('cupy')
cp.RawModule = cp.RawKernel = no_cuda
sys.modules['cupy'] = cp
from easygraph.gpu._arena.bulk_assign import commit_set_edges
from easygraph.gpu._arena.input_hotpath.csr_session import CSRInput
from easygraph.gpu._arena.input_hotpath.owned_csr_v6 import OwnedCSRStore
from easygraph.gpu._arena.round2_topology.gpu_adapter import GraphAdapter
from easygraph.gpu._arena.round4_switch.journal import Mutation
from easygraph.gpu._arena.round8_columns.delta import prepare_delta
from easygraph.gpu._arena.round8_host.packet import make_packet

def register(nodes, row, col, weights):
    store = OwnedCSRStore(1 << 20, host_index_budget_bytes=0)
    ref = store.register('g', nodes, CSRInput(np.asarray(row), np.asarray(col)), weights)
    return store, ref

def packet(store, plan):
    old, new = plan.old_snapshot.host_state, plan.new_snapshot.host_state
    delta, cert, _ = prepare_delta(store, plan.ref, old, new, plan.changes)
    kinds = {('source_sum', 'message_count'), ('weight', 'message_count')}
    if old.m == new.m:
        kinds.add(('out_weight', 'message_count'))
    return make_packet(old.outgoing, old.incoming, new, delta, kinds,
                       index=store.index, certificate=cert).arrays
"""


def run_host(tmp_path, script):
    source = Path(__file__).resolve().parents[2]
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONPATH=os.pathsep.join([str(source), *map(str, sys.path)]),
    )
    subprocess.run(
        [sys.executable, "-B", "-c", HOST + script],
        env=env,
        cwd=tmp_path,
        check=True,
        timeout=30,
    )


def test_rank_threshold_across_flushes_and_incremental_transfer(tmp_path):
    run_host(
        tmp_path,
        """
from easygraph.gpu._arena.round7_recovery.host_authority_v2 import VectorJournalStore
from easygraph.gpu._arena.round8_cold.authority import ColdStore
from easygraph.gpu._arena.round8_columns.authority import Store
from easygraph.gpu._arena.round8_host.host_authority import Store as HostStore

threshold, tiny = 1e-15, 2.0**-104
total = math.fsum([threshold] + [tiny]*7)
assert total > threshold

def star(first):
    return register(np.arange(9), [0] + [8]*9, np.arange(1, 9), [first] + [tiny]*7)

cold, ref = star(threshold)
expected = cold.snapshot(ref).host_state.sums.copy()
np.testing.assert_array_equal(expected, [total] + [0.]*8)
expected[1] = 1.
for split in (False, True):
    store, ref = star(1.)
    commit_set_edges(store, ref, np.array([[1, 2]]), 1.)
    if split:
        store.flush(ref)  # A topology query such as BFS forces this flush.
    commit_set_edges(store, ref, np.array([[0, 1]]), threshold)
    np.testing.assert_array_equal(store.flush(ref).new_snapshot.host_state.sums, expected)

store, ref = star(1.)
commit_set_edges(store, ref, np.array([[0, 1]]), threshold)
old = store.flush(ref).new_snapshot.host_state
resident = old.sums.copy()
commit_set_edges(store, ref, np.array([[1, 2]]), 1.)
plan = store.flush(ref)
patch = packet(store, plan)
np.testing.assert_array_equal(patch['sum_positions'], [1])
resident[patch['sum_positions']] = patch['sum_values']
new = plan.new_snapshot.host_state
np.testing.assert_array_equal(resident, new.sums)
np.testing.assert_array_equal(resident, expected)
np.testing.assert_array_equal(old.sums, [total] + [0.]*8)
# One iteration from uniform rank. Only source 0 contributes to node 1.
for sums in (resident, new.sums):
    active = sums > threshold
    base = (0.15 + 0.85 * np.count_nonzero(~active) / 9) / 9
    rank = base + (0.85 * new.in_weight[0] / sums[0] / 9 if active[0] else 0.)
    assert math.isclose(rank, (0.15 + 0.85 * (7/9 + threshold/total)) / 9, rel_tol=1e-15)
store.discard(ref)
np.testing.assert_array_equal(store.flush(ref).new_snapshot.host_state.sums, expected)

# The direct COO and tuple journals must agree with the owned CSR path.
pairs = np.column_stack((np.zeros(8, int), np.arange(1, 9)))
for factory in (VectorJournalStore, HostStore, ColdStore, Store):
    store = factory(1 << 20)
    ref = store.register('g', np.arange(9), pairs, [threshold] + [tiny]*7)
    resident = store.snapshot(ref).host_state.sums.copy()
    assert resident[0] == total
    store.commit(ref, [Mutation('insert', 1, 2)])
    plan = store.flush(ref)
    if isinstance(store, HostStore):
        patch = packet(store, plan)
        np.testing.assert_array_equal(patch['sum_positions'], [1])
        resident[patch['sum_positions']] = patch['sum_values']
        np.testing.assert_array_equal(resident, plan.new_snapshot.host_state.sums)
    store.discard(ref)
    rebuilt = store.flush(ref).new_snapshot.host_state.sums
    np.testing.assert_array_equal(plan.new_snapshot.host_state.sums, rebuilt)
    np.testing.assert_array_equal(rebuilt, expected)
    for weight in (0., tiny):
        store.commit(ref, [Mutation('set', 0, v, weight) for v in range(2, 9)])
        assert store.flush(ref).new_snapshot.host_state.sums[0] == (threshold if not weight else total)
""",
    )


def test_first_sparse_assignments_keep_compact_csr(tmp_path):
    run_host(
        tmp_path,
        """
m = 4096
nodes = np.arange(m + 1)
for count in (63, 64):
    sources = np.r_[0:32, m-32:m][:count]
    pairs = np.column_stack((sources, sources+1))
    for weight, version in ((1., 0), (2., 1)):
        store, ref = register(nodes, np.r_[nodes, m], nodes[1:], np.ones(m))
        base = store._record(ref).base_edges
        old = store.snapshot(ref)
        receipt = commit_set_edges(store, ref, pairs, weight)
        assert receipt.version == store.version(ref) == version
        assert receipt.changed_edges == (count if version else 0)
        assert base._expanded_pairs is None and base._expanded_keys is None
        plan = store.flush(ref)
        if weight == 1.:
            assert plan.new_snapshot is old and not store.peek_pending(ref)
        else:
            patch = packet(store, plan)
            expected = np.ones(m)
            expected[sources] = weight
            np.testing.assert_array_equal(old.host_state.values, 1.)
            np.testing.assert_array_equal(plan.new_snapshot.host_state.sums, np.r_[expected, 0.])
            np.testing.assert_array_equal(patch['out_weight_positions'], sources)
        assert base._expanded_pairs is None and base._expanded_keys is None
        current = store._record(ref).base_edges
        assert current._expanded_pairs is None and current._expanded_keys is None
        assert store.index.count['builds'] == 0
""",
    )


def test_sparse_packets_with_room_for_only_one_direction(tmp_path):
    run_host(
        tmp_path,
        """
nodes = np.arange(512)
row = np.arange(513)*8
col = np.tile(np.arange(8), 512)
# Without a shared certificate the packet must look up both directions.
store = OwnedCSRStore(1 << 20, host_index_budget_bytes=8*len(col), producer='cached')
tiny = 2.**-104
ref = store.register('g', nodes, CSRInput(row, col), np.full(len(col), tiny))
src = np.arange(64)*8
dst = np.arange(64) % 8
pairs = np.column_stack((src, dst))
for offset in (2., 1e-15):
    costs = src + offset
    commit_set_edges(store, ref, pairs, costs)
    plan = store.flush(ref)
    patch = packet(store, plan)
    np.testing.assert_array_equal(patch['out_weight_positions'], src*8 + dst)
    np.testing.assert_array_equal(patch['weight_positions'], dst*512 + src)
    np.testing.assert_array_equal(patch['weight_values'], costs)
    expected = [math.fsum([cost] + [tiny]*7) for cost in costs]
    np.testing.assert_array_equal(plan.new_snapshot.host_state.sums[src], expected)
stats = store.stats()['host_index']
assert stats.get('evictions', 0) == 0 and stats.get('builds', 0) <= 1, stats
""",
    )


def test_attribute_positions_and_shortest_path_inputs_at_index_cutoff(tmp_path):
    run_host(
        tmp_path,
        """
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

nodes = np.arange(131) + (1 << 35)
for count in (63, 64):
    store, ref = register(nodes, np.r_[np.arange(131), 130], np.arange(1, 131), np.ones(130))
    # A back edge changes both the stable ID order and the incoming positions.
    commit_set_edges(store, ref, nodes[[[1, 0]]], 1.)
    old = store.flush(ref).new_snapshot.host_state
    sources = np.arange(count)*2
    pairs = np.column_stack((nodes[sources], nodes[sources+1]))
    costs = np.arange(count) + 2.
    commit_set_edges(store, ref, np.vstack((pairs[:1], pairs)), np.r_[99., costs])
    plan = store.flush(ref)
    patch = packet(store, plan)
    assert store.index.count['builds'] == 0
    new = plan.new_snapshot.host_state
    np.testing.assert_array_equal(patch['weight_positions'], sources + 1)
    np.testing.assert_array_equal(new.in_weight, new.values[new.incoming.ids])
    incoming = old.in_weight.copy()
    incoming[patch['weight_positions']] = patch['weight_values']
    np.testing.assert_array_equal(incoming, new.in_weight)
    np.testing.assert_array_equal(old.in_weight, 1.)
    graph = GraphAdapter(new)
    weights = graph.get(graph.key('out_weight', 'message_count'))
    matrix = csr_matrix((weights, new.outgoing.col, new.outgoing.row), shape=(131, 131))
    expected = np.ones(130)
    expected[sources] = costs
    np.testing.assert_array_equal(dijkstra(matrix, indices=0), np.r_[0., expected.cumsum()])
    expected[1] += 1.
    np.testing.assert_array_equal(new.sums, np.r_[expected, 0.])
""",
    )


def test_missing_delete_keeps_compact_csr_and_version(tmp_path):
    run_host(
        tmp_path,
        """
nodes = np.array([-10, -2, 1, 1 << 40])
store, ref = register(nodes, [0, 2, 2, 3, 3], [1, 3, 3], [0., 5., 7.])
base = store._record(ref).base_edges
old = store.snapshot(ref)
assert commit_set_edges(store, ref, np.array([[-10, -2]]), 0.).version == 0
receipt = store.commit(ref, [Mutation('delete', -2, 1)])
assert receipt.changed_edges == receipt.version == store.version(ref) == 0
assert store.snapshot(ref) is old and not store.peek_pending(ref)
assert base._expanded_pairs is None and base._expanded_keys is None
receipt = store.commit(ref, [Mutation('delete', -10, 1 << 40)])
assert receipt.changed_edges == receipt.version == 1
assert base._expanded_pairs is None and base._expanded_keys is None
new = store.flush(ref).new_snapshot.host_state
np.testing.assert_array_equal(new.outgoing.row, [0, 1, 1, 2, 2])
np.testing.assert_array_equal(new.outgoing.col, [1, 3])
np.testing.assert_array_equal(new.sums, [0., 0., 7., 0.])
np.testing.assert_array_equal(old.host_state.values, [0., 5., 7.])
store.commit(ref, [Mutation('delete', -10, -2), Mutation('delete', 1, 1 << 40)])
empty = store.flush(ref).new_snapshot.host_state
np.testing.assert_array_equal(empty.outgoing.row, np.zeros(5))
np.testing.assert_array_equal(empty.sums, np.zeros(4))
""",
    )
