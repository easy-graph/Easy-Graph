# Reuse graph inputs and manage GPU memory

Use `eg.gpu.use()` around ordinary EasyGraph calls to reuse graph layouts.
Native sessions can also retain workspace. Each `eg.gpu.run` or `G.run`
computes fresh results on the current graph. The `keep` option controls
which results you can read after a run.

## Use the same workflow with a native session

Choose `backend="native"` to keep one group of CUDA devices across all
steps of a call. Execution requires the Linux CUDA-enabled C++ build. A
CPU extension can prepare inputs but cannot run native GPU queries.
The default `backend="auto"` can choose devices per step on ordinary
graphs. A prepared host snapshot selects the native backend automatically.

```python
import easygraph as eg

G = eg.DiGraph()
G.add_weighted_edges_from([("a", "b", 2), ("b", "c", 1), ("a", "c", 8)])
H = eg.DiGraph()
H.add_edge("a", "d", weight=3)
options = dict(source="a", backend="native", count=1, cycles=1)
print(eg.gpu.run(G, "w1", dry_run=True, **options))
first = eg.gpu.run(G, "w1", **options)
assert first.last("bfs")["c"] == 1
assert first.last("sssp")["a"]["c"] == 3

repeat = eg.gpu.run(
    (G, H), "w2", updates=[[("a", "c", 2)]], beta=0.25, **options
)
assert repeat.last("sssp")["a"]["c"] == 2
assert G["a"]["c"]["weight"] == 2
print(repeat.cache["workflow_devices"], repeat.cache["released_bytes"])
```

- W1 runs PageRank, weak components, BFS and SSSP on one graph.
- W2 runs BFS on G, changes G's weights, runs SSSP on G, runs BFS on H
  and repeats SSSP on G. Supply one update batch per cycle. Native W2
  requires distinct graphs.
- W3 visits G, H and a third graph twice per cycle, using BFS then SSSP
  at each visit. W1, W2 and W3 default to two cycles.
- Q3 applies a batch of edge weights to G, then runs BFS, SSSP, WCC and
  weighted PageRank. It runs one cycle per batch. Start with an empty
  batch to read the original weights first.

W2 and Q3 update the first graph. Whether those changes persist depends
on the input.

- Mutable EasyGraph `Graph`, `DiGraph` and `CSRGraph` objects change in
  place. To preserve the original, pass `G.copy()` for `Graph` or `DiGraph`,
  or build a separate `CSRGraph` from the same edges.
- Each run edits a private copy of a NetworkX `Graph` or `DiGraph`. To keep
  changes, convert once with `G = eg.from_networkx(nx_graph)` and reuse `G`.
- A weighted [prepared input](#reuse-a-host-snapshot-across-runs) starts
  each run with its original weights.

For path steps, use an existing source on each graph. Supply
`graph_sources` for different labels. A missing path source in `run`
raises `ValueError` before any update.

```python
changes = [[("a", "c", 4)], [("a", "c", 1)]]
run = eg.gpu.run(
    G.copy(), "q3", source="a", updates=changes, backend="native",
    rank_start="previous",
)
assert run.last("sssp")["a"]["c"] == 1
print(run.last("pr"), run.cache.get("initial_rank_h2d_bytes"))
```

Q3 uses damping 0.85, a global L1 stopping target of 1e-6 and up to
1,000 iterations. The default starts each solve with uniform scores.
With the native backend, `rank_start="previous"` keeps the last rank
vector on the host, normalizes a copy and sends eight bytes per vertex
to the GPUs in total on each subsequent round. The new weights still
require a fresh convergence check. This can reduce iterations. Check
elapsed time as well, since copying and normalizing scores can outweigh
the saved work, especially on small graphs. The vector is needed even
with `keep="none"`. The counter above totals these uploads.

To avoid uploading an initial vector on every cycle, change just the
argument to `rank_start="resident"`. A native Q3 workflow can start from
the last converged scores in each GPU's existing workspace. Each GPU
checks the graph layout, device order, buffer identity and exclusive use
since the last solve. If a single check fails, the entire group starts
uniformly. This also applies after eviction or a competing query. An
explicit `EGMGPU_WORKSPACE_POLICY=per_view` disables this reuse.

This option keeps a weak reference to scratch space. It does not pin
weights, keep an extra host vector or bypass a solve. The same residual
test runs against every new graph version. Look at `initial_rank_resident_bytes`
to distinguish a hit from a uniform restart. It can be zero. A different
initial guess can change the last few digits within the stopping tolerance.

Use `count=2` to ask for two GPUs, omit `count` for selection across widths,
or specify `devices=(1, 0)` for an assigned pair in that order. The native
planner compares groups that fit all steps. Explicit IDs bypass automatic
load selection. A native dry run with explicit IDs can estimate the layout
without CUDA. With a [device snapshot](placement.md#compare-a-saved-machine-from-a-cpu-laptop),
even explicit IDs must be compatible, idle and have enough memory.

Use nonempty simple Graph, DiGraph or CSRGraph inputs. Custom native
sequences accept BFS, WCC, PageRank and SSSP, one source per path step,
one weight attribute throughout and nonnegative costs. Request full results
without `target` or `n_workers`. Native runs accept `output="python"` or
`output="array"`. Device output (`output="cupy"`) requires the ordinary
CUDA path. Only native workflows accept `partition="work"` or a nonzero
`transfer_cache_bytes`. The `previous` and `resident` rank starts require
native Q3.

Directed WCC reuses the outgoing topology when the extension supports it.
Older extensions can use a separate symmetric projection. With
`output="array"`, BFS and WCC return int32 arrays in node order. BFS
marks unreachable vertices with -1. SSSP returns a row of distances
with positive infinity for unreachable vertices.
The session API below keeps its FP64 contract.

`run.cache` reports the group's resident bytes at the last retention
boundary, earlier releases and separate patch, full-upload and copy-on-write
traffic. Each native step reports `new_input_bytes` and `reused_input_bytes`.
The numbers count the physical allocations backing this step's input view,
once per device and allocation ID. Reuse means the storage was resident at
the previous retention boundary. An in-place weight change can reuse storage
and still transfer values. Use the separate transfer counters to measure it.
Workflow totals add these observations across steps. The same bytes can be
reused several times. The native workflow closes its session before returning.
Use `eg.gpu.memory_report(run)` to inspect the recorded allocation totals.

### Consume one result at a time

```python
import easygraph as eg
import numpy as np

G = eg.gpu.from_edgelist([(0, 1, 2), (1, 2, 1), (0, 2, 9)], directed=True)
distances = []
farthest = []

def consume(step):
    if step.operation == "sssp":
        row = step.value[0]
        distances.append(float(row[2]))
        farthest.append(float(row[np.isfinite(row)].max()))

history = eg.gpu.run(
    G, "q3", source=0, updates=[[], [(0, 2, 1)]],
    output="array", keep="none", on_step=consume,
)
assert distances == [3, 1]
assert farthest == [3, 2]
assert all(step.value is None for step in history.steps)
```

The edit shortens the path to vertex 2 from 3 to 1. Vertex 1 still costs
2 to reach, so the greatest finite distance falls from 3 to 2.

The callback receives the completed `StepResult` before the run discards
its value. Use `keep="last"` to retain just the final value, or the default
`keep="all"` to retain all of them. Copy only the information you need.
Treat graph inputs and result objects as read-only inside a callback.
Calls are synchronous and in sequence order, including completed path
transfers that ran concurrently.

Callbacks contribute to workflow time. A callback exception stops further
delivery and propagates to the caller. Already applied updates persist.
A dry run calls no callback. With `on_step`, W1 runs its steps in sequence.
An individual step can still use multiple cards.

### What did the GPUs copy?

Read the fields on each `StepResult`. A zero is a measured zero. `None`
means the step did not report the counter. For a native multi-GPU run,
`run.cache` also sums reported transfers. Use `.get()` for optional keys.

```python
for step in run.steps:
    print(step.cycle, step.operation, step.devices,
          step.staged_payload_bytes, step.peer_payload_bytes)
print(run.cache.get("staged_payload_bytes"), eg.gpu.memory_report(run))
```

| Step field | What counts |
| --- | --- |
| `staged_payload_bytes` | Explicit partition data copied through host memory. A four-byte value copied to the host and back counts as eight bytes. |
| `peer_payload_bytes` | Partition data copied directly between GPUs. |
| `initial_rank_h2d_bytes` | Scores supplied as a host-side starting vector. |
| `initial_rank_resident_bytes` | Scores used in place on the GPUs. This is reuse, with no seed upload. |
| `rank_sum_weight_full_h2d_bytes` | Full uploads of separately managed outgoing weight sums. |
| `rank_sum_patch_h2d_bytes` | Row IDs and replacement totals, separate from edge changes. |
| `rank_sum_cow_d2d_bytes` | Row totals copied on the same GPU to protect another reader. |
| `collective_delivery_bytes` | PageRank halo delivery to remote ranks via NCCL, including padding for equal strides. |
| `wcc_copy_saved_bytes` | Bytes avoided on the same WCC routes relative to eight-byte labels, counting both legs for host staging. |

The inter-device counters exclude control messages, input preparation
and returning the answer. They measure graph payloads. Physical PCIe or
NVLink traffic can differ, including traffic routed internally by NCCL.

## Start with an existing graph

Use `eg.gpu.Session.native` for dynamic state. Each weight commit creates
a new named version. Existing versions remain readable until dropped.
The session uses FP64 weights and supports snapshot registration and
readers. For fixed snapshots, see [`Session.native_static`](#exact-weights-in-a-read-only-workflow).
Use `Session.arena` for a single device with its own byte budget. These
are session constructors. The only `run` backends are `"auto"` and `"native"`.

Prepare the input on the CPU with the C++ extension. This example keeps
the partitions and the new version in memory.

```python
import easygraph as eg

G = eg.DiGraph()
G.add_weighted_edges_from([("a", "b", 2), ("b", "c", 1), ("a", "c", 8)])
devices = (0,)
base = eg.gpu.prepare(G, weight="weight", devices=devices)
topology = base.topology()
source = {"source": base.index("a")}

with eg.gpu.Session.native({"v0": base, "edges": topology}, devices=devices) as s:
    original = s.query("v0", "sssp", source)
    changes = base.updates([("a", "c", 1)])
    s.commit_weights("v0", "v1", changes, storage="native_memory")
    hops = s.query("edges", "bfs", source)
    updated = s.query("v1", "sssp", source)
    assert base.as_dict(hops.values)["c"] == 1
    assert base.as_dict(updated.values)["c"] == 1
    assert base.as_dict(s.query("v0", "sssp", source).values)["c"] == 3

assert base.as_dict(original.values)["c"] == 3
assert original.values.flags.owndata and not original.values.flags.writeable
```

The `nodes` property keeps the original label order. Call `base.index(node)`
for an integer source and `base.as_dict(result.values)` to restore labels.
For large numeric graphs, `eg.gpu.from_csr(ptr, col, weights).prepare()`
uses zero-based IDs and keeps the stored weight column. A snapshot stays
unchanged if you mutate the original graph. For new vertices or edges,
prepare the changed graph and use `s.register_snapshot("v2", snapshot)`.
A topology change requires fresh positions. The new input can have a
different node order.

Select `devices=(0, 1)` for two visible GPUs. Use the same tuple for
preparation and execution. The default runtime resolves communication from
the available transport and connectivity. The optional environment variable
`EGGPU_COMM_BACKEND=host_staging` selects host transfer explicitly. Each
range partition needs fewer than 2^31 stored arcs and a nonempty range of
vertices. Node IDs are signed 32-bit inside kernels.

| Request | Input | Parameters |
| --- | --- | --- |
| `bfs` | `base.topology()` | `{"source": i}` |
| `sssp` | Weighted snapshot | `{"source": i}` |
| `pr` | Unweighted topology | Optional `{"tolerance_l1": 1e-6}` |
| `weighted_pr` | Weighted snapshot | Same global L1 tolerance |
| `wcc` | `base.topology()` on a directed graph | `{"projection": "weak"}` |
| `wcc` | Already symmetric `eg.gpu.prepare(G, projection="weak", devices=devices)` | None |

A native `pr` or `weighted_pr` request also accepts `{"nstart": scores}`.
Supply a one-dimensional vector in the snapshot's vertex order. All values
must be real, finite and nonnegative, with positive total mass. The request
freezes and normalizes the input. Keep vertex order fixed across versions
when passing in the preceding result. Check `answer.backend_metrics` for
`iterations` and `initial_rank_h2d_bytes`. No initial scores are cached
as a substitute for a solve.

The native session sums dangling mass and the stopping residual in a fixed
order on each card. Look for `ordered_local_sums` in the metrics. Each
block writes one partial sum into the exclusive worker workspace. A final
reduction reads those partials in index order. Its temporary storage is
included in the retained workspace count. Compare bit patterns only when
repeating the same input, build, layout, pull policy and transport. With
different partitions or transports, compare the equation residual instead.

On one or more devices the weak projection joins the endpoints of each
stored arc. It can use the same outgoing rows as BFS. On multiple devices
each owner sends its labels to remote copies and accepts smaller labels
from those copies in a second exchange. This also handles a cut edge
stored in just one direction. A separate symmetric CSR can trade extra
memory for a different communication pattern. Both paths return the minimum
internal vertex ID in each component. Map those IDs through `base.nodes`.

### Choosing consecutive ranges

With `partition="vertices"` (the default), the row counts differ by at
most one. If a small set of high-degree vertices sits near one end of
the CSR, try `partition="work"` with multiple GPUs. It places each cut
near the matching fraction of vertices plus stored arcs, leaving at least
one row per device. This takes a binary search per cut. It keeps the
original IDs and never splits a row. It can increase the number of remote
neighbors, so compare both layouts with the actual workload.

For one call use `eg.gpu.run(G, "w1", source=s, backend="native", count=2,
partition="work")`. The same option works with `eg.gpu.prepare`,
`CSRGraph.prepare`, `CSRGraph.write_partitions` and
`easygraph.gpu.io.write_partitioned_graph`. All accept logical IDs in the requested
order. The manifest records the actual ranges. After changing layouts,
translate updates again with the new input's `updates` method. Reuse a
topology view of that input when you need identical boundaries.

## Change only the weights

`PreparedInput.updates` translates edge labels to partition positions and
absolute values. An undirected edge updates both stored orientations.
Use the same prepared base for every version with unchanged topology.
Changing topology or node order invalidates those positions.

For a numeric CSR graph, pass ordinary Python lists or tuples of
`(source, destination, weight)` to `prepared.updates`. Batches of at least
128 triples can be translated directly into native positions. Larger
batches split the lookups over immutable rows within the host thread cap.
Output order, reverse entries and loop handling are unchanged. Iterators,
NumPy scalars and named nodes use the general converter. In either case,
validation rejects duplicate assignments and edges outside the topology.

D-Maintain matches immutable component contents and layouts. A match reuses
the allocation. A compatible sparse change uses an exclusive write when the
old allocation is idle and has no other holders. If another view holds it,
a device copy protects the reader. The native FP64 sparse threshold is
inclusive at one quarter of the payload in each partition. A patch transfers
a 32-bit position and an FP64 value per changed entry. A larger change or a
missing base requires preparation. A topology-only BFS needs no new weights.

To examine a stored array, use `prepared.partition_array(0, "indices", stop=8)`
or `s.partition_array("v1", 0, "weights", start=4, stop=12)` in a native
session. Partition numbers follow device order. Both forms return an
independent NumPy copy of just the selected interval with normal Python
slice bounds. The local CSR columns are `offsets`, `indices`, `owners`,
`local_to_global`, `owned_global_ids` and, for weighted inputs, `weights`.
Use `local_to_global` to interpret local column IDs. Range owners can
omit the explicit list of owned IDs. No GPU allocation is required to
read a prepared input. A copy remains usable after a snapshot is dropped.

The native host registry shares unchanged arrays. By default a session
keeps the standard SHA-256 of each complete column, including unchanged
bytes. A small edit can keep one immutable base and a sorted list of
replacements. The hash reads each base run and replacement in order.
Reading the column from Python always returns the full logical values.

For range-partitioned FP64 input, the default flat digest uses this
representation for columns of at least 4 MiB with at most 1/256 of their
positions changed. With a verified base and an overlay digest, a column
of at least 64 KiB can take a first edit of up to 1/64 of its positions.
Later batches can change up to 1/64 and add at most 1/256 in new positions.
Restoring or overwriting an existing replacement adds no new position. A
larger batch or a cumulative list exceeding 1/64 creates a new dense base.
These are host storage choices. Device patch eligibility is evaluated
independently.

For a compact graph, an integer NumPy matrix can carry a batch of
`(source, target, weight)` rows in W2 or Q3.
For fractional costs, pass triples with integer endpoints and floating
weights, such as `list(zip(u, v, cost))`. Vertex IDs must remain integers.
All updates are validated before the first change. The last assignment
wins, including opposite orientations of the same undirected edge. These
labels are the positions in the compact graph. A native session receiving
direct absolute sets still requires distinct partition-local positions.

In a long update sequence a full hash can cost much more than applying
the edits. `Session.native(..., commit_digest="overlay")` lets a sparse
memory commit reuse the verified base SHA-256. Native `eg.gpu.run` uses
this option for its private updates on supporting builds. Files, structural
imports without verified bytes, and new dense bases retain flat identities.
Restoring all overrides recovers the base hash. Two representations of the
same logical weights can have different identities. To compare against a
raw file hash, leave `commit_digest="flat"` on the session.

The receipt identifies the actual `digest_scheme` for each partition. For
`f64-overlay-v1` the SHA-256 input is the ASCII prefix
`EGGPU-weights-f64-overlay-v1:`, the 64 ASCII hex digits of the base hash,
two little-endian uint64 values (flat byte count and replacement count),
the sorted int32 offsets and matching FP64 values, both little-endian.
This covers **all** outstanding replacements, with no chain of prior
updates. The scheme also enters the view signature. The base is immutable
and shared. `weight_bytes_hashed` counts flat bytes read in the commit.
`weight_overlay_identity_bytes` counts the encoded bytes hashed instead.
`weight_overlay_identity_columns` counts all active overlay identities.

The commit receipt reports `weight_overlay_bytes` for logical replacement
records, `weight_overlay_base_bytes` for the bases they refer to, and
`copied_array_payload_bytes` for full array copies. These counts exclude
allocator overhead and temporary working buffers. A base can be shared by
many retained snapshots. `EGGPU_HOST_SPARSE_WEIGHTS=0` disables this path.

Each registered version keeps host data alive. In a rolling workflow, first
query the new version to use the previous layout, then drop the old one
with `receipt = s.drop_snapshot("v0")`. The receipt reports how many named
snapshots remain, retired host plans and physical releases. This operation
removes only the session's registration and unleased state. Previously
returned arrays, caller-owned prepared inputs, aliases and partition files
remain valid. Close readers and release explicit retention first. Retired
names are unavailable for future requests or new registrations in this
session. Closing the session releases its registry. A new session can reuse
a retained PreparedInput.
`EGGPU_HOST_SNAPSHOT_STORAGE=deep` is the full-copy comparison.
`route="persistent_full"` requests full weight uploads.

To examine earlier resident inputs, first run SSSP and weighted PageRank
on the same version. Use `with s.snapshot_lease("v0") as reader:` to hold
both layouts across later queries. `reader.read_weights()` copies the
device inputs back to the CPU for inspection. It can be expensive.
The calls are serialized. The session also closes readers on shutdown.
The host mirror used for sparse updates can share the immutable FP64
column with the SSSP or incoming PageRank plan. The mirror owns a handle
to its base and any replacements. An update creates a new version. Once
the device allocation is gone, the next worker inventory drops the mirror.
For sibling versions with the same base, an ordered merge compares only
positions in either overlay, including signed zero and positions restored
to the base value. Different bases use a bounded block comparison.

In `native_dynamic_patch.after_counters`, `host_mirror_live_bytes` is the
logical extent of all current mirrors and `host_mirror_shared_bytes`
is the part that uses immutable handles. Do not add those values to the
input payload. The per-query counter `host_mirror_avoided_copy_bytes`
compares host writes with the prior dense mirror or packet update. It
does not count host-to-device transfers.

When a version is missing from the device, a sparse FP64 column can
reload its immutable base directly, then scatter **all** replacements
before the new view becomes visible. This avoids constructing a dense
host copy. It transfers the whole base plus the patch. The fast path
requires a base of at least 4 MiB and a nonempty packet of at most
1/32 of its size and at most 32 MiB. If that scratch allocation cannot
fit, the worker falls back to a contiguous upload without evicting views
to make room for the packet. `persistent_full` always uses the contiguous
path.

Use `weight_reload_base_bytes` and `weight_reload_overlay_bytes` to
identify these reloads. They are already included in
`weight_full_h2d_bytes` and `patch_h2d_bytes`, respectively.
`weight_reload_scratch_misses` counts optional allocations that could
not fit. Keep reloads separate from small updates to a resident version
when comparing transfer volume.

The lighter `retain_snapshot` API protects a cached view from early retirement
in an unbudgeted session. It does not create an active reader.

BFS and SSSP can share the same resident offsets and indices when their
direction, partitions, ownership and array contents match. Weights keep
separate version identities. For weighted PageRank, a sparse update can also
use the exact previous incoming layout and recompute the affected source
normalizations. A missing parent or mismatched layout uses the full build.
For controlled comparisons, set `EGGPU_PAGERANK_WEIGHT_PATCH=0` to disable
the sparse host transpose update, or `EGGPU_PAGERANK_PAIR_TRANSPOSE=0`
to use the general packed transpose on two ranks. For derived PageRank weight
columns of at least 1 MiB, an ordered index of 4096-byte SHA-256 blocks
can refresh just the changed blocks with a verified parent. The root uses a
separate identity format. `EGGPU_PAGERANK_BLOCK_DIGEST=0` selects the flat
digest for comparison. The derived incoming column also supports one
bounded sorted list of replacements. On a device miss the runtime can
materialize the complete column. Inspect `host_incoming_overlay_bytes` and
`host_patch_detached_weight_bytes` in the PageRank metrics and
`host_overlay_materialized_bytes` in the dynamic transfer counters.
Set `EGGPU_PAGERANK_SPARSE_HOST=0` to measure a dense incoming copy with
the same block digest. This setting does not control outgoing identities.

For derived incoming source columns of at least 16 MiB, the root binds
the domain `EGGPU-PR-indices-i32-4096-v1`, the byte length as a little-endian
uint64 and each 4 KiB page's binary SHA-256 digest in order. The last page
covers its actual bytes. Set `EGGPU_PAGERANK_INDEX_DIGEST=0` for a flat
source digest. This internal key leaves manifest checksums, published
files, shared undirected CSR keys and the weight block format unchanged.

Host workers process at most 4 MiB per task. If the incoming source
column reaches 16 MiB, a full cuSPARSE transpose can compute SHA-256
for complete pages on the GPU. For a single device, it reads the
converted arrays before releasing them and writes the digests into the
expired index buffer. The final columns stay in their original order.
This adds no device allocation and requires no input copy for hashing.

If the final order is assembled on the host across partitions, the GPU
path uploads each complete page for hashing. Each batch uses 4,096 input
bytes and 32 output bytes per page, up to 32,768 pages per card (129 MiB
of scratch). Smaller allowances shrink the batch. Fewer than 1,024 pages
of available workspace or a failed scratch allocation before launch
selects the host implementation. Partial pages and the final root stay
on the host in both paths. Set `EGGPU_PAGERANK_DEVICE_DIGEST=0` to
compare against CPU hashing. The value `1` still respects the layout,
size and memory limits.

The original preparation's metrics end in `_first_prepare`. Each native
`StepResult` can report extra uploads (`digest_h2d_bytes`), returned hashes
(`digest_d2h_bytes`) and input already on the device
(`digest_reused_bytes`). Reused bytes do not cross the bus.
A cache hit that needs no hashing reports zero for all three. These
counters exclude the subsequent graph upload.

On full PageRank preparation, incoming views read the immutable outgoing
CSR directly. No pointer into these temporary inputs survives the build.
For native session results, inspect `answer.backend_metrics` for the bytes
referenced by that plan (`host_pr_borrowed_topology_bytes` and
`host_pr_borrowed_weight_bytes`) and any temporary weight expansion
(`host_pr_expanded_weight_bytes`). Dense FP64 inputs need no expansion.
FP32 is promoted and a sparse outgoing column is materialized when a
complete transpose is required. These are attributes of the original
build. When `host_view_cache_hit` is true, there is no new build or copy.
All these counters describe host payloads. Device transfer counters
cover a separate stage.

### Updating outgoing sums and remote vertex locations

After a fixed-topology update, vertices still belong to the same GPUs.
Each remote entry keeps two int32 indices grouped by source GPU. Host
staging and peer copies use the same map. `host_halo_index_bytes` measures
the two arrays. `host_patch_shared_halo_bytes` counts the part shared with
the parent. For noncontiguous assignments a temporary lookup table
of at most 64 MiB can accelerate construction. Its size is recorded in
`host_halo_lookup_bytes_first_prepare`. All proposed locations are checked
against the actual owner array. Missing entries use binary search.

For weighted PageRank, a native update enables separate versioning of
outgoing totals for partitions owning at least 131,072 vertices. A static
CSR or manifest can enter this path on the first commit. An initial full
upload may still be necessary. Further changes use one int32 row ID
and one FP64 total per changed row when a sparse packet is eligible.
An unchanged sum needs no replacement, even if several edges changed.
The solver counts zero totals, including rows that just became dangling.
Certified byte weights allow exact integer differences. All other edits
recompute each affected row in its original CSR order.

Set `EGGPU_PAGERANK_ROW_SUMS=1` or `0` before launching to force or disable
separate management. The setting only concerns the native weighted
PageRank path. A shared reader still owns its old device allocations.
The runtime can copy, reload or reassign storage under the same checks as
for edge weights. `host_rank_sum_column_bytes` measures logical column size,
`host_rank_sum_overlay_bytes` measures stored changes and
`host_rank_sum_changes_first_prepare` counts the rows that changed when
this view was built. Those three fields are attributes of the prepared
version. Use the per-step traffic counters for actual transfers.

### Reuse a host snapshot across runs

For repeated calls on the same graph, prepare the native partitions once.
The snapshot owns its data and keeps the original labels in `ready.nodes`.
Here both calls use the same stored edges and costs.

```python
import easygraph as eg

G = eg.DiGraph()
G.add_weighted_edges_from([("a", "b", 2), ("b", "c", 3), ("a", "c", 8)])
ready = eg.gpu.prepare(G, weight="weight", devices=(0,))
plan = ready.run("w1", source="a", cycles=1, dry_run=True)
print([(step.operation, step.devices) for step in plan.steps])

first = ready.run("w1", source="a", cycles=1)
second = eg.gpu.run(ready, "sssp", source="b")
assert second.steps[0].value["b"]["c"] == 3
```

Preparation uses the native host extension.
A dry run checks the workflow and layout without executing a CUDA query.
Each real call opens its own native session. Use `cycles` to share device
state across rounds of one call. Use `output="array"` for arrays in node
order. The native backend accepts BFS, SSSP, PageRank and WCC, including
the W1, W2, W3 and Q3 sequences.

Select the attribute to freeze for a regular graph. A compact CSR graph
keeps its stored costs by default. Use `ready.topology()` to omit them.
Later edits to the original graph are invisible to the snapshot. W2 and
Q3 need a weighted snapshot and their edits last for one call. To keep
updates across calls, reuse a mutable EasyGraph graph or `CSRGraph`.

For multiple graphs, prepare each with the same device order and partition
policy. Prepare again to change either. Pass the original graph directly to
`eg.gpu.run` for automatic device selection at request time.

### Independent readers in a repeated W1 workflow

Preview the assignment with `G.run("w1", source=u, cycles=2, dry_run=True)`
on an undirected CSR graph. Automatic placement considers this path
for graphs of at least 16,777,216 vertices with long sampled paths, mean
degree between 1.5 and 4, and some degree variation (0 < CV ≤ 1). The
thresholds are empirical and only apply to W1. It can give PageRank one
eligible PCIe device and assign the component and path operations to a
second, matching device. Results retain their original order within each
cycle. Inspect `result.cache.get("independent_queues")` for the PageRank
and traversal ordinals, in that order.

Each reader needs its own input on its device. The planner considers
this arrangement for at least two read-only cycles with all dense arrays
retained. Matching operator timings from `eg.gpu.tune`, explicit
devices or counts, cache limits, an outer session,
nondefault streams and allocator overrides keep the ordinary
execution path. Set `fuse=False` to disable this optimization. A preview uses
a current observation. The next run checks placement again.

Check `step.devices` on each entry in `run.steps`. Use `run.elapsed_ms`
for elapsed time. Adding individual durations counts overlaps twice.

### First use on a CUDA device

A Linux CUDA wheel built with NVIDIA's compiler and CMake 3.27 or later
can include common BFS, shortest-path, component and PageRank kernels.
The public call is unchanged. CuPy loads a matching image on the selected
device, using the current stream. Missing images, incompatible architectures
and other parameter combinations use the runtime source. A failed kernel
launch propagates to the caller. A compatible binary still needs a driver,
a context and the requested input views. Report the first call separately
from repeated requests and record whether compiler caches were empty.

For a large column, the native CuPy upload path can borrow up to 6 MiB of
pinned host memory per transfer. Host pinning failure permits a direct
copy. This staging limit excludes the graph, the result, device allocations
and blocks retained by a memory pool.

### CPU placement for native shortest paths

On Linux the default native SSSP session checks the calling thread's CPU
set before it chooses where to allocate pinned memory. If a CPU near
every selected GPU is available, the solver can use `numa_local`. When
the container hides a node or the job is restricted to a different socket,
the request uses `caller` within the existing CPU set. The next request
checks the mask again. Its distance type, delta, GPU selection and result
checks are unchanged. `sssp_pinned_placement` in the native session's
backend metrics records the requested policy verified by the solver.
An explicit low-level execution policy still requires an exact match.

### Exact weights in a read-only workflow

In a native run, `step.operation` names the request and `step.solver`
names the method used. On a read-only `CSRGraph` with unit costs, SSSP
can use BFS. In W1, the SSSP step then reports `operation="sssp"` and
`solver="bfs"`. With the default fusion it also reports
`shared_with="bfs"` because it uses the preceding traversal. With
`fuse=False` it runs a separate BFS and `shared_with` is `None`. With
non-unit costs, W1 reports `solver="sssp"` and `shared_with=None`.
SSSP array output has one FP64 row with infinity for unreachable nodes.

Read `run.cache["sssp_encoding"]` once for the whole native workflow.

| Value | Meaning |
| --- | --- |
| `None` | No step used the SSSP solver. This includes a workflow where every SSSP request used BFS. |
| `"f64"` | The dynamic session ran weighted SSSP with FP64 costs. W2 and Q3 keep this path because updates can change costs. |
| `"u8_exact_u32_exact"` | A static session used exact byte weights and uint32 distances on the wire. Distance arithmetic and public session results remain FP64. |

The compact static route requires certified integer weights from 0 to
255 and `(vertices - 1) * max_weight < 2**32 - 1` on every graph using
the SSSP solver. The largest code denotes an unreachable vertex. A
weighted PageRank solve, a nonzero host transfer cache, a changed dynamic
route, nondefault certification or a single-owner override keeps the
workflow on the dynamic path.

For explicitly fixed inputs, `eg.gpu.Session.native_static` requires the
compact certificate by default and rejects ineligible weighted inputs.
Select `sssp_encoding="f64"` there for general FP64 costs. Static sessions
do not support commits, registering new snapshots, explicit snapshot
retention or device readers. Use `Session.native` for those features.
`eg.gpu.run` selects the route itself with `backend="native"`.

Host storage and GPU arithmetic have separate eligibility checks. With
hardware SHA support, large eligible partitions (at least 1,048,576
weights each) can keep a byte base. In-memory CSR and serial, verified
file admission check every entry. The logical hash is still over the
decoded little-endian float64 bytes. A negative zero must retain its sign
in that representation. A fractional edit can live in a sorted overlay.
The versioned route can upload a compact base, expand it on device and
apply the entire overlay. A failed scratch allocation can fall back to a
full upload. An explicit transfer cache uses its own admission policy.

To see what happened, compare `base_encoding` and `host_capacity_bytes`
under the native partition's `host_storage["weights_float64"]` with
`weight_encoding` and `weight_device_bytes` in the SSSP backend metrics.
A later dense reader can materialize the base once. Check the capacity
again after that read. For versioned uploads, sum the per-device deltas
of `transfer_packed_h2d_bytes`, `transfer_saved_h2d_bytes` and
`patch_h2d_bytes` separately. Saved bytes do not cross the bus.

### Repeated weight uploads

When a native workflow repeatedly revisits evicted weights, it can keep a
small lossless copy on the host. Set `transfer_cache_bytes` on `eg.gpu.run`
with `backend="native"`, or on `Session.native`. This is a **per-worker
host limit**, separate from retained GPU memory. It defaults to zero.

```python
result = eg.gpu.run(
    G, ["bfs", "sssp"], source="a", cycles=4,
    backend="native", devices=[0, 1],
    cache_bytes=0, transfer_cache_bytes=192 << 20,
)
print(result.cache.get("weight_full_h2d_bytes"))
print(result.cache.get("transfer_saved_h2d_bytes"))
```

Here `cache_bytes=0` forces the device views to be released between calls
for demonstration. Usually omit it. Keeping a view on the device can avoid
the entire transfer. Host packing adds work, so compare end-to-end time
and bytes on your own access sequence before enabling it.

For a base of at least 4 MiB the worker records its first upload. On a
later visit it can encode integer values from 0 to 255, after checking
every bit of every value against the reconstructed FP64 representation.
Where one integer origin covers the column with offsets from 0 to 15, the
encoder can store two offsets per byte. A later outlier can force a retry
with one byte per value. A fractional base, negative zero, insufficient
capacity or unavailable scratch keeps the contiguous FP64 transfer.
After expansion the worker applies every sparse replacement, including
fractional edits. Arithmetic and the original input remain FP64.

Each worker keeps up to 32 identities and counts encoded payloads against
the limit. An entry holds a weak lifetime handle and the verified base
revision. A changed base cannot reuse an old encoding. `session.free_memory()`
also clears these host entries. Releasing an individual device snapshot
allows a subsequent upload of its live base to reuse the encoding.
Device expansion uses up to 8 MiB of scratch per active worker. An
explicit `route="persistent_full"` requires a zero host cache limit.

| Measurement | Scope |
| --- | --- |
| `weight_full_h2d_bytes` | Actual payload for full-column uploads, including the packed portion. |
| `transfer_packed_h2d_bytes` | Bytes sent using either lossless encoding. |
| `transfer_pair_bytes`, `transfer_paired_values` | Within the packed portion, bytes and original values for 4-bit offsets. The last byte may contain padding. |
| `transfer_saved_h2d_bytes` | Difference from sending the same columns as FP64. |
| `transfer_encoded_host_bytes` | New encoded payload, including recomputation after host eviction. |
| `transfer_cache_hits`, `transfer_packed_uploads` | Reused encodings and all packed uploads. |
| `transfer_cache_bytes` | Total encoded host payload sampled after an individual step. |
| `peak_transfer_cache_bytes` | Maximum of those samples during the workflow. |

Current host occupancy also appears under each worker in `session.inventory()`
as `dynamic.transfer_cache_bytes`. Traffic counters are additive. Occupancy
is a sample, and packed traffic is already counted in full uploads.

### Revisit-aware retention with ordinary EasyGraph functions

For ordinary GPU operations, `eg.gpu.use(retention="closure")` or
`eg.gpu.run(..., retention="closure")` ranks idle views and complete
allocation-owner sets by demand per useful byte. Each complete allocation
counts once, even when several array slices reference it. An in-flight
request protects what it reads. With `retention="closure_refault"` the same
ranking also considers how soon an evicted view was needed again.

For a return after 1 through 32 completed requests, the multiplier is
`1 + (32 - distance) / 32`. It expires after 32 requests. For a request
served by several views, only the largest multiplier applies. A weight
edit clears feedback on the affected payloads and preserves feedback on
unchanged topology. A replacement topology clears both.

```python
with eg.gpu.use(retention="closure_refault", per_device_limit=512 << 20):
    eg.pagerank(G)
    eg.bfs(G, next(iter(G)))
    print(eg.gpu.cache_info())
```

Check `refaults` (cumulative), `remembered_views` (evicted identities),
`boosted_views` (live bonuses), and `over_budget_bytes` (including active
requests). The cooperative counters cover cached device allocations.
They exclude returned arrays, allocator reserves and temporary workspace.
The native allocation receipts below also track persistent workspaces and
their dependencies. Use the native path for that comparison.

## Inspect retained buffers

Use `eg.gpu.memory_report(run)` for a completed workflow. It reads the
recorded state without querying a GPU. A native run captures its final
inventory before closing the session. A cooperative run covers its whole
cache scope, which can include earlier queries. Independent W1 readers
record their own completion states at potentially different times.

Use `eg.gpu.memory_report(session)` for an open native session, or
`eg.gpu.memory_report()` for the current cooperative cache. Inside
`eg.gpu.use()`, `eg.gpu.cache_info()` also reports hits and evictions.

Each row in `report.devices` covers one logical device. In the cooperative
backend a holder is a cached graph view. In the native backend a holder
can be a view or workspace. The catalog's own bookkeeping reference
does not turn an exclusively held buffer into a shared one.

| Field | Interpretation |
| --- | --- |
| `bytes` | Total of unique physical allocations held by this cache or session |
| `allocations` | Number of distinct buffers |
| `exclusive_bytes` | Held by exactly one view or workspace |
| `shared_bytes` | Held by several views or workspaces, counted once |
| `catalog_only_bytes` | Retained only by the native catalog |
| `duplicate_reference_bytes` | For each shared buffer, bytes times the number of additional holders |
| `active_bytes` | Bytes with at least one active lease, counted once |

For example, a 16 MiB buffer held by three views contributes 16 MiB to
`shared_bytes` and 32 MiB to `duplicate_reference_bytes`. Only 16 MiB
contributes to the total. If any of those views has an active lease, the
same 16 MiB also appears in `active_bytes`.

These numbers exclude driver contexts, unrelated processes, returned
arrays, free allocator blocks and scratch space already released.
`report.bytes` is `None` when no snapshot is available. A device row with
zero retained bytes is a real observation. When a backend provides only
per-device totals, unavailable allocation details remain `None`.
`report.to_dict()` omits allocation addresses, holder IDs and graph labels.

## Bound retained GPU state

With several graphs and views, supply **one input per logical graph**
for the budget calculation. For example, the topology and weight views
of graph A share a single entry in the pool.

```python
import easygraph as eg

devices = (0,)
G = eg.DiGraph()
G.add_weighted_edges_from([("a", "b", 2), ("b", "c", 1), ("a", "c", 8)])
H = eg.DiGraph()
H.add_edge("a", "d", weight=3)
a = eg.gpu.prepare(G, devices=devices, weight="weight")
b = eg.gpu.prepare(H, devices=devices, weight="weight")
pool = {"A": a, "B": b}
print(eg.gpu.retention_budgets(pool, beta=0.25))
with eg.gpu.Session.native(
    {**pool, "A-topology": a.topology()},
    devices=devices, beta=0.25, budget_inputs=pool,
) as session:
    result = session.query("A-topology", "bfs", {"source": 0})
    state = result.backend_metrics["resource_management"]
    print(state["budgets"], state["after_retention"]["managed_resident_bytes"])
```

For each GPU, the budget equals the largest input plus a fraction of the
remaining input bytes. A fraction of zero fits the largest single input.
A fraction of one fits the entire input pool. The default footprint uses
CSR offsets, indices and optional weights. Measured per-device input sizes
are also accepted.

For a fixed limit, a native workflow divides `cache_bytes` evenly across
the group. A native session takes per-device limits such as
`budgets={0: 2 << 30}`. Choose a fixed limit or `beta`. A zero limit
releases managed state at each query boundary and leaves returned arrays
usable.

A-Retain applies `policy="closure"` by default with a budget. It counts a
shared allocation once and can remove a group of holders together. A group
gets credit only for bytes actually reclaimable, capped by the remaining
deficit. Recent requests contribute demand once per distinct signature
over the last 32 calls. The latest signature has double weight. Active
leases protect their holders. `closure_refault` optionally raises the score
of state that was removed and soon needed again. After a return within
32 calls, the multiplier is `1 + (32 - distance) / 32`. The largest
matching multiplier applies once per signature. The feedback window is
measured in calls even when a removal covers hundreds of holders.
For comparison use
`lru`, `closure_lru` or `gdsf`. A policy that cannot reclaim enough
unprotected state reports an error.

### When the query order is known

Use `Session.sequence` to stream independent, read-only results in order.
The inputs are the same graph names, operation names and optional keyword
dictionaries accepted by `session.query`. For example, with the pool above
and an integer source belonging to A, a budgeted session can use the
following sequence.

```python
source = a.index("a")
with eg.gpu.Session.native(
    {**pool, "A-topology": a.topology()}, devices=devices,
    beta=0.25, budget_inputs=pool,
) as session:
    jobs = [
        ("A-topology", "bfs", {"source": source}),
        ("B", "weighted_pr"),
        ("A", "sssp", {"source": source}),
        ("A-topology", "bfs", {"source": source}),
    ]
    for result in session.sequence(jobs):
        print(result.values.shape)
```

For a budgeted native session using `policy="closure"`, the iterator
can bind up to 32 upcoming requests to their current snapshot identities.
Before reclaiming a legal group, find the first announced use of any of
its holders. Prefer groups with no use in the window, then groups whose
earliest use is farthest away. The ordinary demand score breaks ties.
A shared workspace can serve the same operation on another graph.
Active leases, dependency expansion and physical byte counts still apply.
The measured impact depends on the sequence and the space available.

The iterator reads at most `lookahead + 1` entries before its first result
and does not hold the session lock while returning control. The caller
may stop at any point. If a bound snapshot changes before execution,
the request fails the usual version check. For a generator that updates
a graph between requests, use `lookahead=0`. Other policies and sessions
without budgets consume one job at a time. Look for `declared_lookahead`
in `resource_management["history_stats"]` and `next_use` in the chosen
candidate during a planned eviction. Ordinary `session.query` and the
paper's history-only controller never inspect future requests.

When several graphs compete for memory, pass `retention="planned"`
to a budgeted native workflow. For example, after constructing G and H
above, you can supply a third graph K.

```python
K = eg.DiGraph()
K.add_edge("a", "e", weight=4)
result = eg.gpu.run(
    (G, H, K), "w3", source="a", backend="native", count=1,
    beta=0.25, retention="planned",
)
print(result.cache["planned_queries"], result.cache["max_declared_lookahead"])
print(result.cache["new_input_bytes"])
```

This preserves the query order. The controller considers the next 32
requests at most, stopping before each weight update. The following query
sees the new version. `planned_queries` counts queries with at least one
hint and `max_declared_lookahead` reports the longest visible suffix.
Both are zero without a retention budget. Compare total time and new input
bytes on your actual sequence. The default native policy, `"closure"`,
uses completed requests only.

For native sessions with a small number of live views, pass
`policy="closure_search"` to `eg.gpu.Session.native` or
`retention="closure_search"` to `eg.gpu.run(..., backend="native")`.
The usual closure policy remains the default with a budget. The search
uses the same 32-request demand weights without revisit bonuses. With
at most 12 removable holders on the affected GPU, including workspaces,
it checks all closed, lease-safe subsets. It selects the least lost
demand that covers the deficit, then breaks ties by recency, released
bytes and the holder mask in sorted ID order. If no subset suffices,
the controller reports a failure before dropping protected state.

Every subset has a mask in sorted holder order. For up to seven removable
holders the search uses scalar loops. For eight to twelve it evaluates
three integer tables together, each with at most 4,096 entries. A physical
allocation contributes bytes when its last holder leaves. A parent selected
without all its children contributes a violation. Each request contributes
saved demand when all holders matching it are in the complement. This counts
a shared request once. The same recency, byte and mask tie breakers apply
to both implementations.

Above the limit the standard closure
menu chooses one action and the next boundary is re-evaluated. Inspect
`resource_management["decisions"][i]["chosen"]["search"]` for
`"exact"` or `"closure_menu"`. Exactness covers that device and decision
only. The objective uses past requests. A lower cost in this model does
not guarantee a faster next request.

The limit applies **after a request**, including retained workspaces and
catalog allocations. Transient construction, unrelated applications, host
snapshots and returned host arrays lie outside the limit. Inspect GPU
utilization separately from managed bytes.

## How sparse partitions are handled

When opening a partition manifest, the native loader checks the SHA-256
of the bytes it consumes for each array. It also checks shapes, endpoints,
ownership and weights before publishing the snapshot. For large inputs,
independent partitions can load concurrently. Compare `partition_workers`
and `partitions_wall_seconds` in the import profile. The sum of per-file
times can exceed elapsed time.

Within one verified session import, arrays of at least 8 MiB are
read in chunks of at most 1 MiB. At 32 MiB and above, one worker can
hash a fully read prefix while another reads the next chunk if the
partition and host thread limits permit. A truncated file, changed
hash or invalid numeric input aborts the import. These checks also apply
when a compact representation is unavailable.

The per-array `streamed` and `parallel_sha256` flags identify that path.
With overlap, `sha256_seconds` measures the wait for the worker and
finalization. `hash_work_seconds` includes work performed concurrently
with the read. Do not add it to the disjoint time totals.

For a new SSSP plan the host checks all endpoint and weight pairs in
disjoint ranges. The default uses AVX2 or Arm NEON when available.
`EGGPU_SSSP_HOST_SCAN=parallel` keeps the ranges with scalar checks.
`EGGPU_SSSP_HOST_SCAN=scalar` also forces a single worker. The loader and
range scans default to at most two workers, bounded by `OMP_NUM_THREADS`.
`EGGPU_HOST_PLAN_THREADS` sets the cap between one and eight.

For an in-memory CSR, `prepare` validates the input before returning an
owned snapshot. Independent tasks build range partitions and convert
weights, subject to the same worker cap. A partition assigns remote
vertices local IDs in increasing global order. Its temporary index stores
one 32-bit bitset and one prefix count per 32 vertices. Single-partition
input skips that index. Inspect `partition_workers` and
`partitions_wall_seconds` for the time until every input has been copied.
A spare worker can start hashing its private weight column during this
interval. The timing table calls this interval `memory_csr_partitions`.

On hosts with hardware SHA-256 support the native loader hashes
independent columns in parallel for snapshots of at least 4 MiB, subject
to the same worker cap. Digests still cover whole columns and match the
file format. A single worker uses the platform hash provider. The native
import profile reports the wall time, total bytes and workers in
`memory_digest_seconds`, `memory_digest_bytes` and `memory_digest_workers`.
The byte count includes columns processed during partitioning. The time
covers only the remaining digest work and final joins. Dividing those
numbers does not give hash throughput. A topology view shares the sealed
columns and reports zero for all three.

For SSSP with integer weights in [0, 16], a step of 16 and an exact
distance bound, light-edge relaxation stays in the current bucket or
enters the next one. Each owner records future vertices once. Closing the
current bucket filters stale entries before promotion. The schedule
reuses the R set, settlement and minimum buffers. The default scan remains
available for other numeric domains. `EGGPU_SSSP_TWO_BUCKET=0` forces it.

On two ranks the ordinary, unprofiled warp implementation can enqueue a
reset, local relaxation, route packing and send-count transfer in one
CUDA stream. Waiting for the count also publishes the packed payload.
The sender still waits for both ranks before reusing its buffer. Each
receiver applies incoming minima before reading its next frontier count.

For a sparse frontier, the first finite update to a remote slot also
appends that slot to the existing send buffer. Later proposals reduce
the same FP64 minimum. Once the producers finish, one thread for each
recorded slot writes the final destination and cost into its own record
and resets the slot to infinity. The first round of each query and the
round following a full scan always reset the entire candidate array.
This path requires the exact two-bucket rule, native atomic minimum,
trimmed barriers and one remote destination. It uses no extra allocation.

`EGGPU_SSSP_ROUTES=auto` considers the list when there are at least
65,536 slots and the frontier is at most 1/32 of the owned vertices and
1/8 of the slots. `scan` keeps the original stream and scan boundaries.
`ordered` uses the same stream with full scans. `touched` requests the list
on all eligible rounds. Check `sssp_route_mode` and per-device
`sssp_touched_route_rounds`. The elapsed exchange time can include waiting
for queued local work. Use complete-request wall time to compare modes.

A WCC forest can exchange the label of each compressed local root and
project it to other vertices only after convergence. Sparse cuts can store
a compact list of boundary arcs with at most one extra byte per owned
vertex. The forest uses the owned prefix in place of a second device copy
of the owner map. On rows with low mean degree, each lane handles the first
eight arcs and the warp shares the tails. `EGGPU_WCC_ADAPTIVE_FOREST=0`
uses the full owner map and per-round projection.

On a single GPU with cooperative launch, the public WCC path can use one
resident grid for 4,096 to 262,143 vertices and fewer than 4,194,304 stored
arcs. Its seed edges must be real edges with decreasing endpoint IDs. Rows
share a topology-only index of 128-arc chunks, so a high-degree vertex can
use multiple blocks. Every remaining arc contributes to the forest before
label compression. Only the input layout and work list can be retained.
The result still uses the minimum vertex of each weak component. In a
native workflow both paths report `step.solver == "wcc"`. This field
cannot identify the resident grid. Set `EGGPU_WCC_LOCAL_GRID=0` to
disable that optimization for comparison.

On the public distributed path, WCC starts each component at a validated
dense vertex ID and only takes minima. When the largest ID fits in uint32
the owner and replica exchange uses four bytes per label. Local labels and
the returned values keep their original types. Set `EGGPU_WCC_LABEL_WIRE=u64`
for the reference transport or `u32` to require this bound on a distributed
forest. The default is `auto`. The raw counters separate the original
`logical_communication_bytes`, encoded `wire_payload_bytes`, and
`physical_transfer_bytes` including the two copies for host staging.
A retained route buffer can have more capacity than the current payload.

The WCC worker output path checks each integer label before converting it
to an exact FP64 value. Once all writers finish, a second pass checks
`label[i] <= i` and `label[label[i]] == label[i]` for every vertex. On x86
this pass can use AVX2 or AVX-512 for signed 32-bit index domains. Larger
domains retain full-width indices. Inspect `wcc_public_certificate_scan`
or use `EGGPU_WCC_CERTIFICATE_SCAN=scalar` for the reference loop.

On a single partition with no boundary routes, a cooperative CUDA grid
can advance a sequence of small BFS levels without a host round trip per
level. It returns to the regular traversal when the frontier grows. SSSP
can also advance multiple light rounds inside the grid under the two-bucket
conditions above. Both paths require an eligible cooperative launch, at
least 4,096 vertices, a non-empty graph with at most eight stored arcs per
vertex on average, and a compatible request. The ordinary path handles
other graphs, policies, profiling and device configurations. To compare
paths, set `EGGPU_BFS_LOCAL_LEVELS=0` or `EGGPU_SSSP_LOCAL_ROUNDS=0`.
Inspect `bfs_local_sparse_levels` and `sssp_local_batches` in the returned
backend metrics to see which path ran.

For public BFS results on graphs with at least 65,536 vertices, the
native runtime can reuse frontier storage after convergence. It transfers
1, 2, 4 or 8 bytes per distance, reserving codes for unreachable and
invalid entries. The owner map restores global node order directly in the
private, read-only float64 result. `bfs_gather_element_bytes` and
`output_gather_bytes` describe this transfer. They do not measure the
resident workspace capacity or the final array size. Set
`EGGPU_BFS_PACK_OUTPUT=0` to use full-width transfers.

For SSSP, the same transfer widths require an exact nonnegative integer
path bound. A simple path has at most `n - 1` edges. With the two-bucket
schedule, consecutive promotions give the additional upper bound of
16 times the number of closed buckets, exclusive. This bound can be
smaller than the simple-path bound. Fractional weights and uncertified
large domains retain full-width results. The optimization applies to
private single-threaded worker assembly on eligible large inputs.
Inspect `sssp_gather_element_bytes` or use `EGGPU_SSSP_PACK_OUTPUT=0`
for the original transfer. Only the transfer is narrowed. All arithmetic
and the public session array remain float64.

A large native BFS, SSSP, WCC or PageRank result has a private NumPy
allocation. PageRank keeps double precision throughout. For integer
distances and labels in contiguous owner ranges, processors with AVX-512F, AVX-512DQ, AVX2
and POPCNT can convert eight integer values at a time and still check
every distance, unreachable code and component label. Irregular owner maps
use indexed writes. On Linux with `MADV_POPULATE_WRITE`, an eligible array
of at least 1,048,576 elements can have its interior pages prepared
by the submitting thread between dispatch and join, in chunks of up to
2 MiB. A ready writer cancels further requests and waits for any current
chunk. Fully prepared spans can use aligned streaming stores, followed
by a fence before validation.

Inspect `host_output_population_started` and `host_output_populated_bytes`
to see whether preparation ran and how many bytes were covered by
successful OS requests. Already resident pages can be included. This
count measures neither extra storage nor PCIe traffic. The fast path for
single-owner shortest paths skips this prefetch, as do paths that prepare
results locally or use a separate output team. Direct PageRank assembly
starts after the workers finish. No additional thread is created for
population, even with `OMP_NUM_THREADS=1`. Use
`EGGPU_HOST_PLAN_THREADS=1` to disable this optional prefetch.
Set `EGGPU_HOST_RESULT=convert` to isolate conversion or
`EGGPU_HOST_RESULT=portable` to disable both optimizations.
The default is `auto`.

### Preparing an incoming PageRank view

For either topology or FP64 weights, the native session can build the incoming
index with [cuSPARSE](https://docs.nvidia.com/cuda/cusparse/index.html#cusparsecsr2cscex2).
Reusing an explicitly selected symmetric view takes precedence.
Automatic conversion needs at least 524,288 vertices and 16,777,216
arcs in a signed 32-bit index domain. Smaller inputs keep the host
builder. Weighted conversion carries each FP64 value with its edge.
A zero-weight edge remains in the incoming index. Outgoing row sums are
computed in source order and zero totals still mark dangling vertices.

For a whole conversion with at least 16 MiB of column indices, one host
worker can allocate the receiving arrays during input validation, row
sums and conversion. The caller performs all CUDA operations. Setting
either `OMP_NUM_THREADS=1` or `EGGPU_HOST_PLAN_THREADS=1` keeps this
preparation serial. `cusparse_transpose_original_build.host_prepare_async`
records whether a worker actually started. In
`host_cusparse_transpose_original_build_seconds`, `host_csc_allocation`
includes time hidden by other work. Use only `host_csc_exposed` when
summing nonoverlapping phases. Repeated hits report the original build.

With one partition, the session first tries the whole conversion. If
the arrays or workspace would exceed the limit it can retry by source
rows. For two through eight consecutive ranges on distinct devices, each
device converts its own source rows. Each destination receives one entry
per distinct remote source it needs. The host merges these rows in source
order, preserving original vertex IDs, denominators and halo ownership.
No peer access or full-graph edge array on a single GPU is required.
Other partition layouts retain the CPU fallback.

Each device leaves the greater of 512 MiB or one eighth of its available
memory free when admitting the explicit work arrays and library
workspace. `EGGPU_PAGERANK_AUTO_TRANSPOSE_LIMIT_BYTES` adds a ceiling on
the total across devices, divided equally among them. Zero disables
automatic conversion. The [free-memory reading](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__MEMORY.html)
is a snapshot. The actual allocation can still fail. Up to eight windows
per rank may be used when a smaller conversion would fit. Boundaries fall
between rows, so a large hub can still require host conversion. Temporary
buffers are released before the next window and before query upload.
Failure to fit uses the host builder. Unrelated CUDA errors propagate.

Inspect `host_transpose_requested`, `host_transpose_engine` and
`host_transpose_reason` on the query. The `range_transpose_original_build`
dictionary includes source windows, transfer bytes, the largest device
peak, a bound on aggregate peak, and conversion and assembly times.
`host_transpose_whole_declined` identifies a failed whole-array size
check even if a windowed retry succeeds. Cached plans retain original
build metrics. Temporary allocations do not count as retained storage.

For a control, set `EGMGPU_PAGERANK_TRANSPOSE_ENGINE=cpu`. Explicit
`cusparse` requires one supported partition and bypasses
automatic limits. When comparing two CPU implementations, setting
`EGGPU_PAGERANK_PAIR_TRANSPOSE` to 0 or 1 pins the corresponding
two-rank host builder. Leave it unset to allow automatic range conversion.

A compatible sparse weight update locates changed outgoing and incoming
slots in batches. When the native snapshot and every edit on this branch
are proven integers in [0, 255], it adjusts each row total by the exact
difference. Even the largest signed 32-bit row then totals less than
2^39, within the exact integer range of FP64. Other edits trigger a
recalculation of affected row totals in source order. This includes a
branch that restores an earlier integer after a fractional edit. Inspect
`exact_sum_edits_first_prepare` for the number of changed positions that
took the exact path at plan construction. Cache hits retain this original
counter. It does not count newly transferred bytes.

## Check the implementation

```sh
python scripts/gpu/verify_lifecycle.py --counts 1 2 --memory
python scripts/gpu/verify_lifecycle.py --counts 1 2
python scripts/gpu/verify_workflows.py --counts 1 2
python scripts/gpu/verify_version_storage.py --counts 1 2
python scripts/gpu/verify_bucket_queue.py --counts 1 2
python scripts/gpu/verify_forest.py --counts 1 2
python scripts/gpu/verify_bfs_levels.py --counts 1 2
python scripts/gpu/verify_local_sssp.py --device 0
python scripts/gpu/verify_distance_output.py --counts 1 2
EGGPU_COMM_BACKEND=host_staging python scripts/gpu/verify_sssp_routes.py
EGGPU_COMM_BACKEND=host_staging python scripts/gpu/verify_sssp_routes.py --reverse
EGGPU_COMM_BACKEND=host_staging python scripts/gpu/verify_exchange.py --devices 0 1 --expect-packed
```

The first command uses private in-memory inputs and the second uses files.
Run on allocated devices, reducing the counts to match the hardware.
`verify_lifecycle.py --prepare-only` validates inputs without GPU execution.
On devices with cooperative launch support, add `--require-local` to
`verify_bfs_levels.py` and `verify_local_sssp.py` to check the fast paths.
The final three commands exercise two devices. The route checks compare
all distances to SciPy on both wire formats, including competing minima,
unreachable vertices, zero weights and changes of source and mode. Use
`--check-inputs` to validate the test graphs without accessing a GPU.
The last command tests host-staged PageRank. Add `--large` to check
weighted PageRank on two graphs of about a million vertices each.
Independent two-vertex solutions check every output. When both cards
exchange at least 4 MiB each way in one contiguous run, the receiver
can start using each of eight chunks as it arrives. The checks cover
both sides of that boundary. Repeat with `--devices 1 0` to reverse
the device order.
The query field `host_sparse_chunks` reports the number of chunks.
When that field is eight, `staging_owned_d2h_wall` includes enqueue time
and `staging_halo_h2d_wall` includes the wait for incoming chunks.
Use full wall time to compare runs. The two transfers overlap.
The full check uses independent host distances and PageRank residuals,
checks private output lifetime, compares device weight traffic above and
below the threshold, reads back held views and verifies release receipts.
It does not reproduce hardware-dependent timings from a publication.
