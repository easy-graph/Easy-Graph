# How EasyGraph chooses GPUs

Use `eg.gpu.info()` to see visible CUDA devices, their current load and
the links between them. `eg.gpu.recommend` estimates placement for one
operation without running it. Both calls return Python objects in memory.

```python
import easygraph as eg

G = eg.path_graph(12)
print(eg.gpu.info())
p = eg.gpu.recommend(G, "pagerank")
print(p.devices, p.reason)
for c in p.candidates:
    print(c.devices, c.path, c.memory_per_device, c.measured_ms)
    print(c.compute_score, c.launch_score, c.exchange_score)
```

`memory_per_device` estimates peak bytes on the busiest device. Compare
scores only within one request. Lower scores indicate less estimated work.
`measured_ms` is a warm median when matching [single-operation
timings](#timing-and-reuse) exist. Otherwise it is `None`.

If `p.devices` is empty, check `p.reason`. A compute process can keep a
card busy even at zero utilization. A memory shortfall means the eligible
groups could not hold the operation. An unsatisfied fixed count raises
an error. Automatic execution can use the ordinary CPU implementation,
reported as `backend="default"` and `devices=()`. An automatic compact CSR
request can rule out busy devices before importing CuPy and reconsider
them when readings refresh.

For a fresh compact graph, pass the expected number of calls to
`eg.gpu.recommend(G, "pr", cycles=16)` to spread estimated setup costs
over those calls where modeled. Omit `cycles` for an open session.
For a workflow, compare the preview with the devices on each completed
step. A preview lists one cycle. The run returns all cycles in order.

```python
options = dict(source=0, cycles=1, output="array")
plan = eg.gpu.run(G, "w1", dry_run=True, **options)
run = eg.gpu.run(G, "w1", **options)
for planned, step in zip(plan.steps, run.steps):
    print(step.operation, planned.devices, step.backend, step.devices)
assert run.last("sssp")[0, 11] == 11
```

On a host with two eligible GPUs, add `count=2` to `options` to require
two cards. Use `devices=(1, 0)` instead to specify ordered logical IDs.
Inside `eg.gpu.use(devices=...)`, a recommendation can choose a subset.
A run and its preview use the full explicit list unless you override it.

## Compare a saved machine from a CPU laptop

Pass an `Inventory` from `eg.gpu.info()`, its `to_dict()` mapping or a JSON
file as `snapshot`. To move the reading, explicitly save it on the target
host before starting work.

```python
import json
import easygraph as eg

with open("node.json", "x", encoding="utf-8") as f:
    json.dump(eg.gpu.info().to_dict(), f)
```

On the machine holding the graph, read the file once. You can reuse the
same inventory for several graphs without a local CUDA runtime.

```python
import easygraph as eg

G = eg.path_graph(12)
node = eg.gpu.read_snapshot("node.json")
choice = eg.gpu.recommend(G, "pagerank", snapshot=node)
print(choice.offline, choice.devices, choice.reason)
plan = eg.gpu.run(G, "w1", source=0, output="array", dry_run=True, snapshot=node)
print(plan.cycles, plan.retained_array_bytes)
for step in plan.steps:
    print(step.operation, step.devices, step.memory_per_device)
```

The default two W1 cycles retain eight arrays, or 576 bytes for this
12-node graph. The estimate excludes container overhead. In `run`,
`snapshot` requires `dry_run=True`. Previews apply no updates. Omit
`snapshot` to execute on the target with current device information.

`read_snapshot` keeps capacity and recorded link rates and drops process
details, UUIDs and PCI addresses. Only compatible cards known to be idle
qualify, even with explicit IDs. Missing process counts, utilization or
free memory exclude a card. Snapshots support up to 64 devices and files
up to 4 MiB. Local tuning, visibility filters and session settings do
not apply. A snapshot cannot establish which CUDA extensions or streams
are available at execution.

The default backend can select devices per step. Add `backend="native"`
to plan one group across all steps. Prepared host layouts keep their
device order. For a weighted native workflow with updates, the planner
allows eight bytes per cost even if initial costs are implicit or use
one byte. See [native workflows and retention](state.md).

### Size a graph without moving it

Use `eg.gpu.graph_profile(G)` on the host holding the edges. You can also
start with a compact graph from `eg.gpu.from_edgelist` or `eg.gpu.from_npz`.
The profile contains aggregate statistics without node labels or edge data.

```python
import json

with open("graph.json", "x", encoding="utf-8") as f:
    json.dump(eg.gpu.graph_profile(G).to_dict(), f)
stats = eg.gpu.read_profile("graph.json")
choice = eg.gpu.recommend(stats, "pagerank", snapshot="node.json")
print(choice.devices, choice.reason)
```

Refresh the profile when the topology or weight representation changes.
Supply the graph itself to validate named vertices, match measured
timings, plan a sequence or execute it.

### Trading some speed for a smaller allocation

`max_slowdown` favors fewer GPUs within a fraction of the best feasible
measured median, or the best model score when timings are unavailable.
The default is 0.05. Use zero for the minimum or 0.10 to allow up to 10%
above it. The fraction must be finite and nonnegative.

```python
plan = eg.gpu.recommend(G, "pagerank", max_slowdown=0.10)
result = eg.gpu.run(G, "pagerank", max_slowdown=0.10)
```

For example, with measured medians of 108 ms on one GPU and 100 ms on
two GPUs, the default picks two. A 0.10 preference picks one. Actual
times can vary with load and layout reuse. Explicit IDs or counts take
precedence. The native backend applies the preference to its combined
score for the sequence. A custom preference uses ordinary per-step
placement for automatic W1.

## What determines eligibility

1. Enumerate the logical CUDA devices in the calling process. Match telemetry
   by UUID, including when the job has reordered or hidden physical GPUs.
   The inventory marks devices compatible when CuPy is available and
   compute capability is at least 6.0. `eg.gpu.info(check=True)` tests
   an FP64 atomic operation on compatible idle devices. A native session
   also needs a CUDA-enabled extension.
2. Exclude devices observed as busy. The dispatcher's own CUDA context
   can stay eligible while subsequent requests use it. Two or more reported
   compute processes disqualify a device even if this process is active.
   Unknown load incurs a score penalty in live planning. A reading cannot
   guarantee exclusive use.
3. Estimate the per-device footprint of the selected operator. Include
   graph layouts, working arrays, a 192 MiB allowance and 20% headroom.
   Check each card separately. The check is approximate. Fragmentation,
   other processes and user-provided allocators can change the actual limit.
4. Compare the groups that fit. `count=2` fixes the width. `devices=[1, 0]`
   pins the exact logical IDs and bypasses the automatic ranking and
   load filter. Invalid IDs raise an error.

With up to eight eligible devices, the planner tests every subset at
each considered width. With up to 32 it still tests every pair. On larger
searches it keeps the fastest devices by estimated compute speed, a
neighborhood around each GPU and any eligible ordered groups with
matching calibration times. A historical WCC timing uses its original
merge root. A busy or undersized device invalidates the measurement.

A fast link to one GPU can hide a slow link between two of its neighbors.
For up to 32 eligible devices, and widths up to four on hosts with 33–64,
the shortlist also contains a group maximizing its slowest pairwise link.
The planner checks whether the requested number of GPUs are all linked
above a trial rate, then raises the rate until no such group remains.
The operator model prices the candidates. WCC accounts for traffic
through the merge root. A shortlist can miss the globally fastest group.

When 9–16 devices fit a width of at least three, the planner also
compares first uploads for PageRank, the merge root and staging cost
for WCC, and integer row assignments for centrality. The optional C++
extension and the NumPy fallback use the same inputs. Both discard a
group if another is at least as good on every relevant cost. The
planner then scores the remaining groups with the live snapshot.
For equal-cost WCC trees both implementations check merge roots and
incoming links in the same order. For independent source batches, adjacent
workers with identical capacity use the cheaper host transfer first.
These tie rules make the selected device IDs reproducible on the same
snapshot. To compare actual times for a read-only operation, use
`eg.gpu.tune` with representative inputs.

When there are enough batches, bit-parallel closeness keeps each
32-source word on one GPU. The estimate and the dispatcher
use the same rule for the last partial word. If there are fewer words
than GPUs, the split reverts to individual sources.

With 9–16 eligible cards, a fixed count can reuse candidate scores from
an automatic plan for the same workload and snapshot. Live eligibility
is checked first. Measured timings always bypass the estimate cache.
An explicit count outside the automatic search gets its own evaluation.

A sequence can change free memory on every step. Repeated estimates on
up to 32 devices can reuse a ranking while the same cards still fit
the same layouts. The separate cache for 9–32 devices holds eight rankings. Each reading is compared with the exact byte requirement
of every width, the full replica and any permitted local neighborhood.
One byte below a threshold can remove a placement. Busy state, support,
load, candidate IDs and links still enter the decision. Measured placements
bypass the score cache. A cached estimate never reserves GPU memory.

A dry run can check eligibility once for all steps sharing a single
inventory and selection policy. Dispatch still checks current availability.
Within each width, equivalent groups can share a cost estimate. The
planner compares all capacity fields except the device ID, including
load, memory thresholds and measured host rates. When links differ, it
computes the actual WCC merge root and compares the path, effective rate,
measurement status and traffic before reusing an estimate. Each group
keeps its own ordered IDs and measured latency. Sums over interchangeable
links and tasks use `math.fsum` so rounding noise is less likely to
change a tie when Python versions differ.

The native backend keeps one group for the entire sequence. It evaluates
all allowed widths together, including multi-card groups for a single
source when other steps could benefit. A group must fit every step, even
when the best individual placements differ. The planner chooses the
smallest group within 5% of the best combined score by default.

If no candidate is available, ordinary automatic dispatch can use the CPU.
Native execution and an unsatisfied explicit count raise an error in
that case. Inspect `eg.gpu.last_execution()` after a direct call, or
`step.backend` and `step.devices` for a sequence. On some narrow inputs
several selected cards may have no independent rows to process.

## Core decomposition on the traversal layout

Use `eg.k_core(G)` or include `"kcore"` in a workflow. On a compatible
single GPU the compiled path can use the same CSR as BFS. A directed graph
also needs its reverse rows. An arc contributes one incidence at each end,
including both incidences at a loop. The solver removes vertices in waves.
For a small wave an entire warp can handle a vertex. It uses the traversal
workspace, including eight counter words even for graphs of one to five
vertices. Each returned vector is independently owned. Changing the
topology invalidates the prepared layout.

## Preparing an interactive graph

Use the same `eg.gpu.use()` scope for preparation and the actual graph
queries. For example, call `eg.gpu.preload(G, "w1", source=s)` before the
first user request. Omit this call for ordinary execution. It requires a
nonempty simple graph and a compatible GPU. The supported layouts are
BFS, SSSP, Dijkstra, weak components and ordinary PageRank. Named weights
and the same sequence syntax as `run` are supported. For paths, the
planner can use the first node when no source is given. Pass an actual
source when you run the query.

The return value reports elapsed time, devices by step, retained view
count and bytes of touched allocations still resident. A zero retention
budget leaves no input bytes on the device. Entries with zero bytes can
still carry layout metadata. A later graph
mutation or different placement can require new preparation. The method
does not execute a solver, warm up answers, or append query history.
It can compile layout kernels, transfer input, and consume memory.
Measure that cost separately and include it in end-to-end timing.

In the single-device compiled path, a successful CuPy package lookup is
reused for at most three seconds within the scope. Changes to the Python
search path or finder trigger a new check. The explicit-device fast path
checks free memory each time.

## One-pass CSR execution

Given a row pointer, column IDs and optional byte costs, `eg.gpu.run_csr`
compiles the same steps as `eg.gpu.from_csr(...).run(...)`. Use it in a
fresh process to measure time to the first answer. Keep an editable graph for
repeated measurements. Record graph creation, first request, warm requests
and transfers separately.

When an explicit single device is already current, a compiled request can
check its compute capability and free bytes directly. This avoids polling
unrelated GPUs and leaves the current device unchanged. Automatic placement,
budgets and other CUDA ordinals keep the usual selection checks. The fast
path still requires a compatible runtime and enough space.

When the planner selects one common device, the CUDA extension can validate
an uploaded snapshot without another full copy on the host. This path requires
contiguous native 32-bit columns, at most 2²⁷ vertices, and 1 to 2³¹ − 257
stored arcs. Endpoints, row order and uniqueness are always checked. For
undirected input it also checks both directions, including zero weights.
A stable radix sort is optional for dense rows. It is used only when its two
key buffers and workspace together fit in a quarter of the remaining free
memory. The low-memory path counts both triangles and verifies every upper
arc with a binary search. A sorted but one-way edge is an error.

Large uploads use at most 6 MiB of temporary page-locked host storage per reader.
Available memory and kernel support still constrain admission. The default
paths remain available for larger indices, explicit memory limits, devices
without cooperative launch and other multi-card requests.

A preloaded PageRank view uses the same source ordering as an ordinary
request with matching parameters. A change of costs, an edit that changes
the graph structure or a different rank policy can require a new view.
When testing the effect, include preload time in a separate first-result
measurement. Compare the median of subsequent calls as well. Preloading
can save input preparation time. Every call still computes its result.

### Two-device CSR requests

The two-device path accepts `count=2`, an ordered pair such as
`devices=[1, 0]`, or an automatic plan whose steps all select the same
pair. In a fresh process these can use `paired_device_csr` for a single
pass. The current ordinal must belong to the pair. Both devices need a
compatible CUDA build, cooperative launch and room for the entire graph
plus scratch space. An explicit pair in a retained session can reuse
both layouts for BFS and byte-weight shortest paths. A pre-existing CuPy
import or a custom cache limit can select the regular engine. With
automatic selection or `count=2`, both devices must be supported and idle
in a fresh reading.
The runtime checks available memory on the two devices again before upload.
A preview includes space for each replica when that raises the estimate.
A device check can still select another execution path. Leave selection
open when optimizing for elapsed time.

For repeated path queries on two assigned GPUs, create one editable
CSR and keep the queries inside the same session.

```python
import easygraph as eg
import numpy as np

with eg.gpu.use(devices=[0, 1]):
    cost = np.array([2, 8, 1], dtype=np.uint8)
    graph = eg.gpu.from_csr([0, 2, 3, 3, 3], [1, 2, 2], cost)
    first = graph.run("sssp", source=0)
    graph.update_weights([(0, 2, 1)])
    hops = graph.run("bfs", source=0)
    second = graph.run("sssp", source=0)
    print(first.last("sssp")[0, 2], hops.last("bfs")[2], second.last("sssp")[0, 2])
    print(second.steps[0].solver, second.cache["patch_bytes"])
```

The first path costs 3 via vertex 1. After the edit the direct path
costs 1. The hop count is 1 throughout. In a fresh process with a
compatible build, look for `paired_device_csr`. The two replicas count
against their own devices and are evicted together. Exiting the context
releases the retained views.

BFS ignores costs. When the next weighted query needs edited byte costs,
the compiled pair sends the latest value per position to each GPU or
replaces each weight column if that is cheaper. Here a complete column is
three bytes and an indexed change costs five, so the session records six
bytes for two columns. `patch_bytes` counts this payload across both devices.
A failed update invalidates both copies. Other execution paths may have
different counters.

In a fresh `run_csr` request for PageRank or weak components, the planner
can account for context setup once per sequence. For unweighted PageRank
with at least 8,388,608 arcs, the relative service estimate uses 3 ms per
million rows and 0.4 ms per million arcs per 20 iterations. For weak
components it uses 1.25 ms per million rows. The staged startup prior
is 650 ms per additional device on a two-4090 host. The peer-access
prior halves this value and needs calibration on the target hardware.
These terms are converted to relative scores and amortized over the
requests. They do not change an explicit count, measured costs or
placement of an already constructed graph. Use `dry_run=True` to
inspect the choice before execution.

If CuPy is already loaded, a large undirected CSR request with no explicit
cache policy may validate reverse arcs on a private copy on a selected GPU.
Even an unweighted operation checks reverse costs when costs are supplied.
Host construction and previews continue to validate on the CPU.

Each reader validates a private copy. BFS and single-source shortest paths
divide the source's outgoing arcs and take the elementwise minimum over
the two answers. Every shortest simple path starts in one of these slices,
even with zero costs. The two traversals can visit many of the same edges.
For weak components, each device starts a forest. With fewer than 65,536
vertices or more than 128 stored arcs per vertex on average, the devices
divide the stored arcs and the host merges the two full label arrays.

On other graphs both replicas start with the same sample, using the first
two and last sorted outgoing neighbors where present. Each merge keeps
the smaller root. The cards split the exhaustive scan of the remaining
rows. A partial spanning tree reaching every vertex already proves
connectivity, so that case needs no exchange.

For all other cases each shard lists the initial roots whose labels have
decreased. The initial trees are identical, and every new tree is their
union. Therefore sending those pairs is sufficient. The card with fewer
changes sends its list to the other card, or a full label array if that
is smaller or the same size. The receiver merges the forests and restores
the minimum vertex of each component. With at most `floor(n / 48)` nonzero
labels it can send only those exceptions to a zero-filled CPU result.
Each result has independent storage, including across subsequent traversals.

Unweighted PageRank gives each card a contiguous half of the destination
rows. Both start from the same uniform vector. The sink mass and L1 stopping
test include all rows. When workspace permits, each card splits incoming
rows above 2,048 entries into 512-entry tiles. The partial sums occupy the
nonlocal half of a score array. At 262,144 vertices or more, each card
inspects the first and last targets in sorted outgoing rows to identify
sources needed by the opposite side. Each side sends packed scores when
fewer than three quarters of its sources cross the cut and the selection
workspace fits. Otherwise it sends its complete slice.

#### How the two devices exchange data

For BFS and shortest paths, reciprocal access lets each GPU merge
its own interval of the answer. Without peer access, large queries
stage candidate distances in the output buffer and merge them before
return. Every packet preserves long distances separately from the
unreachable marker. If the exceptions do not fit, the host takes
the minimum of two complete arrays. The original distances remain
intact until both packets pass validation.

PageRank and weak components can use a pair of private CUDA memory
pools. Each device must support memory pools and be able to access
the other GPU. Both grants are checked. No default pool or system
setting changes. With reciprocal access, both score packets and the
forest merge use explicit copies between GPUs. The receiver waits
for the producer and holds its input until the copy completes. When
the hardware, runtime or available mappings cannot support that route,
the executor stages data through the host. See the [CUDA memory pool
access rules](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/stream-ordered-memory-allocation.html).

The staged PageRank route uses up to two slots per direction, each
holding at most 2¹⁸ scores. The layout can keep one staging area of up
to 8 MiB plus four FP64 scalars for the duration of the workflow.
It can use pageable storage when pinned memory is unavailable.

- `step.peer_payload_bytes` counts each explicit peer copy once. A
  direct FP64 exchange of *s* scores adds 8*s* bytes. A compressed
  exchange adds 2*s* bytes. PageRank checks for convergence before
  submitting a direct copy.
- `step.staged_payload_bytes` counts both legs of a host transfer. A
  full FP64 exchange adds 16*s* bytes. The first staged tile in each
  direction may already be downloaded on early convergence, adding
  8 bytes per score in that tile. Later tiles are skipped on convergence.
  No exchange follows the iteration limit.
- For WCC the fields measure the inter-device merge message. For
  PageRank they cover the exchanged scores. They exclude graph copies,
  counts, selectors, scalar reductions, CPU label merging and the final
  answer. They describe the requested payload at the CUDA API boundary.
  A zero is a measured zero for that field. `None` means there is no
  measurement. The link name alone cannot determine the actual route.

Compare the same operation and backend in `run.steps`. Count only values
that pass `is not None` and check how many steps reported them before
comparing totals. For native workflows, see [transfer counters](state.md#what-did-the-gpus-copy).

### Unit edge costs

Editable CSR graphs maintain a count of costs different from one. Changing
the first or last such cost invalidates the routing decision. An immutable
native workflow with unit costs can solve SSSP using hops and use ordinary
PageRank transitions. The result still follows the requested function's
shape and represents unreachable SSSP distances as infinity. Native
workflows that commit weight edits preserve the weighted plan.

### Single-device snapshot planning

The device checks also supply a maximum row width and weight bounds.
An evenly spaced sample of up to 2,048 rows estimates how many cross the
midpoint. It controls execution cost only. BFS may switch to a pull step
when it has a complete incoming view and a sufficiently large frontier.
Weak components start from actual arcs. An edge can be skipped inside
one sampled component when both incident rows are available. All other
edges still participate. Byte distances use short-row windows or bounded
queues only within their respective ranges. A zero-cost update disables
the strictly positive queue before the next query.

On eligible directed graphs a six-step restart fits an affine combination
of previous PageRank vectors using 2,048 sample entries. Only a full power
step can establish convergence. The default can use preliminary float
sweeps when a rank column is as large as the device's L2 cache. It normalizes
the candidate and takes at least one FP64 step. Set `rank_precision="fp64"`
to keep the entire calculation in double precision. Check `rank_sweeps`
and `rank_float_steps` on the result. Short iteration limits retain their
ordinary finite-step semantics. For an undirected graph without sinks the
Chebyshev variant additionally verifies the full fixed-point residual
against `(1 - alpha) * n * tol`. Lack of a certificate triggers ordinary
iteration. Optional restart history is transient and bounded by a quarter
of free memory at allocation time.

### Reading a numeric table

`eg.gpu.from_edgelist` prepares host arrays before the normal placement
decision. It checks integer endpoints and costs, keeps the last occurrence
only on request, and preserves caller-owned arrays. A path ending in `.gz`
is decompressed while reading. A fast decoder handles regular decimal
records in batches. An unsupported block returns to the Python parser,
which validates the remaining records without reopening the source.
For `relabel=True`, a bounded lookup table handles closely spaced IDs.
More widely separated IDs use a sort over the observed endpoints. The
maximum ID does not set the scratch size when relabeling.

### Receiving large results

The single-device compact workflow can use private host mappings for
results from 16 MiB through 1 GiB on supported Linux builds. The runtime
requests transparent huge pages and, after launching the kernel, asks the
OS to prepare complete pages in the destination. These hints apply only to
the process's private buffers. The OS may ignore them. A NumPy view keeps
its owner alive even after the run object is released. Unsupported sizes
and builds use the ordinary allocation path. Include host materialization
when timing requests that return arrays to Python.

### Distances from several sources on a CPU

On a compact graph, `graph.run([("sssp", {"sources": starts})])`
returns distance rows in first-occurrence order after removing duplicate
starts. The host implementation keeps the public float64 distances and
positive infinity for unreachable vertices. Zero-cost edges and other
non-unit weights continue to use the weighted solvers.

For unit costs, a private byte per vertex can make repeated, irregular
visits cheaper. The compiled host route considers this layout between
131,072 and 1,048,576 vertices, with mean stored degree from 2 up to
12 on directed inputs or 24 on undirected inputs (exclusive upper
bounds). The choice reads at most 64 degree samples and 32 sampled
endpoints. The sample only changes the choice of traversal.
Membership and actual distances are always exact.
The existing bit-parallel route takes precedence for suitable large
batches of sources.

Directed traversals follow outgoing edges. Independent workers can
start nonempty rows before sinks, writing each answer into its original
slot. With validated symmetric CSR, a wide frontier may scan unvisited
rows for the first neighbor on the previous level, following the
[direction-optimizing BFS approach](https://scottbeamer.net/pubs/beamer-sc2012.pdf).
The switch requires at least one quarter of the vertices in the frontier
and at least half as many frontier vertices as undiscovered vertices.

On graphs with at least 524,288 vertices, each worker can start with
one bit per vertex. It records prefix distances in the unused half of
the queue. A small component can finish before the worker initializes
its full label array. A frontier of more than 64 vertices, a degree
above 64, or at least 1/128 of the graph discovered triggers a switch
at a level boundary. The new layout reuses every completed level.

A byte label of 255 is reserved for unseen vertices. When a path extends
beyond 254 hops, the code continues from the pending frontier. For
graphs with at least 524,288 vertices, a worker can use a temporary
32-bit integer per vertex for the remaining hops. Smaller graphs
continue directly in the final output. If a walk visits less than 1/128
of the vertices, the next walk can clear only the labels in its queue.
The temporary labels never limit the returned distances.

These are host traversal choices. The GPU placement model and the
CUDA kernels use separate decisions.


### Sizing the BFS grid

Once a single GPU has been chosen, a sparse, unweighted BFS from one
source can spend time waiting at a barrier after each level. The integer
frontier implementation can reduce the resident grid for regular rows
that expand slowly. It samples at most 256 origins and at most 4,096
second-hop edges, looking for equal degrees, return edges and few distinct
new neighbors. A topology change clears the cached decision. A different
source or new weights do not change this structural test.

This adjustment applies between 2²⁰ and 2²⁵ vertices (exclusive upper
bound) at a stored mean degree of 4 to 12. There must also be at least
8,192 vertices per streaming multiprocessor. The target estimates a
two-dimensional wave with about `sqrt(2 * n)` active rows. It uses the
mean degree, 128 threads per block, the SM count and kernel occupancy
to bound the launch. This is an empirical heuristic. A sample can miss
long-range edges. It cannot restrict which vertices are reached and
does not change the number or identity of assigned GPUs.

## Inputs to the score

`eg.gpu.graph_profile(G)` measures vertex count, logical edge count, stored
arc count, mean and maximum degree, degree variation and maximum degree
centrality. Directed graphs use out-degree. A loop in an undirected graph
contributes twice to degree and once to storage. Two partial BFS sweeps
share a default budget of 4,096 inspected arcs. Their largest observed
shortest distance is a lower bound over reachable pairs. Computing the true
diameter or full betweenness to start a short operation would be expensive.

A separate bounded probe estimates the fraction of sources with a neighbor
in the opposite half of the vertex order. Sorted CSR rows need only their
first and last neighbors. Dictionary graphs use sampled complete rows and
the prepared node index when available. Exact degree statistics still
require a pass over rows. The compact path can reuse statistics from
validation.

The per-card speed prior uses clock rate and SM count, estimated peak
memory bandwidth, and the scalar FP32-to-FP64 ratio for floating-point
operators when reported. The blended speed uses exponents 0.7 for memory
traffic and 0.3 for compute. When the fastest estimate exceeds the
slowest by at least 10%, independent row operators can give more work to
the faster devices. Integer allocations give each worker at least one row
when possible, then minimize the predicted finish time of the slowest
worker. Candidate `work_share` reports the split where available. Equal
row counts do not imply equal runtime when sources reach different
components. Mixing a fast card with a much older one can increase total time.

The path prior requires bidirectional CUDA peer access for a direct link.
For group exchanges the slowest pair contributes the communication term.
For WCC the owner merges a forest from each worker. With three or more
cards, compare the sum of the transfer times into each possible owner.
A slow link between two workers need not be used at all. The driver
and NVML can distinguish an NVLink path, same-switch PCIe, a longer bridge
path and a host-staged exchange. A product name alone cannot establish the
path. Two A100s connected through NVSwitch may make a different choice
than two A100s without peer access. A GPU behind a narrow PCIe slot also
gets a higher staging penalty when no measured rate is available.

`eg.gpu.benchmark_links()` explicitly transfers and verifies buffers in
both directions on idle GPUs. The default payload is 8 MiB. One warm-up
precedes five measurements in each direction. The lower directional
median throughput in GB/s overrides the path estimate for that pair.
Staging includes both legs. Measurements stay in this process and are
keyed by device UUIDs, driver and route. The optional `include_host=True`
also times upload and download through pinned memory. A large input
(`nodes + arcs >= 524288`) with complete host measurements gets a bounded
tie-breaker. Estimate forward upload plus output bytes, charge one quarter
of the relative time gap to the fastest host path, and cap that penalty
at 8%. This can distinguish otherwise identical GPUs near different NUMA
nodes without changing the caller's CPU affinity.

For reuse across processes, call `eg.gpu.benchmark_links(save="links.json")`
on the target host. In the process running the graph, call
`node = eg.gpu.load_links("links.json")` before planning. The loader
checks hardware, route, driver, CPU affinity and age. It can match
reordered visible devices. Inspect `link.transfer_gbs` for each link in
`node.links`. A missing measurement is `None`. Load and free memory
still come from the current machine.

## Operation-specific parallelism

| Request | Dominant term and placement behavior |
| --- | --- |
| Single-source BFS and shortest paths | Prefer one local traversal when it fits. Explicit multi-GPU execution can split the first edges and reduce path lengths with an elementwise minimum. Subsequent paths may overlap, so extra devices can lose time. |
| Multiple sources | Account for uneven batches and a grid barrier at each level. Deeper sampled traversals can amortize extra launches with fewer sources. |
| Unweighted closeness | Where eligible, one 32-bit word propagates 32 source masks. Count words instead of treating every source as a complete scan. Long traversals can fall back to queue-based BFS. |
| Betweenness | Compare independent source blocks with a cooperating grid. Account for active rows per wave, memory limits, depth, sinks, and the return of a full partial score vector per GPU. Adjacent matching closeness can share the searches. |
| Local and structural-hole metrics | Use target count, degree concentration and skew. Neighborhood intersections become more expensive near hubs. |
| WCC | Score the local forests and their merge into one owner. Sparse staged packets can be much smaller than a dense array of parents. |
| SCC | On two cards, overlap the first forward and backward sweeps. Charge one label vector to the link and later refinement to the owner. A graph with few sampled sinks can favor the shared single-card pass. |
| Core numbers | Balance independent ranges of core levels and charge a final maximum over the partial vectors. |
| PageRank | Compare a local FP64 gather with partitioned sweeps, including the part of the rank vector exchanged at each step. |

### Exchanging a single shortest-path result

When the selected GPUs can read each other's memory, the reducer compares
the original distances directly. On a route through host memory, nonnegative
integral distances may travel in one or two bytes. The all-ones code marks
unreachable vertices. Each rare finite distance at or above that code has
a separate (vertex, distance) pair in the same transfer. A separate thread
compares that pair on the reducer. Its ordinary lane skips the marker.

The side table reserves eight bytes per 1,024 vertices. A full table still
fits. On overflow, the transport retries with two bytes or the original
element width. Fractional or out-of-range values require the original
width. The arrays and counters reuse the completed frontier queues. The
caller receives the same shape, precision and unreachable values.

For a two-GPU result of at least 8 MiB with integer packing and no
peer reads, each GPU reduces one range. Each sends only its other
range to host memory. The streams can transfer concurrently and
each reducer returns its half directly into the final array. A wide
fallback in one direction leaves the other packet unchanged. Requests
for a device array keep a single owner.

### Reusing incoming rows for a breadth-first search

A normal single-source BFS expands the outgoing edges of the current
frontier. When many vertices are active, an undiscovered vertex can
instead test its incoming neighbors and stop on its first match. The
direction-optimizing solver needs a full incoming index on every
participating device. It can borrow a PageRank or SCC index or use a
proven symmetric adjacency. A partition containing only some destination
rows is insufficient. Reordered PageRank source IDs use a permuted
snapshot of the bitmap. Distances and returned IDs stay in graph order.

For a single traversal this path never builds an extra transpose. A new
single-device sequence with at least 16 known compact BFS calls may
prepare it once, subject to the automatic cache and workspace limits.
An explicit budget or caller-owned scope disables this speculative build.
The graph must have at least 524,288 vertices and eight arcs per vertex
on average. A sample of up to 2,048 sources checks whether at least one
third connect across the middle ID cut. This filters out graphs on which
global sweeps are often wasteful. The solver switches a level to pull
when the number of queued edge tiles reaches one eighth of the vertex
count. These thresholds are cost heuristics. The solver name records
eligibility, not the number of levels that switched.

Each pull step reads a snapshot of completed levels. A newly discovered
vertex can contribute only on the following step. For a source split
across GPUs, each worker sees only its assigned first edges. All later
expansions are complete, so the source is excluded from that worker's
pull snapshot. An empty slice contributes zero at the source and infinity
elsewhere before the minimum reduction. This also handles fewer first
edges than workers without requiring a full host transpose.

### When work can be skipped safely

A graph sample determines which route to try. It can never prove
symmetry, acyclicity or reachability. The SCC path can cheaply check
large, almost ordered, canonical CSR inputs. Ignore self-loops and try
to assign each vertex an integer rank greater than all of its successors.
Start with IDs in ascending or descending order. The extreme endpoint of
each sorted row identifies its largest violation. Every increase propagates
to all predecessors. If independent groups of initial violations are
processed on different cards, take the pointwise maximum conceptually.
Every increased rank was propagated to its predecessors, so every edge
satisfies the inequality when all queues are empty. A nontrivial directed
cycle would imply a strict inequality from a vertex to itself. If any
queue overflows or a round limit is reached, run the full algorithm.
The implementation retains only the direction hint across calls.

For paired centrality, a Brandes search already determines the reached
count `r` (excluding the source) and the distance sum `s`. Return
`r² / ((n-1) s)` when `s > 0`, or zero otherwise. The second step retains
only one scalar per source. On the CPU, bounded integer weights use a
256-slot circular queue for costs up to 255. Positive fractional costs
keep the indexed heap. Unit costs use level-based BFS. When every vertex
has at most one outgoing arc, following the unique path until its first
repeat suffices. On large GPU requests, reduce partial score vectors by
contiguous owner intervals or transfer the sparse nonzeros when the
bounded buffers fit. A full buffer switches to the dense route.

### Bounded positive shortest paths

For integer weights from 1 through 16, the Dial path needs only a ring
of 17 pending distances. A vertex can be enqueued once at each distance.
The exact label array can rebuild any bucket that spills. Positive weights
prevent an insertion into the current bucket, so no two rounds overlap.
The solver first checks the 32-bit path bound and the graph size in
[the queue layout](../../easygraph/gpu/_bounded_paths.py).

When the label vector exceeds twice the reported L2 capacity on every
selected device, an additional settled bit can skip random label reads.
Only a confirmed current label can set a bit. An unset bit still goes
through the normal distance test. Devices with missing cache sizes keep
the ordinary path. For large columns with cache-resident labels we split
adjacency lists into 64-edge tiles. If the largest hub reaches at least
1/128 of the graph and the average row fits in a tile, use 128-edge tiles
and make each of the 17 sparse queues 50% larger. Smaller columns and
very dense graphs use 256-edge tiles. These thresholds affect only
scheduling. They are empirical starting points for other hardware.

With `n` vertices, `m` arcs and tile width `t`, the full spill area holds
`n + floor(m/t)` words. A row's first tile consumes one entry and every
additional entry accounts for at least one preceding full tile. Total
scratch stays within `queue_words`. On SM 80 and later with CUDA 12 or
newer, a [PTX cache hint](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-ld)
asks the device to evict one-use column IDs early. The ordinary load
preserves the same results on older devices.

### PageRank example

For a single resident GPU, each ordinary power sweep ends with a global
reduction. Small graphs can spend more time combining blocks than reading
edges. If the column indices and one FP64 vector fit within the reported
L2 capacity, use two 128-thread blocks per SM up to 2,048 rows per SM.
Up to 8,192 rows per SM, allow three blocks when the sweep reads a
degree-normalized input or uses long-row tiles. The occupancy limit always
applies. Below 100,000 rows, keep the two-block ceiling and separate
damping from the gather only for normalized inputs with long-row tiles.
These choices change the order of floating-point reductions. They leave
the full convergence check and user tolerance in place.

For the common two-way estimate, let `N` and `M` be millions of vertices
and stored arcs. Let `w` be the number of cards, `s` the device speed,
`f` the estimated remote-source fraction and `B` the effective GB/s of
the slowest pair. `L2` is in bytes. The score in
[the planner](../../easygraph/gpu/_planner.py) uses these terms.

```text
skew     = min(0.25, degree_cv / 16 + max_degree_centrality)
work     = 0.075 N + 0.018 M (1 + skew)
pressure = clamp(8 (8 n / L2 - 0.8), 0, 3)
compute  = max_over_cards(work (1 + pressure) / s) / (1 + 0.8 (w - 1))
launch   = 0.13 (w - 1)
exchange = 4 N f (w - 1) / B
score    = compute + launch + exchange
```

Here `n` is the actual vertex count. Pressure defaults to zero when the
cache size is unknown. The estimate approximates the cost of random reads
once an FP64 input vector outgrows L2. For a dense cut (`f >= 0.60`),
the exchange term uses a contiguous vector slice with `f = 1`. Both
launch and exchange are zero on one GPU. A default host-staged rate near
9 GB/s refers to PCIe 4.0 x16. Slot generation and width scale that prior.
The two-way estimate is extrapolated conservatively for wider groups.
A graph without a cut sample uses the general synchronization estimate.

The solver computes the real exchange set before using it. When fresh
outgoing CSR copies are available, sorted rows identify the exact remote
sources. For two contiguous partitions, only the first or last destination
in each nonempty row is needed. Interior partitions use binary search.
Without suitable sorted rows, the fallback marks every incoming source.
A bitmap and a prefix count per 32 vertices recover sparse IDs in original
order. On a dense two-device cut no ID list needs to reach the host.
The per-device transposes are submitted before collecting hub counts so
their scatter work can overlap.

A fresh compact sequence also accounts for the first unweighted upload
at 8,388,608 arcs and above. Let `H` be the lowest host upload rate in the
group (measured when available), in GB/s. Amortize the extra charge

```text
0.9 (w - 1) 4 (n + m + 1) max_pressure / (1e6 H sweeps)
```

over the known PageRank calls times up to 20 sweeps per call. Here `m` is
the arc count. A staged cold start also caps the expected speedup in the
warm term at 25% extra throughput per additional card. WCC on a compact
graph with at least 262,144 nodes and at least six arcs per node adds a
one-time transfer of two int32 endpoints per row per extra card. The
sequence shares this expense over its known WCC calls.

For a fresh compact graph, a later weighted shortest path can consume a
byte column uploaded during unweighted PageRank. The two-card score
multiplies the cold upload charge by 0.15 when all of these apply:

- At least 32 MiB of byte weights and at least 40 planned sweeps.
- On both devices the FP64 vector occupies at most five times the known L2 size.
- One graph, a private run scope and no explicit retention limit.

The 0.15 factor is an empirical prior from two PCIe RTX 4090s on Orkut
and Indochina. A second check on Twitter, UK and the US road network
extended its use to vectors larger than L2. The cache pressure term for
random gathers still applies. This factor adjusts the placement score.
Use local measurements to estimate the actual time saved.

The partitioned executor stages up to four 8 MiB host buffers on a
separate copy stream. For columns above 256 MiB it uses up to four
32 MiB buffers to feed the transfer in fewer rounds. Each buffer waits
for its own event before reuse.
An early convergence drains the pending copies before publishing the
weights. A failed walk discards partial transfers. A missing or already
cached column requires no upload. Check `step.rank_prefetched_bytes`
on PageRank for the actual size, or `None` when no upload took place.

### Choosing devices for fused structural-hole scores

For a full, unweighted `ego_metrics` request on a compact undirected graph
with at most 262,144 nodes and 2,097,152 arcs, a warp can inspect 32
neighbors together. The planner estimates two-hop visits as the sum of
squared degrees, using the stored mean and coefficient of variation.
It charges one scan plus one unit per 32 visits, capped by the general
estimate for skewed inputs. No additional traversal is needed. This is
a relative cost estimate. Measured placements and an explicit device
count still take precedence.

### Selecting a few structural-hole scores

A compact CSR request with `nodes` can upload just the requested vertices
and their neighbors. Effective size and constraint still depend on ties to
vertices outside that set. The extractor computes the full strength and
peak mutual weight of every retained vertex before slicing. Opposite arcs are
combined, including reciprocal weights that add to more than 255. Python
results follow first occurrence order in `nodes`. Use `step.solver` to see
what happened.

| Value | How the input was prepared |
| --- | --- |
| `ego_neighborhood` | Extract on the host and upload only the neighborhood. |
| `ego_resident_slice` | Read the outgoing rows already on a selected GPU. |
| `ego_staged_slice` | Copy missing columns to one GPU and extract there. |
| `ego_cached_slice` | Reuse an extracted neighborhood and remap the requested order. |
| `ego_device` | Compute with full mutual views available on every worker. |

On a directed graph with at least 1,048,576 vertices and 16,777,216 arcs,
a worker with sufficient free memory can stage missing columns. With a
conditional placement the host checks the size first. For a small graph
the native host selector avoids loading the GPU extractor on its first
call. A custom allocator or a CuPy pool limit disables the extra GPU
scratch buffers. Reuse is scoped to the current graph and its dependencies.
It never reuses the final scores.

The compact layout keeps one byte per unweighted directed tie. For
positive uint8 weights, the sum of two directions can reach 510. Both the
full and selected views keep this value in uint16. Neighbor IDs remain
int32 even with int64 offsets. Strengths, maxima and score arithmetic
use FP64. A fractional update widens the weight column and restores the
general FP64 projection and its memory estimate. A zero-strength input
uses the reference implementation.

The native selector checks sorted, loop-free int32 CSR with unit or positive
byte costs. It considers at most 4,096 targets and 1/64 of the vertices on
graphs of at least 32,768 vertices. It stops if more than 1/8 of the graph
or 524,288 vertices would remain, or if the slice has more than 4,194,304
outgoing arcs. Large directed rows use bounded incoming positions to find
reciprocal pairs. Overflow leads to an exact reverse-edge search. Supported
x86 CPUs can reject misses in batches. The final membership check is exact.
The first query still scans the original graph. The host keeps one recent
selection per weight column and invalidates it when dependencies change.
The cache key uses the set of target IDs. The output order can change
without forcing a second scan.

Automatic placement first looks for a full projection that fits. If none
fits at the requested width, `plan.requires_neighborhood` marks a
conditional recommendation. This estimate covers the maximum slice,
all output rows, reduction space and allocation headroom. If the host check
fails, no full projection is uploaded on that plan. Normal CPU fallback
rules apply. With larger memory the regular full projection is also
available. Explicit device IDs bypass load-based placement.

### Weak components and graph structure

The weak-component solver starts from at most two **actual neighbor IDs**
per nonempty row. Every remaining edge is scanned or proved redundant
by a connected component of the current forest. A missing bridge in a
sample never proves disconnection.

A high-degree compact CSR can sometimes avoid uploading the full adjacency.
This requires at least 262,144 vertices, 32 arcs per vertex on average, no
empty row in the bounded probe and a sample that crosses the row split.
When the first neighbors concentrate on at most 32 hubs, inspect their
first two edges as well. Separate groups of hubs favor the general scan.
This heuristic can only decline an optimization.

For an eligible layout, the optional native reader gathers one or two
neighbors from **every** row. An empty row cancels this attempt. Each
GPU joins the same candidate edges and checks a disjoint interval of
vertex IDs. Only when every vertex reaches root zero can the result be
returned immediately. Otherwise the full solver runs and future calls
on this layout skip the failed attempt. A retained candidate contains
only actual adjacency entries. Each call reconstructs a fresh forest,
checks its roots again and returns a separate result.

For a dense layout (at least 262,144 vertices and six arcs per vertex),
one packed pair of int32 slots costs eight bytes per row, including empty
rows. Each device exchanges its own rows with the other devices before
starting the forest. For a pair of cards a CUDA copy can use either direct
access or driver-managed staging, with a bounded host buffer as a fallback.
For larger groups, destinations without peer access can share one pinned
copy per producer. On two or more simultaneous shard misses with at least
2²⁴ vertices plus arcs, the first uploads share a 32 MiB staging budget.
Each device rebases its own row offsets. An existing forward layout is
borrowed without changing its offsets. Required remote pairs take priority over optional local
copies. When cache space runs out the solver can read the local CSR
directly. Parent arrays and component labels are built on every call.

For large graphs the adjacency scan uses groups of four, eight or sixteen
threads per row. A sample of nonempty rows estimates how much work each
active row carries. This matters on graphs where most vertices are sinks.
Very long rows also receive extra thread blocks. The thresholds affect
work assignment only. The least vertex ID in each weak component remains
the representative in array output.

The constants were calibrated on a two-card RTX 4090 system without
peer access. They describe warm calls and initial uploads. They do not encode
dataset names or guarantee the fastest choice on a different system.
In particular, a prediction involving NVLink needs measurements on that
physical system. Calibrate representative work with `tune` before using
a recommendation as experimental evidence.

### Weighted PageRank and graph updates

For a compact CSR with a `uint8` column, at least 65,536 vertices and
nonempty 32-bit adjacency, ordinary power iteration builds the incoming
rows on the selected GPUs. An atomic scatter writes the source and cost
to the same slot. A reciprocal edge alone cannot prove matching weights.
Only an undirected input with validated matching weights can use the
original costs in reverse. The sum of even the largest possible row fits
in 39 bits. A nonempty row containing only zeros is a dangling row.

The default for at least four arcs per vertex is one byte per arc
and a double-precision reciprocal per source. Each step sends the score
divided by the source's outgoing strength and multiplies by the stored
byte on arrival. The residual and the returned scores use the ordinary
unnormalized-by-strength ranks. For shorter rows the default is to fold the source
factor into each incoming contribution at construction. This saves a
dense normalization pass per sweep. For a single card with 262,144 to 1,048,575 vertices
and fewer than six arcs per vertex, fold the factor when the estimated
inputs (`12m + 21n` bytes) are within 1.25 times the reported L2 capacity.
This threshold is a performance heuristic.
For folded factors, a bounded
walk (under 4,194,304 vertices and 8,388,608 arcs) can capture non-peer
copies in the same CUDA graphs as the sweeps. A long transfer on a
denser walk can instead overlap with the other GPU's computation.

For captured non-peer communication, an existing gather or scatter kernel
can write or read a mapped, pinned slot directly. The runtime checks the
[device address](https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/structcudaPointerAttributes.html)
on each participating card. Each sweep reads one slot and writes into the
other. A stream wait on all cards precedes the next sweep. Ordinary DMA
remains available independently on either side. Direct peer reads and
asynchronous copy streams use their own transports.

For ordinary single-device cooperative power iteration, the final
normalization reuses the inactive bank of block statistics. The last
grid-wide barrier separates the reads and writes of the score vector.
Only the normalized result and two scalar counters return to the host.
A device output stays on the selected GPU.

For a retained byte layout, sparse edits refresh the exact strength at
every affected source on all partitions. Each worker scans each edited
destination row it owns once. A batch larger than the smaller of 16,384
edits and one sixteenth of the vertex count invalidates the view. A
promoted weight column and precomputed edge factors also invalidate it.
Unweighted PageRank and BFS may borrow immutable incoming endpoints
while a cost patch is pending. Two layouts with different orders never
share per-edge probabilities. The general host path transposes endpoints
and values together and may retain one reversed cost column up to 64 MiB.
It is invalidated by an edit and omitted from copies and serialization.

### Choosing a PageRank solver

The ordinary fixed-point map is `F(x)`, including the dangling mass. For
an ordinary PageRank call the stopping threshold for a power step
is `epsilon = n * tol`. Acceleration is optional. A short budget, unsupported
parameters or insufficient workspace keep the ordinary solver available.

* On verified symmetric adjacency without sinks the normalized transition
  has real spectrum in `[-1, 1]`. Chebyshev semi-iteration accepts a
  nonnegative rank vector only after an ordinary full residual below
  `(1 - alpha) * epsilon`. The contraction bound then limits its L1 error
  to the fixed point by `epsilon`.
* For large unweighted and compact byte-weighted walks, an alternative
  is restarted vector extrapolation. Four power steps precede windows of 6, 8,
  10 or 14 steps. For byte costs, at least 4,194,304 arcs and at least four
  arcs per vertex, a shorter walk can use 6 or 10 steps at 1,048,576
  vertices or more. Below that size a host-staged walk averaging at least
  four and fewer than six arcs per vertex can use eight steps on multiple
  GPUs in automatic precision.
  A folded per-edge factor table is ineligible for this restart.
  Each GPU supplies up to 4,096 samples of the local **differences**
  between iterates. For `epsilon <= 1e-8`, select the largest last change
  in each bucket. Otherwise use equally spaced IDs. Add the small Gram
  matrices and minimize the damped squared residual subject to weights
  summing to one. Reject a coefficient L1 norm above 12. Disable the fit if
  estimated L1 change fails to drop below 80% of the latest step, or 40%
  for at most 1,048,576 vertices.
* The fit can propose a starting point only. A fresh ordinary step must
  have nonnegative input and output and pass the full L1 test on all
  partitions. Scratch history uses `8 (depth + 1) local_rows` bytes per
  card and is skipped above one third of the current free memory.
  The graph can remember four declined configurations to avoid repeating
  a poor fit. Weighted and unweighted walks keep separate histories.
  Edits invalidate the weighted history. Each new call recomputes the scores.

The extrapolation method draws on [Kamvar et al. on PageRank extrapolation](https://areto.ethz.ch/CDstore/www2003/papers/refereed/p270/kamvar-270-xhtml/index.html)
and [Sidi on polynomial vector extrapolation](https://epubs.siam.org/doi/10.1137/1.9781611974966.ch1).
The sampling, rejection rules and cutoffs describe this implementation.

### Precision of intermediate PageRank data

Use `rank_precision="fp64"` on `eg.gpu.run` or `eg.gpu.use` to keep the
gathers and transfers in double precision. The default `"auto"` keeps ranks,
history, sampling, dangling mass and the final acceptance check in FP64.
It can reduce traffic on the accelerated paths described above.

Each staged GPU reduces the full residual and dangling mass on-device,
then returns two doubles to the host after each sweep. A verified CUDA
mapping allows a direct write to private pinned memory. Otherwise the
runtime explicitly copies the same 16 bytes. Transfers of the rank vector
itself are counted separately.

* On a large host-staged link (at least 262,144 values), the sender may
  send a bfloat16 difference from the **last decoded** vector. The sender
  reconstructs the same value as the receiver, so the next difference
  carries any prior rounding error. This is per solve and per directed
  link. A short transfer or insufficient scratch keeps the FP64 path.
* For extrapolated solves with `epsilon >= 1e-7`, large resident grids can
  gather a temporary vector in float. Staged partitions can do this when
  the estimated working set exceeds the cache threshold. Staged partitions
  sum the contributions in double. The initial resident gather rounds each
  normalized contribution to multiples of `2^-58` and adds the signed
  contributions with 64-bit modular arithmetic. This makes the sum
  independent of arc order in concurrently transposed rows. The fixed-point
  conversion adds at most `m * 2^-59` L1 error per sweep before conversion
  back to float, less than `2^-28` for a signed 32-bit arc count. The
  representable magnitude is 32. Restart coefficients have L1 norm at most
  12. A signed iterate triggers a return to double before a further coarse
  restart, as do small residuals and short remaining budgets. The bound
  applies only to this rounding step. Floating-point reduction and the
  last full solve can still differ in low bits.
* For tighter solves with a full vector at least twice the L2 size, each
  shifted window starts from `p` and its product `F(p)`. Gather only the
  normalized change in float, then use `F(x) = F(p) + alpha P(x - p)`
  with the change in dangling mass included. The absolute change shrinks
  near convergence. Staged execution uses a separate FP64 anchor on each
  participating card. It can decline this path if scratch is scarce.

An approximate sweep can request a check. Acceptance requires a fresh
FP64 sweep with full inputs. For `y = F(x)` and `s = sum(y)`, accept the
normalized output `y/s` only when
`alpha ||y-x||_1 + (1-alpha) |s-1| < s epsilon`. This bounds the residual
after normalization because the transition including sinks is stochastic.
For Chebyshev the returned iterate is `x`. Use `s = sum(x)`, remove
`alpha` from the first term and require the tighter threshold above.
Equally ranked vertices can change order at a top-k cutoff. Use a
deterministic secondary key when presenting ties.

A `StepResult` may report `rank_sweeps`, `rank_float_steps`,
`rank_delta_steps`, `rank_staged_bytes` and `rank_saved_bytes`. The
staged counter counts each score sent through host memory once,
including speculative sends. The saved counter measures the bytes
avoided by compression against FP64 for the same messages. It also
includes compression on direct copies for paired snapshots. Read
`peer_payload_bytes` separately for the size of direct copies. The delta
count is the maximum number of compressed sends on any one link.

Related work includes [reduced-precision GPU PageRank](https://research.ibm.com/publications/high-performance-gpu-implementation-of-pagerank-with-reduced-precision-based-on-mantissa-segmentation)
and [inner-outer PageRank iteration](https://epubs.siam.org/doi/10.1137/080727397).
The thresholds, link codec and shifted windows here are implementation choices.

### Keeping frequently read scores together

For a large unweighted, asymmetric directed walk, a source with many
outgoing edges is read many times in each sweep. With `rank_precision="auto"`
and global tolerance at least `1e-7`, a projected walk can put those sources
next to each other in its private incoming index. This requires at least
2^20 vertices, at least twelve arcs per vertex on average and an FP32
vector at least twice the size of the device's reported L2 cache.

At most 16,384 evenly spaced rows estimate the degree cutoff for half of
L2. Decline the layout when ties exceed that target by more than a quarter
or the chosen rows account for less than half of the sampled arcs. This
estimate affects performance only. The transpose assigns each arc its
source slot directly. It keeps one inverse int32 permutation per card,
not a second set of arcs for this walk. The largest temporary reordered
vector costs eight bytes per vertex. On supported CUDA targets, streaming
source IDs have a lower cache priority than the reused scores.

Rows, updates, communication, checks and returned values stay in the
original vertex order. A later traversal needing ordinary incoming IDs
can reconstruct them from the inverse permutation. Existing ordinary
indices can be reused directly. There is no cache of PageRank answers.

## Timing and reuse

Automatic choices favor fewer GPUs within 5% of the best score by default. They can
also reuse an existing forward layout on an equivalently ranked card.
On repeated, sufficiently expensive requests the dispatcher can try one
nearby width on a later real call. It discards the first timing for each
placement. It never reruns an operation just to collect a timing.

Compact inputs have a tighter rule. Only betweenness, closeness and SCC
qualify, with a conservative retained-layout estimate of at most 64 MiB
per card. The second candidate must be within 12% of the initial score,
use a nested set of already active devices and fit the available cache.
The first placement must take at least 0.55 ms on warm calls. Compare
three warm observations per placement. When a losing candidate has both
a substantially faster and a substantially slower observation, at most
two additional real calls can resolve the uncertainty. An explicit count,
a calibration or a planned workflow takes precedence. A source change
does not inherit the previous timing window.

`eg.gpu.tune(G, "pagerank", counts=[1, 2])` explicitly runs one read-only
operation repeatedly, including result delivery. It requires available
GPUs and rejects CPU fallback. By default it tests one eligible group at
each width. Set `search="all"` to compare all feasible groups the planner
considers. The return value is a recommendation. Timings stay in this
process unless you pass `save`. The calibration retains no result arrays.

```python
# First run, when two devices are available. This runs the operation repeatedly.
best = eg.gpu.tune(G, "pagerank", counts=[1, 2], search="all", save="rank.json")

# Later, after reconstructing G in the same order
n = eg.gpu.load_tuning(G, "rank.json", max_age=86400)
plan = eg.gpu.recommend(G, "pagerank")
print(n, plan.devices, plan.reason)
```

Saving and restoring each scan the graph once outside the timed interval.
Restoring never executes the algorithm. Each file holds warm median times for
one call signature and logical device sets, with hashes of the ordered graph,
request and machine. It contains no node labels, results or GPU serial numbers.
Use the default in-memory mode for custom Python labels that cannot be encoded.
The optional age limit is in seconds. A mismatched graph, device order,
topology, driver or package version raises `ValueError`, as does an expired
or damaged file. A different source, argument or output format simply gets
no timing match. The planner rechecks available memory and device activity.
Explicit device choices still take precedence. For a sequence such as W1,
compare `run.elapsed_ms` for complete runs with the same options.

The graph-view cache accounts for unique physical allocations. A slice
shared with another operator releases bytes only after its final owner
is evicted. In-flight views stay protected. The `demand` policy counts the
union of affected signatures in the last 32 completed requests, giving the
latest signature double weight. It divides lost demand by the smaller of
the released bytes and the current deficit. The optional `adaptive` policy
adds six initial units for a reusable forward CSR and multiplies lost
demand by the released bytes plus 16 MiB. This experimental extension
estimates the cost of preparing a view again. Use `lru` to compare against
recency alone, or `cache_bytes=0` to disable device retention. The
`planned` policy uses future requests in a known sequence to rank
layouts by next use. `run(..., dry_run=True)` previews the steps and
retained array storage without executing them.

## Reproduce a local comparison

`eg.gpu.info(check=True)` checks compatible idle GPUs. Link benchmarking
is a separate diagnostic. A fresh benchmark process uses its own readings
unless it explicitly loads a matching link profile.

```bash
python scripts/gpu/benchmark_workflows.py --nodes 50000 --counts 1 2 auto \
  --ops bfs sssp wcc pr w1 --warmup 2 --repeat 5 --output measurements.json
```

For a held-out graph, keep source IDs, weights, tolerance and return form
identical. Report the initial preparation separately. Divide the median
for the chosen fixed width by the minimum fixed-width median to measure
selection error. Report the observed automatic latency separately so that
planner overhead remains visible. A warmed-up query and a first call
answer different performance questions.

## Further reading

* [Faraji et al., Topology-Aware GPU Selection on Multi-GPU Nodes](https://www.queensu.ca/academia/afsahi/pprl/papers/AsHES-2016.pdf) and [MAPA, SC 2021](https://danielwong.org/files/MAPA-SC2021.pdf) motivate scoring subsets by the communication pattern.
* [NVIDIA NVTAGS](https://docs.nvidia.com/datacenter/nvtags/latest/nvtags-user-guide/) and [CUDA multi-GPU programming](https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/multi-gpu-systems.html) describe mapping and cross-device access.
* [Beamer, chapter 3](https://scottbeamer.net/pubs/beamer-thesis.pdf#page=33) explains direction selection in BFS. [Liu and Huang, Enterprise, SC 2015](https://www2.seas.gwu.edu/~howie/publications/SC2015.pdf) studies direction switching and work assignment on GPUs.
* [Then et al., The More the Merrier](https://www.vldb.org/pvldb/vol8/p449-then.pdf) explains sharing graph reads across multiple BFS sources.
* [NVML device queries](https://docs.nvidia.com/deploy/nvml-api/latest/api/group__nvmlDeviceQueries.html), [CUDA visibility](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/environment-variables.html) and [nvitop's selection API](https://nvitop.readthedocs.io/en/stable/select.html) provide background on inventory and filtering.

### Independent paths on different devices

Automatic W2 and W3 placement can keep one unfinished single-source result
per GPU. The graphs must be distinct compact inputs of at least 65,536
vertices each, and the caller must request array output. The calling thread
submits each traversal, any requested host copy and a CUDA event in sequence.
An independent
request may start before a prior event has been collected. A new use of
the same device or input waits for that result. A weight update waits for
every pending result. Views and temporary storage stay alive until the
last DMA completes even when retention is disabled. A failure drains the
outstanding events and discards any unfinished output.

For large inputs (each column index array at least 32 MiB), the planner
tries every admissible assignment among the eight closest single-card
candidates per graph. It uses the single-request scores to estimate
when the host can submit each step and when each device becomes available.
Each path waits for its device. A weight change waits for all devices.
Prefer the lowest card count within 10% of the best estimated completion.
This accounts for useful concurrency even when all inputs would fit on
one card. The thresholds are heuristics. Explicit settings and measured
placements take priority.

Step times report wall time from dispatch after a dependency wait through
host collection. They include time spent running other steps before
collection and may exceed the actual time on the stream. Read
`run.steps` in workflow order and use `run.elapsed_ms` for throughput.
Manual device lists, a fixed device count and `fuse=False` preserve
synchronous execution. No host result is memoized.
