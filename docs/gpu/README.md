# Graph computation with EasyGraph 1.7

[中文快速上手](zh-CN.md) · [Edge tables and CSR files](analyze.md) · [Device placement](placement.md) · [PyTorch hypergraphs](hypergraphs.md)

## Install and check the machine

EasyGraph supports Python 3.8–3.15. The standard wheel runs on the CPU.
For optional CUDA execution, choose **one** of the `cuda12` or `cuda13`
extras to match your driver and toolkit, for example
`Python-EasyGraph[cuda12]`. The extras include the NVIDIA management
bindings and select [CuPy](https://docs.cupy.dev/en/stable/install.html)
on Python 3.10 or later where compatible packages are available.
The standard wheel can use CuPy. [Native CUDA sessions](#native-sessions)
require a separate Linux build. See the [CUDA wheel instructions](../../scripts/PYTHON_RELEASE.md)
and [changes since 1.6.3](compatibility.md).

Start with a directed graph. W1 runs unweighted PageRank, weakly connected
components (WCC) and two path queries. Breadth-first search (BFS) counts hops.
Single-source shortest paths (SSSP) minimize total cost. The direct edge
from `a` to `c` costs 8, so the cheapest route goes through `b`.

```python
import easygraph as eg

info = eg.gpu.info()
print(info)
G = eg.DiGraph()
G.add_weighted_edges_from([("a", "b", 2), ("b", "c", 1), ("a", "c", 8)])

with eg.gpu.use():
    G.run("w1", source="a", cycles=1, keep="none")  # Warm up
    run = eg.gpu.run(G, "w1", source="a", cycles=1)

cost = run.last("sssp")["a"]["c"]
hops = run.last("bfs")["c"]
print("cost", cost, "hops", hops)
assert (cost, hops) == (3, 1)
for step in run.steps:
    print(step.operation, step.backend, step.devices, step.elapsed_ms)
```

The first call warms up the same graph and devices when possible.
Each call computes fresh answers. Check the backend and logical GPU IDs
on **each step**. A CPU run shows `default` and `()`. The values 3 and 1
verify the graph calculation on either backend. These calls need no files.

### Repeat a query on the same graph

Use the same `eg.gpu.use()` block for a graph that changes between calls.
For a fixed graph and a native CUDA build, prepare its
[host partitions](state.md#reuse-a-host-snapshot-across-runs) once.
This example uses the graph above and assumes GPU 0 is assigned to you.

```python
snapshot = eg.gpu.prepare(G, weight="weight", devices=(0,))
for source in ("a", "b"):
    result = eg.gpu.run(snapshot, "w1", source=source, cycles=1, devices=(0,))
    print(result.last("sssp")[source]["c"])  # 3, then 1
```

A snapshot keeps the graph as it was when you prepared it. Prepare it
again to include subsequent edits. Each call still creates a session and
computes new distances. Include preparation in your first-call timing.

### Read the device inventory

`eg.gpu.info()` works without CuPy. `info.count` counts visible devices,
`info.supported_count` counts preliminary matches and `info.available`
lists the compatible logical IDs confirmed idle. A match requires a CUDA
driver, compute capability 6.0 or later and detectable CuPy. To actually
test FP64 atomics on compatible idle cards, use `eg.gpu.info(check=True)`.
A device with `verified=None` has not been tested.

Set `CUDA_VISIBLE_DEVICES` before starting Python. With a mask of `3,1`,
logical device 0 is the first card in that list. An empty mask or `-1`
selects CPU-only operation. Explicit CUDA requests can then raise an error.

Inspect `info.devices` for free memory and `idle_reason`, and `info.links`
for interconnect paths and peer access. Idle requires zero compute
processes, GPU activity at most 5%, memory activity at most 5% when known,
and at least 95% of usable memory free. Missing process, GPU activity or
free memory readings leave the load unknown unless another reading shows
the card is busy. Availability can change before a call starts.

## Run an existing graph

Keep ordinary EasyGraph calls for automatic dispatch. To run the same
four core operators in one versioned C++ session, add `backend="native"`
to `eg.gpu.run`. See [the native workflow example](state.md) for updates,
device groups and memory accounting.

```python
import easygraph as eg

G = eg.DiGraph()
G.add_weighted_edges_from([("a", "b", 2), ("b", "c", 1), ("a", "c", 8)])
G.add_node("isolated")

with eg.gpu.use():
    print(eg.bfs(G, "a"))
    print(eg.gpu.last_execution())
    print(eg.pagerank(G, weight=None))
    print(eg.gpu.cache_info())
```

`eg.gpu.enable()` keeps a dispatcher active across calls until `eg.gpu.disable()`.
A `use()` context restores the caller's previous settings when it exits.
Automatic calls use the regular backend when CUDA is unavailable or a
supported GPU implementation cannot preserve the requested semantics.
For example, multigraphs keep their existing implementation. An invalid
explicit device selection raises an error. Inspect the actual backend for
each call. The cooperative GPU backend is reported as `"cooperative"`.

### Look up a node

```python
import easygraph as eg

G = eg.Graph()
G.add_edge(1, 2)
G.add_node(3)
assert eg.single_source_bfs(G, "1") == {}  # One UserWarning
assert eg.single_source_bfs(G, 1) == {1: 0, 2: 1}
assert eg.single_source_bfs(G, 3) == {3: 0}
```

Text fields from a CSV can look like integer IDs. Check the label type before
converting it. BFS, Dijkstra and Bellman–Ford warn about a missing source.
A missing target also produces a warning and returns the reachable distances.
An existing, unreachable target produces no warning.

Use `G.has_node("1")` or `G.has_edge("1", 2)` to check a label without a
warning. A missing or unhashable endpoint gives `False` for these probes,
zero for the edge count between two labels, and the supplied default for
`G.get_edge_data("1", 2, default=None)`. Calling `G.number_of_edges()` without
endpoints still counts all edges. A missing node in a neighbor query
produces one warning and an empty iterator.

`G.nodes_subgraph([2, "1", 1])` keeps nodes 2 and 1 in that order and
warns once about the missing string. The previous Python implementation
raised `KeyError` here. Use `strict=True` to reject the selection with
`eg.NodeNotFound`. To ignore absent edges while editing, call
`G.remove_edges_from(pairs)`. On a simple graph, `G.remove_edges(pairs)`
stops at the first missing pair with `eg.EdgeNotFound` and leaves earlier
removals in effect. Existing `except KeyError` handlers still catch it.

With a valid target, Dijkstra stops when its distance is final. Unsettled
vertices are omitted from mappings and marked with positive infinity in
native dense rows. A missing source in a batch gets an empty mapping or
a full row of NaNs. Dense results keep the input positions. A dictionary
omits labels such as lists and arrays that cannot be keys.
Dijkstra checks for finite nonnegative costs throughout the graph, even
when a target is supplied. Use Bellman–Ford for signed edges.

Both Python and C++ graphs use the `weight` attribute for `eg.eccentricity(G)`
and `eg.diameter(G)`. Missing weights default to one. A chain with costs
8, 6 and 2 has diameter 16. Set `weight=None` for its hop count of 3.
If `(1, 2)` is a vertex, `v=(1, 2)` selects that vertex and `v=[1, 2]`
selects two separate vertices.

`predecessor` returns all shortest-path parents, including ties. An absent
source gives an empty mapping, or an empty list when you also specify a
target. With `return_seen=True`, a missing or unreachable target has
distance `-1`. A zero cutoff only visits the source.

Workflows validate required sources before the first operation. For
example, `G.run("w1", source="missing")` raises `ValueError` before
PageRank if the label is absent. The same validation applies to
`eg.gpu.run` and to previews.

### Start with an edge table

For a Python sequence use `G = eg.DiGraph([("A", "B"), ("B", "C")])`.
A plain list or iterator does not need pandas. For an existing two-column
NumPy edge table call `G.add_edges_from(edges)` on an empty graph. With
a third cost column use `G.add_weighted_edges_from(edges, weight="cost")`.
Passing a NumPy array to the constructor means an adjacency matrix.

For a pandas table, keep integer IDs and fractional costs in separate
columns. The following example keeps IDs in their original type, even for
integers above 2 to the power of 53.

```python
import easygraph as eg
import pandas as pd

a = 2**55
edges = pd.DataFrame({
    "source": [a, a, a + 1], "target": [a + 1, a + 2, a + 2],
    "cost": [2.0, 8.0, 1.0],
})
G = eg.DiGraph(edges)
run = eg.gpu.run(G, "w1", source=a, weight="cost", cycles=1)
assert run.last("sssp")[a][a + 2] == 3.0
```

The constructor recognizes `source` and `target` and keeps other fields.
A square frame with matching row and column labels takes precedence as
an adjacency matrix. Use `eg.from_pandas_edgelist(edges, source="u",
target="v", edge_attr="cost", create_using=eg.DiGraph)` for custom
headings or to select the edge-table interpretation explicitly. Both
formats build ordinary, editable graphs.

### Run a sequence on an existing EasyGraph graph

`Graph`, `DiGraph`, `GraphC` and `DiGraphC` expose the same workflow as
`eg.gpu.run(G, ...)`. On an ordinary graph the default keeps the normal
EasyGraph return values and node labels. For NumPy arrays across graph
types, pass `output="array"`. A compact CSR graph's own `C.run(...)` defaults
to arrays. `eg.gpu.run(C, ...)` defaults to Python results.

```python
import easygraph as eg

G = eg.DiGraph()
G.add_weighted_edges_from([("a", "b", 2), ("b", "c", 1), ("a", "c", 8)])
preview = G.run("w1", source="a", cycles=1, dry_run=True)
result = G.run("w1", source="a", cycles=1)
assert result.last("bfs")["c"] == 1
assert result.last("sssp")["a"]["c"] == 3
```

Omitting `cycles` runs W1 twice. A list such as
`G.run([eg.bfs, "sssp"], source="a")` runs once by default. These calls
reuse the existing planner and respect an enclosing `eg.gpu.use(...)`.
For NetworkX graphs or several input graphs, use `eg.gpu.run(...)`.

If you choose the next source after seeing an answer, keep the same
graph and use one scope. Each call computes fresh distances. Compatible
GPU inputs can stay on the device until the scope closes.

```python
with eg.gpu.use():
    for start in ("a", "b"):
        walk = G.run([eg.bfs], source=start)
        print(start, walk.last("bfs")["c"], walk.steps[0].backend)
```

A Python graph alone does not guarantee GPU reuse. Check the
reported backend for each walk.

### Use a NetworkX graph directly

Already have a NetworkX `Graph` or `DiGraph`? Pass it straight to the
workflow. Use a node ID from that graph as the source.

```python
import easygraph as eg
import networkx as nx

g = nx.DiGraph()
g.add_weighted_edges_from([("A", "B", 2), ("B", "C", 1), ("A", "C", 8)])
r = eg.gpu.run(g, "w1", source="A", cycles=1)
assert r.last("bfs")["C"] == 1
assert r.last("sssp")["A"]["C"] == 3
print([(s.operation, s.backend, s.devices) for s in r.steps])
```

One call takes one private snapshot per distinct NetworkX graph. Repeated
steps share it, including weight edits in W2 and Q3. Your original graph
keeps its weights. A later call reads the latest source data. For reuse
across calls or persistent edits, convert once with `G = eg.from_networkx(g)`
and run on `G`. Updates to an EasyGraph graph apply to that graph.

This version retains weights during conversion. Use `weight=None` for
unweighted distances. `eg.from_networkx` and `eg.to_networkx` preserve
isolates, neighbor order, parallel edge keys and attributes. Node and edge
dictionaries are independent shallow copies. Objects inside them can still
be shared. GPU workflows accept simple graphs only.

## Choose cards

Use the three-node `G` from the first example. Compare a single-operation
recommendation with a preview of the whole sequence.

```python
print(eg.gpu.graph_profile(G))
plan = eg.gpu.recommend(G, "pagerank")
print(plan)
print(plan.candidates)
preview = G.run("w1", source="a", output="array", dry_run=True)
for step in preview.steps:
    print(step.operation, step.devices, step.memory_per_device, step.reason)
print(preview.retained_array_bytes)
```

The profile includes node and edge counts, degree distribution, maximum
degree centrality, a sampled lower bound on reachable distances and a
sample of sources crossing a balanced two-way split. The planner uses the
operator, source count, available memory, model capabilities, current
activity and interconnect. `recommend` runs no graph kernels. Its scores
are relative costs. See [how placement works](placement.md).

| Goal | Call |
| --- | --- |
| Let each step choose its own GPUs | `eg.gpu.run(G, "w1", source="a")` |
| Request a single GPU | `eg.gpu.run(G, "w1", source="a", count=1)` |
| Choose a feasible pair per operation | `eg.gpu.run(G, "w1", source="a", count=2)` |
| Specify logical IDs in order | `eg.gpu.run(G, "w1", source="a", devices=[1, 0])` |
| Apply a selection to ordinary graph functions | `with eg.gpu.use(devices=[0]): ...` |

Use either `count` or `devices`. A fixed count still considers load and
estimated memory. Explicit IDs bypass load-based ranking. Use only cards
allocated to you. These options select devices for the computation without
taking file locks. Some steps have fewer independent work items than
requested cards. Check `step.backend` and `step.devices` after execution.

A preview estimates one cycle and the retained array payload across all
cycles. It runs no graph operations and applies no weight changes.
For an offline preview, pass `snapshot` with `dry_run=True`. It accepts
an inventory, its `to_dict()` mapping or a JSON file containing that mapping.
Only compatible devices recorded as idle qualify, even with explicit IDs.

```python
snapshot = eg.gpu.read_snapshot(info.to_dict())
offline = G.run("w1", source="a", output="array", dry_run=True, snapshot=snapshot)
assert offline.offline
print(offline.devices, offline.retained_array_bytes)
```

Omit `snapshot` and `dry_run` to compute with current hardware. To measure
links or tune **one operation**, the following calls run real work on
eligible GPUs.

```python
links = eg.gpu.benchmark_links()
print(links)
best = eg.gpu.tune(G, "pagerank", repeats=3, warmup=2)
print(best)
print(eg.gpu.recommend(G, eg.pagerank))
```

`tune` tries one eligible set per requested width. Pass `counts=[1, 2]` to
limit the search. With `search="all"` it tests all feasible sets considered by
the planner, including every subset of the requested widths on hosts with
at most eight eligible devices. Set `output="array"` for NumPy or
`output="cupy"` for device results. Timings include the selected result
delivery. The planner keeps separate timings for the two. A source change, graph
mutation, change of parameters or hardware identity invalidates a prior
match. Measurements live in this Python process. Explicit measurement can be expensive for all-sources
centrality. Supply representative `sources`.

Use `eg.gpu.load_links("links.json")` to reuse measurements from
`eg.gpu.benchmark_links(include_host=True, save="links.json")`. The driver,
physical endpoints, route and CPU affinity must match. The default maximum
age is one day. Load, memory and device visibility are checked live.

## Run several operations

```python
r = eg.gpu.run(G, "w1", source="a")
print(r)
for step in r.steps:
    print(step.cycle, step.operation, step.devices, step.backend, step.elapsed_ms)
    print(step.placement, step.reason, step.solver, step.shared_with, step.retained_bytes)
print(r.last("sssp")["a"]["c"])    # 3
print(r.last("bfs")["c"])          # 1
print(r.cache)

sequence = [eg.bfs, (eg.pagerank, {"weight": None}), ("sssp", {"sources": ["a", "b"]})]
r = eg.gpu.run(G, sequence, source="a", cycles=3, keep="last")
cost = r.last(eg.multi_source_dijkstra)["a"]["c"]
print(cost)
assert cost == 3
```

Pass a function directly for a single operation, as in
`eg.gpu.run(G, eg.bfs, source="a")`. You can also mix EasyGraph functions
and short names in a sequence. Both forms use the same workflow options,
output formats and placement rules. See `eg.gpu.operators()` for supported
functions. The planner rejects arbitrary callbacks, including functions
with the same name from other packages.

Each `StepResult` reports a cycle and graph index starting at zero.
It can also explain placement, identify the solver or a shared traversal,
and report retained bytes. A missing measurement is `None`.
See [PageRank solver choices](placement.md) for convergence checks.

For a full double-precision reference, pass `rank_precision="fp64"` to
`eg.gpu.run` or `eg.gpu.use`. The default can reduce traffic during
earlier iterations of large PageRank solves. Results still use FP64.
Inspect `step.rank_sweeps`, `step.rank_float_steps`, `step.rank_delta_steps`,
`step.rank_staged_bytes` and `step.rank_saved_bytes` to see the work and
transfer sizes. The [precision guide](placement.md) explains when
each method applies.

Results follow the requested order. Each operation sees the same graph
until an explicit update. W1, W2 and W3 use two cycles by default. Q3 uses
one cycle per update batch. A custom list uses one. Choose `keep="all"`,
`"last"` (only the final step) or `"none"` to limit retained results. All steps still
execute and complete their result delivery.

| Preset | Input | One cycle |
| --- | --- | --- |
| `w1` | G | Unweighted PageRank, WCC, BFS, weighted SSSP. |
| `w2` | (G, H) | BFS on G, update G, SSSP on G, BFS on H, return to SSSP on G. |
| `w3` | (G, H, K) | Visit G, H, K, G, H, K. Each visit runs BFS then SSSP. |
| `q3` | G | Apply edge weights, then BFS, SSSP, WCC and weighted PageRank. |

W1 uses damping 0.85, a per-vertex stopping tolerance of `1e-6 / n` and up
to 200 iterations. For an undirected graph WCC means connected components.
Supply a common `source` or one label per graph using `graph_sources`.

```python
H, K = G.copy(), G.copy()
w2 = eg.gpu.run(
    (G, H), "w2", graph_sources=["a", "b"],
    updates=[[("a", "b", 4)], [("a", "b", 1)]],
)
assert w2.last("sssp")["a"]["c"] == 2
w3 = eg.gpu.run((G, H, K), "w3", source="a", beta=0.25)
assert w3.last("sssp", graph_index=1)["a"]["c"] == 3
```

For example, `eg.gpu.run(G, "q3", source="a", updates=[[("a", "b", 2)]])`
changes one edge before the four queries. See [state and reuse](state.md)
for the optional native PageRank start from the preceding cycle.

**W2 and Q3 change G in place.** Each batch sets finite, nonnegative weights on
existing edges. Supply one batch per cycle. Use a copy to preserve the
original graph. Inputs are checked before the first update. A later
execution error does not undo already applied changes. Other presets
leave the graph untouched. Avoid simultaneous writes while a request runs.

With automatic placement, W2 and W3 can run a path on one GPU while a
different GPU finishes a path on another graph. This applies to distinct
compact graphs of at least 65,536 vertices each with `output="array"` or
`output="cupy"`. The workflow submits every step in order, waits before
changing weights and returns only after all arrays are ready. For a synchronous
comparison use `fuse=False`. When overlap is enabled, look for
`pipelined_steps` and `peak_pending` in `run.cache`. Measure a whole
sequence with `run.elapsed_ms`. Individual step times can overlap.

A custom sequence can refer to any of the input graphs by position. Each
item is `(index, operator)` or `(index, operator, options)`. When the run
owns the GPU scope, it uses the known order to prioritize layouts with a
nearby next use. A custom sequence does not edit its graphs.

```python
batch = eg.gpu.run(
    (G, H),
    [(0, "bfs"), (1, "pr"), (0, "sssp"), (1, "bfs", {"source": "b"})],
    graph_sources=("a", "b"),
)
print(batch.last("bfs", graph_index=1)["c"])  # 1
```

### Share a shortest-path traversal

```python
both = eg.gpu.centralities(G, sources=["a", "b"], weight="weight")
print(both.last("bc"))          # one score per vertex in graph order
print(both.last("closeness"))   # one score per requested source, in input order
print(both.cache.get("shared_traversals", 0))
```

The equivalent sequence is a `bc` step immediately followed by a
`closeness` step on the same graph, weight column and ordered sources.
The CUDA and native CPU paths can derive reachability and distance sums
while computing Brandes dependencies. The first step accounts for the
shared work. The second returns its own vector. Set `fuse=False` to time
the two operations independently. The intermediate vector is scoped to
the pair. It is never reused after a graph change. Unsupported combinations
run independently. Use strictly positive weights for betweenness when
shortest-path multiplicity matters.

For an undirected simple graph `U`, `eg.gpu.brokers(U, k=32)` computes
effective size and constraint together, shortlists candidates, ranks them
by reachability-adjusted closeness and returns the winning source, BFS
distances and components. `eg.gpu.ego_metrics(U)` computes effective size,
efficiency, constraint and hierarchy in a single traversal per ego network.

To see which device handled each stage, pass `profile=True`. The four records
contain timing and placement without keeping intermediate output arrays.
A missing byte counter is reported as `None`.

```python
import easygraph as eg

U = eg.Graph()
U.add_edges_from([("a", "b"), ("b", "c"), ("c", "d"), ("a", "c")])
people = eg.gpu.brokers(U, k=32, profile=True)
print(people["source"], people["ranked"][:3])
for stage in people["profile"]:
    print(stage["operation"], stage["devices"], stage["elapsed_ms"])
```

## Build a compact graph from edges

Pass the source and destination columns directly. For a graph with labels
from zero to four, include the isolated last vertex with `num_nodes=5`.

```python
import easygraph as eg
import numpy as np

C = eg.gpu.from_coo([2, 0, 1], [3, 1, 2], [2, 0, 1], num_nodes=5)
paths = C.run(["bfs", "sssp"], source=0)
np.testing.assert_array_equal(paths.last("bfs"), [0, 1, 2, 3, -1])
np.testing.assert_array_equal(paths.last("sssp"), [[0, 0, 1, 3, np.inf]])
```

You can also pass a CPU `edge_index` of shape `(2, m)` or a square SciPy
COO matrix. A matrix supplies its shape and data column. The builder
sorts edges and owns the resulting arrays. Vertex IDs are zero-based
integer positions. Use an ordinary Graph or DiGraph for arbitrary labels.
For undirected graphs, supply each edge once and set `directed=False`.
A repeated edge raises by default, including reverse duplicates in an
undirected input. With `duplicates="last"` the last input occurrence
supplies the weight, including zero.

### Read an edge table and keep the original IDs

Use `eg.gpu.from_edgelist` for row data, including CSV and compressed
files. With `relabel=True`, signed integer IDs map to positions in sorted
order. With `relabel="text"`, names such as `"001"` and `"1"` stay distinct.

```python
import easygraph as eg

rows = [(-7, 42, 2), (42, 1000, 1), (-7, 1000, 7)]
roads, ids = eg.gpu.from_edgelist(rows, relabel=True)
assert ids.tolist() == [-7, 42, 1000]
paths = roads.run(["bfs", "sssp"], source=0)
assert paths.last("bfs").tolist() == [0, 1, 1]
assert paths.last("sssp").tolist() == [[0, 2, 3]]
```

### Reuse a graph across processes

`roads.save_npz("roads.npz", ids=ids)` writes a new graph archive.
Use `eg.gpu.from_npz("roads.npz", return_ids=True)` to recover the graph
and labels. See [edge tables and CSR files](analyze.md) for file formats,
weight changes, SciPy interoperability and processing results in order.

## Work with large CSR graphs

```python
import easygraph as eg
import numpy as np

C = eg.gpu.from_csr(
    [0, 2, 3, 3, 3],                  # one row per vertex, including isolates
    [1, 2, 2],                        # sorted targets
    np.array([2, 8, 1], dtype=np.uint8),
)
answer = C.run("w1", source=0, cycles=1)
np.testing.assert_array_equal(answer.last("bfs"), [0, 1, 1, -1])
assert answer.last("sssp")[0, 2] == 3
C.update_weights([(0, 1, 1)])
assert C.run(["dijkstra"], source=0).last("dijkstra")[2] == 2
```

You can inspect the same input without converting it to a mutable graph.

```python
print(C.degree_values())               # [2, 2, 2, 0], one total per vertex
print(C.in_degree(weight=None)[2])     # 2 incoming edges
print(C[0][1]["weight"])               # 1 after the edit
print(eg.average_clustering(C))
```

`degree_values()` counts arcs, with a loop contributing twice to the total.
`degree()`, `in_degree()`, `out_degree()` and the corresponding centrality
functions follow EasyGraph's default weight convention. Use
`degree(weight=None)` to count incident edges even when a cost column exists.
`adj` and directed `pred` provide read-only rows. Fetch a new row after
`update_weights`. Use `C.edges` as an iterator. Explicitly converting to
`eg.DiGraph(C)` or `eg.to_networkx(C)` creates an independent mutable graph.

### Query a CSR manifest

With the native extension installed, `eg.read_eggpu_csr("graph.json")`
loads an `eggpu-csr-v1` manifest into one immutable snapshot. Its labels
are integers from zero through `len(G) - 1`, including isolated nodes.

```python
from itertools import islice
import easygraph as eg

G = eg.read_eggpu_csr("graph.json")
if 0 in G:
    print(G.number_of_nodes(), G.number_of_edges(), G.has_edge(0, 1))
    print(list(islice(G.neighbors(0), 10)))
    run = G.run(["bfs", "sssp"], source=0, output="array")
    print(run.last("bfs")[:10])
```

Neighbor rows, degree values and kernels read the same owned columns even
if a file changes after loading. Each destination must occur once per row.
An undirected edge needs both orientations with matching costs. Store a
self-loop once. It counts twice toward degree. For directed graphs, the
first predecessor query builds a reverse index. The forward rows keep
their input order.

Sorted rows with implicit units or a nonnegative `weight` column can
share their storage with the compact workflow engine. Use
`G.degree_values()` for an array of degrees. Passing a stored key such
as `"cost"` selects weighted degrees. Accessing `G.edges` creates a full
Python edge list. Call `G.py()` to make a separate editable Python graph
when that representation fits in memory.

### Change costs from three arrays

Use `G.weight_updates(sources, targets, weights)` for a compact graph when
the data already comes in columns. Integer vertex positions stay exact
even with fractional costs. The returned NumPy batch owns its data.
Packing leaves the graph untouched. Pass the batch to `G.update_weights`
to apply it now, or include it in W2 or Q3.

```python
import easygraph as eg

roads = eg.gpu.from_csr([0, 2, 3, 3], [1, 2, 2], [2, 8, 1])
rush = roads.weight_updates([0, 0], [2, 2], [5.5, 1.25])
trip = roads.run("q3", source=0, updates=[[], rush], output="array")
distance = [s.value[0, 2] for s in trip.steps if s.operation == "sssp"]
assert distance == [3.0, 1.25]
```

The first cycle reads the original graph. The next assigns two costs
to the same direct edge, so the final cost is 1.25. On an undirected
graph the last assignment covers both directions. The updates remain
on the graph. Each update uses vertex positions. See the
[file guide](analyze.md) for converting original IDs to positions.

For a single pass over existing CSR arrays, call `eg.gpu.run_csr`.
To repeat a workflow or edit weights, construct a graph once with
`eg.gpu.from_csr` and keep requests inside `with eg.gpu.use():`.
An ordinary EasyGraph graph works directly with `eg.gpu.run`.
All three forms accept the same sequence, sources and device choices.

Inside the same scope, `G = eg.gpu.from_csr(row, col, cost, directed=False,
preload="sssp")` also prepares the shortest-path input. Set `preload=True`
for W1, or use any supported `eg.gpu.preload` sequence. Omit the argument
to construct the graph without starting CUDA.

When a large compact graph is a candidate for a connectivity check,
`eg.gpu.preload(G, "wcc")` can stage the first two neighbors per vertex.
Each query verifies connectivity again using real graph edges. If that
check fails, the session releases the sample after its last reader and
reads the full adjacency lists. Allow room for that fallback when sizing
the GPU budget. Preload never computes or caches component labels.

For an undirected graph with at least 8,388,608 stored arcs, a preloaded
import can check every reverse edge and cost on a private GPU copy. The
host validates the offsets, sorted targets, bounds and numerical domain
first. The check computes no algorithm results. Insufficient retention
space keeps the CPU symmetry check.
In either path a missing edge or unequal reverse cost raises before return.

```python
import easygraph as eg
import numpy as np

row = np.array([0, 2, 3, 3, 3], dtype=np.int32)
col = np.array([1, 2, 2], dtype=np.int32)
cost = np.array([2, 8, 1], dtype=np.uint8)

batch = eg.gpu.run_csr(row, col, "w1", weights=cost, source=0, cycles=1)
assert batch.last("sssp")[0, 2] == 3
for step in batch.steps:
    print(step.operation, step.devices, step.solver, step.elapsed_ms)
```

`verified_device_csr` means EasyGraph checked a private device copy.
For this route use contiguous native `int32` indices and optional `uint8`
costs. Sorted rows must contain unique targets. The default is directed.
For `directed=False`, supply matching reverse entries with equal costs.
An existing read-only NumPy memory map works too. Keep the input stable
until the call returns. Each step owns its answer. The temporary graph
is released at the end of the request, including when the result is kept.
`batch.cache["transient_csr_bytes"]` counts the temporary layout on this
route. Conversion scratch, intermediate iterates and host results are separate.
Other types and placements follow ordinary graph construction and dispatch.

### Read a graph from local files

Use `eg.gpu.run_csr` for one sequence or `eg.gpu.from_csr` for an editable
graph. Both calls use the same CSR conventions as the array interface. Each
file supplies one column. The example checks the answer again after closing
the input files and changing one edge.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import easygraph as eg
import numpy as np

with TemporaryDirectory() as folder:
    rows, targets, costs = [Path(folder) / name for name in ("r.npy", "t.npy", "w.npy")]
    np.save(rows, np.array([0, 2, 3, 3, 3], "i4"))
    np.save(targets, np.array([1, 2, 2], "i4"))
    np.save(costs, np.array([2, 8, 1], "u1"))
    graph = eg.gpu.from_csr(rows, targets, costs, file_format="npy")
    result = eg.gpu.run_csr(
        rows, targets, ["bfs", "sssp", "pr"],
        weights=costs, file_format="npy", source=0,
    )

assert result.last("bfs")[2] == 1
assert result.last("sssp")[0, 2] == 3
graph.update_weights([(0, 2, 1)])
assert graph.run("sssp", source=0).last("sssp")[0, 2] == 1
assert result.last("sssp")[0, 2] == 3
```

Use `file_format="npy"` for one numeric NumPy vector per file. Object
arrays, pickles and archives are rejected. For `file_format="raw"`, store
little-endian signed 32-bit offsets and targets and optional unsigned
8-bit costs, all without headers. Keep the files unchanged during the read.
Positions start at zero. A final repeated offset preserves an isolated
vertex. An explicit zero cost is a real edge.

For `run_csr`, leave device selection open to consider startup and link
costs. One shot can also use a pair selected by `count=2`. If two devices
are already allocated, `devices=[0, 1]` requests those IDs in order.
Use `dry_run=True` to inspect the plan. After execution, check
`step.solver` to see whether `paired_device_csr` ran. For supported paths,
PageRank and weak components, inspect `step.peer_payload_bytes` for copies
between GPUs and `step.staged_payload_bytes` for the combined size of
both legs through the host. Zero applies to that route only. `None`
means the corresponding counter is unavailable.
See [placement and exchange](placement.md) for eligibility and
the exact counting convention.

### Get hop counts and costs in one traversal

```python
import easygraph as eg

roads = eg.gpu.from_csr([0, 2, 3, 3, 3], [1, 2, 2])
walk = roads.run(["bfs", "sssp"], source=0)
print(walk.last("bfs").tolist())      # [0, 1, 1, -1]
print(walk.last("sssp")[0].tolist())  # [0.0, 1.0, 1.0, inf]
print(walk.steps[1].shared_with)      # bfs

roads.update_weights([(0, 2, 4)])
walk = roads.run(["bfs", "sssp"], source=0)
print(walk.last("bfs")[2], walk.last("sssp")[0, 2])  # 1 2.0
```

Every edge initially costs one. A full path query from the same source
can use the preceding BFS result. After the edit, the one-hop trip costs
four and the two-hop trip costs two. The next run computes both answers
separately. With `weight=None`, the path request ignores edge costs.

For compact graphs this applies to single-source `sssp`, `dijkstra` and
`bellman_ford` immediately after BFS. Native sequences support the BFS
and SSSP pair when both resolve to the same physical traversal. The
two public results stay independent. Callbacks receive them in order.
`shared_traversals` counts saved traversals. When overlapping paths supply
a second result, `pipelined_traversals` counts the physical traversals.
Measure the full call. Use `fuse=False` for independent, synchronous steps.

### Compiled layouts for repeated calls

In a fresh Python process, the CUDA extension can run a short sequence on one
card without importing CuPy. A compatible CuPy installation is still required
for device eligibility. This works with ordinary `Graph` and `DiGraph`
inputs too. For example, start with `result = eg.gpu.run(G, "w1", source=s)`
and inspect `[step.solver for step in result.steps]`. The value
`"compiled_csr"` means BFS, weak components, unweighted PageRank and
single-source paths shared one device allocation through the sequence.
The return type still follows `output`, and each step owns a distinct result.

You can also combine measures on the same graph. For example, this run
returns two centralities in node order and the core number of each node.

```python
import easygraph as eg

G = eg.Graph()
G.add_weighted_edges_from([("a", "b", 2), ("b", "c", 1), ("a", "c", 4)])
G.add_node("d")
report = eg.gpu.run(G, ["bc", "closeness", "kcore"], output="array")
print(dict(zip(G, report.last("kcore").tolist())))
print([step.solver or step.backend for step in report.steps])
print(report.cache.get("shared_traversals", 0))
```

The three triangle vertices have core number 2. The isolate has 0.
These centralities use unweighted paths. A matching closeness request
can consume distances from the preceding betweenness traversal.
Set `fuse=False` to measure the two independently. An independent
closeness computation may batch 32 sources per word. If the distance
limit is exceeded, the solver completes an unrestricted traversal.

Within the single-card limits below, selected-source closeness preserves
query order and repeated sources. Unweighted structural hole measures can
use the same compiled layout on a loop-free, simple undirected graph.
The optional index for high-degree neighbors uses at most 8 MiB of
temporary device memory. If it does not fit, the kernel scans the rows.

Up to 32,768 vertices, compiled kernels also cover unweighted all-source
centralities, strong components of directed graphs and minimum spanning
forests. Local clustering additionally requires a loop-free, simple
undirected graph with maximum degree 512 or less. Single-source
Bellman–Ford can share the shortest-path kernel for nonnegative byte
costs. Other inputs, including negative costs, use the usual dispatcher.

A tree returned as a Graph owns its attributes. Reading its edge list can
avoid building an adjacency dictionary until the first use of that dictionary.
Editing a weight through a returned edge updates the tree alone.

When building a graph in Python, use `G.add_weighted_edges_from(rows)` for
a ready sequence of triples. A stream can still call `G.add_edge(u, v, weight=w)`
one record at a time. Both interfaces update the graph's mutation generation.

For a compact graph, this path keeps one immutable host topology for
later runs. The two CSR directions and the hub index use at most 19 MiB.
Weights are read anew on upload. Copies and serialization omit the cached
topology. Ordinary graphs take a new snapshot per session to preserve
node labels, edge edits and isolated nodes. Eligible costs are exact
integers from 0 to 255. Compact graphs need a byte column for weighted
requests. Fractional costs use the normal dispatcher.

This path accepts at most 262,144 vertices and 2,097,152 stored arcs.
It requires a compatible binary, cooperative launch, no kernel timeout and
enough free memory. An existing CuPy import, an explicit cache budget,
multiple devices or an unsupported operation
keeps the usual route. Automatic placement still uses the standard
recommendation.

A prepared CSR just beyond those limits can also use a checked
device snapshot below 524,288 vertices and 8,388,608 stored arcs.
For an editable CSR at or above either threshold, a fresh request can
share a private copy across two to eight steps. For example, after
`G = eg.gpu.from_csr(row, col, cost)`, call
`run = G.run("w1", source=0)`. Cycles count toward the
eight-step limit. A single repeated operation does not enable this shortcut.

This path covers compatible combinations of BFS, SSSP, Dijkstra,
unweighted PageRank and weak components when every step selects the same
single card. It still checks free memory, device support and the input
format. Changes, result callbacks, shared traversal pairs, explicit memory
budgets or an existing CuPy import keep the usual dispatch. Use an enclosing
`eg.gpu.use()` scope for repeated requests and edits to the same large graph.
It can retain individual columns between calls. The one-pass `run_csr`
interface has its own input checks and can also use a private copy.

To check reuse, inspect each step on the compact graph `C` from the
[CSR example](#work-with-large-csr-graphs). The totals cover the steps
that reported these fields.

```python
run = C.run("w1", source=0)
for step in run.steps:
    print(step.operation, step.new_input_bytes, step.reused_input_bytes)
print(run.cache.get("transient_csr_bytes"), run.cache["bytes"])
```

A private layout counts row offsets, targets and any weight column it
contains once per replica. The first step reports that logical size as
`new_input_bytes`. Subsequent steps report the same size as
`reused_input_bytes`. Repeated uses can add up to more than the device
capacity. These counters exclude derived indices and scratch and do not
measure traffic or actual savings. Look at `transient_csr_bytes` for the
temporary allocation and `bytes` for the size of the retained cache.
A missing field or `None` means the path did not report a value. Zero is
a recorded value.

For cached CSR layouts (`verified_device_csr` and `paired_device_csr`),
these fields count the
input columns requested by the current call. A BFS can reuse the offsets
and endpoints of a weighted layout without reading its costs. Updating
costs in place still reuses storage. Check the change in
`eg.gpu.cache_info()["patch_bytes"]` for the update payload including
positions. The result totals retain earlier measurements if a later
step switches executors.

An enclosing `with eg.gpu.use(devices=[0]):` can reuse the same compiled
layout across ordinary calls and a later `eg.gpu.run`. For example, pair
`eg.single_source_dijkstra(G, source)` with `eg.bfs(G, source)`.
The cache keeps the original node labels. An edit invalidates the affected
weights or topology before the next call. A returned result is independent
of later edits. `eg.gpu.cache_info()` shows the active scope's usage.

For undirected CSR on the CPU, if the owned copy has all unit weights or
the exact minimum and maximum of a `uint8` column agree, the reverse-edge
check need not reread the costs. It still checks every reverse arc and
keeps the original column for queries and edits.

`from_csr` accepts a square SciPy CSR matrix or outgoing, zero-based CSR
arrays. It validates and owns a copy. Rows must be sorted and unique.
For contiguous native 32- and 64-bit indices, the optional C++ extension
can validate and copy directly into compact 32-bit storage. Pass the
original arrays. Casting first could hide an out-of-range endpoint.
The default is directed. For `directed=False`, store both directions of
each non-loop edge with identical weights. Updates then patch both entries
and each self-loop is stored once. The vertex and
arc counts must each be below 2³¹. Weights must be real, finite and
nonnegative. An explicit zero is a real zero-cost edge. A missing weight
column gives unit costs. A duplicate edge in an update batch takes its last
value. Topology is immutable. Create a new graph for structural changes.

`C.run` defaults to arrays. Regular graphs default to their public Python
return types. Request `output="array"` to avoid building Python objects
per vertex. All 16 registered operations have compact-input routes where
the graph kind applies. Use `eg.gpu.operators()` for the installed mapping.
Compact inputs have one optional column named `weight`. Array output
supports a `nodes` selection for the four structural-hole metrics and
`ego_metrics`. Other operations require full outputs without a `target`
or `nodes` filter.

| Operations | Array contract |
| --- | --- |
| `pr`, `kcore`, `lcc`, `bc` | One value per vertex in `tuple(G)` order. |
| `effective_size`, `efficiency`, `constraint`, `hierarchy` | One value per distinct vertex in `nodes`, in first-occurrence order. Omit `nodes` for all vertices in `tuple(G)` order. |
| `closeness` | One value per requested source, preserving repeats and order. |
| `wcc`, `scc` | Minimum vertex position in the corresponding component. SCC requires a directed graph. |
| `bfs`, `dijkstra` | One value per vertex. Unreachable values are `-1` and infinity respectively. |
| `sssp`, `bellman_ford` | One row per distinct source in first-occurrence order. Infinity marks unreachable vertices. |
| `mst` | Two vertex positions per forest edge. An undirected input is required. Tied weights may admit different valid forests. |
| `ego_metrics` | One row per distinct metric with the same vertex order as the individual scores. The default order is effective size, efficiency, constraint and hierarchy. |

### CPU execution on compact graphs

A compact graph works on a CPU with the same calls. The compiled host
extension can reuse an immutable layout across weak components, BFS,
shortest paths, PageRank and centrality. Each call returns its own scores.
For PageRank, the host samples destination IDs to choose between outgoing
rows and incoming rows. Rows with no positive strength redistribute mass
uniformly. A weight edit invalidates any layout that depends on the costs.

Tight tolerances on graphs with hubs can expose rounding error from
adding many small contributions. The CPU solver sums long rows in blocks.
It can reuse the block boundaries between calls. Each call has private
accumulators, including concurrent queries with different tolerances.

For a Python graph, `eg.pagerank(G, max_iter=20, tol=0)` returns the
last iterate. To require convergence, call
`easygraph.analysis.sparse_pagerank(G, max_iter=100, tol=1e-10)`. Its
tolerance is per vertex. It raises `PageRankNotConverged` if the budget
runs out. It reads the current rows on each call. Custom probability
distributions continue to use the SciPy implementation.

For example, `C.run([("sssp", {"sources": [3, 0]})]).last("sssp")` returns
one row for vertex 3 and one for vertex 0, in that order. On the compiled
host path, a worker can reuse its queue between rows. Repeating a source keeps its first position. A single source
still gives a two-dimensional result. The returned matrix occupies eight
bytes per vertex per distinct source, separate from the search workspace.

When there is only one distinct positive cost, the compact CPU solver
keeps zero-cost edges in the current layer and advances positive edges to
the next one. Each layer adds the original increment once. For multiple
positive costs, a circular queue accepts exact fractional ticks. Costs of
0.125 and 1.25 correspond to ticks 1 and 10. This needs a common power of
two up to 65,536 that maps every edge exactly to an integer from 0 through
255. Other inputs use the ordinary heap. Only the queue index uses ticks.
Returned distances remain in the original units.

Rows with one successor allow direct walks. For weak components, forward
runs ending in a cycle or linking back to an earlier run can inherit a
minimum ID in one pass. A jump beyond the current run triggers a complete
union-find pass. Dense, strictly ordered rows can skip already discovered
intervals. A gap in a row prevents that row from certifying an interval.

For unreachable vertices, SSSP returns `+inf` and BFS returns `-1`.
For irregular unit-cost graphs, a worker can use a byte per vertex for
the first 254 hops. Longer searches
resume from the pending rows with wider labels. On a symmetric graph, a wide
frontier can be cheaper to explore by looking for a parent of each unseen
vertex. The public result keeps the same order and precision.

For unweighted distances, the compiled CPU solver can share a BFS across
up to 32 sources. One bit per source records which searches reached a
vertex. A second mask holds discoveries for the next level. A search
sets its bit once per vertex, so it writes exactly the first distance.
Each source still has its own output row. This uses the shared traversal
idea from [Then et al.](https://www.vldb.org/pvldb/vol8/p449-then.pdf).

This optimization targets undirected inputs with 2,048 to 524,288
vertices, 3 to fewer than 24 stored arcs per vertex on average, and
little locality in sampled rows. It requires at least 12 sources per
planned worker. Smaller batches can still split independent rows
among threads. Weighted distances continue to use the cost solvers.

The usual threshold for parallel work is 4 MiB of estimated traffic.
On graphs meeting those structural conditions, unweighted queries with
at least eight sources use a 1 MiB threshold. Work stays serial inside
an OpenMP region. The default limit is four threads including the caller.
Set `EGGPU_HOST_PLAN_THREADS=1` for serial execution, or choose a value
up to eight. Hardware concurrency, the number of sources and a positive
`OMP_NUM_THREADS` can lower the limit. Helpers have a combined 64 MiB
frontier estimate, separate from the result and the caller's workspace.
The caller checks for interruptions between rows or batches and during
long shared traversals. All workers join before the call returns.

For compact graphs, the CPU solver can group eight destinations with
the same number of incoming contributions. It stores those contributions
side by side without padding. Individual rows that do not fill a group,
and rows with 48 or more contributions, keep the scalar reduction.
This draws on [sliced ELLPACK](https://doi.org/10.1137/130930352).
The layout preserves the vertex IDs and the order of additions within
each row. A short sample of the adjacency guides the choice. Graphs with
few edges or predictable row lengths often need no additional layout.
Weight edits invalidate the affected transition.

Large PageRank calls can split incoming rows across the same bounded
number of CPU workers. Each destination has one writer. Workers finish
all of their rows before the next iteration begins. The solver preserves
source order and high-degree summation boundaries. If a new reduction
order could change the stopping decision, it rechecks the residual in
the original order. Short runs of one or two iterations do not start
worker threads. The first query includes any transpose and packing cost.

Uniform initialization also provides a shortcut for unweighted graphs
with the same positive in-degree and out-degree at every vertex. The
solver checks every row length and destination count and then advances a
single coordinate. This shortcut is independent of the parallel path.
A graph with equal out-degrees alone does not qualify.

Each graph can retain up to 64 MiB of numeric data for this host layout,
including one normalized transition. This is separate from device memory
and excludes results and temporary arrays. Large inputs and installations
without the extension can use SciPy. Inspect each step's backend before
interpreting timings. Report the first request and repeated requests separately.
Copies have independent mutable weights and serialization drops derived layouts.

## Keep a result on the GPU

With `output="cupy"` a completed call returns owning CuPy arrays in the
same layouts as above. Use it for downstream GPU work. CUDA and a
supported placement for every step are required. Use `output="array"` for
a host array and CPU fallback. Placement can change across steps.
Inspect `step.value.device.id` before feeding the array into another library.

```python
if eg.gpu.info().available:
    graph = eg.gpu.from_csr([0, 2, 3, 3], [1, 2, 2], [2, 8, 1])
    run = graph.run("w1", source=0, cycles=1, output="cupy", keep="last")
    step = run.steps[-1]
    print(step.operation, step.output_path, step.value.device.id)
    assert float(step.value[0, 2]) == 3
```

For example, if PyTorch is installed with CUDA support, use
[`tensor = torch.from_dlpack(step.value)`](https://docs.pytorch.org/docs/stable/generated/torch.from_dlpack.html)
after `import torch`. Both objects now share the same storage. Writing
through one changes the other. Copy or clone first for independent data.
See the [CuPy interoperability guide](https://docs.cupy.dev/en/stable/user_guide/interoperability.html).

* `step.output_path == "device"` means EasyGraph kept the result on a GPU.
  Shards can require a copy to the first participating GPU. Some steps also
  use host scratch or staged transfers when peer access is unavailable.
* `"upload"` identifies a result assembled on the host and copied back,
  such as a forest requiring sequential edge order. This is useful for a
  uniform return type but adds transfer time.
* Retained outputs remain valid after the session ends. They consume
  additional device memory outside the graph cache. Use `keep="last"`
  when only the final answer is needed. A preview reports
  `device_results` and `retained_array_bytes`.

## Manage memory and reuse

```python
import easygraph as eg

C = eg.gpu.from_csr([0, 2, 3, 3], [1, 2, 2], [2, 8, 1])
with eg.gpu.use(cache_bytes=2 << 30, per_device_limit=1 << 30):
    first = C.run(["bfs", "sssp"], source=0)
    second = C.run(["bfs", "sssp"], source=0)
    assert first.last("sssp")[0, 2] == second.last("sssp")[0, 2] == 3
    print(eg.gpu.cache_info())
    print(eg.gpu.memory_report())
report = eg.gpu.memory_report(second)
print(report)
```

Repeated calls reuse topology, weights and derived views. No query answers
are memoized. Graph mutations invalidate the affected views. Compatible
sparse patches update only changed positions. A topology change invalidates
the dependent layouts. Read the following cache counters at request boundaries.

| Counter | Meaning |
| --- | --- |
| `bytes`, `device_bytes` | Unique physical allocations held by the cache, with shared slices counted once. |
| `prepared_bytes`, `reused_bytes` | Newly prepared device allocations and logical bytes served by cache hits. These differ from PCIe traffic. |
| `released_bytes`, `evictions` | Unique bytes released from the cache by eviction and number of views removed. |
| `weight_patches`, `patched_elements`, `patch_bytes` | Applied sparse device updates, entries and payload. |

`eg.gpu.memory_report()` inspects the current cooperative cache.
Pass a completed run for the whole scope at completion, which may include
earlier requests, or an open native session for its current allocations.
Each physical allocation counts once per device. Exclusive, shared and
catalog-only bytes add up to the total. Active bytes can overlap these
categories. A run without a snapshot has no device rows and `bytes=None`.
Use `report.to_dict()` for the underlying counts.

`cache_bytes=0` disables retention. The total and per-device ceilings apply
after a request completes. Live scratch space, returned arrays, driver memory
and unused blocks held by a CUDA allocator have separate lifetimes. For
standalone W2/W3 the default `beta=0.25` sets a per-card limit between the
largest graph input and the sum of the distinct inputs. An outer `use()`
scope can retain data across calls. With no explicit ceiling the usual
compact limit is a quarter of the reported free bytes per compatible GPU.
A missing reading uses a 256 MiB allowance. Storage is acquired on demand.

One fresh sequence can benefit from a larger limit on an idle card or a
card with an active local context and at most one compute process. This
applies to a single compact graph with repeated unweighted PageRank and
at least one WCC or path step. Estimate storage for both CSR directions,
metadata and any path costs. If this exceeds the usual limit, bound the
target by 60% of free bytes plus reusable idle CuPy blocks, 75% of actual
free bytes and the configured allocator limit. Only retention can count
idle blocks. Admission still uses current free memory. An explicit budget
or a caller-managed cache takes precedence.

The default `retention="demand"` ranks legal removal
groups by recent demand and physical space released. `retention="adaptive"`
also estimates the cost of preparing each layout again and favors shared
forward indices. `retention="lru"` evicts the least recently used idle view.
`retention="planned"` uses the order of a known workload. Cache settings
do not cap the full process. Large host results from the CuPy BFS, SSSP,
PageRank and component paths can go directly into page-locked NumPy
arrays. The shared output allocator limits
its live payloads to 512 MiB and can fall back to pageable memory. A slice
can keep its entire backing array alive. Temporary staging buffers and
CuPy's allocator have independent lifetimes.

When pinning is unavailable, cooperative transfers on supported Linux
builds can prepare private pages for contiguous numeric results up to
1 GiB. This starts at 32 MiB per array, or 16 MiB when a multi-step
`output="array", keep="all"` call retains the results. The arrays remain
writable and slices keep their storage alive after the graph closes.
No additional pages are pinned.

Large uploads interleave immutable columns on the caller's CUDA streams,
using up to 32 MiB of pinned staging per transfer pipeline. On compatible
x86-64 builds with AVX-512F and little-endian Arm64 builds with NEON, the
loader samples 64 runs of 256 values from a contiguous int32 column of at
least 64 MiB. If more than 8,192 adjacent pairs in the sample differ by
exactly +1, it sends a bitmap and nonzero gaps in blocks of 32. A second layout
handles columns of at least 512 MiB when at least two thirds of the gaps
fit into 16 bits after subtracting one. It sends every low half and only
the nonzero high halves. Each block starts with an absolute value. The GPU
restores every bit, including across row boundaries and signed wraparound.
A partial block or an expanding slot uses raw values.

Up to six workers fill eight 4 MiB slots, or sixteen 2 MiB slots if a
column uses split halves. Each receiving GPU reuses one slot of scratch
space, with a raw fallback if the allocation fails or the host encoder is
unavailable. The encoding preserves graph storage, element widths, operator
inputs and the cache counters.

## PyTorch hypergraphs

See [CPU and CUDA hypergraphs](hypergraphs.md) for grouped message passing, implicit HGNN smoothing, gradients and the storage cost of projections.

## Native sessions

Use a separate Linux build with `EASYGRAPH_ENABLE_GPU=TRUE`, CMake 3.23
or newer, a C++ compiler, pybind11 and a CUDA toolkit with cuSPARSE.
Choose `CMAKE_CUDA_ARCHITECTURES` for the target GPUs. Adding CuPy to
the CPU wheel leaves its compiled extension CPU-only.

`eg.gpu.run(G, "w1", source="a", backend="native")` uses one device group
for the sequence. Choose `partition="work"` to balance vertices plus arcs
instead of vertex counts alone. Explicit native execution requires CUDA.

For a graph already in Python, skip intermediate files. The
[native input and state guide](state.md) explains weights, topology-only
requests, read leases, per-device budgets and the verification script.

```python
import easygraph as eg

G = eg.DiGraph()
G.add_weighted_edges_from([("a", "b", 2), ("b", "c", 1), ("a", "c", 8)])
snapshot = eg.gpu.prepare(G, weight="weight", devices=(0,))
with eg.gpu.Session.native({"G": snapshot}, devices=(0,)) as session:
    query = session.query("G", "sssp", {"source": snapshot.index("a")})
    assert snapshot.as_dict(query.values)["c"] == 3
    print(eg.gpu.memory_report(session))
```

### Exact byte storage for partition files

Use `G.write_partitions(path, weight_storage="uint8")` on a weighted
`CSRGraph` with nonnegative integer costs through 255. The same option
works for `write_partitioned_graph` and `write_partitioned_csr`. The default
is `"float64"`. Each byte replaces one eight-byte weight. Vertex maps,
edges, host arrays and device arithmetic keep their existing types. The
writer rejects fractions, negative zero and out-of-range costs before
creating the directory. When updating a byte file, a cost that needs
binary64 promotes just the affected column in the new snapshot.

```python
import easygraph as eg
from tempfile import TemporaryDirectory
from pathlib import Path

g = eg.gpu.from_csr([0, 2, 3, 3], [1, 2, 2], [0, 8, 3])
with TemporaryDirectory() as directory:
    path = g.write_partitions(Path(directory) / "network", weight_storage="uint8")
    with eg.gpu.Session.native_static({"net": path}) as session:
        answer = session.query("net", "sssp", {"source": 0})
        assert answer.values.tolist() == [0., 0., 3.]
```

For compact inputs, `C.write_partitions` writes the existing partitioned
manifest and checksums directly. Each destination directory must be new.
Use the same outgoing topology for BFS and weak components on one or
more devices. This skips storing a second copy of a directed graph with
reverse edges. A prepared symmetric graph also works with `"wcc"` and no
extra parameters.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
import easygraph as eg

C = eg.gpu.from_csr([0, 2, 3, 3], [1, 2, 2], [2, 8, 1])
with TemporaryDirectory() as tmp:
    root = Path(tmp)
    paths = {
        kind: C.write_partitions(root / kind, devices=(0,), projection=kind)
        for kind in ("stored", "topology")
    }
    with eg.gpu.Session.native_static(paths, devices=(0,)) as session:
        print(session.query("stored", "sssp", {"source": 0}).values)
        print(session.query("topology", "bfs", {"source": 0}).values)
        print(session.query("topology", "wcc", {"projection": "weak"}).values)
```

`Session.native_static` defaults to verified integer weights in [0, 255]
and a strict uint32 distance bound. Use `sssp_encoding="f64"` for general
FP64 weights. `Session.native` supports versioned updates and read leases.
D-Maintain can patch changed weights or copy a column when a reader
still needs the old version. With per-device `budgets` or `beta`,
the default A-Retain policy (`closure`) accounts for shared allocations
when choosing which idle state to release. See [state and reuse](state.md).

`Session.arena` uses one GPU for mutable graph data and requires an
explicit `budget_bytes` for its backing allocation. `Session.create`
selects a backend by input format, devices and update model. Use
`eg.gpu.plan_session` to inspect that choice before opening a session.

## Benchmark and verify

Warm up with the same graph, source and solver settings before comparing
repeated runs. Check the answers and each step's backend and devices.
Measure the full sequence with `run.elapsed_ms` since steps can overlap.
Report startup separately. For larger checks, see the
[implementation and verification guide](verification.md).
