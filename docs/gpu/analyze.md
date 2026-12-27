# Analyze an edge table or a CSR graph in Python

The direct road from −7 to 1000 costs 7. Going via 42 costs 3. Use
`eg.gpu.from_edgelist` to keep the original IDs while running both
path queries on a compact graph. The examples work on a CPU. See the
[compute guide](README.md) for optional CUDA support.

## Read a table and check a route

The example reads CSV from memory. For a local file, replace `roads`
in the call to `from_edgelist` with `"roads.csv"` or `"roads.csv.gz"`.
With `relabel=True`, the graph uses zero-based positions in the sorted
array of original IDs. Use these positions as sources and result indices.

```python
from io import StringIO
import easygraph as eg

roads = StringIO("""source,target,weight
-7,42,2
42,1000,1
-7,1000,7
8,9,4
""")
G, ids = eg.gpu.from_edgelist(roads, relabel=True)
assert ids.tolist() == [-7, 8, 9, 42, 1000]
start, end = 0, 4
assert ids[start] == -7 and ids[end] == 1000

plan = G.run("w1", source=start, cycles=1, dry_run=True)
print(plan.devices, plan.retained_array_bytes)
run = G.run("w1", source=start, cycles=1)
assert run.last("bfs")[end] == 1
assert run.last("sssp")[0, end] == 3
assert run.last("wcc").tolist() == [0, 1, 1, 0, 0]
for step in run.steps:
    print(step.operation, step.backend, step.devices)
```

W1 runs unweighted PageRank, weakly connected components (WCC),
breadth-first search (BFS) and single-source shortest paths (SSSP).
The preview estimates placement and memory without running the operations.
Read the actual backend and devices from the completed steps.

`G.run` on this compact graph returns NumPy arrays by default. BFS has
one entry per vertex. SSSP has a row per distinct source, even for just
one source. Vertices 8 and 9 form a separate component, so BFS reports
`-1` and SSSP reports positive infinity for both. Component labels are
the smallest positions in their components. Use `ids[run.last("wcc")]`
to get the original representative IDs.

### Edge table formats

- Supply pairs or weighted triples with the same number of fields on
  every row. Omitted weights cost one. Weights must be finite and
  nonnegative. A zero-cost edge still counts as one hop.
- Inputs can be row iterators, NumPy arrays of shape `(m, 2)` or `(m, 3)`,
  file objects or paths. Files accept commas or whitespace, an optional
  `source,target` or `source,target,weight` header and `#` comments.
  Set `delimiter="|"` for a custom file separator.
- Edges are directed by default. For `directed=False`, supply each edge
  once. Repeated edges raise an error, including opposite orientations
  in undirected input. Use `duplicates="last"` to keep the last weight.
- With the default `relabel=False`, the return value is just the graph.
  IDs start at zero and gaps represent isolated vertices. Pass `num_nodes`
  for trailing isolates or large gaps. Both relabeling modes include
  only endpoints in the input and exclude `num_nodes`.

## Names and leading zeros

Use `relabel="text"` to distinguish `"001"` from `"1"`. It returns a tuple
of strings sorted by Unicode code point. In a UTF-8 CSV file, quote
names containing commas or starting with `#`. Spaces in CSV names matter.
Use one record per line and whole lines for comments.

```python
from io import StringIO
import easygraph as eg

stops = StringIO('''source,target,weight
001,1,2
1,"上海,站",1.5
001,"上海,站",7
''')
S, names = eg.gpu.from_edgelist(stops, relabel="text")
assert names == ("001", "1", "上海,站")
i, j = names.index("001"), names.index("上海,站")
trip = S.run(["bfs", "sssp"], source=i)
assert trip.last("bfs")[j] == 1
assert trip.last("sssp")[0, j] == 3.5
```

## Reuse a graph across processes

To repeat queries in one process, keep the graph and call `S.run` again.
To reuse it in another process, explicitly save the graph to a **new**
`.npz` path. Include `ids=names` to retain the original labels.

```python
S.save_npz("stops.npz", ids=names)
H, labels = eg.gpu.from_npz("stops.npz", return_ids=True)
assert labels == names
result = H.run("sssp", source=labels.index("001"))
assert result.last("sssp")[0, labels.index("上海,站")] == 3.5
```

The archive stores the topology, direction, current weights and vertex
order. Later edits affect only the in-memory graph. SciPy can read the
compressed sparse row (CSR) matrix with `scipy.sparse.load_npz`. Saving
it again through SciPy drops EasyGraph's labels and direction metadata.

`eg.gpu.from_npz` also accepts plain SciPy CSR archives with `format`,
`shape`, `indptr`, `indices` and `data`. Supply a square matrix with
sorted, unique column positions per row and finite, nonnegative costs.
A stored zero is an edge. A missing entry means there is no edge.
Plain archives use row positions as IDs and default to directed edges.
Pass `directed=False` to verify matching reverse arcs and costs. For
EasyGraph archives, a conflicting direction raises an error.

## Run several versions or graphs

Use the road graph `G` and its positions `start` and `end` from the first
example. Q3 applies one batch of weight changes per cycle, then runs BFS,
SSSP, WCC and weighted PageRank. An empty first batch measures the original
graph. The next batch lowers the cost of the direct road to 1.

```python
costs, hops = [], []

def collect(step):
    if step.operation == "sssp":
        costs.append(float(step.value[0, end]))
    elif step.operation == "bfs":
        hops.append(int(step.value[end]))

changes = [[], [(start, end, 1)]]
versions = G.run("q3", source=start, updates=changes, on_step=collect, keep="none")
assert costs == [3, 1] and hops == [1, 1]
assert all(step.value is None for step in versions.steps)
assert G.run("sssp", source=start).last("sssp")[0, end] == 1
assert run.last("sssp")[0, end] == 3
```

`on_step` receives each completed `StepResult` in order, with its value.
Here the callback keeps just the requested distances. With `keep="none"`,
the returned steps retain their metadata. Callback time counts toward
`versions.elapsed_ms`.

Updates use `(source_position, target_position, new_weight)` for existing
edges. The last assignment wins, including both directions of an
undirected edge. Changes persist on `G`. Earlier answers stay independent.
For two or three graphs, see the [W2 and W3 examples](README.md#run-several-operations).
Use `graph_sources` with the positions from each graph's own ID mapping.
