# EasyGraph 1.7 compatibility

Use `eg.cycle_ratio_centrality(G)` and `eg.pagerank(G)` for ordinary graphs.
The older `eg.functions.centrality.cycle_ratio_centrality` path and its four
helpers also resolve regardless of import order. These calls work without
PyTorch. With PyTorch installed, the historical wildcard export binds
`eg.centrality` and `eg.functions.centrality` to the hypergraph module.
The ordinary centrality module also resolves the historical hypergraph
functions before that export. For a stable module path, import PageRank
with `from easygraph.functions.centrality import pagerank` and hypergraph
functions from `easygraph.functions.hypergraph.centrality`.

## Changes since 1.6.3

| Input | Behavior |
| --- | --- |
| Missing source in a direct single-source BFS, Dijkstra, Bellman–Ford or predecessor call | One `UserWarning` and `{}`. Check whether the input is a string or a number. |
| Missing node in `connected_component_of_node` | One warning and an empty set. |
| Missing source hyperedge in `s_eccentricity` | One warning and NaN. |
| Empty directed or undirected graph in `average_clustering`, or zero total edge weight in `modularity` | One warning and NaN. Use `math.isnan` to check it. |
| Empty graph or single node in `greedy_modularity_communities` | An empty list or one singleton community. The caller continues. |
| Node 0 in the directed cycle 0 → 1 → 2 → 0 | Ego betweenness is 1.0 because the only shortest path from 2 to 1 passes through 0. |
| Negative cycle in `Floyd` | `ValueError` because repeated trips around the cycle make the distance unbounded below. |

Direct graph queries distinguish `101` from `"101"`. An isolated source is a
valid node with distance zero to itself. A workflow such as `G.run("w1")`
validates its parameters before starting and rejects a missing source.

## Graph input

Use hashable labels other than `None`. In Python `Graph` and `DiGraph`, a single
invalid `None` label raises `AssertionError`. The `*_from` batch methods and
native graph classes raise `ValueError` for this label. A rejected `None`
endpoint leaves neither a new node nor a half-edge. A batch keeps its valid
prefix. An unhashable target still raises `TypeError` and can leave the first
endpoint in a Python graph. The older Python `add_edges` method reports a
bad record and continues with subsequent records.

### Neighbor order in Python Graph and DiGraph

Use `G[u]` and `G.adj[u]` to read neighbors. You can edit edge attributes
in place with `G[u][v]["weight"] = 2`. Directly inserting, deleting
or reordering neighbor keys bypasses graph change tracking. CPU and GPU
queries can then disagree on the order of equal-distance vertices, even
when every distance stays the same.

To reinsert an existing edge while keeping its attribute values, use
`data = dict(G[u][v])`, then `G.remove_edge(u, v)` and
`G.add_edges_from([(u, v, data)])`. This also reinserts the reverse
entry in an undirected graph or the predecessor entry in a directed
graph. If you already reordered a single row without changing the edges
or their attributes, use `G.copy()` once and query the copy.

## Native sessions and benchmark adapters

* Within one session, a graph ID and generation identify one manifest. Two
  names can refer to the same manifest. Give distinct graphs separate IDs.
  Use `session.commit_weights` to create a new version and keep the parent
  available. A conflicting manifest raises `ValueError` before worker startup.
* Ordinary queries keep the three positional arguments. A query with a
  logical version forwards it to the backend. A topology shared by BFS calls
  can still serve multiple distinct weight versions. Adapters that receive a
  version must preserve it. The session never retries a rejected call by
  discarding the version.
* Directed BFS and weak components can send topology alone. Accept `None`
  for an unused weight column. A subsequent weighted shortest-path query
  still needs the correct weights. Weak ego traversal chooses vertices
  using both directions and keeps the original arcs in the induced graph.
* A CPU-only build stays CPU-only after a device mask is lifted. An allocation
  report can include shared bytes from an ownership snapshot even with tracing
  off. Missing ownership information leaves the shared count unknown.
* A legacy unordered device group is sorted before comparing candidates.
  Explicit tuples retain their order. For standalone WCC validation, keep
  `scripts/gpu/icde_checks.py` and `reference_answers.py` in the same folder.

## CPU checks

Run `python -m pytest -q tests/gpu/test_legacy_calls.py tests/gpu/test_legacy_imports.py tests/gpu/test_graph_input_validation.py`
from a source checkout. The native host preparation check requires a built
extension. These tests use host-side workers and do not measure CUDA performance.
