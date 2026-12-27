from heapq import heappop
from heapq import heappush
from itertools import count
from math import isnan
from operator import itemgetter
from sys import modules as _modules

from easygraph.utils.decorators import *
from easygraph.utils.gpu_runtime import *


__all__ = [
    "minimum_spanning_edges",
    "maximum_spanning_edges",
    "minimum_spanning_tree",
    "maximum_spanning_tree",
]


@hybrid("cpp_boruvka_mst_edges")
def boruvka_mst_edges(G, minimum=True, weight="weight", data=True, ignore_nan=False):
    """Iterate over edges of a Borůvka's algorithm min/max spanning tree.

    Parameters
    ----------
    G : EasyGraph Graph
        The edges of `G` must have distinct weights,
        otherwise the edges may not form a tree.

    minimum : bool (default: True)
        Find the minimum (True) or maximum (False) spanning tree.

    weight : string (default: 'weight')
        The name of the edge attribute holding the edge weights.

    data : bool (default: True)
        Flag for whether to yield edge attribute dicts.
        If True, yield edges `(u, v, d)`, where `d` is the attribute dict.
        If False, yield edges `(u, v)`.

    ignore_nan : bool (default: False)
        If a NaN is found as an edge weight normally an exception is raised.
        If `ignore_nan is True` then that edge is ignored instead.

    """
    forest = UnionFind(G)
    edges = _weighted_edges(G, weight, minimum, ignore_nan)
    remaining = len(G) - 1
    while True:
        best = {}
        crossing = []
        for edge in edges:
            cost, u, v, attrs = edge
            left, right = forest[u], forest[v]
            if left is right:
                continue
            # Only edges crossing this cut can still be useful next round.
            crossing.append(edge)
            for root in (left, right):
                if root not in best or cost < best[root][0]:
                    best[root] = edge
        if not best:
            return
        edges = crossing
        for _, u, v, attrs in best.values():
            if forest._merge(u, v):
                remaining -= 1
                yield (u, v, attrs) if data else (u, v)
                if remaining == 0:
                    return


def _mst_cost(u, v, attrs, weight, sign, ignore_nan):
    cost = 1 if weight is None else attrs.get(weight, 1)
    if type(cost) not in (int, float):
        # Negating a fixed-width minimum can wrap. Keep the original edge data.
        numpy = _modules.get("numpy")
        if numpy is not None and (
            isinstance(cost, numpy.integer)
            or (
                isinstance(cost, numpy.ndarray)
                and cost.ndim == 0
                and cost.dtype.kind in "iu"
            )
        ):
            cost = int(cost)
    if type(cost) is not int and isnan(cost):
        if ignore_nan:
            return None
        raise ValueError(f"NaN found as an edge weight. Edge {(u, v, attrs)}")
    return cost * sign


def _weighted_edges(G, weight, minimum, ignore_nan):
    sign = 1 if minimum else -1
    for u, v, attrs in G.edges:
        cost = _mst_cost(u, v, attrs, weight, sign, ignore_nan)
        if u != v and cost is not None:
            yield cost, u, v, attrs


@hybrid("cpp_kruskal_mst_edges")
def kruskal_mst_edges(G, minimum=True, weight="weight", data=True, ignore_nan=False):
    """Iterate over edges of a Kruskal's algorithm min/max spanning tree.

    Parameters
    ----------
    G : EasyGraph Graph
        The graph holding the tree of interest.

    minimum : bool (default: True)
        Find the minimum (True) or maximum (False) spanning tree.

    weight : string (default: 'weight')
        The name of the edge attribute holding the edge weights.

    data : bool (default: True)
        Flag for whether to yield edge attribute dicts.
        If True, yield edges `(u, v, d)`, where `d` is the attribute dict.
        If False, yield edges `(u, v)`.

    ignore_nan : bool (default: False)
        If a NaN is found as an edge weight normally an exception is raised.
        If `ignore_nan is True` then that edge is ignored instead.

    """
    forest = UnionFind(G)
    remaining = len(G) - 1
    edges = _weighted_edges(G, weight, minimum, ignore_nan)
    for _, u, v, attrs in sorted(edges, key=itemgetter(0)):
        if forest._merge(u, v):
            yield (u, v, attrs) if data else (u, v)
            remaining -= 1
            if remaining == 0:
                break


@hybrid("cpp_prim_mst_edges")
def prim_mst_edges(G, minimum=True, weight="weight", data=True, ignore_nan=False):
    """Iterate over edges of Prim's algorithm min/max spanning tree.

    Parameters
    ----------
    G : EasyGraph Graph
        The graph holding the tree of interest.

    minimum : bool (default: True)
        Find the minimum (True) or maximum (False) spanning tree.

    weight : string (default: 'weight')
        The name of the edge attribute holding the edge weights.

    data : bool (default: True)
        Flag for whether to yield edge attribute dicts.
        If True, yield edges `(u, v, d)`, where `d` is the attribute dict.
        If False, yield edges `(u, v)`.

    ignore_nan : bool (default: False)
        If a NaN is found as an edge weight normally an exception is raised.
        If `ignore_nan is True` then that edge is ignored instead.

    """
    push = heappush
    pop = heappop

    nodes = set(G)
    c = count()
    sign = 1 if minimum else -1
    adjacency = G.adj
    frontier = []

    def extend(u):
        for v, attrs in adjacency[u].items():
            if u != v and v not in nodes:
                continue
            cost = _mst_cost(u, v, attrs, weight, sign, ignore_nan)
            if u != v and cost is not None:
                push(frontier, (cost, next(c), u, v, attrs))

    while nodes:
        extend(nodes.pop())
        while frontier and nodes:
            _, _, u, v, attrs = pop(frontier)
            if v not in nodes:
                continue
            nodes.remove(v)
            yield (u, v, attrs) if data else (u, v)
            extend(v)


ALGORITHMS = {
    "boruvka": boruvka_mst_edges,
    "borůvka": boruvka_mst_edges,
    "kruskal": kruskal_mst_edges,
    "prim": prim_mst_edges,
}


@not_implemented_for("multigraph")
@only_implemented_for_UnDirected_graph
def minimum_spanning_edges(
    G, algorithm="kruskal", weight="weight", data=True, ignore_nan=False
):
    """Generate edges in a minimum spanning forest of an undirected
    weighted graph.

    A minimum spanning tree is a subgraph of the graph (a tree)
    with the minimum sum of edge weights.  A spanning forest is a
    union of the spanning trees for each connected component of the graph.

    Parameters
    ----------
    G : undirected Graph
       An undirected graph. If `G` is connected, then the algorithm finds a
       spanning tree. Otherwise, a spanning forest is found.

    algorithm : string
       The algorithm to use when finding a minimum spanning tree. Valid
       choices are 'kruskal', 'prim', or 'boruvka'. The default is 'kruskal'.

    weight : string
       Edge data key to use for weight (default 'weight').

    data : bool, optional
       If True yield the edge data along with the edge.

    ignore_nan : bool (default: False)
        If a NaN is found as an edge weight normally an exception is raised.
        If `ignore_nan is True` then that edge is ignored instead.

    Returns
    -------
    edges : iterator
       An iterator over edges in a maximum spanning tree of `G`.
       Edges connecting nodes `u` and `v` are represented as tuples:
       `(u, v, k, d)` or `(u, v, k)` or `(u, v, d)` or `(u, v)`

    Examples
    --------
    >>> from easygraph.functions.basic import mst

    Find minimum spanning edges by Kruskal's algorithm

    >>> G.add_edge(0, 3, weight=2)
    >>> mst = mst.minimum_spanning_edges(G, algorithm="kruskal", data=False)
    >>> edgelist = list(mst)
    >>> sorted(sorted(e) for e in edgelist)
    [[0, 1], [1, 2], [2, 3]]

    Find minimum spanning edges by Prim's algorithm

    >>> G.add_edge(0, 3, weight=2)
    >>> mst = mst.minimum_spanning_edges(G, algorithm="prim", data=False)
    >>> edgelist = list(mst)
    >>> sorted(sorted(e) for e in edgelist)
    [[0, 1], [1, 2], [2, 3]]

    Notes
    -----
    For Borůvka's algorithm, each edge must have a weight attribute, and
    each edge weight must be distinct.

    For the other algorithms, if the graph edges do not have a weight
    attribute a default weight of 1 will be used.

    Modified code from David Eppstein, April 2006
    http://www.ics.uci.edu/~eppstein/PADS/

    """
    try:
        algo = ALGORITHMS[algorithm]
    except KeyError as e:
        msg = f"{algorithm} is not a valid choice for an algorithm."
        raise ValueError(msg) from e

    return algo(G, minimum=True, weight=weight, data=data, ignore_nan=ignore_nan)


@not_implemented_for("multigraph")
@only_implemented_for_UnDirected_graph
def maximum_spanning_edges(
    G, algorithm="kruskal", weight="weight", data=True, ignore_nan=False
):
    """Generate edges in a maximum spanning forest of an undirected
    weighted graph.

    A maximum spanning tree is a subgraph of the graph (a tree)
    with the maximum possible sum of edge weights.  A spanning forest is a
    union of the spanning trees for each connected component of the graph.

    Parameters
    ----------
    G : undirected Graph
       An undirected graph. If `G` is connected, then the algorithm finds a
       spanning tree. Otherwise, a spanning forest is found.

    algorithm : string
       The algorithm to use when finding a maximum spanning tree. Valid
       choices are 'kruskal', 'prim', or 'boruvka'. The default is 'kruskal'.

    weight : string
       Edge data key to use for weight (default 'weight').

    data : bool, optional
       If True yield the edge data along with the edge.

    ignore_nan : bool (default: False)
        If a NaN is found as an edge weight normally an exception is raised.
        If `ignore_nan is True` then that edge is ignored instead.

    Returns
    -------
    edges : iterator
       An iterator over edges in a maximum spanning tree of `G`.
       Edges connecting nodes `u` and `v` are represented as tuples:
       `(u, v, k, d)` or `(u, v, k)` or `(u, v, d)` or `(u, v)`

    Examples
    --------
    >>> from easygraph.functions.path import mst

    Find maximum spanning edges by Kruskal's algorithm

    >>> G.add_edge(0, 3, weight=2)
    >>> mst = mst.maximum_spanning_edges(G, algorithm="kruskal", data=False)
    >>> edgelist = list(mst)
    >>> sorted(sorted(e) for e in edgelist)
    [[0, 1], [0, 3], [1, 2]]

    Find maximum spanning edges by Prim's algorithm

    >>> G.add_edge(0, 3, weight=2)  # assign weight 2 to edge 0-3
    >>> mst = mst.maximum_spanning_edges(G, algorithm="prim", data=False)
    >>> edgelist = list(mst)
    >>> sorted(sorted(e) for e in edgelist)
    [[0, 1], [0, 3], [2, 3]]

    Notes
    -----
    For Borůvka's algorithm, each edge must have a weight attribute, and
    each edge weight must be distinct.

    For the other algorithms, if the graph edges do not have a weight
    attribute a default weight of 1 will be used.

    Modified code from David Eppstein, April 2006
    http://www.ics.uci.edu/~eppstein/PADS/
    """
    try:
        algo = ALGORITHMS[algorithm]
    except KeyError as e:
        msg = f"{algorithm} is not a valid choice for an algorithm."
        raise ValueError(msg) from e

    return algo(G, minimum=False, weight=weight, data=data, ignore_nan=ignore_nan)


@not_implemented_for("multigraph")
def minimum_spanning_tree(G, weight="weight", algorithm="kruskal", ignore_nan=False):
    """Returns a minimum spanning tree or forest on an undirected graph `G`.

    Parameters
    ----------
    G : undirected graph
        An undirected graph. If `G` is connected, then the algorithm finds a
        spanning tree. Otherwise, a spanning forest is found.

    weight : str
       Data key to use for edge weights.

    algorithm : string
       The algorithm to use when finding a minimum spanning tree. Valid
       choices are 'kruskal', 'prim', or 'boruvka'. The default is
       'kruskal'.

    ignore_nan : bool (default: False)
        If a NaN is found as an edge weight normally an exception is raised.
        If `ignore_nan is True` then that edge is ignored instead.

    Returns
    -------
    G : EasyGraph Graph
       A minimum spanning tree or forest.

    Examples
    --------
    >>> G.add_edge(0, 3, weight=2)
    >>> T = eg.minimum_spanning_tree(G)
    >>> sorted(T.edges(data=True))
    [(0, 1, {}), (1, 2, {}), (2, 3, {})]


    Notes
    -----
    For Borůvka's algorithm, each edge must have a weight attribute, and
    each edge weight must be distinct.

    For the other algorithms, if the graph edges do not have a weight
    attribute a default weight of 1 will be used.

    Isolated nodes with self-loops are in the tree as edgeless isolated nodes.

    """
    if algorithm == "kruskal" and not ignore_nan and not G.is_directed():
        gpu_tree = _minimum_spanning_tree_gpu_runtime_dispatch(G, weight=weight)
        if gpu_tree is not None:
            return gpu_tree

    edges = minimum_spanning_edges(
        G, algorithm, weight, data=True, ignore_nan=ignore_nan
    )
    return _spanning_tree(G, edges)


@not_implemented_for("multigraph")
def maximum_spanning_tree(G, weight="weight", algorithm="kruskal", ignore_nan=False):
    """Returns a maximum spanning tree or forest on an undirected graph `G`.

    Parameters
    ----------
    G : undirected graph
        An undirected graph. If `G` is connected, then the algorithm finds a
        spanning tree. Otherwise, a spanning forest is found.

    weight : str
       Data key to use for edge weights.

    algorithm : string
       The algorithm to use when finding a maximum spanning tree. Valid
       choices are 'kruskal', 'prim', or 'boruvka'. The default is
       'kruskal'.

    ignore_nan : bool (default: False)
        If a NaN is found as an edge weight normally an exception is raised.
        If `ignore_nan is True` then that edge is ignored instead.


    Returns
    -------
    G : EasyGraph Graph
       A maximum spanning tree or forest.


    Examples
    --------
    >>> G.add_edge(0, 3, weight=2)
    >>> T = eg.maximum_spanning_tree(G)
    >>> sorted(T.edges(data=True))
    [(0, 1, {}), (0, 3, {'weight': 2}), (1, 2, {})]


    Notes
    -----
    For Borůvka's algorithm, each edge must have a weight attribute, and
    each edge weight must be distinct.

    For the other algorithms, if the graph edges do not have a weight
    attribute a default weight of 1 will be used.

    There may be more than one tree with the same minimum or maximum weight.
    See :mod:`easygraph.tree.recognition` for more detailed definitions.

    Isolated nodes with self-loops are in the tree as edgeless isolated nodes.

    """
    edges = maximum_spanning_edges(
        G, algorithm, weight, data=True, ignore_nan=ignore_nan
    )
    return _spanning_tree(G, edges)


def _spanning_tree(G, edges):
    tree = G.__class__()
    if hasattr(G, "_copy_edge_attr_factory_to"):
        G._copy_edge_attr_factory_to(tree)
    tree.add_nodes_from(G.nodes)
    _copy_tree_attributes(tree, G)
    tree.add_edges_from(edges)
    return tree


def _copy_tree_attributes(tree, G, *, empty_attrs=None):
    tree.graph.update(G.graph)
    # Graph mapping hooks may edit nodes. Check the live mappings afterwards,
    # and preserve truth testing and dict.update for every nontrivial case.
    source = G.nodes
    if empty_attrs is not None and empty_attrs(source):
        return
    nodes = None
    for node, attrs in source.items():
        if attrs:
            if nodes is None:
                nodes = tree.nodes
            nodes[node].update(attrs)


def edge_boundary(G, nbunch1, nbunch2=None, data=False, default=None):
    """Returns the edge boundary of `nbunch1`.

    The *edge boundary* of a set *S* with respect to a set *T* is the
    set of edges (*u*, *v*) such that *u* is in *S* and *v* is in *T*.
    If *T* is not specified, it is assumed to be the set of all nodes
    not in *S*.

    Parameters
    ----------
    G : EasyGraph graph

    nbunch1 : iterable
        Iterable of nodes in the graph representing the set of nodes
        whose edge boundary will be returned. (This is the set *S* from
        the definition above.)

    nbunch2 : iterable
        Iterable of nodes representing the target (or "exterior") set of
        nodes. (This is the set *T* from the definition above.) If not
        specified, this is assumed to be the set of all nodes in `G`
        not in `nbunch1`.

    data : bool or object
        This parameter has the same meaning as in
        :meth:`MultiGraph.edges`.

    default : object
        This parameter has the same meaning as in
        :meth:`MultiGraph.edges`.

    Returns
    -------
    iterator
        An iterator over the edges in the boundary of `nbunch1` with
        respect to `nbunch2`. If `keys`, `data`, or `default`
        are specified and `G` is a multigraph, then edges are returned
        with keys and/or data, as in :meth:`MultiGraph.edges`.

    Notes
    -----
    Any element of `nbunch` that is not in the graph `G` will be
    ignored.

    `nbunch1` and `nbunch2` are usually meant to be disjoint, but in
    the interest of speed and generality, that is not required here.

    """
    source = set(nbunch1)
    target = None if nbunch2 is None else set(nbunch2)
    for u, v, attrs in G.edges:
        if u in source and (v not in source if target is None else v in target):
            a, b = u, v
        elif (
            not G.is_directed()
            and v in source
            and (u not in source if target is None else u in target)
        ):
            a, b = v, u
        else:
            continue
        if data is False:
            yield a, b
        else:
            yield a, b, attrs if data is True else attrs.get(data, default)


"""
Union-find data structure.
"""


class UnionFind:
    """Union-find data structure.

    Each unionFind instance X maintains a family of disjoint sets of
    hashable objects, supporting the following two methods:

    - X[item] returns a name for the set containing the given item.
      Each set is named by an arbitrarily-chosen one of its members; as
      long as the set remains unchanged it will keep the same name. If
      the item is not yet part of a set in X, a new singleton set is
      created for it.

    - X.union(item1, item2, ...) merges the sets containing each item
      into a single larger set.  If any item is not yet part of a set
      in X, it is added to X as one of the members of the merged set.

      Union-find data structure. Based on Josiah Carlson's code,
      http://aspn.activestate.com/ASPN/Cookbook/Python/Recipe/215912
      with significant additional changes by D. Eppstein.
      http://www.ics.uci.edu/~eppstein/PADS/UnionFind.py

    """

    def __init__(self, elements=None):
        """Create a new empty union-find structure.

        If *elements* is an iterable, this structure will be initialized
        with the discrete partition on the given set of elements.

        """
        if elements is None:
            elements = ()
        self.parents = {}
        self.weights = {}
        for x in elements:
            self.weights[x] = 1
            self.parents[x] = x

    def __getitem__(self, object):
        """Find and return the name of the set containing the object."""

        # check for previously unknown object
        if object not in self.parents:
            self.parents[object] = object
            self.weights[object] = 1
            return object

        parents = self.parents
        root = object
        while parents[root] is not root:
            root = parents[root]
        while parents[object] is not root:
            parent = parents[object]
            parents[object] = root
            object = parent
        return root

    def _merge(self, u, v):
        """Join two components by size and report whether they were disjoint."""
        left, right = self[u], self[v]
        if left is right:
            return False
        if self.weights[left] < self.weights[right]:
            left, right = right, left
        self.parents[right] = left
        self.weights[left] += self.weights[right]
        return True

    def __iter__(self):
        """Iterate through all items ever found or unioned by this structure."""
        return iter(self.parents)

    def to_sets(self):
        """Iterates over the sets stored in this structure.

        For example::

            >>> partition = UnionFind("xyz")
            >>> sorted(map(sorted, partition.to_sets()))
            [['x'], ['y'], ['z']]
            >>> partition.union("x", "y")
            >>> sorted(map(sorted, partition.to_sets()))
            [['x', 'y'], ['z']]

        """
        # Ensure fully pruned paths

        def groups(parents: dict):
            sets = {}
            for v, k in parents.items():
                if k not in sets:
                    sets[k] = set()
                sets[k].add(v)
            return sets

        for x in self.parents.keys():
            _ = self[x]  # Evaluated for side-effect only

        yield from groups(self.parents).values()

    def union(self, *objects):
        """Find the sets containing the objects and merge them all."""
        # Find the heaviest root according to its weight.
        roots = iter(
            sorted(
                {self[x] for x in objects}, key=self.weights.__getitem__, reverse=True
            )
        )
        try:
            root = next(roots)
        except StopIteration:
            return

        for r in roots:
            self.weights[root] += self.weights[r]
            self.parents[r] = root


def _populate_mst_tree_fast(T, G, edges, weight="weight", *, edge_data=False):
    """Populate an EasyGraph MST result without per-edge public API overhead."""
    try:
        # The undirected bulk layout does not maintain DiGraph._pred. Its
        # existing public-add fallback maintains both directed indices.
        if T.is_directed():
            return False
        node_index = getattr(T, "_node_index", None)
        inner_factory = T.adjlist_inner_dict_factory
        node_factory = T.node_attr_dict_factory
        new_edge_attrs = T._new_edge_attr_dict
        clear_cache = T._clear_cache
    except Exception:
        return False

    try:
        # MST results generally keep the original vertex set. Building the
        # node/adjacency dictionaries in bulk avoids two membership tests per
        # returned tree edge, which dominates large-graph E2E time after the
        # CUDA kernel has finished.
        nodes = list(G.nodes)
        T._adj = {n: inner_factory() for n in nodes}
        T._node = {n: node_factory() for n in nodes}
        if node_index is not None:
            T._node_index = {n: i for i, n in enumerate(nodes)}
        T._id = len(nodes)
        adj = T._adj
        if not getattr(G, "_eggpu_bulk_csr", False):
            _copy_tree_attributes(T, G)

        for u, v, value in edges:
            datadict = new_edge_attrs(value if edge_data else {weight: value})
            adj[u][v] = datadict
            adj[v][u] = datadict

        clear_cache()
        return True
    except Exception:
        # Retrying a selected forest would replay user mapping callbacks.
        if edge_data:
            raise
        return False


def _minimum_spanning_tree_gpu_runtime_dispatch(G, weight="weight"):
    if not gpu_runtime_enabled():
        return None

    try:
        from easygraph.classes.graph import Graph
        from easygraph.utils import gpu_eggpu_backend as eggpu_backend

        if not eggpu_backend.eggpu_backend_enabled():
            return None
        if (
            isinstance(G, Graph)
            and not G.is_directed()
            and (type(G).edges is not Graph.edges or type(G).adj is not Graph.adj)
        ):
            return None
        tree = eggpu_backend.minimum_spanning_tree(G, weight=weight)
        if tree is None:
            edges = eggpu_backend.minimum_spanning_tree_edges(G, weight=weight)
    except Exception:
        if gpu_strict_errors():
            raise
        return None

    # GPU selection supplies endpoints and numeric costs. On a regular
    # graph, take the complete attributes from the original edges.
    original = isinstance(G, Graph) and not getattr(G, "_eggpu_bulk_csr", False)
    labels = None
    if tree is not None:
        if not original or not isinstance(tree, Graph):
            return tree
        # Native row IDs follow the backend's node order. Reading tree.edges
        # would build another adjacency and an attribute mapping per edge.
        edges = tree.cache.get("_lazy_edges")
        arrays = tree.cache.get("_lazy_edge_arrays")
        if edges is None and arrays is not None:
            src, dst, costs, _ = arrays
            if not len(src) == len(dst) == len(costs):
                raise ValueError("Inconsistent forest array lengths")
            labels = tree.index2node
        elif edges is None:
            edges = tree.edges
        del tree
    T = G.__class__()
    if hasattr(G, "_copy_edge_attr_factory_to"):
        G._copy_edge_attr_factory_to(T)
    if original:
        adj = G.adj

        def selected():
            if labels is None:
                for u, v, _ in edges:
                    yield u, v, adj[u][v]
                return
            for i, j in zip(src, dst):
                try:
                    u, v = labels[int(i)], labels[int(j)]
                except (KeyError, IndexError):
                    raise ValueError("Invalid forest endpoint") from None
                yield u, v, adj[u][v]

        if not _populate_mst_tree_fast(T, G, selected(), edge_data=True):
            return _spanning_tree(G, selected())
    elif not _populate_mst_tree_fast(T, G, edges, weight=weight):
        if edges:
            T.add_weighted_edges_from(edges, weight=weight)
        if len(T) < len(G):
            T.add_nodes_from(node for node in G.nodes if node not in T)
    return T
