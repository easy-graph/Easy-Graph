import weakref as _weakref

from typing import Dict
from typing import List

import easygraph as easygraph
import easygraph.convert as convert

from easygraph.classes.graph import _EDITED_ATTRIBUTES
from easygraph.classes.graph import Graph
from easygraph.classes.graph import _CacheAwareEdgeAttrDict
from easygraph.classes.graph import _degree_weight
from easygraph.classes.graph import _link_edge
from easygraph.classes.graph import _missing_neighbors
from easygraph.utils.exception import EasyGraphError
from easygraph.utils.exception import EdgeNotFound


class DiGraph(Graph):
    """
    Base class for directed graphs.

        Nodes are allowed for any hashable Python objects, including int, string, dict, etc.
        Edges are stored as Python dict type, with optional key/value attributes.

    Parameters
    ----------
    graph_attr : keywords arguments, optional (default : None)
        Attributes to add to graph as key=value pairs.

    See Also
    --------
    Graph

    Examples
    --------
    Create an empty directed graph with no nodes and edges.

    >>> G = eg.DiGraph()

    Create a deep copy graph *G2* from existing Graph *G1*.

    >>> G2 = G1.copy()

    Create an graph with attributes.

    >>> G = eg.DiGraph(name='Karate Club', date='2020.08.21')

    **Attributes:**

    Returns the adjacency matrix of the graph.

    >>> G.adj

    Returns all the nodes with their attributes.

    >>> G.nodes

    Returns all the edges with their attributes.

    >>> G.edges

    """

    gnn_data_dict_factory = dict
    graph_attr_dict_factory = dict
    node_dict_factory = dict
    node_attr_dict_factory = dict
    adjlist_outer_dict_factory = dict
    adjlist_inner_dict_factory = dict
    edge_attr_dict_factory = dict
    node_index_dict = dict

    def __init__(self, incoming_graph_data=None, **graph_attr):
        self.graph = self.graph_attr_dict_factory()
        self._ndata = self.gnn_data_dict_factory()
        self._node = self.node_dict_factory()
        self._adj = self.adjlist_outer_dict_factory()
        self._pred = self.adjlist_outer_dict_factory()
        self._node_index = self.node_index_dict()
        self._id = 0
        self.cflag = 0
        self.cache = {}
        self._mutation_generation = 0
        self.device = "cpu"
        if incoming_graph_data is not None:
            convert.to_easygraph_graph(incoming_graph_data, create_using=self)
        self.graph.update(graph_attr)

    def __getitem__(self, node):
        # return list(self._adj[node].keys())
        return self._adj[node]

    @property
    def ndata(self):
        return self._ndata

    @property
    def pred(self):
        """
        Return the pred of each node
        """
        return self._pred

    @property
    def adj(self):
        """
        Return the adjacency matrix
        """
        return self._adj

    @property
    def nodes(self):
        """
        return [node for node in self._node]
        """
        return self._node

    @property
    def edges(self):
        """
        Return an edge list
        """
        if type(self) is DiGraph:
            entries = self._native_edges()
            if entries is not None:
                return entries
        return [(u, v, data) for u, row in self._adj.items() for v, data in row.items()]

    def _iter_adjacency_edges(self):
        for u, row in self._adj.items():
            for v, data in row.items():
                yield u, v, data

    @property
    def name(self):
        """String identifier of the graph.

        This graph attribute appears in the attribute dict G.graph
        keyed by the string `"name"`. as well as an attribute (technically
        a property) `G.name`. This is entirely user controlled.
        """
        return self.graph.get("name", "")

    @name.setter
    def name(self, s):
        """
        Set graph name

        Parameters
        ----------
        s : name
        """
        self.graph["name"] = s

    def out_degree(self, weight="weight"):
        """Returns the weighted out degree of each node.

        Parameters
        ----------
        weight : string, optional (default : 'weight')
            Weight key of the original weighted graph.

        Returns
        -------
        out_degree : dict
            Each node's (key) weighted out degree (value).

        Notes
        -----
        If the graph is not weighted, all the weights will be regarded as 1.

        See Also
        --------
        in_degree
        degree

        Examples
        --------

        >>> G.out_degree(weight='weight')

        """
        if type(self) is DiGraph:
            if weight is None:
                return {u: len(row) for u, row in self._adj.items()}
            result = self._native_degree(weight, incoming=False)
            if result is not None:
                return result
        degree = dict()
        edges = self._iter_adjacency_edges() if type(self) is DiGraph else self.edges
        for u, v, d in edges:
            cost = _degree_weight(d, weight)
            degree[u] = degree[u] + cost if u in degree else cost

        # For isolated nodes
        for node in self.nodes:
            if node not in degree:
                degree[node] = 0

        return degree

    def in_degree(self, weight="weight"):
        """Returns the weighted in degree of each node.

        Parameters
        ----------
        weight : string, optional (default : 'weight')
            Weight key of the original weighted graph.

        Returns
        -------
        in_degree : dict
            Each node's (key) weighted in degree (value).

        Notes
        -----
        If the graph is not weighted, all the weights will be regarded as 1.

        See Also
        --------
        out_degree
        degree

        Examples
        --------

        >>> G.in_degree(weight='weight')

        """
        if type(self) is DiGraph:
            if weight is None:
                return {u: len(row) for u, row in self._pred.items()}
            result = self._native_degree(weight, outgoing=False)
            if result is not None:
                return result
        degree = dict()
        edges = self._iter_adjacency_edges() if type(self) is DiGraph else self.edges
        for u, v, d in edges:
            cost = _degree_weight(d, weight)
            degree[v] = degree[v] + cost if v in degree else cost

        # For isolated nodes
        for node in self.nodes:
            if node not in degree:
                degree[node] = 0

        return degree

    def degree(self, weight="weight"):
        """Returns the weighted degree of each node, i.e. sum of out/in degree.

        Parameters
        ----------
        weight : string, optional (default : 'weight')
            Weight key of the original weighted graph.

        Returns
        -------
        degree : dict
            Each node's (key) weighted in degree (value).
            For directed graph, it returns the sum of out degree and in degree.

        Notes
        -----
        If the graph is not weighted, all the weights will be regarded as 1.

        See also
        --------
        out_degree
        in_degree

        Examples
        --------

        >>> G.degree()
        >>> G.degree(weight='weight')

        or you can customize the weight key

        >>> G.degree(weight='weight_1')

        """
        if type(self) is DiGraph:
            if weight is None:
                return {
                    u: len(row) + len(self._pred[u]) for u, row in self._adj.items()
                }
            result = self._native_degree(weight)
            if result is not None:
                return result
            incoming, outgoing = {}, {}
            # The predecessor dict can have a different insertion order.
            # Accumulate in edge order so floating-point sums stay unchanged.
            for u, row in self._adj.items():
                for v, data in row.items():
                    cost = _degree_weight(data, weight)
                    if u in outgoing:
                        outgoing[u] = outgoing[u] + cost
                    else:
                        outgoing[u] = cost
                    if v in incoming:
                        incoming[v] = incoming[v] + cost
                    else:
                        incoming[v] = cost
            return {u: outgoing.get(u, 0) + incoming.get(u, 0) for u in self._node}
        degree = dict()
        outdegree = self.out_degree(weight=weight)
        indegree = self.in_degree(weight=weight)
        all_nodes = set(outdegree.keys()) | set(indegree.keys())
        for u in all_nodes:
            degree[u] = outdegree[u] + indegree[u]
        return degree

    def size(self, weight=None):
        """Returns the number of edges or total of all edge weights.

        Parameters
        -----------
        weight : String or None, optional
            The weight key. If None, it will calculate the number of
            edges, instead of total of all edge weights.

        Returns
        -------
        size : int or float, optional (default: None)
            The number of edges or total of all edge weights.

        Examples
        --------

        Returns the number of edges in G:

        >>> G.size()

        Returns the total of all edge weights in G:

        >>> G.size(weight='weight')

        """
        if weight is None and type(self) is DiGraph:
            return sum(map(len, self._adj.values()))
        s = sum(d for v, d in self.out_degree(weight=weight).items())
        return int(s) if weight is None else s

    def number_of_edges(self, u=None, v=None):
        """Returns the number of edges between two nodes.

        Parameters
        ----------
        u, v : nodes, optional (default=all edges)
            If u and v are specified, return the number of edges between
            u and v. Otherwise return the total number of all edges.

        Returns
        -------
        nedges : int
            The number of edges in the graph.  If nodes `u` and `v` are
            specified return the number of edges between those nodes. If
            the graph is directed, this only returns the number of edges
            from `u` to `v`. A missing endpoint gives zero.

        See Also
        --------
        size

        Examples
        --------
        For undirected graphs, this method counts the total number of
        edges in the graph:

        >>> G = eg.path_graph(4)
        >>> G.number_of_edges()
        3

        If you specify two nodes, this counts the total number of edges
        joining the two nodes:

        >>> G.number_of_edges(0, 1)
        1

        For directed graphs, this method can count the total number of
        directed edges from `u` to `v`:

        >>> G = eg.DiGraph()
        >>> G.add_edge(0, 1)
        >>> G.add_edge(1, 0)
        >>> G.number_of_edges(0, 1)
        1

        """
        if u is None and v is None:
            return int(self.size())
        return int(self.has_edge(u, v))

    def neighbors(self, node):
        """Returns an iterator of a node's neighbors (successors).

        Parameters
        ----------
        node : Hashable
            The target node.

        Returns
        -------
        neighbors : iterator
            An iterator of a node's neighbors (successors).

        Examples
        --------
        >>> G = eg.Graph()
        >>> G.add_edges([(1,2), (2,3), (2,4)])
        >>> for neighbor in G.neighbors(node=2):
        ...     print(neighbor)

        """
        # successors
        try:
            return iter(self._adj[node])
        except (KeyError, TypeError):
            return _missing_neighbors(node)

    successors = neighbors

    def predecessors(self, node):
        """Returns an iterator of a node's neighbors (predecessors).

        Parameters
        ----------
        node : Hashable
            The target node.

        Returns
        -------
        neighbors : iterator
            An iterator of a node's neighbors (predecessors).

        Examples
        --------
        >>> G = eg.Graph()
        >>> G.add_edges([(1,2), (2,3), (2,4)])
        >>> for predecessor in G.predecessors(node=2):
        ...     print(predecessor)

        """
        # predecessors
        try:
            return iter(self._pred[node])
        except (KeyError, TypeError):
            return _missing_neighbors(node)

    def all_neighbors(self, node):
        """Returns an iterator of a node's neighbors, including both successors and predecessors.

        Parameters
        ----------
        node : Hashable
            The target node.

        Returns
        -------
        neighbors : iterator
            An iterator of a node's neighbors, including both successors and predecessors.

        Examples
        --------
        >>> G = eg.Graph()
        >>> G.add_edges([(1,2), (2,3), (2,4)])
        >>> for neighbor in G.all_neighbors(node=2):
        ...     print(neighbor)

        """
        # union of successors and predecessors
        try:
            neighbors = list(self._adj[node])
            neighbors.extend(self._pred[node])
            return iter(neighbors)
        except (KeyError, TypeError):
            return _missing_neighbors(node)

    def add_node(self, node_for_adding, **node_attr):
        """Add one node

        Add one node, type of which is any hashable Python object, such as int, string, dict, or even Graph itself.
        You can add with node attributes using Python dict type.

        Parameters
        ----------
        node_for_adding : any hashable Python object
            Nodes for adding.

        node_attr : keywords arguments, optional
            The node attributes.
            You can customize them with different key-value pairs.

        See Also
        --------
        add_nodes

        Examples
        --------
        >>> G.add_node('a')
        >>> G.add_node('hello world')
        >>> G.add_node('Jack', age=10)

        >>> G.add_node('Jack', **{
        ...     'age': 10,
        ...     'gender': 'M'
        ... })

        """
        try:
            self._add_one_node(node_for_adding, node_attr)
        finally:
            self._clear_cache()

    def add_nodes(self, nodes_for_adding: list, nodes_attr: List[Dict] = []):
        """Add nodes with a list of nodes.

        Parameters
        ----------
        nodes_for_adding : list

        nodes_attr : list of dict
            The corresponding attribute for each of *nodes_for_adding*.

        See Also
        --------
        add_node

        Examples
        --------
        Add nodes with a list of nodes.
        You can add with node attributes using a list of Python dict type,
        each of which is the attribute of each node, respectively.

        >>> G.add_nodes([1, 2, 'a', 'b'])
        >>> G.add_nodes(range(1, 200))

        >>> G.add_nodes(['Jack', 'Tom', 'Lily'], nodes_attr=[
        ...     {
        ...         'age': 10,
        ...         'gender': 'M'
        ...     },
        ...     {
        ...         'age': 11,
        ...         'gender': 'M'
        ...     },
        ...     {
        ...         'age': 10,
        ...         'gender': 'F'
        ...     }
        ... ])

        """
        self._add_node_batch(nodes_for_adding, nodes_attr)

    def add_nodes_from(self, nodes_for_adding, **attr):
        """Add multiple nodes.

        Parameters
        ----------
        nodes_for_adding : iterable container
            A container of nodes (list, dict, set, etc.).
            OR
            A container of (node, attribute dict) tuples.
            Node attributes are updated using the attribute dict.
        attr : keyword arguments, optional (default= no attributes)
            Update attributes for all nodes in nodes.
            Node attributes specified in nodes as a tuple take
            precedence over attributes specified via keyword arguments.

        See Also
        --------
        add_node

        Examples
        --------
        >>> G = eg.Graph()  # or DiGraph, MultiGraph, MultiDiGraph, etc
        >>> G.add_nodes_from("Hello")
        >>> K3 = eg.Graph([(0, 1), (1, 2), (2, 0)])
        >>> G.add_nodes_from(K3)
        >>> sorted(G.nodes(), key=str)
        [0, 1, 2, 'H', 'e', 'l', 'o']

        Use keywords to update specific node attributes for every node.

        >>> G.add_nodes_from([1, 2], size=10)
        >>> G.add_nodes_from([3, 4], weight=0.4)

        Use (node, attrdict) tuples to update attributes for specific nodes.

        >>> G.add_nodes_from([(1, dict(size=11)), (2, {"color": "blue"})])
        >>> G.nodes[1]["size"]
        11
        >>> H = eg.Graph()
        >>> H.add_nodes_from(G.nodes(data=True))
        >>> H.nodes[1]["size"]
        11

        """
        self._insert_nodes(nodes_for_adding, attr, directed=True)

    def _add_one_node(self, one_node_for_adding, node_attr: dict = {}):
        node = one_node_for_adding
        if node is None:
            raise AssertionError("Nodes can not be None.")
        if node not in self._node:
            attr_dict = self._add_node_rows(node, self._adj, self._pred)
            self._node_index[node] = self._id
            self._id += 1
            attr_dict.update(node_attr)
        else:  # If already exists, there is no complain and still updating the node attribute
            self._node[node].update(node_attr)

    def add_edge(self, u_of_edge, v_of_edge, **edge_attr):
        """Add a directed edge.

        Parameters
        ----------
        u_of_edge : object
            The start end of this edge

        v_of_edge : object
            The destination end of this edge

        edge_attr : keywords arguments, optional
            The attribute of the edge.

        Notes
        -----
        Nodes of this edge will be automatically added to the graph, if they do not exist.

        See Also
        --------
        add_edges

        Examples
        --------

        >>> G.add_edge(1,2)
        >>> G.add_edge('Jack', 'Tom', weight=10)

        Add edge with attributes, edge weight, for example,

        >>> G.add_edge(1, 2, **{
        ...     'weight': 20
        ... })

        """
        change = None
        try:
            change = self._add_one_edge(u_of_edge, v_of_edge, edge_attr)
        finally:
            if change is not _EDITED_ATTRIBUTES:
                self._clear_cache()

    def add_weighted_edge(self, u_of_edge, v_of_edge, weight):
        """Add a weighted edge

        Parameters
        ----------
        u_of_edge : start node

        v_of_edge : end node

        weight : weight value

        Examples
        --------
        Add a weighted edge

        >>> G.add_weighted_edge( 1 , 3 , 1.0)

        """
        change = None
        try:
            change = self._add_one_edge(
                u_of_edge, v_of_edge, edge_attr={"weight": weight}
            )
        finally:
            if change is not _EDITED_ATTRIBUTES:
                self._clear_cache()

    def add_edges(self, edges_for_adding, edges_attr: List[Dict] = []):
        """Add a list of edges.

        Parameters
        ----------
        edges_for_adding : list of 2-element tuple
            The edges for adding. Each element is a (u, v) tuple, and u, v are
            start end and destination end, respectively.

        edges_attr : list of dict, optional
            The corresponding attributes for each edge in *edges_for_adding*.

        Examples
        --------
        Add a list of edges into *G*

        >>> G.add_edges([
        ...     (1, 2),
        ...     (3, 4),
        ...     ('Jack', 'Tom')
        ... ])

        Add edge with attributes, for example, edge weight,

        >>> G.add_edges([(1,2), (2, 3)], edges_attr=[
        ...     {
        ...         'weight': 20
        ...     },
        ...     {
        ...         'weight': 15
        ...     }
        ... ])

        """
        self._add_edges_with_attrs(edges_for_adding, edges_attr)

    def add_edges_from(self, ebunch_to_add, **attr):
        """Add all the edges in ebunch_to_add.

        Parameters
        ----------
        ebunch_to_add : container of edges
            Each edge given in the container will be added to the
            graph. The edges must be given as 2-tuples (u, v) or
            3-tuples (u, v, d) where d is a dictionary containing edge data.
        attr : keyword arguments, optional
            Edge data (or labels or objects) can be assigned using
            keyword arguments.

        See Also
        --------
        add_edge : add a single edge
        add_weighted_edges_from : convenient way to add weighted edges

        Notes
        -----
        Adding the same edge twice has no effect but any edge data
        will be updated when each duplicate edge is added.

        Edge attributes specified in an ebunch take precedence over
        attributes specified via keyword arguments.

        Examples
        --------
        >>> G = eg.Graph()  # or DiGraph, MultiGraph, MultiDiGraph, etc
        >>> G.add_edges_from([(0, 1), (1, 2)])  # using a list of edge tuples
        >>> e = zip(range(0, 3), range(1, 4))
        >>> G.add_edges_from(e)  # Add the path graph 0-1-2-3

        Associate data to edges

        >>> G.add_edges_from([(1, 2), (2, 3)], weight=3)
        >>> G.add_edges_from([(3, 4), (1, 4)], label="WN2898")
        """
        self._add_edge_batch(ebunch_to_add, attr, self._pred, type(self) is DiGraph)

    def _add_one_edge(self, u_of_edge, v_of_edge, edge_attr: dict = {}):
        u, v = u_of_edge, v_of_edge
        if u is None or v is None:
            raise AssertionError("Nodes can not be None.")
        if u not in self._node:
            self._add_one_node(u)
        if v not in self._node:
            self._add_one_node(v)
        # add the edge
        row = self._adj[u]
        datadict = row.get(v)
        new = datadict is None
        if (
            datadict is None
            and type(self) is DiGraph
            and type(edge_attr) is dict
            and self.edge_attr_dict_factory is dict
        ):
            datadict = dict.__new__(_CacheAwareEdgeAttrDict)
            datadict._owner_ref = _weakref.ref(self)
            if edge_attr:
                dict.update(datadict, edge_attr)
        elif (
            type(self) is DiGraph
            and type(datadict) is _CacheAwareEdgeAttrDict
            and type(edge_attr) is dict
            and self.edge_attr_dict_factory is dict
            and datadict._owner_ref is not None
            and datadict._owner_ref() is self
            and self._pred[v].get(u) is datadict
        ):
            keys = tuple(edge_attr)
            dict.update(datadict, edge_attr)
            datadict._invalidate(keys)
            return _EDITED_ATTRIBUTES
        else:
            datadict = self._update_edge_attrs(datadict, edge_attr)
        _link_edge(row, v, self._pred[v], u, datadict, new)

    def remove_node(self, node_to_remove):
        """Remove one node from your graph.

        Parameters
        ----------
        node_to_remove : object
            The node you want to remove.

        See Also
        --------
        remove_nodes

        Examples
        --------
        Remove node *Jack* from *G*

        >>> G.remove_node('Jack')

        """
        try:
            succs = list(self._adj[node_to_remove])
            preds = list(self._pred[node_to_remove])
            del self._node[node_to_remove]
        except KeyError:  # Node not exists in self
            raise EasyGraphError(
                f"No node {node_to_remove!r} in graph. Use remove_nodes_from to ignore"
                " absent nodes."
            ) from None
        for succ in succs:  # Remove edges start with node_to_remove
            del self._pred[succ][node_to_remove]
        for pred in preds:  # Remove edges end with node_to_remove
            del self._adj[pred][node_to_remove]

        # Remove this node
        del self._adj[node_to_remove]
        del self._pred[node_to_remove]
        self._node_index.pop(node_to_remove, None)
        self._clear_cache()

    def remove_edge(self, u, v):
        """Remove one edge or raise EdgeNotFound if it is absent.

        Use remove_edges_from([(u, v)]) to ignore an absent edge.

        Parameters
        ----------
        u : object
            The start end of the edge.

        v : object
            The destination end of the edge.

        See Also
        --------
        remove_edges

        Examples
        --------
        Remove edge (1,2) from *G*

        >>> G.remove_edge(1,2)

        """
        try:
            del self._adj[u][v]
        except KeyError:
            raise EdgeNotFound(u, v) from None
        del self._pred[v][u]
        self._clear_cache()

    def remove_edges(self, edges_to_remove):
        """Remove edge pairs in order, stopping at the first missing edge.

        Earlier removals remain in effect if this raises EdgeNotFound.
        Use remove_edges_from to skip missing pairs.

        Examples
        --------
        >>> G.remove_edges([('Jack', 'Mary'), ('Mary', 'Tom')])
        """
        if type(self) is DiGraph:
            return self._remove_simple_edges(edges_to_remove, strict=True)
        for edge in edges_to_remove:
            u, v = edge[:2]
            self.remove_edge(u, v)
        self._clear_cache()

    def remove_edges_from(self, ebunch):
        """Remove all edges specified in ebunch.

        Parameters
        ----------
        ebunch: list or container of edge tuples
            Each edge given in the list or container will be removed
            from the graph. The edges can be:

                - 2-tuples (u, v) edge between u and v.
                - 3-tuples (u, v, k) where k is ignored.

        See Also
        --------
        remove_edge : remove a single edge

        Notes
        -----
        Will fail silently if an edge in ebunch is not in the graph.

        Examples
        --------
        >>> G = eg.path_graph(4)  # or DiGraph, MultiGraph, MultiDiGraph, etc
        >>> ebunch = [(1, 2), (2, 3)]
        >>> G.remove_edges_from(ebunch)
        """
        self._remove_simple_edges(ebunch, strict=False)

    def has_edge(self, u, v):
        """Returns whether an edge exists

        Parameters
        ----------
        u : start node

        v: end node

        Returns
        -------
        Bool : True (exist) or False (not exists)

        """
        try:
            return v in self._adj[u]
        except (KeyError, TypeError):
            return False

    def is_directed(self):
        """Returns True if graph is a directed_graph, False otherwise."""
        return True

    def copy(self):
        """Return a deep copy of the graph.

        Returns
        -------
        copy : easygraph.DiGraph
            A deep copy of the original graph.

        Examples
        --------
        *G2* is a deep copy of *G1*

        >>> G2 = G1.copy()

        """
        return Graph.copy(self)

    def to_index_node_graph(self, begin_index=0):
        """Return a graph with node indices and independent attribute mappings.

        Considering that the nodes of your graph may be any possible hashable Python object,
        you can get an isomorphic graph of the original one, with each node switched to its index.

        Parameters
        ----------
        begin_index : int
            The begin index of the index graph.

        Returns
        -------
        G : easygraph.Graph
            Deep copy of graph, with each node switched to its index.

        index_of_node : dict
            Index of node

        node_of_index : dict
            Node of index

        Examples
        --------
        The following method returns this isomorphic graph and index-to-node dictionary
        as well as node-to-index dictionary.

        >>> G = eg.Graph()
        >>> G.add_edges([
        ...     ('Jack', 'Maria'),
        ...     ('Maria', 'Andy'),
        ...     ('Jack', 'Tom')
        ... ])
        >>> G_index_graph, index_of_node, node_of_index = G.to_index_node_graph()

        """
        return Graph.to_index_node_graph(self, begin_index)

    def cpp(self):
        from ._native_graphs import DiGraphC
        from ._native_graphs import _convert

        return _convert(self, DiGraphC, standard=type(self) is DiGraph)


def __getattr__(name):
    # Preserve the historical dotted name and wildcard export for native types.
    if name in ("DiGraphC", "__all__"):
        from ._native_graphs import DiGraphC

        globals()["DiGraphC"] = DiGraphC
        if name == "__all__":
            return [key for key in globals() if not key.startswith("_")]
        return DiGraphC
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
