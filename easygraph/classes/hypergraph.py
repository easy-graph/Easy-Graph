import pickle
import random

from copy import deepcopy
from pathlib import Path
from typing import Any
from typing import Dict
from typing import List
from typing import Optional
from typing import Tuple
from typing import Union

import numpy as np
import torch

import easygraph as eg

from easygraph.classes import _hypergraph_ops as _ops
from easygraph.classes import _hypergraph_views as _views
from easygraph.classes.base import BaseHypergraph
from easygraph.classes.graph import Graph
from easygraph.functions.drawing import draw_hypergraph
from easygraph.utils.exception import EasyGraphError


__all__ = ["Hypergraph"]


def _numpy_features(features):
    """Convert detached features to NumPy without narrowing float64."""
    features = features.cpu()
    if features.dtype == torch.bfloat16:
        features = features.float()
    return features.numpy()


class _HyperGCNGraph(Graph):
    """Keep the propagation identity separate from the projected edges."""

    @property
    def e_both_side(self):
        if self.cache.get("e_both_side") is None:
            edges, weights = [], []
            for u, v, data in self.edges:
                weight = data.get("weight", 1.0)
                edges.append((u, v))
                weights.append(weight)
                if u != v:
                    edges.append((v, u))
                    weights.append(weight)
            edges.extend((v, v) for v in self)
            weights.extend([1.0] * len(self))
            self.cache["e_both_side"] = edges, weights
        return self.cache["e_both_side"]

    @property
    def A(self):
        # Graph.A uses the prepared edge list only when it is in the cache.
        # Rebuild it after a graph copy or an edge attribute change.
        _ = self.e_both_side
        return super().A


class Hypergraph(BaseHypergraph):

    """
    The ``Hypergraph`` class is developed for hypergraph structures.
    Please notice that node id in hypergraph is in [0, num_v)

    Parameters
    ----------
        num_v  : (int) The number of vertices in the hypergraph
        e_list : (Union[List[int], List[List[int]]], optional) A list of hyperedges describes how the vertices point to the hyperedges. Defaults to ``None``
        v_property: Optional[List[Dict]], A list of node properties. Defaults to ``None``
        e_property: Optional[List[Dict]], A list of hyperedges properties. Defaults to ``None``
        e_weight : (Union[float, List[float]], optional)  A list of weights for hyperedges. If set to None, the value ``1`` is used for all hyperedges. Defaults to None
        merge_op : (str) The operation to merge those conflicting hyperedges in the same hyperedge group, which can be ``'mean'``, ``'sum'`` or ``'max'``. Defaults to ``'mean'``
        device : (torch.device, optional) The device to store the hypergraph. Defaults to torch.device('cpu')


    """

    gnn_data_dict_factory = dict
    degree_data_dict = dict

    def __init__(
        self,
        num_v: int,
        v_property: Optional[List[Dict]] = None,
        e_list: Optional[Union[List[int], List[List[int]]]] = None,
        e_weight: Optional[Union[float, List[float]]] = None,
        e_property: Optional[List[Dict]] = None,
        merge_op: str = "mean",
        device: torch.device = torch.device("cpu"),
    ):
        super().__init__(
            num_v,
            v_property=v_property,
            device=device,
        )

        self._ndata = self.gnn_data_dict_factory()
        self.device = _ops.resolve_device(device)
        if e_list is not None:
            self.add_hyperedges(
                e_list=e_list,
                e_weight=e_weight,
                e_property=e_property,
                merge_op=merge_op,
            )

    @property
    def n_e_dict(self):
        """Vertex memberships, in the same order as the columns of H."""
        if "memberships" not in self.cache:
            h = self.incidence_matrix
            self.cache["memberships"] = {
                i: h.indices[h.indptr[i] : h.indptr[i + 1]].tolist()
                for i in range(self.num_v)
            }
        return self.cache["memberships"]

    @property
    def deg_v_dict(self):
        """Count distinct incident hyperedges including separate groups."""
        if "degrees" not in self.cache:
            degrees = self.degree_data_dict()
            degrees.update(enumerate(np.diff(self.incidence_matrix.indptr).tolist()))
            self.cache["degrees"] = degrees
        return self.cache["degrees"]

    @property
    def edge_index(self):
        return self.num_e - 1

    def __repr__(self) -> str:
        r"""Print the hypergraph information."""
        return f"Hypergraph(num_vertex={self.num_v}, num_hyperedge={self.num_e})"

    @property
    def ndata(self):
        return self._ndata

    @property
    def state_dict(self) -> Dict[str, Any]:
        r"""Get the state dict of the hypergraph."""
        return {
            "num_v": self.num_v,
            "v_property": self.v_property,
            "v_weight": deepcopy(self._v_weight),
            "e_property": self.e_property,
            "raw_groups": self._raw_groups,
            "deg_v_dict": self.deg_v_dict,
        }

    def unique_edge_sizes(self):
        """A function that returns the unique edge sizes.

        Returns
        -------
        list()
            The unique edge sizes in ascending order by size.
        """
        edge_size_set = set()
        edge_lst = self.e[0]
        for e in edge_lst:
            edge_size_set.add(len(e))

        return sorted(edge_size_set)

    def is_uniform(self):
        """Order of uniformity if the hypergraph is uniform, or False.

        A hypergraph is uniform if all its edges have the same order.

        Returns d if the hypergraph is d-uniform, that is if all edges
        in the hypergraph (excluding singletons) have the same degree d.
        Returns False if not uniform.

        Returns
        -------
        d : int or False
            If the hypergraph is d-uniform, return d, or False otherwise.

        Examples
        --------
        This function can be used as a boolean check:

        >>> import easygraph as eg
        >>> H = eg.Hypergraph(v_num = 5, e_list = [(0, 1, 2), (1, 2, 3), (2, 3, 4)])
        >>> H.is_uniform()
        2
        """
        edge_sizes = self.unique_edge_sizes()
        if 1 in edge_sizes:
            edge_sizes.remove(1)

        if edge_sizes is None or len(edge_sizes) != 1:
            return False

        # order of all edges
        return edge_sizes.pop()

    def save(self, file_path: Union[str, Path]):
        r"""Save the EasyGraph's hypergraph structure a file.

        Parameters:
            ``file_path`` (``Union[str, Path]``): The file path to store the EasyGraph's hypergraph structure.
        """
        file_path = Path(file_path)
        assert file_path.parent.exists(), "The directory does not exist."
        data = {
            "class": "Hypergraph",
            "state_dict": self.state_dict,
        }
        with open(file_path, "wb") as fp:
            pickle.dump(data, fp)

    @staticmethod
    def load(file_path: Union[str, Path]):
        r"""Load the EasyGraph's hypergraph structure from a file.

        Parameters:
            ``file_path`` (``Union[str, Path]``): The file path to load the EasyGraph's hypergraph structure.
        """
        file_path = Path(file_path)
        assert file_path.exists(), "The file does not exist."
        with open(file_path, "rb") as fp:
            data = pickle.load(fp)
        assert (
            data["class"] == "Hypergraph"
        ), "The file is not a EasyGraph's hypergraph file."
        return Hypergraph.from_state_dict(data["state_dict"])

    def draw(
        self,
        e_style: str = "circle",
        v_label: Optional[List[str]] = None,
        v_size: Union[float, list] = 1.0,
        v_color: Union[str, list] = "r",
        v_line_width: Union[str, list] = 1.0,
        e_color: Union[str, list] = "gray",
        e_fill_color: Union[str, list] = "whitesmoke",
        e_line_width: Union[str, list] = 1.0,
        font_size: float = 1.0,
        font_family: str = "sans-serif",
        push_v_strength: float = 1.0,
        push_e_strength: float = 1.0,
        pull_e_strength: float = 1.0,
        pull_center_strength: float = 1.0,
    ):
        r"""Draw the hypergraph structure.

        Parameters:
            ``e_style`` (``str``): The style of hyperedges. The available styles are only ``'circle'``. Defaults to ``'circle'``.
            ``v_label`` (``list``): The labels of vertices. Defaults to ``None``.
            ``v_size`` (``float`` or ``list``): The size of vertices. Defaults to ``1.0``.
            ``v_color`` (``str`` or ``list``): The `color <https://matplotlib.org/stable/gallery/color/named_colors.html>`_ of vertices. Defaults to ``'r'``.
            ``v_line_width`` (``float`` or ``list``): The line width of vertices. Defaults to ``1.0``.
            ``e_color`` (``str`` or ``list``): The `color <https://matplotlib.org/stable/gallery/color/named_colors.html>`_ of hyperedges. Defaults to ``'gray'``.
            ``e_fill_color`` (``str`` or ``list``): The fill `color <https://matplotlib.org/stable/gallery/color/named_colors.html>`_ of hyperedges. Defaults to ``'whitesmoke'``.
            ``e_line_width`` (``float`` or ``list``): The line width of hyperedges. Defaults to ``1.0``.
            ``font_size`` (``float``): The font size of labels. Defaults to ``1.0``.
            ``font_family`` (``str``): The font family of labels. Defaults to ``'sans-serif'``.
            ``push_v_strength`` (``float``): The strength of pushing vertices. Defaults to ``1.0``.
            ``push_e_strength`` (``float``): The strength of pushing hyperedges. Defaults to ``1.0``.
            ``pull_e_strength`` (``float``): The strength of pulling hyperedges. Defaults to ``1.0``.
            ``pull_center_strength`` (``float``): The strength of pulling vertices to the center. Defaults to ``1.0``.
        """
        draw_hypergraph(
            self,
            e_style,
            v_label,
            v_size,
            v_color,
            v_line_width,
            e_color,
            e_fill_color,
            e_line_width,
            font_size,
            font_family,
            push_v_strength,
            push_e_strength,
            pull_e_strength,
            pull_center_strength,
        )

    def clear(self):
        r"""Clear all hyperedges and caches from the hypergraph."""

        super().clear()
        self._ndata = {}

    def clone(self) -> "Hypergraph":
        r"""Return a copy of the hypergraph."""
        # Clone the canonical structure only. A cached graph, tensor or
        # sparse matrix can be both large and bound to a particular device.
        hg = Hypergraph(self.num_v, device=self.device)
        hg._raw_groups = deepcopy(self._raw_groups)
        hg._v_property = deepcopy(self._v_property)
        hg._v_weight = deepcopy(self._v_weight)
        hg._ndata = {
            k: v.clone() if torch.is_tensor(v) else deepcopy(v)
            for k, v in self._ndata.items()
        }
        return hg

    def to(self, device: torch.device):
        r"""Move the hypergraph to the specified device.

        Parameters:
            ``device`` (``torch.device``): The target device.
        """
        target = _ops.resolve_device(device)
        # Convert all live tensors before publishing a new device. Include
        # intermediate degree vectors that are not public DL properties.
        updates = [
            (cache, key, value.to(target))
            for cache in (self.cache, *self.group_cache.values(), self._ndata)
            for key, value in cache.items()
            if torch.is_tensor(value)
        ]
        for cache, key, value in updates:
            cache[key] = value
        self.device = target
        return self

    # =====================================================================================
    # some construction functions
    @staticmethod
    def from_state_dict(state_dict: dict):
        r"""Load the hypergraph from the state dict.

        Parameters:
            ``state_dict`` (``dict``): The state dict to load the hypergraph.
        """
        _hg = Hypergraph(state_dict["num_v"])
        _hg._raw_groups = deepcopy(state_dict["raw_groups"])
        _hg._v_property = deepcopy(state_dict["v_property"])
        _hg._v_weight = deepcopy(state_dict.get("v_weight"))
        return _hg

    @staticmethod
    def _e_list_from_feature_kNN(features: torch.Tensor, k: int):
        import scipy

        r"""Construct hyperedges from the feature matrix. Each hyperedge in the hypergraph is constructed by the central vertex and its :math:`k-1` neighbor vertices.

        Parameters:
            ``features`` (``torch.Tensor``): The feature matrix.
            ``k`` (``int``): The number of nearest neighbors.
        """
        assert features.ndim == 2, "The feature matrix should be 2-D."
        assert k <= features.shape[0], (
            "The number of nearest neighbors should be less than or equal to the number"
            " of vertices."
        )
        if k == 1:
            return [[i] for i in range(features.shape[0])]
        features = _numpy_features(features.detach())
        tree = scipy.spatial.cKDTree(features)
        _, nbr_array = tree.query(features, k=k)
        edges = nbr_array.tolist()
        for center, edge in enumerate(edges):
            # Tied distances can exclude the center for identical features.
            if center not in edge:
                edge[-1] = center
        return edges

    @staticmethod
    def from_feature_kNN(
        features: torch.Tensor, k: int, device: torch.device = torch.device("cpu")
    ):
        r"""Construct the hypergraph from the feature matrix. Each hyperedge in the hypergraph is constructed by the central vertex and its :math:`k-1` neighbor vertices.

        .. note::
            Each vertex contributes one k-element hyperedge. Identical hyperedges are merged.

        Parameters:
            ``features`` (``torch.Tensor``): The feature matrix.
            ``k`` (``int``): The number of nearest neighbors.
            ``device`` (``torch.device``, optional): The device to store the hypergraph. Defaults to ``torch.device('cpu')``.
        """
        e_list = Hypergraph._e_list_from_feature_kNN(features, k)
        hg = Hypergraph(num_v=features.shape[0], e_list=e_list, device=device)
        return hg

    @staticmethod
    def from_graph(graph, device: torch.device = torch.device("cpu")) -> "Hypergraph":
        r"""Construct the hypergraph from the graph. Each edge in the graph is treated as a hyperedge in the constructed hypergraph.

        .. note::
            Parallel edges become one hyperedge with their mean weight.

        Parameters:
            ``graph`` (``eg.Graph``): The graph to construct the hypergraph.
            ``device`` (``torch.device``, optional): The device to store the hypergraph. Defaults to ``torch.device('cpu')``.
        """
        e_list, e_weight, v_property, e_property = graph.e
        hg = Hypergraph(
            num_v=len(graph.nodes),
            e_list=e_list,
            e_weight=e_weight,
            v_property=v_property,
            e_property=e_property,
            device=device,
        )
        return hg

    @staticmethod
    def _e_list_from_graph_kHop(
        graph,
        k: int,
        only_kHop: bool = False,
    ) -> List[tuple]:
        r"""Construct the hyperedge list from the graph by k-Hop neighbors. Each hyperedge in the hypergraph is constructed by the central vertex and its :math:`k`-Hop neighbor vertices.

        .. note::
            If the graph have :math:`|\mathcal{V}|` vertices, the constructed hypergraph will have :math:`|\mathcal{V}|` vertices and equal to or less than :math:`|\mathcal{V}|` hyperedges.

        Parameters:
            ``graph`` (``eg.Graph``): The graph to construct the hypergraph.
            ``k`` (``int``): The number of hop neighbors.
            ``only_kHop`` (``bool``, optional): If set to ``True``, only the central vertex and its :math:`k`-th Hop neighbors are used to construct the hyperedges. By default, the constructed hyperedge will include the central vertex and its [ :math:`1`-th, :math:`2`-th, :math:`\cdots`, :math:`k`-th ] Hop neighbors. Defaults to ``False``.
        """
        assert (
            k >= 1
        ), "The number of hop neighbors should be larger than or equal to 1."
        A_1, A_k = graph.A.clone(), graph.A.clone()
        A_history = []
        for _ in range(k - 1):
            A_k = torch.sparse.mm(A_k, A_1)
            if not only_kHop:
                A_history.append(A_k.clone())
        if not only_kHop:
            A_k = A_1
            for A_ in A_history:
                A_k = A_k + A_
        e_list = [
            tuple(set([v_idx] + A_k[v_idx]._indices().cpu().squeeze(0).tolist()))
            for v_idx in range(len(graph.nodes))
        ]
        return e_list

    @staticmethod
    def from_graph_kHop(
        graph,
        k: int,
        only_kHop: bool = False,
        device: torch.device = torch.device("cpu"),
    ) -> "Hypergraph":
        r"""Construct the hypergraph from the graph by k-Hop neighbors. Each hyperedge in the hypergraph is constructed by the central vertex and its :math:`k`-Hop neighbor vertices.

        .. note::
            If the graph have :math:`|\mathcal{V}|` vertices, the constructed hypergraph will have :math:`|\mathcal{V}|` vertices and equal to or less than :math:`|\mathcal{V}|` hyperedges.

        Parameters:
            ``graph`` (``eg.Graph``): The graph to construct the hypergraph.
            ``k`` (``int``): The number of hop neighbors.
            ``only_kHop`` (``bool``): If set to ``True``, only the central vertex and its :math:`k`-th Hop neighbors are used to construct the hyperedges. By default, the constructed hyperedge will include the central vertex and its [ :math:`1`-th, :math:`2`-th, :math:`\cdots`, :math:`k`-th ] Hop neighbors. Defaults to ``False``.
            ``device`` (``torch.device``, optional): The device to store the hypergraph. Defaults to ``torch.device('cpu')``.
        """
        e_list = Hypergraph._e_list_from_graph_kHop(graph, k, only_kHop)
        hg = Hypergraph(num_v=len(graph.nodes), e_list=e_list, device=device)
        return hg

    def isOutRange(self, id):
        if id >= self.num_v or id < 0:
            return False
        return True

    def add_hyperedges(
        self,
        e_list: Union[List[int], List[List[int]]],
        e_weight: Optional[Union[float, List[float]]] = None,
        e_property: Optional[Union[Dict, List[Dict]]] = None,
        merge_op: str = "sum",
        group_name: str = "main",
    ):
        r"""Add hyperedges to the hypergraph. If the ``group_name`` is not specified, the hyperedges will be added to the default ``main`` hyperedge group.

        Parameters:
            ``e_list`` (``Union[List[int], List[List[int]]]``): A list of hyperedges describes how the vertices point to the hyperedges.
            ``e_weight`` (``Union[float, List[float]]``, optional): A list of weights for hyperedges. If set to ``None``, the value ``1`` is used for all hyperedges. Defaults to ``None``.
            ``merge_op`` (``str``): Combine duplicate weights with ``"sum"`` (default), ``"max"`` or ``"mean"``. A batch mean counts an existing weight once.
            ``group_name`` (``str``, optional): The target hyperedge group to add these hyperedges. Defaults to the ``main`` hyperedge group.
        """
        e_list = _views.members(e_list, self.num_v)
        if e_weight is None:
            e_weight = [1.0] * len(e_list)
        elif np.isscalar(e_weight):
            e_weight = [e_weight]
        elif not isinstance(e_weight, (list, tuple, np.ndarray)):
            raise TypeError(
                f"Expected a scalar or sequence for e_weight, got {type(e_weight)}"
            )
        if len(e_list) != len(e_weight):
            raise EasyGraphError("The number of weights must match the hyperedges")

        if merge_op not in ("mean", "sum", "max"):
            raise ValueError("merge_op must be mean, sum or max")
        if isinstance(e_property, dict):
            e_property = [e_property]
        if e_property is not None and len(e_property) != len(e_list):
            raise EasyGraphError(
                "The number of hyperedge properties must match the edges"
            )
        # Validate before insertion. Do not change a caller's input records.
        values = list(map(float, e_weight))
        properties = (
            None if e_property is None else [dict(record) for record in e_property]
        )
        # Accumulate in place and keep counts only for duplicates in this batch.
        counts = {}
        op = "sum" if merge_op == "mean" else merge_op
        for i, edge in enumerate(e_list):
            content = properties[i] if properties is not None else {}
            content["w_e"] = values[i]
            code = self._hyperedge_code(edge, edge)
            merged = self._add_hyperedge(code, content, op, group_name)
            if merged and merge_op == "mean":
                counts[code] = counts.get(code, 1) + 1
        for code, count in counts.items():
            self._raw_groups[group_name][code]["w_e"] /= count
        self._clear_cache(group_name)

    def _merge_hyperedges(self, e1, e2, op="mean"):
        # The weight has a requested numeric reducer. All other attributes
        # are ordinary user data, including keys absent from the later edge.
        weight = super()._merge_hyperedges(e1, {"w_e": e2["w_e"]}, op)
        return {**e2, **weight}

    def add_hyperedges_from_feature_kNN(
        self, feature: torch.Tensor, k: int, group_name: str = "main"
    ):
        r"""Add hyperedges from the feature matrix by k-NN. Each hyperedge contains the central vertex and its :math:`k-1` nearest neighbors.

        Parameters:
            ``features`` (``torch.Tensor``): The feature matrix.
            ``k`` (``int``): The number of nearest neighbors.
            ``group_name`` (``str``, optional): The target hyperedge group to add these hyperedges. Defaults to the ``main`` hyperedge group.
        """
        assert feature.shape[0] == self.num_v, (
            "The number of vertices in the feature matrix is not equal to the number of"
            " vertices in the hypergraph."
        )
        e_list = Hypergraph._e_list_from_feature_kNN(feature, k)
        self.add_hyperedges(e_list, group_name=group_name)

    def add_hyperedges_from_graph(self, graph, group_name: str = "main"):
        r"""Add hyperedges from edges in the graph. Each edge in the graph is treated as a hyperedge.

        Parameters:
            ``graph`` (``eg.Graph``): The graph to join the hypergraph.
            ``group_name`` (``str``, optional): The target hyperedge group to add these hyperedges. Defaults to the ``main`` hyperedge group.
        """
        assert self.num_v == len(
            graph.nodes
        ), "The number of vertices in the hypergraph and the graph are not equal."
        node_index = graph.node_index
        e_list, e_weight = [], []
        for edge in graph.edges:
            e_list.append((node_index[edge[0]], node_index[edge[1]]))
            e_weight.append(edge[-1].get("weight", 1.0))
        self.add_hyperedges(e_list, e_weight=e_weight, group_name=group_name)

    def add_hyperedges_from_graph_kHop(
        self, graph, k: int, only_kHop: bool = False, group_name: str = "main"
    ):
        r"""Add hyperedges from vertices and its k-Hop neighbors in the graph. Each hyperedge in the hypergraph is constructed by the central vertex and its :math:`k`-Hop neighbor vertices.

        .. note::
            If the graph have :math:`|\mathcal{V}|` vertices, the constructed hypergraph will have :math:`|\mathcal{V}|` vertices and equal to or less than :math:`|\mathcal{V}|` hyperedges.

        Parameters:
            ``graph`` (``eg.Graph``): The graph to join the hypergraph.
            ``k`` (``int``): The number of hop neighbors.
            ``only_kHop`` (``bool``): If set to ``True``, only the central vertex and its :math:`k`-th Hop neighbors are used to construct the hyperedges. By default, the constructed hyperedge will include the central vertex and its [ :math:`1`-th, :math:`2`-th, :math:`\cdots`, :math:`k`-th ] Hop neighbors. Defaults to ``False``.
            ``group_name`` (``str``, optional): The target hyperedge group to add these hyperedges. Defaults to the ``main`` hyperedge group.
        """
        assert self.num_v == len(
            graph.nodes
        ), "The number of vertices in the hypergraph and the graph are not equal."
        e_list = Hypergraph._e_list_from_graph_kHop(graph, k, only_kHop=only_kHop)
        self.add_hyperedges(e_list, group_name=group_name)

    def remove_hyperedges(
        self,
        e_list: Union[List[int], List[List[int]]],
        group_name: Optional[str] = None,
    ):
        r"""Remove the specified hyperedges from the hypergraph.

        Parameters:
            ``e_list`` (``Union[List[int], List[List[int]]]``): A list of hyperedges describes how the vertices point to the hyperedges.
            ``group_name`` (``str``, optional): Remove these hyperedges from the specified hyperedge group. If not specified, the function will
                remove those hyperedges from all hyperedge groups. Defaults to the ``None``.
        """
        assert (
            group_name is None or group_name in self.group_names
        ), "The specified group_name is not in existing hyperedge groups."
        e_list = _views.members(e_list, self.num_v)
        names = self.group_names if group_name is None else (group_name,)
        for edge in e_list:
            code = self._hyperedge_code(edge, edge)
            for name in names:
                self._raw_groups[name].pop(code, None)
        self._clear_cache(group_name)

    def remove_group(self, group_name: str):
        r"""Remove the specified hyperedge group from the hypergraph.

        Parameters:
            ``group_name`` (``str``): The name of the hyperedge group to remove.
        """
        self._raw_groups.pop(group_name, None)
        self._clear_cache(group_name)

    def drop_hyperedges(self, drop_rate: float, ord="uniform"):
        r"""Randomly drop hyperedges from the hypergraph. This function will return a new hypergraph with non-dropped hyperedges.

        Parameters:
            ``drop_rate`` (``float``): The drop rate of hyperedges.
            ``ord`` (``str``): The order of dropping edges. Currently, only ``'uniform'`` is supported. Defaults to ``uniform``.
        """
        if not 0 <= drop_rate <= 1:
            raise ValueError("drop_rate must be in [0, 1]")
        if ord == "uniform":
            _raw_groups = {}
            for name in self.group_names:
                _raw_groups[name] = {
                    k: v
                    for k, v in self._raw_groups[name].items()
                    if random.random() >= drop_rate
                }
            state_dict = {
                "num_v": self.num_v,
                "raw_groups": _raw_groups,
                "v_property": self._v_property,
                "v_weight": self._v_weight,
            }
            _hg = Hypergraph.from_state_dict(state_dict)
            _hg = _hg.to(self.device)
        else:
            raise ValueError(f"Unknown drop order: {ord}.")
        return _hg

    def drop_hyperedges_of_group(
        self, group_name: str, drop_rate: float, ord="uniform"
    ):
        r"""Randomly drop hyperedges from the specified hyperedge group. This function will return a new hypergraph with non-dropped hyperedges.

        Parameters:
            ``group_name`` (``str``): The name of the hyperedge group.
            ``drop_rate`` (``float``): The drop rate of hyperedges.
            ``ord`` (``str``): The order of dropping edges. Currently, only ``'uniform'`` is supported. Defaults to ``uniform``.
        """
        if not 0 <= drop_rate <= 1:
            raise ValueError("drop_rate must be in [0, 1]")
        if ord == "uniform":
            _raw_groups = {}
            for name in self.group_names:
                if name == group_name:
                    _raw_groups[name] = {
                        k: v
                        for k, v in self._raw_groups[name].items()
                        if random.random() >= drop_rate
                    }
                else:
                    _raw_groups[name] = self._raw_groups[name]
            state_dict = {
                "num_v": self.num_v,
                "raw_groups": _raw_groups,
                "v_property": self._v_property,
                "v_weight": self._v_weight,
            }
            _hg = Hypergraph.from_state_dict(state_dict)
            _hg = _hg.to(self.device)
        else:
            raise ValueError(f"Unknown drop order: {ord}.")
        return _hg

    # =====================================================================================
    # properties for representation
    @property
    def v(self) -> List[int]:
        r"""Return the list of vertices."""
        return super().v

    @property
    def e(self) -> Tuple[List[List[int]], List[float]]:
        r"""Return all hyperedges and weights in the hypergraph."""
        if self.cache.get("e", None) is None:
            e_list, e_weight, e_property = [], [], []
            for name in self.group_names:
                _e = self.e_of_group(name)
                e_list.extend(_e[0])
                e_weight.extend(_e[1])
                e_property.extend(_e[2])
            self.cache["e"] = (e_list, e_weight, e_property)
        return self.cache["e"]

    def e_of_group(self, group_name: str) -> Tuple[List[List[int]], List[float]]:
        r"""Return all hyperedges and weights of the specified hyperedge group.

        Parameters:
            ``group_name`` (``str``): The name of the specified hyperedge group.
        """
        assert (
            group_name in self.group_names
        ), f"The specified {group_name} is not in existing hyperedge groups."
        if self.group_cache[group_name].get("e", None) is None:
            e_list = [e_code[0] for e_code in self._raw_groups[group_name].keys()]
            e_weight = [
                e_content.get("w_e", 1.0)
                for e_content in self._raw_groups[group_name].values()
            ]

            e_property = []
            for e_content in self._raw_groups[group_name].values():
                properties = {}
                for k, v in e_content.items():
                    if k != "w_e":
                        properties[k] = v
                e_property.append(properties)
            self.group_cache[group_name]["e"] = (e_list, e_weight, e_property)
        return self.group_cache[group_name]["e"]

    @property
    def num_v(self) -> int:
        r"""Return the number of vertices in the hypergraph."""
        return super().num_v

    @property
    def num_e(self) -> int:
        r"""Return the number of hyperedges in the hypergraph."""
        return super().num_e

    def num_e_of_group(self, group_name: str) -> int:
        r"""Return the number of hyperedges of the specified hyperedge group.

        Parameters:
            ``group_name`` (``str``): The name of the specified hyperedge group.
        """
        return super().num_e_of_group(group_name)

    @property
    def deg_v(self) -> List[int]:
        r"""Return the degree list of each vertex."""
        return _views.degrees(self, None, vertex=True).tolist()

    def deg_v_of_group(self, group_name: str) -> List[int]:
        r"""Return the degree list of each vertex of the specified hyperedge group.

        Parameters:
            ``group_name`` (``str``): The name of the specified hyperedge group.
        """
        return _views.degrees(self, group_name, vertex=True).tolist()

    @property
    def deg_e(self) -> List[int]:
        r"""Return the degree list of each hyperedge."""
        return _views.degrees(self, None, vertex=False).tolist()

    def deg_e_of_group(self, group_name: str) -> List[int]:
        r"""Return the degree list of each hyperedge of the specified hyperedge group.

        Parameters:
            ``group_name`` (``str``): The name of the specified hyperedge group.
        """
        return _views.degrees(self, group_name, vertex=False).tolist()

    def nbr_e(self, v_idx: int) -> List[int]:
        r"""Return the neighbor hyperedge list of the specified vertex.

        Parameters:
            ``v_idx`` (``int``): The index of the vertex.
        """
        return _views.neighbors(self, v_idx, None, vertex=True)

    def nbr_e_of_group(self, v_idx: int, group_name: str) -> List[int]:
        r"""Return the neighbor hyperedge list of the specified vertex of the specified hyperedge group.

        Parameters:
            ``v_idx`` (``int``): The index of the vertex.
            ``group_name`` (``str``): The name of the specified hyperedge group.
        """
        return _views.neighbors(self, v_idx, group_name, vertex=True)

    def nbr_v(self, e_idx: int) -> List[int]:
        r"""Return the neighbor vertex list of the specified hyperedge.

        Parameters:
            ``e_idx`` (``int``): The index of the hyperedge.
        """
        return _views.neighbors(self, e_idx, None, vertex=False)

    def nbr_v_of_group(self, e_idx: int, group_name: str) -> List[int]:
        r"""Return the neighbor vertex list of the specified hyperedge of the specified hyperedge group.

        Parameters:
            ``e_idx`` (``int``): The index of the hyperedge.
            ``group_name`` (``str``): The name of the specified hyperedge group.
        """
        return _views.neighbors(self, e_idx, group_name, vertex=False)

    @property
    def num_groups(self) -> int:
        r"""Return the number of hyperedge groups in the hypergraph."""
        return super().num_groups

    @property
    def group_names(self) -> List[str]:
        r"""Return the names of all hyperedge groups in the hypergraph."""
        return super().group_names

    # =====================================================================================
    # properties for deep learning
    @property
    def vars_for_DL(self) -> List[str]:
        r"""Return a name list of available variables for deep learning in the hypergraph including

        Sparse Matrices:

        .. math::
            \mathbf{H}, \mathbf{H}^\top, \mathcal{L}_{sym}, \mathcal{L}_{rw} \mathcal{L}_{HGNN},

        Sparse Diagnal Matrices:

        .. math::
            \mathbf{W}_e, \mathbf{D}_v, \mathbf{D}_v^{-1}, \mathbf{D}_v^{-\frac{1}{2}}, \mathbf{D}_e, \mathbf{D}_e^{-1},

        Vectors:

        .. math::
            \overrightarrow{v2e}_{src}, \overrightarrow{v2e}_{dst}, \overrightarrow{v2e}_{weight},\\
            \overrightarrow{e2v}_{src}, \overrightarrow{e2v}_{dst}, \overrightarrow{e2v}_{weight}

        """
        return [
            "H",
            "H_T",
            "L_sym",
            "L_rw",
            "L_HGNN",
            "W_e",
            "D_v",
            "D_v_neg_1",
            "D_v_neg_1_2",
            "D_e",
            "D_e_neg_1",
            "v2e_src",
            "v2e_dst",
            "v2e_weight",
            "e2v_src",
            "e2v_dst",
            "e2v_weight",
        ]

    @property
    def v2e_src(self) -> torch.Tensor:
        r"""Return the source vertex index vector :math:`\overrightarrow{v2e}_{src}` of the connections (vertices point to hyperedges) in the hypergraph.
        """
        return self.H_T._indices()[1].clone()

    def v2e_src_of_group(self, group_name: str) -> torch.Tensor:
        r"""Return the source vertex index vector :math:`\overrightarrow{v2e}_{src}` of the connections (vertices point to hyperedges) in the specified hyperedge group.

        Parameters:
            ``group_name`` (``str``): The name of the specified hyperedge group.
        """
        assert (
            group_name in self.group_names
        ), f"The specified {group_name} is not in existing hyperedge groups."
        return self.H_T_of_group(group_name)._indices()[1].clone()

    @property
    def v2e_dst(self) -> torch.Tensor:
        r"""Return the destination hyperedge index vector :math:`\overrightarrow{v2e}_{dst}` of the connections (vertices point to hyperedges) in the hypergraph.
        """
        return self.H_T._indices()[0].clone()

    def v2e_dst_of_group(self, group_name: str) -> torch.Tensor:
        r"""Return the destination hyperedge index vector :math:`\overrightarrow{v2e}_{dst}` of the connections (vertices point to hyperedges) in the specified hyperedge group.

        Parameters:
            ``group_name`` (``str``): The name of the specified hyperedge group.
        """
        assert (
            group_name in self.group_names
        ), f"The specified {group_name} is not in existing hyperedge groups."
        return self.H_T_of_group(group_name)._indices()[0].clone()

    @property
    def v2e_weight(self) -> torch.Tensor:
        r"""Return the weight vector :math:`\overrightarrow{v2e}_{weight}` of the connections (vertices point to hyperedges) in the hypergraph.
        """
        return self.H_T._values().clone()

    def v2e_weight_of_group(self, group_name: str) -> torch.Tensor:
        r"""Return the weight vector :math:`\overrightarrow{v2e}_{weight}` of the connections (vertices point to hyperedges) in the specified hyperedge group.

        Parameters:
            ``group_name`` (``str``): The name of the specified hyperedge group.
        """
        assert (
            group_name in self.group_names
        ), f"The specified {group_name} is not in existing hyperedge groups."
        return self.H_T_of_group(group_name)._values().clone()

    @property
    def e2v_src(self) -> torch.Tensor:
        r"""Return the source hyperedge index vector :math:`\overrightarrow{e2v}_{src}` of the connections (hyperedges point to vertices) in the hypergraph.
        """
        return self.H._indices()[1].clone()

    def e2v_src_of_group(self, group_name: str) -> torch.Tensor:
        r"""Return the source hyperedge index vector :math:`\overrightarrow{e2v}_{src}` of the connections (hyperedges point to vertices) in the specified hyperedge group.

        Parameters:
            ``group_name`` (``str``): The name of the specified hyperedge group.
        """
        assert (
            group_name in self.group_names
        ), f"The specified {group_name} is not in existing hyperedge groups."
        return self.H_of_group(group_name)._indices()[1].clone()

    @property
    def e2v_dst(self) -> torch.Tensor:
        r"""Return the destination vertex index vector :math:`\overrightarrow{e2v}_{dst}` of the connections (hyperedges point to vertices) in the hypergraph.
        """
        return self.H._indices()[0].clone()

    def e2v_dst_of_group(self, group_name: str) -> torch.Tensor:
        r"""Return the destination vertex index vector :math:`\overrightarrow{e2v}_{dst}` of the connections (hyperedges point to vertices) in the specified hyperedge group.

        Parameters:
            ``group_name`` (``str``): The name of the specified hyperedge group.
        """
        assert (
            group_name in self.group_names
        ), f"The specified {group_name} is not in existing hyperedge groups."
        return self.H_of_group(group_name)._indices()[0].clone()

    @property
    def e2v_weight(self) -> torch.Tensor:
        r"""Return the weight vector :math:`\overrightarrow{e2v}_{weight}` of the connections (hyperedges point to vertices) in the hypergraph.
        """
        return self.H._values().clone()

    def e2v_weight_of_group(self, group_name: str) -> torch.Tensor:
        r"""Return the weight vector :math:`\overrightarrow{e2v}_{weight}` of the connections (hyperedges point to vertices) in the specified hyperedge group.

        Parameters:
            ``group_name`` (``str``): The name of the specified hyperedge group.
        """
        assert (
            group_name in self.group_names
        ), f"The specified {group_name} is not in existing hyperedge groups."
        return self.H_of_group(group_name)._values().clone()

    @property
    def H(self) -> torch.Tensor:
        r"""Return the hypergraph incidence matrix :math:`\mathbf{H}` with ``torch.Tensor`` format.
        """

        if self.cache.get("H") is None:
            self.cache["H"] = _views.tensor(self.incidence_matrix, self.device)
        return self.cache["H"]

    @property
    def e_set(self):
        if self.cache.get("e_set") is None:
            e_lst = []
            for name in self.group_names:
                _e = self.e_of_group(name)
                e_lst.extend(_e[0])
            self.cache["e_set"] = e_lst
        return self.cache["e_set"]

    @property
    def incidence_matrix(self):
        """Vertex by hyperedge CSR, following the grouped order of e."""
        if self.cache.get("incidence_matrix") is None:
            self.cache["incidence_matrix"] = _views.incidence(self)
        return self.cache["incidence_matrix"]

    def get_star_expansion(self):
        r"""
        The star expansion algorithm creates a graph  G*(V*, E*) for every hypergraph G(V, E).
        The graph G*(V*, E*) introduces a node e∈E for each hyperedge in G(V, E), where V* = V ∪ E.
        Each node e is connected to all the nodes belonging to the hyperedge it originates from, i.e., E* = {(u, e): u∈e, e∈E}.
        It is worth noting that each hyperedge in the set E corresponds to a star-shaped structure in the graph G*(V*, E*),
        and G* is a bipartite graph. The star expansion redistributes the weights of hyperedges to their corresponding ordinary pairwise graph edges.

        $ \omega ^{*}(u,e)=\frac{\omega(e)}{\delta(e)} $

        References
        ----------
        Antelmi, Alessia, et al. "A survey on hypergraph representation learning." ACM Computing Surveys 56.1 (2023): 1-38.

        """
        star_expansion_graph = eg.Graph()
        for node in self.v:
            star_expansion_graph.add_node(node, type="node")
        e_index = len(self.v)
        hyperedge_edge_list = self.e[0]
        hyperedge_weight_list = self.e[1]
        hyperedge_property_list = self.e[2]
        for hyperedge_index, e in enumerate(hyperedge_edge_list):
            hyperedge_weight = hyperedge_weight_list[hyperedge_index]
            star_expansion_graph.add_node(e_index, type="hyperedge")
            for node in e:
                star_expansion_graph.add_edge(
                    e_index,
                    node,
                    weight=hyperedge_weight / len(e),
                    hyperedge_index=hyperedge_index,
                    edge_property=hyperedge_property_list[hyperedge_index].copy(),
                )
            e_index = e_index + 1
        return star_expansion_graph

    def neighbor_of_node(self, node):
        return _views.neighbors_of_vertex(self, node)

    def adjacency_matrix(self, s=1, weight=False):
        """Connect distinct vertices sharing at least s hyperedges.

        Weighted entries count common hyperedges. Binary entries equal one.
        """
        return _views.adjacency(self, s, weight, edges=False)

    def edge_adjacency_matrix(self, s=1, weight=False):
        """Connect distinct hyperedges sharing at least s vertices.

        Weighted entries count common vertices. Binary entries equal one.
        """
        return _views.adjacency(self, s, weight, edges=True)

    def _fetch_H(self, direction="v2e", group_name="main"):
        r"""Fetch the H matrix of the specified hyperedge group with ``torch.sparse_coo_tensor`` format.
        Args:
            ``direction`` (``str``): The direction of hyperedges can be either ``'v2e'`` or ``'e2v'``.
            ``group_name`` (``str``): The name of the group.
        """
        if direction not in ("v2e", "e2v"):
            raise ValueError("Expected v2e or e2v")
        matrix = _views.matrix(self, group_name)
        return self.H if self.num_groups == 1 else _views.tensor(matrix, self.device)

    def H_of_group(self, group_name: str) -> torch.Tensor:
        r"""Return the hypergraph incidence matrix :math:`\mathbf{H}` of the specified hyperedge group with ``torch.Tensor`` format.

        Parameters:
            ``group_name`` (``str``): The name of the specified hyperedge group.
        """
        assert (
            group_name in self.group_names
        ), f"The specified {group_name} is not in existing hyperedge groups."
        if self.group_cache[group_name].get("H") is None:
            self.group_cache[group_name]["H"] = self._fetch_H(group_name=group_name)
        return self.group_cache[group_name]["H"]

    def edge_distance(self, source, target, s=1):
        """

        Parameters
        ----------
        source
        target
        s

        Returns
        -------
        s- walk distance : the shortest s-walk edge distance

        Notes
        -----
            The s-distance is the shortest s-walk length between the edges.
            An s-walk between edges is a sequence of edges such that
            consecutive pairwise edges intersect in at least s nodes. The
            length of the shortest s-walk is 1 less than the number of edges
            in the path sequence.

        """
        return _views.distance(self, source, target, s, edges=True)

    def distance(self, source, target=None, s=1):
        """

        Parameters
        ----------
        source : node in the hypergraph
        target : node in the hypergraph
        s : positive integer
            the number of edges

        Returns
        -------
        s-walk distance : int

        Notes
        -----
        The s-distance is the shortest s-walk length between the nodes.
        An s-walk between nodes is a sequence of nodes that pairwise share
        at least s edges. The length of the shortest s-walk is 1 less than
        the number of nodes in the path sequence.

        Uses the EasyGraph's Dijkstra method on the graph
        generated by the s-adjacency matrix.

        """
        return _views.distance(self, source, target, s, edges=False)

    def edge_diameter(self, s=1):
        """
        Returns the length of the longest shortest s-walk between edges in
        hypergraph

        Parameters
        ----------
        s : int, optional, default 1

        Return
        ------
        edge_diameter : int

        Raises
        ------
        EasyGraphXError
            If hypergraph is not s-edge-connected

        Notes
        -----
        Two edges are s-adjacent if they share s nodes.
        Two nodes e_start and e_end are s-walk connected if there is a
        sequence of edges e_start, e_1, e_2, ... e_n-1, e_end such that
        consecutive edges are s-adjacent. If the graph is not connected, an
        error will be raised.

        """
        return _views.diameter(self, s, edges=True)

    def diameter(self, s=1):
        """
        Returns the length of the longest shortest s-walk between nodes in
        hypergraph

        Parameters
        ----------
        s : int, optional, default 1

        Returns
        -------
        diameter : int
        Raises
        ------
        EasyGraphError
            If hypergraph is not s-edge-connected

        Notes
        -----
        Two nodes are s-adjacent if they share s edges.
        Two nodes v_start and v_end are s-walk connected if there is a
        sequence of nodes v_start, v_1, v_2, ... v_n-1, v_end such that
        consecutive nodes are s-adjacent. If the graph is not connected,
        an error will be raised.
        """
        return _views.diameter(self, s, edges=False)

    @property
    def H_T(self) -> torch.Tensor:
        r"""Return the transpose of the hypergraph incidence matrix :math:`\mathbf{H}^\top` with ``torch.Tensor`` format.
        """
        if self.cache.get("H_T") is None:
            self.cache["H_T"] = self.H.t().coalesce()
        return self.cache["H_T"]

    def H_T_of_group(self, group_name: str) -> torch.Tensor:
        r"""Return the transpose of the hypergraph incidence matrix :math:`\mathbf{H}^\top` of the specified hyperedge group with ``torch.Tensor`` format.

        Parameters:
            ``group_name`` (``str``): The name of the specified hyperedge group.
        """
        assert (
            group_name in self.group_names
        ), f"The specified {group_name} is not in existing hyperedge groups."
        if self.group_cache[group_name].get("H_T") is None:
            self.group_cache[group_name]["H_T"] = (
                self.H_of_group(group_name).t().coalesce()
            )
        return self.group_cache[group_name]["H_T"]

    @property
    def W_e(self) -> torch.Tensor:
        r"""Return the weight matrix :math:`\mathbf{W}_e` of hyperedges with ``torch.Tensor`` format.
        """
        return _ops.diagonal(self, None, "W_e")

    def W_e_of_group(self, group_name: str) -> torch.Tensor:
        r"""Return the weight matrix :math:`\mathbf{W}_e` of hyperedges of the specified hyperedge group with ``torch.Tensor`` format.

        Parameters:
            ``group_name`` (``str``): The name of the specified hyperedge group.
        """
        return _ops.diagonal(self, group_name, "W_e")

    @property
    def degree_node(self):
        return self.deg_v_dict

    @property
    def D_v(self) -> torch.Tensor:
        r"""Return the vertex degree matrix :math:`\mathbf{D}_v` with ``torch.sparse_coo_tensor`` format.
        """
        return _ops.diagonal(self, None, "D_v")

    def D_v_of_group(self, group_name: str) -> torch.Tensor:
        r"""Return the vertex degree matrix :math:`\mathbf{D}_v` of the specified hyperedge group with ``torch.sparse_coo_tensor`` format.

        Parameters:
            ``group_name`` (``str``): The name of the specified hyperedge group.
        """
        return _ops.diagonal(self, group_name, "D_v")

    @property
    def D_v_neg_1(self) -> torch.Tensor:
        r"""Return the vertex degree matrix :math:`\mathbf{D}_v^{-1}` with ``torch.sparse_coo_tensor`` format.
        """
        return _ops.diagonal(self, None, "D_v_neg_1")

    def D_v_neg_1_of_group(self, group_name: str) -> torch.Tensor:
        r"""Return the vertex degree matrix :math:`\mathbf{D}_v^{-1}` of the specified hyperedge group with ``torch.sparse_coo_tensor`` format.

        Parameters:
            ``group_name`` (``str``): The name of the specified hyperedge group.
        """
        return _ops.diagonal(self, group_name, "D_v_neg_1")

    @property
    def D_v_neg_1_2(self) -> torch.Tensor:
        r"""Return the vertex degree matrix :math:`\mathbf{D}_v^{-\frac{1}{2}}` with ``torch.sparse_coo_tensor`` format.
        """
        return _ops.diagonal(self, None, "D_v_neg_1_2")

    def D_v_neg_1_2_of_group(self, group_name: str) -> torch.Tensor:
        r"""Return the vertex degree matrix :math:`\mathbf{D}_v^{-\frac{1}{2}}` of the specified hyperedge group with ``torch.sparse_coo_tensor`` format.

        Parameters:
            ``group_name`` (``str``): The name of the specified hyperedge group.
        """
        return _ops.diagonal(self, group_name, "D_v_neg_1_2")

    @property
    def D_e(self) -> torch.Tensor:
        r"""Return the hyperedge degree matrix :math:`\mathbf{D}_e` with ``torch.sparse_coo_tensor`` format.
        """
        return _ops.diagonal(self, None, "D_e")

    def D_e_of_group(self, group_name: str) -> torch.Tensor:
        r"""Return the hyperedge degree matrix :math:`\mathbf{D}_e` of the specified hyperedge group with ``torch.sparse_coo_tensor`` format.

        Parameters:
            ``group_name`` (``str``): The name of the specified hyperedge group.
        """
        return _ops.diagonal(self, group_name, "D_e")

    @property
    def D_e_neg_1(self) -> torch.Tensor:
        r"""Return the hyperedge degree matrix :math:`\mathbf{D}_e^{-1}` with ``torch.sparse_coo_tensor`` format.
        """
        return _ops.diagonal(self, None, "D_e_neg_1")

    def D_e_neg_1_of_group(self, group_name: str) -> torch.Tensor:
        r"""Return the hyperedge degree matrix :math:`\mathbf{D}_e^{-1}` of the specified hyperedge group with ``torch.sparse_coo_tensor`` format.

        Parameters:
            ``group_name`` (``str``): The name of the specified hyperedge group.
        """
        return _ops.diagonal(self, group_name, "D_e_neg_1")

    def N_e(self, v_idx: int) -> torch.Tensor:
        r"""Return the neighbor hyperedges of the specified vertex with ``torch.Tensor`` format.

        .. note::
            The ``v_idx`` must be in the range of [0, :attr:`num_v`).

        Parameters:
            ``v_idx`` (``int``): The index of the vertex.
        """
        indices = _views.neighbors(self, v_idx, None, vertex=True)
        return torch.tensor(indices, dtype=torch.long, device=self.device)

    def N_e_of_group(self, v_idx: int, group_name: str) -> torch.Tensor:
        r"""Return the neighbor hyperedges of the specified vertex of the specified hyperedge group with ``torch.Tensor`` format.

        .. note::
            The ``v_idx`` must be in the range of [0, :attr:`num_v`).

        Parameters:
            ``v_idx`` (``int``): The index of the vertex.
            ``group_name`` (``str``): The name of the specified hyperedge group.
        """
        indices = _views.neighbors(self, v_idx, group_name, vertex=True)
        return torch.tensor(indices, dtype=torch.long, device=self.device)

    def N_v(self, e_idx: int) -> torch.Tensor:
        r"""Return the neighbor vertices of the specified hyperedge with ``torch.Tensor`` format.

        .. note::
            The ``e_idx`` must be in the range of [0, :attr:`num_e`).

        Parameters:
            ``e_idx`` (``int``): The index of the hyperedge.
        """
        indices = _views.neighbors(self, e_idx, None, vertex=False)
        return torch.tensor(indices, dtype=torch.long, device=self.device)

    def N_v_of_group(self, e_idx: int, group_name: str) -> torch.Tensor:
        r"""Return the neighbor vertices of the specified hyperedge of the specified hyperedge group with ``torch.Tensor`` format.

        .. note::
            The ``e_idx`` must be in the range of [0, :func:`num_e_of_group`).

        Parameters:
            ``e_idx`` (``int``): The index of the hyperedge.
            ``group_name`` (``str``): The name of the specified hyperedge group.
        """
        indices = _views.neighbors(self, e_idx, group_name, vertex=False)
        return torch.tensor(indices, dtype=torch.long, device=self.device)

    # =====================================================================================
    # spectral-based convolution/smoothing
    def smoothing(self, X: torch.Tensor, L: torch.Tensor, lamb: float) -> torch.Tensor:
        return super().smoothing(X, L, lamb)

    @property
    def L_sym(self) -> torch.Tensor:
        r"""Return the symmetric Laplacian matrix :math:`\mathcal{L}_{sym}` of the hypergraph with ``torch.sparse_coo_tensor`` format.

        .. math::
            \mathcal{L}_{sym} = \mathbf{I} - \mathbf{D}_v^{-\frac{1}{2}} \mathbf{H} \mathbf{W}_e \mathbf{D}_e^{-1} \mathbf{H}^\top \mathbf{D}_v^{-\frac{1}{2}}
        """
        return _ops.laplacian(self, None, "L_sym")

    def L_sym_of_group(self, group_name: str) -> torch.Tensor:
        r"""Return the symmetric Laplacian matrix :math:`\mathcal{L}_{sym}` of the specified hyperedge group with ``torch.sparse_coo_tensor`` format.

        .. math::
            \mathcal{L}_{sym} = \mathbf{I} - \mathbf{D}_v^{-\frac{1}{2}} \mathbf{H} \mathbf{W}_e \mathbf{D}_e^{-1} \mathbf{H}^\top \mathbf{D}_v^{-\frac{1}{2}}

        Parameters:
            ``group_name`` (``str``): The name of the specified hyperedge group.
        """
        return _ops.laplacian(self, group_name, "L_sym")

    @property
    def L_rw(self) -> torch.Tensor:
        r"""Return the random walk Laplacian matrix :math:`\mathcal{L}_{rw}` of the hypergraph with ``torch.sparse_coo_tensor`` format.

        .. math::
            \mathcal{L}_{rw} = \mathbf{I} - \mathbf{D}_v^{-1} \mathbf{H} \mathbf{W}_e \mathbf{D}_e^{-1} \mathbf{H}^\top
        """
        return _ops.laplacian(self, None, "L_rw")

    def L_rw_of_group(self, group_name: str) -> torch.Tensor:
        r"""Return the random walk Laplacian matrix :math:`\mathcal{L}_{rw}` of the specified hyperedge group with ``torch.sparse_coo_tensor`` format.

        .. math::
            \mathcal{L}_{rw} = \mathbf{I} - \mathbf{D}_v^{-1} \mathbf{H} \mathbf{W}_e \mathbf{D}_e^{-1} \mathbf{H}^\top

        Parameters:
            ``group_name`` (``str``): The name of the specified hyperedge group.
        """
        return _ops.laplacian(self, group_name, "L_rw")

    ## HGNN Laplacian smoothing
    @property
    def L_HGNN(self) -> torch.Tensor:
        r"""Return the HGNN Laplacian matrix :math:`\mathcal{L}_{HGNN}` of the hypergraph with ``torch.sparse_coo_tensor`` format.

        .. math::
            \mathcal{L}_{HGNN} = \mathbf{D}_v^{-\frac{1}{2}} \mathbf{H} \mathbf{W}_e \mathbf{D}_e^{-1} \mathbf{H}^\top \mathbf{D}_v^{-\frac{1}{2}}
        """
        return _ops.laplacian(self, None, "L_HGNN")

    def L_HGNN_of_group(self, group_name: str) -> torch.Tensor:
        r"""Return the HGNN Laplacian matrix :math:`\mathcal{L}_{HGNN}` of the specified hyperedge group with ``torch.sparse_coo_tensor`` format.

        .. math::
            \mathcal{L}_{HGNN} = \mathbf{D}_v^{-\frac{1}{2}} \mathbf{H} \mathbf{W}_e \mathbf{D}_e^{-1} \mathbf{H}^\top \mathbf{D}_v^{-\frac{1}{2}}

        Parameters:
            ``group_name`` (``str``): The name of the specified hyperedge group.
        """
        return _ops.laplacian(self, group_name, "L_HGNN")

    def smoothing_with_HGNN(
        self, X: torch.Tensor, drop_rate: float = 0.0
    ) -> torch.Tensor:
        r"""Return the smoothed feature matrix with the HGNN Laplacian matrix :math:`\mathcal{L}_{HGNN}`.

            .. math::
                \mathbf{X} = \mathbf{D}_v^{-\frac{1}{2}} \mathbf{H} \mathbf{W}_e \mathbf{D}_e^{-1} \mathbf{H}^\top \mathbf{D}_v^{-\frac{1}{2}} \mathbf{X}

        Parameters:
            ``X`` (``torch.Tensor``): The feature matrix. Size :math:`(|\mathcal{V}|, C)`.
            ``drop_rate`` (``float``): Dropout rate. Randomly dropout the connections in incidence matrix with probability ``drop_rate``. Default: ``0.0``.
        """
        return _ops.smoothing(self, None, X, drop_rate)

    def smoothing_with_HGNN_of_group(
        self, group_name: str, X: torch.Tensor, drop_rate: float = 0.0
    ) -> torch.Tensor:
        r"""Return the smoothed feature matrix with the HGNN Laplacian matrix :math:`\mathcal{L}_{HGNN}`.

            .. math::
                \mathbf{X} = \mathbf{D}_v^{-\frac{1}{2}} \mathbf{H} \mathbf{W}_e \mathbf{D}_e^{-1} \mathbf{H}^\top \mathbf{D}_v^{-\frac{1}{2}} \mathbf{X}

        Parameters:
            ``group_name`` (``str``): The name of the specified hyperedge group.
            ``X`` (``torch.Tensor``): The feature matrix. Size :math:`(|\mathcal{V}|, C)`.
            ``drop_rate`` (``float``): Dropout rate. Randomly dropout the connections in incidence matrix with probability ``drop_rate``. Default: ``0.0``.
        """
        return _ops.smoothing(self, group_name, X, drop_rate)

    def smoothing_with_HWNN_approx(
        self,
        X: torch.Tensor,
        par: torch.nn.Parameter,
        W_d: torch.nn.Parameter,
        K1: int,
        K2: int,
        W: torch.nn.Parameter,
    ) -> torch.Tensor:
        r"""Return the smoothed feature matrix with the approximated HWNN Laplacian matrix :math:`\mathcal{L}_{HGNN}`.

            .. math::
                \mathbf{X} = \mathbf{theta}_{sum} \mathbf{Lambda}_{beta} \mathbf{theta'}_{sum}

        Parameters:
            ``X`` (``torch.Tensor``): The feature matrix. Size :math:`(|\mathcal{V}|, C)`.
            ``par`` (``torch.nn.Parameter``): A learnable parameter used in the HWNN approximation.
            ``W_d`` (``torch.nn.Parameter``): A trainable weight matrix for feature transformation.
            ``K1`` (``int``): The order of approximation for the first transformation step.
            ``K2`` (``int``): The order of approximation for the second transformation step.
            ``W`` (``torch.nn.Parameter``): A learnable weight matrix applied in the feature transformation step.
        """
        X, W_d, W = _ops.hwnn_inputs(self, X, W_d, W, par)
        par = par.to(X)

        def polynomial(features, start, order):
            # Theta is symmetric, so both Horner recurrences use the same factors.
            last = start + max(order - 1, 0)
            result = par[last] * features
            for k in range(last - 1, start - 1, -1):
                result = self.smoothing_with_HGNN(result) + par[k] * features
            return result

        # Project sparse or wide inputs first to keep propagation on dense features.
        project_first = W.ndim == 2 and (
            X.layout != torch.strided or W.size(1) < X.size(1)
        )
        if project_first:
            X = X @ W
        X = polynomial(X, K1, K2)
        X = polynomial(W_d * X, 0, K1)
        return X if project_first else X @ W

    def smoothing_with_HWNN_wavelet(
        self, X: torch.Tensor, W_d: torch.nn.Parameter, W: torch.nn.Parameter
    ) -> torch.Tensor:
        r"""Return the smoothed feature matrix with original HWNN Laplacian matrix :


            .. math::
                \mathbf{X} = \mathbf{Psi}_{s} \mathbf{Lambda}_{beta} \mathbf{Psi}_{s}^{-1}

        Parameters:
            ``X`` (``torch.Tensor``): The feature matrix. Size :math:`(|\mathcal{V}|, C)`.
            ``W_d`` (``torch.nn.Parameter``): A trainable weight matrix for feature transformation.
            ``W`` (``torch.nn.Parameter``): A learnable weight matrix applied in the feature transformation step.
        """
        X, W_d, W = _ops.hwnn_inputs(self, X, W_d, W)
        lap = _ops.laplacian(self, None, "L_sym", _ops.real_dtype(X.dtype))
        values, basis = torch.linalg.eigh(lap.to_dense(), UPLO="U")
        if X.is_complex():
            basis = basis.to(X)
        # Apply exp(+L) and exp(-L) in the eigenbasis without clipping signed entries.
        inverse = basis @ (values.exp()[:, None] * (basis.T @ X.to(basis)))
        filtered = basis.T @ (W_d * inverse)
        return (basis @ ((-values).exp()[:, None] * filtered)).to(X) @ W

    # =====================================================================================
    # spatial-based convolution/message-passing
    # general message passing functions
    def v2e_aggregation(
        self,
        X: torch.Tensor,
        aggr: str = "mean",
        v2e_weight: Optional[torch.Tensor] = None,
        drop_rate: float = 0.0,
    ):
        r"""Message aggregation step of ``vertices to hyperedges``.

        Parameters:
            ``X`` (``torch.Tensor``): Vertex feature matrix. Size :math:`(|\mathcal{V}|, C)`.
            ``aggr`` (``str``): The aggregation method. Can be ``'mean'``, ``'sum'`` and ``'softmax_then_sum'``.
            ``v2e_weight`` (``torch.Tensor``, optional): The weight vector attached to connections (vertices point to hyperedges). If not specified, the function will use the weights specified in hypergraph construction. Defaults to ``None``.
            ``drop_rate`` (``float``): Dropout rate. Randomly dropout the connections in incidence matrix with probability ``drop_rate``. Default: ``0.0``.
        """
        return _ops.aggregate(self, None, X, aggr, v2e_weight, drop_rate, to_edges=True)

    def v2e_aggregation_of_group(
        self,
        group_name: str,
        X: torch.Tensor,
        aggr: str = "mean",
        v2e_weight: Optional[torch.Tensor] = None,
        drop_rate: float = 0.0,
    ):
        r"""Message aggregation step of ``vertices to hyperedges`` in specified hyperedge group.

        Parameters:
            ``group_name`` (``str``): The specified hyperedge group.
            ``X`` (``torch.Tensor``): Vertex feature matrix. Size :math:`(|\mathcal{V}|, C)`.
            ``aggr`` (``str``): The aggregation method. Can be ``'mean'``, ``'sum'`` and ``'softmax_then_sum'``.
            ``v2e_weight`` (``torch.Tensor``, optional): The weight vector attached to connections (vertices point to hyperedges). If not specified, the function will use the weights specified in hypergraph construction. Defaults to ``None``.
            ``drop_rate`` (``float``): Dropout rate. Randomly dropout the connections in incidence matrix with probability ``drop_rate``. Default: ``0.0``.
        """
        return _ops.aggregate(
            self, group_name, X, aggr, v2e_weight, drop_rate, to_edges=True
        )

    def v2e_update(self, X: torch.Tensor, e_weight: Optional[torch.Tensor] = None):
        r"""Message update step of ``vertices to hyperedges``.

        Parameters:
            ``X`` (``torch.Tensor``): Hyperedge feature matrix. Size :math:`(|\mathcal{E}|, C)`.
            ``e_weight`` (``torch.Tensor``, optional): The hyperedge weight vector. If not specified, the function will use the weights specified in hypergraph construction. Defaults to ``None``.
        """
        return _ops.update_edges(self, None, X, e_weight)

    def v2e_update_of_group(
        self, group_name: str, X: torch.Tensor, e_weight: Optional[torch.Tensor] = None
    ):
        r"""Message update step of ``vertices to hyperedges`` in specified hyperedge group.

        Parameters:
            ``group_name`` (``str``): The specified hyperedge group.
            ``X`` (``torch.Tensor``): Hyperedge feature matrix. Size :math:`(|\mathcal{E}|, C)`.
            ``e_weight`` (``torch.Tensor``, optional): The hyperedge weight vector. If not specified, the function will use the weights specified in hypergraph construction. Defaults to ``None``.
        """
        return _ops.update_edges(self, group_name, X, e_weight)

    def v2e(
        self,
        X: torch.Tensor,
        aggr: str = "mean",
        v2e_weight: Optional[torch.Tensor] = None,
        e_weight: Optional[torch.Tensor] = None,
        drop_rate: float = 0.0,
    ):
        r"""Message passing of ``vertices to hyperedges``. The combination of ``v2e_aggregation`` and ``v2e_update``.

        Parameters:
            ``X`` (``torch.Tensor``): Vertex feature matrix. Size :math:`(|\mathcal{V}|, C)`.
            ``aggr`` (``str``): The aggregation method. Can be ``'mean'``, ``'sum'`` and ``'softmax_then_sum'``.
            ``v2e_weight`` (``torch.Tensor``, optional): The weight vector attached to connections (vertices point to hyperedges). If not specified, the function will use the weights specified in hypergraph construction. Defaults to ``None``.
            ``e_weight`` (``torch.Tensor``, optional): The hyperedge weight vector. If not specified, the function will use the weights specified in hypergraph construction. Defaults to ``None``.
            ``drop_rate`` (``float``): Dropout rate. Randomly dropout the connections in incidence matrix with probability ``drop_rate``. Default: ``0.0``.
        """

        X = self.v2e_aggregation(X, aggr, v2e_weight, drop_rate=drop_rate)
        X = self.v2e_update(X, e_weight)
        return X

    def v2e_of_group(
        self,
        group_name: str,
        X: torch.Tensor,
        aggr: str = "mean",
        v2e_weight: Optional[torch.Tensor] = None,
        e_weight: Optional[torch.Tensor] = None,
        drop_rate: float = 0.0,
    ):
        r"""Message passing of ``vertices to hyperedges`` in specified hyperedge group. The combination of ``e2v_aggregation_of_group`` and ``e2v_update_of_group``.

        Parameters:
            ``group_name`` (``str``): The specified hyperedge group.
            ``X`` (``torch.Tensor``): Vertex feature matrix. Size :math:`(|\mathcal{V}|, C)`.
            ``aggr`` (``str``): The aggregation method. Can be ``'mean'``, ``'sum'`` and ``'softmax_then_sum'``.
            ``v2e_weight`` (``torch.Tensor``, optional): The weight vector attached to connections (vertices point to hyperedges). If not specified, the function will use the weights specified in hypergraph construction. Defaults to ``None``.
            ``e_weight`` (``torch.Tensor``, optional): The hyperedge weight vector. If not specified, the function will use the weights specified in hypergraph construction. Defaults to ``None``.
            ``drop_rate`` (``float``): Dropout rate. Randomly dropout the connections in incidence matrix with probability ``drop_rate``. Default: ``0.0``.
        """
        assert (
            group_name in self.group_names
        ), f"The specified {group_name} is not in existing hyperedge groups."
        X = self.v2e_aggregation_of_group(
            group_name, X, aggr, v2e_weight, drop_rate=drop_rate
        )
        X = self.v2e_update_of_group(group_name, X, e_weight)
        return X

    def e2v_aggregation(
        self,
        X: torch.Tensor,
        aggr: str = "mean",
        e2v_weight: Optional[torch.Tensor] = None,
        drop_rate: float = 0.0,
    ):
        r"""Message aggregation step of ``hyperedges to vertices``.

        Parameters:
            ``X`` (``torch.Tensor``): Hyperedge feature matrix. Size :math:`(|\mathcal{E}|, C)`.
            ``aggr`` (``str``): The aggregation method. Can be ``'mean'``, ``'sum'`` and ``'softmax_then_sum'``.
            ``e2v_weight`` (``torch.Tensor``, optional): The weight vector attached to connections (hyperedges point to vertices). If not specified, the function will use the weights specified in hypergraph construction. Defaults to ``None``.
            ``drop_rate`` (``float``): Dropout rate. Randomly dropout the connections in incidence matrix with probability ``drop_rate``. Default: ``0.0``.
        """
        return _ops.aggregate(
            self, None, X, aggr, e2v_weight, drop_rate, to_edges=False
        )

    def e2v_aggregation_of_group(
        self,
        group_name: str,
        X: torch.Tensor,
        aggr: str = "mean",
        e2v_weight: Optional[torch.Tensor] = None,
        drop_rate: float = 0.0,
    ):
        r"""Message aggregation step of ``hyperedges to vertices`` in specified hyperedge group.

        Parameters:
            ``group_name`` (``str``): The specified hyperedge group.
            ``X`` (``torch.Tensor``): Hyperedge feature matrix. Size :math:`(|\mathcal{E}|, C)`.
            ``aggr`` (``str``): The aggregation method. Can be ``'mean'``, ``'sum'`` and ``'softmax_then_sum'``.
            ``e2v_weight`` (``torch.Tensor``, optional): The weight vector attached to connections (hyperedges point to vertices). If not specified, the function will use the weights specified in hypergraph construction. Defaults to ``None``.
            ``drop_rate`` (``float``): Dropout rate. Randomly dropout the connections in incidence matrix with probability ``drop_rate``. Default: ``0.0``.
        """
        return _ops.aggregate(
            self, group_name, X, aggr, e2v_weight, drop_rate, to_edges=False
        )

    def e2v_update(self, X: torch.Tensor):
        r"""Message update step of ``hyperedges to vertices``.

        Parameters:
            ``X`` (``torch.Tensor``): Vertex feature matrix. Size :math:`(|\mathcal{V}|, C)`.
        """
        # if self.device != X.device:
        #     self.to(X.device)
        return X

    def e2v_update_of_group(self, group_name: str, X: torch.Tensor):
        r"""Message update step of ``hyperedges to vertices`` in specified hyperedge group.

        Parameters:
            ``group_name`` (``str``): The specified hyperedge group.
            ``X`` (``torch.Tensor``): Vertex feature matrix. Size :math:`(|\mathcal{V}|, C)`.
        """
        assert (
            group_name in self.group_names
        ), f"The specified {group_name} is not in existing hyperedge groups."
        # if self.device != X.device:
        #     self.to(X.device)
        return X

    def e2v(
        self,
        X: torch.Tensor,
        aggr: str = "mean",
        e2v_weight: Optional[torch.Tensor] = None,
        drop_rate: float = 0.0,
    ):
        r"""Message passing of ``hyperedges to vertices``. The combination of ``e2v_aggregation`` and ``e2v_update``.

        Parameters:
            ``X`` (``torch.Tensor``): Hyperedge feature matrix. Size :math:`(|\mathcal{E}|, C)`.
            ``aggr`` (``str``): The aggregation method. Can be ``'mean'``, ``'sum'`` and ``'softmax_then_sum'``.
            ``e2v_weight`` (``torch.Tensor``, optional): The weight vector attached to connections (hyperedges point to vertices). If not specified, the function will use the weights specified in hypergraph construction. Defaults to ``None``.
            ``drop_rate`` (``float``): Dropout rate. Randomly dropout the connections in incidence matrix with probability ``drop_rate``. Default: ``0.0``.
        """
        X = self.e2v_aggregation(X, aggr, e2v_weight, drop_rate=drop_rate)
        X = self.e2v_update(X)
        return X

    def e2v_of_group(
        self,
        group_name: str,
        X: torch.Tensor,
        aggr: str = "mean",
        e2v_weight: Optional[torch.Tensor] = None,
        drop_rate: float = 0.0,
    ):
        r"""Message passing of ``hyperedges to vertices`` in specified hyperedge group. The combination of ``e2v_aggregation_of_group`` and ``e2v_update_of_group``.

        Parameters:
            ``group_name`` (``str``): The specified hyperedge group.
            ``X`` (``torch.Tensor``): Hyperedge feature matrix. Size :math:`(|\mathcal{E}|, C)`.
            ``aggr`` (``str``): The aggregation method. Can be ``'mean'``, ``'sum'`` and ``'softmax_then_sum'``.
            ``e2v_weight`` (``torch.Tensor``, optional): The weight vector attached to connections (hyperedges point to vertices). If not specified, the function will use the weights specified in hypergraph construction. Defaults to ``None``.
            ``drop_rate`` (``float``): Dropout rate. Randomly dropout the connections in incidence matrix with probability ``drop_rate``. Default: ``0.0``.
        """
        assert (
            group_name in self.group_names
        ), f"The specified {group_name} is not in existing hyperedge groups."
        X = self.e2v_aggregation_of_group(
            group_name, X, aggr, e2v_weight, drop_rate=drop_rate
        )
        X = self.e2v_update_of_group(group_name, X)
        return X

    def v2v(
        self,
        X: torch.Tensor,
        aggr: str = "mean",
        drop_rate: float = 0.0,
        v2e_aggr: Optional[str] = None,
        v2e_weight: Optional[torch.Tensor] = None,
        v2e_drop_rate: Optional[float] = None,
        e_weight: Optional[torch.Tensor] = None,
        e2v_aggr: Optional[str] = None,
        e2v_weight: Optional[torch.Tensor] = None,
        e2v_drop_rate: Optional[float] = None,
    ):
        r"""Message passing of ``vertices to vertices``. The combination of ``v2e`` and ``e2v``.

        Parameters:
            ``X`` (``torch.Tensor``): Vertex feature matrix. Size :math:`(|\mathcal{V}|, C)`.
            ``aggr`` (``str``): The aggregation method. Can be ``'mean'``, ``'sum'`` and ``'softmax_then_sum'``. If specified, this ``aggr`` will be used to both ``v2e`` and ``e2v``.
            ``drop_rate`` (``float``): Dropout rate. Randomly dropout the connections in incidence matrix with probability ``drop_rate``. Default: ``0.0``.
            ``v2e_aggr`` (``str``, optional): The aggregation method for hyperedges to vertices. Can be ``'mean'``, ``'sum'`` and ``'softmax_then_sum'``. If specified, it will override the ``aggr`` in ``e2v``.
            ``v2e_weight`` (``torch.Tensor``, optional): The weight vector attached to connections (vertices point to hyperedges). If not specified, the function will use the weights specified in hypergraph construction. Defaults to ``None``.
            ``v2e_drop_rate`` (``float``, optional): Dropout rate for hyperedges to vertices. Randomly dropout the connections in incidence matrix with probability ``drop_rate``. If specified, it will override the ``drop_rate`` in ``e2v``. Default: ``None``.
            ``e_weight`` (``torch.Tensor``, optional): The hyperedge weight vector. If not specified, the function will use the weights specified in hypergraph construction. Defaults to ``None``.
            ``e2v_aggr`` (``str``, optional): The aggregation method for vertices to hyperedges. Can be ``'mean'``, ``'sum'`` and ``'softmax_then_sum'``. If specified, it will override the ``aggr`` in ``v2e``.
            ``e2v_weight`` (``torch.Tensor``, optional): The weight vector attached to connections (hyperedges point to vertices). If not specified, the function will use the weights specified in hypergraph construction. Defaults to ``None``.
            ``e2v_drop_rate`` (``float``, optional): Dropout rate for vertices to hyperedges. Randomly dropout the connections in incidence matrix with probability ``drop_rate``. If specified, it will override the ``drop_rate`` in ``v2e``. Default: ``None``.
        """
        if v2e_aggr is None:
            v2e_aggr = aggr
        if e2v_aggr is None:
            e2v_aggr = aggr
        if v2e_drop_rate is None:
            v2e_drop_rate = drop_rate
        if e2v_drop_rate is None:
            e2v_drop_rate = drop_rate

        X = self.v2e(X, v2e_aggr, v2e_weight, e_weight, drop_rate=v2e_drop_rate)
        X = self.e2v(X, e2v_aggr, e2v_weight, drop_rate=e2v_drop_rate)

        return X

    def v2v_of_group(
        self,
        group_name: str,
        X: torch.Tensor,
        aggr: str = "mean",
        drop_rate: float = 0.0,
        v2e_aggr: Optional[str] = None,
        v2e_weight: Optional[torch.Tensor] = None,
        v2e_drop_rate: Optional[float] = None,
        e_weight: Optional[torch.Tensor] = None,
        e2v_aggr: Optional[str] = None,
        e2v_weight: Optional[torch.Tensor] = None,
        e2v_drop_rate: Optional[float] = None,
    ):
        r"""Message passing of ``vertices to vertices`` in specified hyperedge group. The combination of ``v2e_of_group`` and ``e2v_of_group``.

        Parameters:
            ``group_name`` (``str``): The specified hyperedge group.
            ``X`` (``torch.Tensor``): Vertex feature matrix. Size :math:`(|\mathcal{V}|, C)`.
            ``aggr`` (``str``): The aggregation method. Can be ``'mean'``, ``'sum'`` and ``'softmax_then_sum'``. If specified, this ``aggr`` will be used to both ``v2e_of_group`` and ``e2v_of_group``.
            ``drop_rate`` (``float``): Dropout rate. Randomly dropout the connections in incidence matrix with probability ``drop_rate``. Default: ``0.0``.
            ``v2e_aggr`` (``str``, optional): The aggregation method for hyperedges to vertices. Can be ``'mean'``, ``'sum'`` and ``'softmax_then_sum'``. If specified, it will override the ``aggr`` in ``e2v_of_group``.
            ``v2e_weight`` (``torch.Tensor``, optional): The weight vector attached to connections (vertices point to hyperedges). If not specified, the function will use the weights specified in hypergraph construction. Defaults to ``None``.
            ``v2e_drop_rate`` (``float``, optional): Dropout rate for hyperedges to vertices. Randomly dropout the connections in incidence matrix with probability ``drop_rate``. If specified, it will override the ``drop_rate`` in ``e2v_of_group``. Default: ``None``.
            ``e_weight`` (``torch.Tensor``, optional): The hyperedge weight vector. If not specified, the function will use the weights specified in hypergraph construction. Defaults to ``None``.
            ``e2v_aggr`` (``str``, optional): The aggregation method for vertices to hyperedges. Can be ``'mean'``, ``'sum'`` and ``'softmax_then_sum'``. If specified, it will override the ``aggr`` in ``v2e_of_group``.
            ``e2v_weight`` (``torch.Tensor``, optional): The weight vector attached to connections (hyperedges point to vertices). If not specified, the function will use the weights specified in hypergraph construction. Defaults to ``None``.
            ``e2v_drop_rate`` (``float``, optional): Dropout rate for vertices to hyperedges. Randomly dropout the connections in incidence matrix with probability ``drop_rate``. If specified, it will override the ``drop_rate`` in ``v2e_of_group``. Default: ``None``.
        """
        assert (
            group_name in self.group_names
        ), f"The specified {group_name} is not in existing hyperedge groups."
        if v2e_aggr is None:
            v2e_aggr = aggr
        if e2v_aggr is None:
            e2v_aggr = aggr
        if v2e_drop_rate is None:
            v2e_drop_rate = drop_rate
        if e2v_drop_rate is None:
            e2v_drop_rate = drop_rate
        X = self.v2e_of_group(
            group_name, X, v2e_aggr, v2e_weight, e_weight, drop_rate=v2e_drop_rate
        )
        X = self.e2v_of_group(
            group_name, X, e2v_aggr, e2v_weight, drop_rate=e2v_drop_rate
        )
        return X

    def get_linegraph(self, s=1, weight=True):
        """Return one vertex per hyperedge, including isolated hyperedges.

        Two distinct hyperedges are adjacent if they share at least s
        vertices. With weight=True, store the size of the intersection.
        """
        return _views.expansion(self, s, weight, edges=True)

    def get_clique_expansion(self, s=1, weight=True):
        """Project onto the original vertices, retaining isolates.

        Join distinct vertices appearing together in at least s hyperedges.
        With weight=True, store the number of shared hyperedges.
        """
        return _views.expansion(self, s, weight, edges=False)

    def cluster_coefficient(self):
        g = self.get_linegraph()
        return eg.clustering(g)

    def s_connected_components(self, s=1, edges=True, return_singletons=False):
        """
        Returns a generator for the :term:`s-edge-connected components
        <s-edge-connected component>`
        or the :term:`s-node-connected components <s-connected component,
        s-node-connected component>` of the hypergraph.

        Parameters
        ----------
        s : int, optional, default 1

        edges : boolean, optional, default = True
            If True will return edge components, if False will return node
            components
        return_singletons : bool, optional, default = False

        Notes
        -----
        If edges=True, this method returns the s-edge-connected components as
        lists of lists of edge uids.
        An s-edge-component has the property that for any two edges e1 and e2
        there is a sequence of edges starting with e1 and ending with e2
        such that pairwise adjacent edges in the sequence intersect in at least
        s nodes. If s=1 these are the path components of the hypergraph.

        If edges=False this method returns s-node-connected components.
        A list of sets of uids of the nodes which are s-walk connected.
        Two nodes v1 and v2 are s-walk-connected if there is a
        sequence of nodes starting with v1 and ending with v2 such that
        pairwise adjacent nodes in the sequence share s edges. If s=1 these
        are the path components of the hypergraph.

        Example
        -------
            >>> S = {'A':{1,2,3},'B':{2,3,4},'C':{5,6},'D':{6}}
            >>> H = Hypergraph(S)

            >>> list(H.s_components(edges=True))
            [{'C', 'D'}, {'A', 'B'}]
            >>> list(H.s_components(edges=False))
            [{1, 2, 3, 4}, {5, 6}]

        Yields
        ------
        s_connected_components : iterator
            Iterator returns sets of uids of the edges (or nodes) in the
            s-edge(node) components of hypergraph.

        """
        yield from _views.components(self, s, edges, return_singletons)

    @staticmethod
    def from_hypergraph_hypergcn(
        hypergraph,
        feature,
        with_mediator=False,
        remove_selfloop=True,
    ):
        r"""Construct a graph from a hypergraph with methods proposed in `HyperGCN: A New Method of Training Graph Convolutional Networks on Hypergraphs <https://arxiv.org/pdf/1809.02589.pdf>`_ paper .

        Args:
            ``hypergraph`` (``Hypergraph``): The source hypergraph.
            ``feature`` (``torch.Tensor``): The feature of the vertices.
            ``with_mediator`` (``bool``): Whether to connect the extrema to each mediator. Defaults to ``False``.
            ``remove_selfloop`` (``bool``): Whether to remove projected self-loops. Propagation always adds a unit diagonal.
        """

        num_v = hypergraph.num_v
        assert (
            num_v == feature.shape[0]
        ), "The number of vertices in hypergraph and feature.shape[0] must be equal!"
        graph = _HyperGCNGraph()
        graph.add_nodes_from(range(num_v))

        def add_pair(u, v, weight):
            data = graph.get_edge_data(u, v)
            if data is None:
                graph.add_edge(u, v, weight=weight)
            else:
                data["weight"] += weight

        projection = None
        for edge in hypergraph.e[0]:
            size = len(edge)
            if size < 2:
                if size and not remove_selfloop:
                    add_pair(edge[0], edge[0], 1.0)
                continue
            if projection is None:
                rv = torch.rand(
                    (feature.shape[1], 1), device=feature.device, dtype=feature.dtype
                )
                # Transfer one score per vertex once, before selecting endpoints.
                projection = _numpy_features(feature.detach() @ rv)
            scores = projection[edge, 0]
            u, v = edge[scores.argmax()], edge[scores.argmin()]
            if u == v:
                if with_mediator:
                    # The mediator construction needs two distinct extrema.
                    v = edge[-1]
                elif remove_selfloop:
                    continue
            weight = 1.0 / (2 * size - 3 if with_mediator else size)
            add_pair(u, v, weight)
            if with_mediator:
                for middle in edge:
                    if middle != u and middle != v:
                        add_pair(u, middle, weight)
                        add_pair(v, middle, weight)

        _ = graph.e_both_side
        return graph
