import json
import os

from tempfile import TemporaryDirectory
from warnings import warn

import requests

from easygraph._optional import require_torch
from easygraph.datasets.graph_dataset_base import EasyGraphDataset
from easygraph.datasets.utils import _get_eg_url
from easygraph.datasets.utils import tensor
from easygraph.utils.exception import EasyGraphError


__all__ = [
    "load_dynamic_hypergraph_dataset",
]

dataset_index_url = "https://gitlab.com/easy-graph/easygraph-data/-/raw/main/dataset_index.json?inline=false"


def request_json_from_url(url):
    try:
        r = requests.get(url)
    except requests.ConnectionError:
        raise EasyGraphError("Connection Error!")

    if r.ok:
        return r.json()
    else:
        raise EasyGraphError(f"Error: HTTP response {r.status_code}")


def _build_hypergraph(data, max_order=None, is_dynamic=None, *, dataset=None):
    """Map JSON identifiers to vertices without changing the source records."""
    from easygraph.classes.hypergraph import Hypergraph

    nodes = {str(key): dict(attrs) for key, attrs in data["node-data"].items()}
    # Keep consecutive IDs in numeric order, including one-based inputs.
    start = 0 if "0" in nodes else 1
    numbers = range(start, start + len(nodes))
    consecutive = all(str(i) in nodes for i in numbers)
    names = [str(i) for i in numbers] if consecutive else list(nodes)
    # Hospital_Lyon transforms also use the original IDs for consecutive nodes.
    hospital = dataset == "hospital_lyon"
    if not consecutive or hospital:
        for name, attrs in nodes.items():
            if "name" not in attrs:
                attrs["name"] = name
            elif "id" not in attrs:
                attrs["id"] = name
            elif hospital and attrs["id"] != name:
                attrs.setdefault("original_id", name)
    indices = {name: i for i, name in enumerate(names)}
    edge_data = data.get("edge-data", {})
    if is_dynamic is None:
        is_dynamic = any("timestamp" in attrs for attrs in edge_data.values())

    timestamps = []
    groups = {}
    max_size = None if max_order is None else max_order + 1
    for key, edge in data["edge-dict"].items():
        if max_size is not None and len(edge) > max_size:
            # Count 10 and "10" once. Stop before mapping a large rejected edge.
            distinct = {}
            for node in edge:
                distinct[str(node)] = None
                if len(distinct) > max_size:
                    break
            if len(distinct) > max_size:
                continue
            edge = distinct
        members = []
        for node in edge:
            name = str(node)
            if name not in indices:
                warn(f"Missing node data for {name!r}.", stacklevel=2)
                indices[name] = len(names)
                names.append(name)
                nodes[name] = {"name": name}
            members.append(indices[name])
        attrs = edge_data.get(key)
        if attrs is None:
            attrs = edge_data.get(str(key), {})
        group = "main"
        if is_dynamic:
            group = attrs.get("timestamp")
            if group is None:
                raise EasyGraphError(f"Missing timestamp for hyperedge {key!r}.")
            timestamps.append(group)
        edges, properties = groups.setdefault(group, ([], []))
        edges.append(members)
        properties.append(attrs)

    if not names:
        raise EasyGraphError("A hypergraph needs at least one vertex.")
    graph = Hypergraph(num_v=len(names), v_property=[nodes[k] for k in names])
    for group, (edges, properties) in groups.items():
        graph.add_hyperedges(
            edges,
            e_weight=[attrs.get("w_e", 1.0) for attrs in properties],
            e_property=properties,
            group_name=group,
        )
    return graph, timestamps


def load_dynamic_hypergraph_dataset(
    dataset=None,
    local_read=False,
    path="",
    max_order=None,
):
    """Return a hypergraph and its timestamps in input order, or list datasets.

    With ``local_read=True``, a local JSON file takes precedence over the
    remote index. Edge timestamps distinguish dynamic from static files.
    """
    if dataset is not None:
        require_torch("Hypergraph datasets")
        key = dataset.lower()
    if dataset is not None and local_read:
        filename = os.path.join(path, dataset + ".json")
        if os.path.isfile(filename):
            with open(filename) as f:
                return _build_hypergraph(json.load(f), max_order, dataset=key)
        warn(f"No local copy found at {filename}. Requesting the dataset online.")

    index = request_json_from_url(dataset_index_url)
    if dataset is None:
        print("Please refer to available list")
        print(*index, sep="\n")
        return

    if key not in index:
        print("Valid dataset names:")
        print(*index, sep="\n")
        raise EasyGraphError("Must choose a valid dataset name!")
    entry = index[key]
    data = request_json_from_url(entry["url"])
    return _build_hypergraph(data, max_order, entry.get("is_dynamic"), dataset=key)


class _DynamicDataset(EasyGraphDataset):
    """Cache the raw JSON in raw_dir, with a fallback for old save_dir copies."""

    def __init__(
        self,
        raw_dir=None,
        force_reload=False,
        verbose=True,
        transform=None,
        save_dir="./",
    ):
        require_torch("Hypergraph datasets")
        super().__init__(
            name=self._dataset_name,
            url=_get_eg_url(self._urls[self._dataset_name]),
            raw_dir=raw_dir,
            force_reload=force_reload,
            verbose=verbose,
            transform=transform,
            save_dir=save_dir,
        )

    @EasyGraphDataset.url.setter
    def url(self, value):
        self._url = value

    @property
    def save_name(self):
        return self.name

    def _cache_files(self):
        filename = self.save_name + ".json"
        roots = (os.path.abspath(self.raw_dir), os.path.abspath(self.save_path))
        for root in dict.fromkeys(roots):
            path = os.path.join(root, filename)
            if os.path.isfile(path):
                yield path

    def has_cache(self):
        return any(self._cache_files())

    def load(self):
        for path in self._cache_files():
            try:
                with open(path) as f:
                    self.load_data = json.load(f)
                return
            except (OSError, ValueError):
                continue
        raise EasyGraphError(f"No readable JSON cache for {self.name!r}.")

    def _has_raw_data(self, path):
        # The JSON file checked by has_cache() is the only input.
        return False

    def save(self):
        filename = self.save_name + ".json"
        with TemporaryDirectory(dir=self.raw_dir) as tmp:
            path = os.path.join(tmp, filename)
            with open(path, "w") as f:
                json.dump(self.load_data, f)
            os.replace(path, os.path.join(self.raw_dir, filename))

    def preprocess(self, data, max_order=None, is_dynamic=True):
        return _build_hypergraph(data, max_order, is_dynamic, dataset=self.name)

    def process(self):
        self._g, _ = self.preprocess(self.load_data, is_dynamic=True)
        self._g.ndata["hyperedge_feature"] = tensor(range(1, self._g.num_e + 1))

    def __getitem__(self, idx):
        if idx != 0:
            raise IndexError("This dataset has only one graph")
        return self._g if self._transform is None else self._transform(self._g)

    def __len__(self):
        return 1
