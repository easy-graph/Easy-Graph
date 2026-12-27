"""GitHub Users Social Network Dataset (musae_git)

This dataset represents the undirected social network of GitHub developers
who mutually follow each other. For compatibility the loader returns a
DiGraph with an edge in each direction for each mutual relationship.

Each node also includes:
- Features: Indices of active features.
- Labels: Machine learning or web development.

Statistics:
- Nodes: 37,700
- Undirected links: 289,003 (578,006 directed edges)
- Feature dim: 4,005 (indices 0 to 4,004)
- Classes: 2

Reference:
J. Leskovec et al. "SNAP Datasets: Stanford Large Network Dataset Collection",
https://snap.stanford.edu/data/github-social.html
"""

import csv
import json
import os

import numpy as np

import easygraph as eg

from .graph_dataset_base import EasyGraphBuiltinDataset


class GitHubUsersDataset(EasyGraphBuiltinDataset):
    r"""GitHub developers social graph (musae_git).

    Each mutual follow appears in both directions in the returned DiGraph.
    The node attribute ``feat`` retains the variable-length float32 array of
    active feature IDs. Use ``get_features()`` for a multi-hot CSR matrix
    with one column per feature ID.

    Parameters
    ----------
    raw_dir : str, optional
        Directory to store raw data. Default: None
    force_reload : bool, optional
        Force re-download and processing. Default: False
    verbose : bool, optional
        Print processing information. Default: True
    transform : callable, optional
        Transform to apply to the graph on each access.

    Examples
    --------
    >>> from easygraph.datasets import GitHubUsersDataset
    >>> dataset = GitHubUsersDataset()
    >>> g = dataset[0]
    >>> print("Nodes:", g.number_of_nodes())
    >>> print("Edges:", g.number_of_edges())
    >>> print("Active feature IDs:", g.nodes[0]['feat'])
    >>> print("Feature matrix shape:", dataset.get_features().shape)
    >>> print("Label:", g.nodes[0]['label'])
    """

    _raw_files = (
        "git_web_ml/musae_git_features.json",
        "git_web_ml/musae_git_target.csv",
        "git_web_ml/musae_git_edges.csv",
    )

    def __init__(self, raw_dir=None, force_reload=False, verbose=True, transform=None):
        name = "musae_git"
        url = "https://snap.stanford.edu/data/git_web_ml.zip"
        super(GitHubUsersDataset, self).__init__(
            name=name,
            url=url,
            raw_dir=raw_dir,
            force_reload=force_reload,
            verbose=verbose,
            transform=transform,
        )

    def process(self):
        g = eg.DiGraph()
        base_path = os.path.join(self.raw_path, "git_web_ml")

        # Load node features
        with open(os.path.join(base_path, "musae_git_features.json"), "r") as f:
            features = json.load(f)
        if not isinstance(features, dict):
            raise ValueError("Expected GitHub feature IDs keyed by user")

        # Load labels
        labels = {}
        with open(os.path.join(base_path, "musae_git_target.csv"), "r") as f:
            reader = csv.DictReader(f)
            if not {"id", "ml_target"}.issubset(reader.fieldnames or ()):
                raise ValueError("Missing GitHub target columns")
            for row in reader:
                node_id = int(row["id"])
                labels[node_id] = int(row["ml_target"])

        # Load edges
        with open(os.path.join(base_path, "musae_git_edges.csv"), "r") as f:
            reader = csv.DictReader(f)
            if not {"id_1", "id_2"}.issubset(reader.fieldnames or ()):
                raise ValueError("Missing GitHub edge columns")
            for row in reader:
                u, v = int(row["id_1"]), int(row["id_2"])
                g.add_edge(u, v)
                g.add_edge(v, u)

        # Preserve edge insertion order and include users absent from the edges.
        max_feature = -1
        for node_id, ids in features.items():
            if not isinstance(ids, list):
                raise ValueError(f"Expected a feature list for GitHub user {node_id}")
            for index in ids:
                if isinstance(index, float) and index.is_integer():
                    index = int(index)
                if not isinstance(index, int) or index < 0:
                    raise ValueError(f"Invalid feature ID for GitHub user {node_id}")
                if index > max_feature:
                    max_feature = index
            g.add_node(int(node_id), feat=np.asarray(ids, dtype=np.float32))
        for node_id, label in labels.items():
            g.add_node(node_id, label=label)
        for attrs in g.nodes.values():
            attrs.setdefault("label", -1)
            if "feat" not in attrs:
                attrs["feat"] = np.empty(0, dtype=np.float32)

        self._g = g
        self._num_classes = len(set(labels.values()))
        self._num_features = max_feature + 1
        # A transform can edit both the node order and the arrays in place.
        if self._transform is not None:
            self._feature_rows = [attrs["feat"].copy() for attrs in g.nodes.values()]

        if self.verbose:
            print("Finished loading GitHub Users dataset.")
            print(f"  NumNodes: {g.number_of_nodes()}")
            print(f"  NumEdges: {g.number_of_edges()}")
            print(f"  Feature dim: {self._num_features}")
            print(f"  NumClasses: {self._num_classes}")

    def get_features(self):
        """Return a float32 CSR matrix in the untransformed graph's node order."""
        from scipy.sparse import csr_matrix

        if self._transform is None:
            rows = [attrs["feat"] for attrs in self._g.nodes.values()]
        else:
            rows = self._feature_rows
        shape = (len(rows), self._num_features)
        if not rows:
            return csr_matrix(shape, dtype=np.float32)
        columns = np.concatenate(rows).astype(np.int32)
        indices = np.repeat(np.arange(len(rows)), [len(row) for row in rows])
        matrix = csr_matrix(
            (np.ones(len(columns), dtype=np.float32), (indices, columns)), shape=shape
        )
        # Repeated IDs in one record still denote a single active feature.
        matrix.data.fill(1)
        return matrix

    def __getitem__(self, idx):
        if idx != 0:
            raise IndexError("GitHubUsersDataset only contains one graph")
        return self._g if self._transform is None else self._transform(self._g)

    def __len__(self):
        return 1

    @property
    def num_classes(self):
        return self._num_classes
