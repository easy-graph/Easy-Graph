"""Facebook Ego-Net Dataset

This dataset contains a subset of Facebook’s social network collected from
survey participants in the SNAP EgoNet project. Nodes represent users, and
edges indicate friendship links between them.

Each ego network is centered on a user and includes their friend connections
and friend-to-friend connections. The `.circles` files contain labeled groups
(i.e., communities) of friends identified by the ego user.

This version merges all ego networks into a single undirected graph. The
`.edges` files list friendships between friends. Each row of `.feat` also
identifies a friend of the ego user named by the file. Feature values and
circle labels are not attached to the graph.

Statistics (based on merged graph):
- Nodes: 4,039
- Edges: 88,234
- Features: None
- Classes: None

Reference:
J. McAuley and J. Leskovec, “Learning to Discover Social Circles in Ego Networks,”
in NIPS, 2012. [https://snap.stanford.edu/data/egonets-Facebook.html]
"""

from pathlib import Path

import easygraph as eg

from .graph_dataset_base import EasyGraphBuiltinDataset


class FacebookEgoNetDataset(EasyGraphBuiltinDataset):
    r"""Facebook Ego-Net social network dataset.

    Each node is a user, and edges represent friendship. The dataset
    includes 10 ego networks centered on different users.

    Parameters
    ----------
    raw_dir : str, optional
        Directory to store the raw downloaded files. Default: None
    force_reload : bool, optional
        Whether to re-download and process the dataset. Default: False
    verbose : bool, optional
        Whether to print detailed processing logs. Default: True
    transform : callable, optional
        Optional transform to apply on the graph.

    Examples
    --------
    >>> from easygraph.datasets import FacebookEgoNetDataset
    >>> dataset = FacebookEgoNetDataset()
    >>> g = dataset[0]
    >>> print("Nodes:", g.number_of_nodes())
    >>> print("Edges:", g.number_of_edges())
    """

    _archive_suffix = ".tar.gz"

    def __init__(self, raw_dir=None, force_reload=False, verbose=True, transform=None):
        name = "facebook"
        url = "https://snap.stanford.edu/data/facebook.tar.gz"
        super(FacebookEgoNetDataset, self).__init__(
            name=name,
            url=url,
            raw_dir=raw_dir,
            force_reload=force_reload,
            verbose=verbose,
            transform=transform,
        )

    def _fetch_archive(self, archive, extracted):
        super()._fetch_archive(archive, extracted)
        # Pin the current archive's egos without deleting older or user files.
        stems = {file.stem for file in self._ego_files(extracted)}
        if stems:
            (Path(extracted) / ".easygraph-egos").write_text("\n".join(sorted(stems)))

    def _ego_files(self, path):
        folder = Path(path) / "facebook"
        if not folder.is_dir():
            return []
        manifest = Path(path) / ".easygraph-egos"
        suffixes = (".edges", ".feat")
        if manifest.is_file():
            # Every archived ego needs both files, either of which may be empty.
            stems = manifest.read_text().split()
            if not all(stem.isdecimal() for stem in stems):
                return []
            return [folder / (stem + ext) for stem in stems for ext in suffixes]
        # Legacy local inputs can describe an ego with only one of the files.
        return [
            file
            for file in folder.iterdir()
            if file.suffix in suffixes and file.stem.isdecimal() and file.is_file()
        ]

    def _has_raw_data(self, path):
        files = self._ego_files(path)
        return bool(files) and all(file.is_file() for file in files)

    def process(self):
        g = eg.Graph()
        friends = {}
        for file in self._ego_files(self.raw_path):
            neighbors = friends.setdefault(int(file.stem), {})
            edges = file.suffix == ".edges"
            with file.open() as f:
                for line in f:
                    if not line.strip():
                        continue
                    if edges:
                        u, v = map(int, line.split())
                        g.add_edge(u, v)
                        neighbors[u] = neighbors[v] = None
                    else:
                        neighbors[int(line.split(maxsplit=1)[0])] = None

        # Both endpoints are friends, even when local feature rows are missing.
        for ego, neighbors in friends.items():
            g.add_node(ego)
            for friend in neighbors:
                if friend != ego:
                    g.add_edge(ego, friend)

        self._g = g
        self._num_nodes = g.number_of_nodes()
        self._num_edges = g.number_of_edges()

        if self.verbose:
            print("Finished loading Facebook Ego-Net dataset.")
            print(f"  NumNodes: {self._num_nodes}")
            print(f"  NumEdges: {self._num_edges}")

    def __getitem__(self, idx):
        if idx != 0:
            raise IndexError("FacebookEgoNetDataset only contains one merged graph")
        return self._g if self._transform is None else self._transform(self._g)

    def __len__(self):
        return 1
