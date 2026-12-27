import easygraph as eg

from easygraph.datasets._snap import download_gzip
from easygraph.datasets.graph_dataset_base import EasyGraphBuiltinDataset
from easygraph.datasets.utils import download


_EDGES = "twitter_combined.txt.gz"


class TwitterEgoDataset(EasyGraphBuiltinDataset):
    r"""
    Twitter Ego Network Dataset

    The Twitter dataset was collected from public sources and contains a large ego-network of Twitter users.
    By default the graph is undirected. Set ``directed=True`` to preserve the
    direction of each follow link, including both links for mutual follows.

    Source: J. McAuley and J. Leskovec, Stanford SNAP, 2012
    URL: https://snap.stanford.edu/data/egonets-Twitter.html
    File used: https://snap.stanford.edu/data/twitter_combined.txt.gz
    """

    def __init__(
        self,
        raw_dir=None,
        force_reload=False,
        verbose=True,
        transform=None,
        *,
        directed=False,
    ):
        self.directed = directed
        super(TwitterEgoDataset, self).__init__(
            name="twitter_ego",
            url="https://snap.stanford.edu/data/twitter_combined.txt.gz",
            raw_dir=raw_dir,
            force_reload=force_reload,
            verbose=verbose,
            transform=transform,
        )

    def _download(self):
        # Defer downloading until process() can validate and build in one pass.
        self._refresh = self._force_reload

    def download(self):
        download_gzip(download, self.raw_path, {_EDGES: self.url})

    def process(self):
        G = download_gzip(
            download,
            self.raw_path,
            {_EDGES: self.url},
            graph_type=eg.DiGraph if self.directed else eg.Graph,
            force=self._refresh,
        )
        self._refresh = False

        self._graphs = [G]
        self._graph = G
        self._processed = True

    def __getitem__(self, idx):
        if idx != 0:
            raise IndexError("TwitterEgoDataset only contains one graph")
        return self._graph if self._transform is None else self._transform(self._graph)

    def __len__(self):
        return 1
