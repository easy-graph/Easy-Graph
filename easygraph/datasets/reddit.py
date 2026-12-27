import os
import zlib

from tempfile import TemporaryDirectory
from zipfile import BadZipFile

import numpy as np
import scipy.sparse as sp

import easygraph as eg

from .graph_dataset_base import EasyGraphBuiltinDataset
from .utils import extract_archive


class RedditDataset(EasyGraphBuiltinDataset):
    r"""Reddit posts graph (Sept 2014) for community (subreddit) classification.

    Statistics:
    - Nodes: ~232,965
    - Edges: ~114 million (approx.)
    - Features per node: 602
    - Classes: number of subreddit communities

    Data are split by post-day: first 20 days train, then validation (30%), test (rest).

    Parameters
    ----------
    self_loop : bool
        Add self-loop edges if True.
    raw_dir, force_reload, verbose, transform : same as EasyGraphBuiltinDataset
    """

    _raw_files = ("reddit_data.npz", "reddit_graph.npz")

    def __init__(
        self,
        self_loop=False,
        raw_dir=None,
        force_reload=False,
        verbose=True,
        transform=None,
    ):
        name = "reddit"
        url = "https://data.dgl.ai/dataset/reddit.zip"
        self.self_loop = self_loop
        super().__init__(
            name=name,
            url=url,
            raw_dir=raw_dir,
            force_reload=force_reload,
            verbose=verbose,
            transform=transform,
        )

    def download(self):
        """Recover missing inputs locally, even on a forced reload."""
        archive = os.path.join(self.raw_dir, self.name + self._archive_suffix)
        if os.path.isfile(archive) and not self._has_raw_data(self.raw_path):
            with TemporaryDirectory(dir=self.raw_dir) as tmp:
                try:
                    extract_archive(archive, tmp, overwrite=True)
                    complete = self._has_raw_data(tmp)
                except (BadZipFile, EOFError, zlib.error):
                    complete = False
                if complete:
                    os.makedirs(self.raw_path, exist_ok=True)
                    for name in self._raw_files:
                        os.replace(
                            os.path.join(tmp, name), os.path.join(self.raw_path, name)
                        )
                    return
        super().download()

    def process(self):
        data_file, graph_file = self._raw_files
        with np.load(os.path.join(self.raw_path, data_file)) as data:
            feat = data["feature"]  # shape [N, 602]
            labels = data["label"]  # shape [N]
            split = data["node_types"]  # 1=train,2=val,3=test

        adj = sp.load_npz(os.path.join(self.raw_path, graph_file))
        num_nodes = adj.shape[0]
        src, dst = adj.nonzero()
        del adj

        # Append loops last, preserving the original NumPy label type and order.
        g = eg.Graph()
        batch_size = 1 << 16
        dtype = np.result_type(src, int) if self.self_loop else src.dtype
        for start in range(0, len(src), batch_size):
            stop = start + batch_size
            g.add_edges_from(
                np.array((src[start:stop], dst[start:stop]), dtype=dtype).T
            )
        del src, dst
        if self.self_loop:
            for start in range(0, num_nodes, batch_size):
                nodes = np.arange(start, min(start + batch_size, num_nodes))
                g.add_edges_from(np.column_stack((nodes, nodes)))

        # Assign node features, labels, and masks
        for i in range(feat.shape[0]):
            g.add_node(
                i,
                feat=feat[i],
                label=int(labels[i]),
                train_mask=(split[i] == 1),
                val_mask=(split[i] == 2),
                test_mask=(split[i] == 3),
            )

        self._g = g
        self._num_classes = int(np.max(labels) + 1)

        if self.verbose:
            print("Loaded Reddit dataset:")
            print(f"  NumNodes: {g.number_of_nodes()}")
            print(f"  NumEdges: {g.number_of_edges()}")
            print(f"  NumFeats: {feat.shape[1]}")
            print(f"  NumClasses: {self._num_classes}")

    def __getitem__(self, idx):
        if idx != 0:
            raise IndexError("RedditDataset only contains one graph")
        return self._g if self._transform is None else self._transform(self._g)

    def __len__(self):
        return 1

    @property
    def num_classes(self):
        return self._num_classes
