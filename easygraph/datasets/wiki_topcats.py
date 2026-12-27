"""Wikipedia Top Categories Dataset (wiki-topcats)

This dataset is a directed graph of Wikipedia articles restricted to
top-level categories (at least 100 articles), capturing the largest
strongly connected component.

Statistics:
- Nodes: 1,791,489
- Edges: 28,511,807
- Categories: 17,364
- Overlapping labels per node

Source:
H. Yin, A. Benson, J. Leskovec, D. Gleich.
"Local Higher-order Graph Clustering", KDD 2017
Data: https://snap.stanford.edu/data/wiki-topcats.html
"""

import easygraph as eg

from easygraph.datasets._snap import download_gzip
from easygraph.datasets.graph_dataset_base import EasyGraphBuiltinDataset
from easygraph.datasets.utils import download


_EDGES = "wiki-topcats.txt.gz"
_CATEGORIES = "wiki-topcats-categories.txt.gz"
_NAMES = "wiki-topcats-page-names.txt.gz"


def _read_names(nodes, lines, numbered=None):
    for attrs in nodes.values():
        attrs["name"] = ""
    for index, line in enumerate(lines):
        title = line.strip()
        if not title:
            continue
        if numbered is not False:
            fields = title.split(maxsplit=1)
            if numbered is None:
                numbered = len(fields) == 2 and fields[0].isdecimal()
            elif not fields[0].isdecimal():
                # A numeric title looked like an ID. Discard tentative names
                # and replay by original line number, including blank lines.
                lines.seek(0)
                return _read_names(nodes, lines, numbered=False)
            if numbered:
                index = int(fields[0])
                title = fields[1] if len(fields) == 2 else ""
        if index in nodes:
            nodes[index]["name"] = title


def _read_categories(nodes, lines):
    for attrs in nodes.values():
        attrs["label"] = []
    for line in lines:
        if not line.strip():
            continue
        category, members = line.split(";", 1)
        category = category.strip()
        for node in map(int, members.replace(";", " ").split()):
            if node in nodes:
                nodes[node]["label"].append(category)


class WikiTopCatsDataset(EasyGraphBuiltinDataset):
    """Wikipedia Top Categories Snapshot from 2011 (SNAP)"""

    def __init__(self, raw_dir=None, force_reload=False, verbose=True, transform=None):
        super(WikiTopCatsDataset, self).__init__(
            name="wiki_topcats",
            url="https://snap.stanford.edu/data/wiki-topcats.txt.gz",
            raw_dir=raw_dir,
            force_reload=force_reload,
            verbose=verbose,
            transform=transform,
        )

    def _download(self):
        # Defer downloading until process() can validate and build in one pass.
        self._refresh = self._force_reload

    def download(self):
        self._read_files(self._force_reload)

    def _read_files(self, force, graph_type=None):
        metadata = {_CATEGORIES: _read_categories, _NAMES: _read_names}
        files = {
            name: self.url.replace(_EDGES, name) for name in (_EDGES, *metadata)
        }
        return download_gzip(
            download,
            self.raw_dir,
            files,
            graph_type=graph_type,
            metadata=metadata,
            force=force,
        )

    def process(self):
        G = self._read_files(self._refresh, eg.DiGraph)
        self._refresh = False
        if self.verbose:
            print(
                f"Loaded graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges"
            )

        self._graph = G
        self._graphs = [G]
        self._processed = True

    def __getitem__(self, idx):
        if idx != 0:
            raise IndexError("WikiTopCatsDataset only contains one graph")
        return self._graph if self._transform is None else self._transform(self._graph)

    def __len__(self):
        return 1
