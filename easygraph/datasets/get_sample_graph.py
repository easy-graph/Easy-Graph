from pathlib import Path

import easygraph as eg


__all__ = [
    "get_graph_karateclub",
    "get_graph_blogcatalog",
    "get_graph_youtube",
    "get_graph_flickr",
]


def get_graph_karateclub():
    """Returns the undirected graph of Karate Club.

    Returns
    -------
    get_graph_karateclub : easygraph.Graph
        The undirected graph instance of karate club from dataset:
        http://vlado.fmf.uni-lj.si/pub/networks/data/Ucinet/UciData.htm

    References
    ----------
    .. [1] http://vlado.fmf.uni-lj.si/pub/networks/data/Ucinet/UciData.htm

    """
    club1 = {0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 16, 17, 19, 21}

    G = eg.Graph(name="Zachary's Karate Club")
    for row in range(34):
        G.add_node(row + 1, club="Mr. Hi" if row in club1 else "Officer")

    zacharydat = """\
0 1 1 1 1 1 1 1 1 0 1 1 1 1 0 0 0 1 0 1 0 1 0 0 0 0 0 0 0 0 0 1 0 0
1 0 1 1 0 0 0 1 0 0 0 0 0 1 0 0 0 1 0 1 0 1 0 0 0 0 0 0 0 0 1 0 0 0
1 1 0 1 0 0 0 1 1 1 0 0 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 1 1 0 0 0 1 0
1 1 1 0 0 0 0 1 0 0 0 0 1 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
1 0 0 0 0 0 1 0 0 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
1 0 0 0 0 0 1 0 0 0 1 0 0 0 0 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
1 0 0 0 1 1 0 0 0 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
1 1 1 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
1 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1 0 1 1
0 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1
1 0 0 0 1 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
1 0 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
1 1 1 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1 1
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1 1
0 0 0 0 0 1 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
1 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1 1
1 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1 1
1 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1 1
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1 0 1 0 1 0 0 1 1
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1 0 1 0 0 0 1 0 0
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1 1 0 0 0 0 0 0 1 0 0
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1 0 0 0 1
0 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1 1 0 0 0 0 0 0 0 0 1
0 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1 0 1
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1 0 0 1 0 0 0 0 0 1 1
0 1 0 0 0 0 0 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1 1
1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1 1 0 0 1 0 0 0 1 1
0 0 1 0 0 0 0 0 1 0 0 0 0 0 1 1 0 0 1 0 1 0 1 1 0 0 0 0 0 1 1 1 0 1
0 0 0 0 0 0 0 0 1 1 0 0 0 1 1 1 0 0 1 1 1 0 1 1 0 0 1 1 1 1 1 1 1 0"""

    for row, line in enumerate(zacharydat.split("\n")):
        thisrow = [int(b) for b in line.split()]
        for col, entry in enumerate(thisrow):
            if entry == 1:
                G.add_edge(row + 1, col + 1)

    return G


def get_graph_blogcatalog(path=None):
    """Returns the undirected graph of blogcatalog.

    Parameters
    ----------
    path : str or path-like, optional
        MAT file containing the sparse network. Defaults to the packaged sample,
        falling back to ``samples/blogcatalog.mat`` if the sample is missing.

    Returns
    -------
    get_graph_blogcatalog : easygraph.Graph
        The undirected graph instance of blogcatalog from dataset:
        https://github.com/phanein/deepwalk/blob/master/example_graphs/blogcatalog.mat

    References
    ----------
    .. [1] https://github.com/phanein/deepwalk/blob/master/example_graphs/blogcatalog.mat

    """
    from scipy.io import loadmat

    def sparse2graph(x):
        from collections import defaultdict

        G = defaultdict(lambda: set())
        for i, j in zip(*x.tocoo().nonzero()):
            G[i].add(j)
        return {str(k): [str(x) for x in v] for k, v in G.items()}

    if path is None:
        sample = Path("samples") / "blogcatalog.mat"
        path = Path(__file__).parent / sample
        if not path.is_file():
            path = sample
    mat = loadmat(path)
    A = mat["network"]
    data = sparse2graph(A)

    G = eg.Graph()
    for u in data:
        for v in data[u]:
            G.add_edge(u, v)

    # Append isolates without changing the order of connected nodes.
    if len(G) < A.shape[0]:
        G.add_nodes_from(map(str, range(A.shape[0])))
    return G


def get_graph_youtube():
    """Returns the undirected graph of Youtube dataset.

    Returns
    -------
    get_graph_youtube : easygraph.Graph
        The undirected graph instance of Youtube from dataset:
        http://socialnetworks.mpi-sws.mpg.de/data/youtube-links.txt.gz

    References
    ----------
    .. [1] http://socialnetworks.mpi-sws.mpg.de/data/youtube-links.txt.gz

    """
    return _get_graph_links("youtube")


def get_graph_flickr():
    """Returns the undirected graph of Flickr dataset.

    Returns
    -------
    get_graph_flickr : easygraph.Graph
        The undirected graph instance of Flickr from dataset:
        http://socialnetworks.mpi-sws.mpg.de/data/flickr-links.txt.gz

    References
    ----------
    .. [1] http://socialnetworks.mpi-sws.mpg.de/data/flickr-links.txt.gz

    """
    return _get_graph_links("flickr")


def _get_graph_links(name):
    import gzip

    from os import link
    from shutil import copyfileobj
    from tempfile import TemporaryDirectory

    from ._snap import has_data
    from .utils import download

    def publish(source, target):
        try:
            link(source, target)
        except FileExistsError:
            # Another caller can publish a complete file while we decompress.
            if not has_data(target):
                raise

    path = Path("samples") / f"{name}-links.txt"
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        archive = path.with_suffix(".txt.gz")
        with TemporaryDirectory(dir=path.parent) as tmp:
            source = archive
            if not archive.exists():
                source = Path(tmp) / archive.name
                url = f"http://socialnetworks.mpi-sws.mpg.de/data/{archive.name}"
                download(url, path=str(source), overwrite=False)
            extracted = Path(tmp) / path.name
            with gzip.open(source, "rb") as src, extracted.open("wb") as dst:
                copyfileobj(src, dst)
            if not has_data(extracted):
                raise gzip.BadGzipFile(f"Empty edge list in {archive.name}")
            # Publish only complete files, without replacing existing ones.
            if source != archive:
                publish(source, archive)
            publish(extracted, path)

    G = eg.Graph()
    G.add_edges_from_file(file=path)
    return G
