import easygraph as eg

from easygraph.functions._node_checks import selected_nodes as _selected_nodes


__all__ = [
    "plot_Followers",
    "plot_Connected_Communities",
    "plot_Betweenness_Centrality",
    "plot_Neighborhood_Followers",
]


def _plot_cdf(G, SHS, values, title):
    """Plot each nonempty sample at its exact, right-continuous jumps."""
    import matplotlib.pyplot as plt
    import numpy as np

    spanners = _selected_nodes(G.nodes, SHS, strict=False)
    ordinary, selected = [], []
    for node, value in values:
        sample = selected if node in spanners else ordinary
        sample.append(value)

    _, ax = plt.subplots()
    for sample, style, label in (
        (ordinary, "b--", "Ordinary User"),
        (selected, "r", "SH Spanner"),
    ):
        if not sample:
            continue
        x, counts = np.unique(sample, return_counts=True)
        y = np.cumsum(counts) / len(sample)
        # Include the first vertical jump, even for a constant sample.
        ax.step(np.r_[x[0], x], np.r_[0.0, y], style, where="post", label=label)
    ax.set(title=title, xlabel=title, ylabel="Cumulative Distribution Function")
    if ordinary or selected:
        ax.legend(loc="lower right")
    plt.show()


# Number of Followers
def plot_Followers(G, SHS):
    """
    Returns the CDF curves of "Number of Followers" of SH spanners and ordinary users in graph G.

    Parameters
    ----------
    G : graph
        A easygraph graph.

    SHS : list
        The SH Spanners in graph G.

    Returns
    -------
    plt : CDF curves
        the CDF curves of "Number of Followers" of SH spanners and ordinary users in graph G.
    """
    _plot_cdf(G, SHS, G.degree().items(), "Number of Followers")


# Number of Connected Communities
def plot_Connected_Communities(G, SHS):
    """
    Returns the CDF curves of "Number of Connected Communities" of SH spanners and ordinary users in graph G.

    Parameters
    ----------
    G : graph
        A easygraph graph.

    SHS : list
        The SH Spanners in graph G.

    Returns
    -------
    plt : CDF curves
        the CDF curves of "Number of Connected Communities" of SH spanners and ordinary users in graph G.
    """
    community = {
        node: label for label, members in eg.LPA(G).items() for node in members
    }
    counts = ((node, len({community[v] for v in G.neighbors(node)})) for node in G)
    _plot_cdf(G, SHS, counts, "Number of Connected Communities")


# Betweenness Centrality
def plot_Betweenness_Centrality(G, SHS):
    """
    Returns the CDF curves of "Betweenness Centralitys" of SH spanners and ordinary users in graph G.

    Parameters
    ----------
    G : graph
        A easygraph graph.

    SHS : list
        The SH Spanners in graph G.

    Returns
    -------
    plt : CDF curves
        the CDF curves of "Betweenness Centrality" of SH spanners and ordinary users in graph G.
    """
    scores = eg.betweenness_centrality(G)
    values = ((node, scores[i]) for node, i in G.node_index.items())
    _plot_cdf(G, SHS, values, "Betweenness Centrality")


# Arg. Number of Followers of the Neighborhood Users
def plot_Neighborhood_Followers(G, SHS):
    """
    Returns the CDF curves of "Arg. Number of Followers of the Neighborhood Users" of SH spanners and ordinary users in graph G.
    Nodes with no neighbors contribute zero to their group's sample.

    Parameters
    ----------
    G : graph
        A easygraph graph.

    SHS : list
        The SH Spanners in graph G.

    Returns
    -------
    plt : CDF curves
        the CDF curves of "Arg. Number of Followers of the Neighborhood Users
        " of SH spanners and ordinary users in graph G.
    """
    degree = G.degree()

    def neighborhood_means():
        for node in G:
            total = count = 0
            for neighbor in G.neighbors(node):
                total += degree[neighbor]
                count += 1
            yield node, total / count if count else 0

    _plot_cdf(
        G,
        SHS,
        neighborhood_means(),
        "Arg. Number of Followers of the Neighborhood Users",
    )
