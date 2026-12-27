import random
import warnings

import numpy as np

from tqdm import tqdm

from easygraph.utils import *


__all__ = ["node2vec"]


@not_implemented_for("multigraph")
def node2vec(
    G,
    dimensions=128,
    walk_length=80,
    num_walks=10,
    p=1.0,
    q=1.0,
    weight_key=None,
    workers=None,
    **skip_gram_params,
):
    """Graph embedding via Node2Vec.

    Parameters
    ----------
    G : easygraph.Graph or easygraph.DiGraph

    dimensions : int
        Embedding dimensions, optional(default: 128)

    walk_length : int
        Number of nodes in each walk, optional(default: 80)

    num_walks : int
        Number of walks per node, optional(default: 10)

    p : float
        The return hyper parameter, optional(default: 1.0)

    q : float
        The input parameter, optional(default: 1.0)

    weight_key : string or None (default: None)
        Key for nonnegative edge weights. Walks stop at nodes with no
        positive outgoing weight.

    workers : int or None, optional(default : None)
        Number of workers generating random walks. None runs in the caller.

    skip_gram_params : dict
        Pass Word2Vec options as keyword arguments. Defaults are sg=1,
        min_count=1 and vector_size=dimensions. A seed also controls the
        walks and selects single-worker training for reproducibility.
        Nodes filtered by an explicit min_count are omitted with a warning.
        If this removes every node, both result dictionaries are empty.
        An empty graph or zero walks still raises RuntimeError.

    Returns
    -------
    embedding_vector : dict
        The embedding vector of each node

    most_similar_nodes_of_node : dict
        The most similar nodes of each node and its similarity

    Examples
    --------

    >>> node2vec(G,
    ...          dimensions=128, # The graph embedding dimensions.
    ...          walk_length=80, # Walk length of each random walks.
    ...          num_walks=10, # Number of random walks.
    ...          p=1.0, # The `p` possibility in random walk in [1]_
    ...          q=1.0, # The `q` possibility in random walk in [1]_
    ...          weight_key='weight',
    ...          window=10, min_count=1, batch_words=4)

    References
    ----------
    .. [1] https://arxiv.org/abs/1607.00653

    """
    G_index, index_of_node, node_of_index = G.to_index_node_graph()
    walks = simulate_walks(
        G_index,
        walk_length=walk_length,
        num_walks=num_walks,
        p=p,
        q=q,
        weight_key=weight_key,
        seed=skip_gram_params.get("seed"),
        workers=workers,
    )

    model = learn_embeddings(walks=walks, dimensions=dimensions, **skip_gram_params)

    (
        embedding_vector,
        most_similar_nodes_of_node,
    ) = _get_embedding_result_from_gensim_skipgram_model(
        G=G, index_of_node=index_of_node, node_of_index=node_of_index, model=model
    )

    del G_index
    return embedding_vector, most_similar_nodes_of_node


def _get_embedding_result_from_gensim_skipgram_model(
    G, index_of_node, node_of_index, model
):
    embedding_vector = dict()
    most_similar_nodes_of_node = dict()

    def change_string_to_node_from_gensim_return_value(value_including_str):
        # As the return value of gensim model.wv.most_similar includes string index in G_index,
        # the string index should be changed to the original node element in G.
        result = []
        for node_index, value in value_including_str:
            node_index = int(node_index)
            node = node_of_index[node_index]
            result.append((node, value))
        return result

    missing = 0
    for node in G.nodes:
        # Output node names are always strings in gensim
        key = str(index_of_node[node])
        try:
            embedding_vector[node] = model.wv[key]
        except KeyError:
            missing += 1
            continue

        most_similar_nodes = model.wv.most_similar(key)
        most_similar_nodes_of_node[
            node
        ] = change_string_to_node_from_gensim_return_value(most_similar_nodes)

    if missing:
        warnings.warn(
            f"Word2Vec omitted {missing} node(s) from its vocabulary. Check min_count.",
            stacklevel=3,
        )
    return embedding_vector, most_similar_nodes_of_node


def simulate_walks(
    G, walk_length, num_walks, p, q, weight_key=None, seed=None, workers=None
):
    # Prepare once so workers never need the graph or its unrelated attributes.
    tables = _preprocess_transition_probs(G, p, q, weight_key)
    if workers is None or workers == 1:
        return _walk_rounds(tables, walk_length, num_walks, seed)

    from joblib import Parallel
    from joblib import delayed

    groups = np.array_split(range(num_walks), workers)
    batches = Parallel(n_jobs=workers)(
        delayed(_walk_rounds)(
            tables,
            walk_length,
            len(group),
            None if seed is None else int(seed) + int(group[0]),
        )
        for group in groups
        if len(group)
    )
    return [walk for batch in batches for walk in batch]


def _walk_rounds(tables, walk_length, num_walks, seed):
    neighbors, alias_nodes, alias_edges = tables
    walks = []
    nodes = list(neighbors)
    for walk_iter in tqdm(range(num_walks)):
        # A seeded round is independent of how workers split the rounds.
        if seed is None:
            rng = None
            random.shuffle(nodes)
        else:
            rng = random.Random(int(seed) + walk_iter)
            nodes = list(neighbors)
            rng.shuffle(nodes)
        for node in nodes:
            walks.append(
                _node2vec_walk(
                    neighbors,
                    walk_length=walk_length,
                    start_node=node,
                    alias_nodes=alias_nodes,
                    alias_edges=alias_edges,
                    rng=rng,
                )
            )

    return walks


def _preprocess_transition_probs(G, p, q, weight_key=None):
    if not (p > 0 and q > 0):
        raise ValueError("p and q must be positive")
    neighbors = {}
    weights = {}
    alias_nodes = {}

    for node in G.nodes:
        row = sorted(G.neighbors(node))
        neighbors[node] = row
        if weight_key is None:
            weights[node] = [1.0] * len(row)
        else:
            weights[node] = [G[node][nbr][weight_key] for nbr in row]
        alias_nodes[node] = _alias_setup(weights[node])

    # With no return or outward bias every step uses the first-step table.
    if p == q == 1:
        return neighbors, alias_nodes, None

    # Outgoing rows cover both orientations of each undirected edge.
    alias_edges = {}
    for src, row in neighbors.items():
        for dst in row:
            probs = []
            for nbr, weight in zip(neighbors[dst], weights[dst]):
                if nbr == src:
                    weight = weight / p
                elif not G.has_edge(nbr, src):
                    weight = weight / q
                probs.append(weight)
            alias_edges[src, dst] = _alias_setup(probs)
    return neighbors, alias_nodes, alias_edges


def _alias_setup(probs):
    total = sum(map(float, probs))
    if not np.isfinite(total) or any(prob < 0 for prob in probs):
        raise ValueError("Node2Vec needs finite, nonnegative transition weights")
    if total == 0:
        return alias_setup([])
    return alias_setup([float(prob) / total for prob in probs])


def _node2vec_walk(
    neighbors, walk_length, start_node, alias_nodes, alias_edges, rng=None
):
    """
    Simulate a random walk starting from start node.
    """
    walk = [start_node]

    while len(walk) < walk_length:
        cur = walk[-1]
        if len(walk) == 1 or alias_edges is None:
            table = alias_nodes[cur]
        else:
            table = alias_edges[walk[-2], cur]
        if not len(table[0]):
            break
        walk.append(neighbors[cur][_alias_draw(*table, rng=rng)])

    return walk


def _alias_draw(J, q, rng=None):
    draw = np.random.rand if rng is None else rng.random
    K = len(J)
    kk = int(draw() * K)
    if draw() < q[kk]:
        return kk
    else:
        return J[kk]


def learn_embeddings(walks, dimensions, **skip_gram_params):
    """
    Learn embeddings with Word2Vec.
    """
    from gensim.models import Word2Vec

    walks = [list(map(str, walk)) for walk in walks]

    skip_gram_params.setdefault("vector_size", dimensions)
    skip_gram_params.setdefault("sg", 1)
    skip_gram_params.setdefault("min_count", 1)
    if skip_gram_params.get("seed") is not None:
        skip_gram_params.setdefault("workers", 1)

    if not walks or skip_gram_params["min_count"] <= 1:
        return Word2Vec(walks, **skip_gram_params)

    # Let Gensim apply its vocabulary rules before starting training. An empty
    # vocabulary uses the same missing-node warning as a partially filtered one.
    trim_rule = skip_gram_params.pop("trim_rule", None)
    callbacks = skip_gram_params.pop("callbacks", ())
    model = Word2Vec(**skip_gram_params)
    model.build_vocab(walks, trim_rule=trim_rule)
    if len(model.wv):
        model.train(
            walks,
            total_examples=model.corpus_count,
            total_words=model.corpus_total_words,
            epochs=model.epochs,
            compute_loss=model.compute_loss,
            callbacks=callbacks,
        )
    return model
