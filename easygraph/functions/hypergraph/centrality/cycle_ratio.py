import itertools

import easygraph as eg


__all__ = [
    "my_all_shortest_paths",
    "getandJudgeSimpleCircle",
    "getSmallestCycles",
    "StatisticsAndCalculateIndicators",
    "cycle_ratio_centrality",
]


def my_all_shortest_paths(G, source, target):
    """Yield all shortest paths and warn once for a missing endpoint."""
    from easygraph.functions._node_checks import warn_missing
    from easygraph.functions.basic.predecessor_path_based import _predecessors

    if source not in G:
        warn_missing(source, "Source node")
        return
    if target not in G:
        warn_missing(target, "Target node")
        return
    pred, _ = _predecessors(G, source, target)
    if target not in pred:
        raise eg.EasyGraphNoPath(
            f"Target {target} cannot be reached from given sources"
        )
    sources = {source}
    seen = {target}
    stack = [[target, 0]]
    top = 0
    while top >= 0:
        node, i = stack[top]
        if node in sources:
            yield [p for p, n in reversed(stack[: top + 1])]
        if len(pred[node]) > i:
            stack[top][1] = i + 1
            next = pred[node][i]
            if next in seen:
                continue
            else:
                seen.add(next)
            top += 1
            if top == len(stack):
                stack.append([next, 0])
            else:
                stack[top][:] = [next, 0]
        else:
            seen.discard(node)
            top -= 1


def getandJudgeSimpleCircle(objectList, G):  # 这里添加 G 作为参数
    numEdge = 0
    for eleArr in list(itertools.combinations(objectList, 2)):
        if G.has_edge(eleArr[0], eleArr[1]):
            numEdge += 1
    if numEdge != len(objectList):
        return False
    else:
        return True


def getSmallestCycles(G, NodeGirth, Coreness, DEF_IMPOSSLEN):
    """Yield the union of shortest cycles through each vertex, updating its girth."""
    nodes = [u for u in G.nodes if NodeGirth[u] != 0]
    try:
        nodes = sorted(nodes)
    except TypeError:
        pass  # Use insertion order for incomparable labels.
    order = {u: i for i, u in enumerate(nodes)}

    # Every triangle is a shortest cycle. Visit each one once.
    for u in nodes:
        later = [v for v in G.neighbors(u) if v in order and order[u] < order[v]]
        later.sort(key=order.get)
        for v, w in itertools.combinations(later, 2):
            if G.has_edge(v, w):
                NodeGirth[u] = NodeGirth[v] = NodeGirth[w] = 3
                yield (u, v, w)

    residual = [u for u in nodes if NodeGirth[u] == DEF_IMPOSSLEN]
    if not residual:
        return

    # Only adjacency matters for simple cycles. Work on independent rows so
    # that removing an edge never changes the caller's graph or its attributes.
    work = eg.Graph()
    work.add_nodes_from(nodes)
    work.add_edges_from(
        (u, v)
        for u in nodes
        for v in G.neighbors(u)
        if v in order and order[u] < order[v]
    )
    adj = work.adj
    visited = set()
    # A single edge can have exponentially many shortest detours, none of
    # which need be shortest for a vertex. Find the girths before listing ties.
    edges = []
    for u in residual:
        if u in visited:
            continue
        for v in list(adj[u]):
            if v in visited:
                continue
            work.remove_edge(u, v)
            _, distance = eg.predecessor(
                work, u, v, cutoff=max(NodeGirth[u], NodeGirth[v]) - 1, return_seen=True
            )
            work.add_edge(u, v)
            length = distance + 1 if distance >= 0 else DEF_IMPOSSLEN
            if distance >= 0:
                edges.append((u, v, length))

            # Every cycle using a degree-two chain uses the entire chain.
            # One edge therefore supplies the distance for both ends as well.
            for node, previous in ((u, v), (v, u)):
                while node not in visited and len(adj[node]) == 2:
                    NodeGirth[node] = length
                    visited.add(node)
                    a, b = adj[node]
                    previous, node = node, b if previous == a else a
                NodeGirth[node] = min(NodeGirth[node], length)
            if u in visited:
                break
        visited.add(u)

    # Deduplicate by previously enumerated edges, without retaining cycles.
    # A shorter cycle through a shared edge does not cover a longer one.
    covered = {}
    for u, v, length in edges:
        if length not in (NodeGirth[u], NodeGirth[v]):
            continue
        work.remove_edge(u, v)
        for path in my_all_shortest_paths(work, u, v):
            if not any(covered.get(pair) == length for pair in zip(path, path[1:])):
                yield tuple(sorted(path, key=order.get))
        work.add_edge(u, v)
        covered[u, v] = covered[v, u] = length


def StatisticsAndCalculateIndicators(SmallestCyclesOfNodes, CycLenDict, SmallestCycles):
    NumSmallCycles = len(SmallestCycles)
    for cyc in SmallestCycles:
        lenCyc = len(cyc)
        CycLenDict[lenCyc] += 1
        for nod in cyc:
            SmallestCyclesOfNodes[nod].add(cyc)
    CycleRatio = {}  # 这里将 CycleRatio 作为局部变量
    for objNode, SmaCycs in SmallestCyclesOfNodes.items():
        if len(SmaCycs) == 0:
            continue
        cycleNeighbors = set()
        NeiOccurTimes = {}
        for cyc in SmaCycs:
            for n in cyc:
                if n in NeiOccurTimes.keys():
                    NeiOccurTimes[n] += 1
                else:
                    NeiOccurTimes[n] = 1
            cycleNeighbors = cycleNeighbors.union(cyc)
        cycleNeighbors.remove(objNode)
        del NeiOccurTimes[objNode]
        sum = 0
        for nei in cycleNeighbors:
            sum += float(NeiOccurTimes[nei]) / len(SmallestCyclesOfNodes[nei])
        CycleRatio[objNode] = sum + 1
    return CycleRatio


def cycle_ratio_centrality(G):
    """
    Parameters
    ----------
    G :   eg.Graph

    Returns
    -------
    cycle ratio centrality of each node in G : dict

    Example
    -------
    >>> G = eg.Graph()
    >>> G.add_edges([(1, 2), (1, 3), (1, 4), (2, 3), (2, 4), (3, 4), (1, 5), (2, 5)])
    >>> cycle_ratio_centrality(G)
    {1: 4.083333333333333, 2: 4.083333333333333, 3: 2.6666666666666665, 4: 2.6666666666666665, 5: 1.5}

    """
    DEF_IMPOSSLEN = G.number_of_nodes() + 1
    Coreness = dict(zip(G.nodes, eg.k_core(G)))
    NodeGirth = {u: DEF_IMPOSSLEN if k >= 2 else 0 for u, k in Coreness.items()}
    SmallestCyclesOfNodes = {u: set() for u in G.nodes}
    CycLenDict = dict.fromkeys(range(3, DEF_IMPOSSLEN), 0)

    SmallestCycles = set(getSmallestCycles(G, NodeGirth, Coreness, DEF_IMPOSSLEN))
    cycle_ratio = StatisticsAndCalculateIndicators(
        SmallestCyclesOfNodes, CycLenDict, SmallestCycles
    )
    return cycle_ratio
