# -*- coding: utf-8 -*-
"""
Created on Tue Dec 21 11:00:36 2021
Updated on Sun Jun 09 12:33:06 2024

Local Search (LS) algorithm proposed in 
Dingyi Shi, Fan Shang, Bingsheng Chen, Paul Expert, Linyuan Lv, H. Eugene Stanley, Renaud Lambiotte, Tim S. Evans, Ruiqi Li, 
Local dominance unveils clusters in networks, Communications Physics, 2024, 7:170 [PDF: https://rdcu.be/dJxY0]

"Hidden directionality unifies community detection and cluster analysis"

@authors: Fan Shang & Tim S. Evans & Ruiqi Li & Dingyi Shi
"""

import os
import random

from datetime import datetime
from queue import Queue

import numpy as np

import easygraph as eg


# from LS_other_function import plot_combination

font = {
    "family": "Times New Roman",
    "style": "italic",
    "weight": "normal",
    "size": 22,
}


def plot_combination(
    x,
    y,
    text,
    x1,
    y1,
    text1,
    center_id,
    subplot_location,
    xlim_start_end,
    ylim_start_end,
    font_location,
    filepath="./",
    dataname="LS_default",
    save=False,
    show=False,
):
    """
    input:
        x：节点的度值(数据类型：list)k
        y：节点的最短路径(数据类型：list)l
        x1：节点按照乘积~{k_i} * ~{l_i}的rank排序 (数据类型：list)
        y1：~{k_i} * ~{l_i}(数据类型：list)
        text：节点的id(数据类型：list)
        filepath：需要存储的文件路径(数据类型：str)
        center_id: LS算法识别的社团中心节点集合(数据类型：list)
        dataname: 当前网络的名称(数据类型：str)
        save：是否需要存储文件(数据类型：boolean)
    return:
       plot
    """

    try:
        import colorsys

        import matplotlib.colors as mc
        import matplotlib.pyplot as plt

        from matplotlib.ticker import MultipleLocator
    except ImportError as exc:
        raise ImportError(
            "plot_combination requires matplotlib to be installed"
        ) from exc

    def adjust_lightness(color, amount=0.5):
        try:
            c = mc.cnames[color]
        except KeyError:
            c = color
        hls_color = colorsys.rgb_to_hls(*mc.to_rgb(c))
        return colorsys.hls_to_rgb(
            hls_color[0], max(0, min(1, amount * hls_color[1])), hls_color[2]
        )

    fig = plt.figure(figsize=(8, 7))
    basecolor = "#FFA900"
    edgecolor = adjust_lightness(basecolor, amount=1)
    left, bottom, width, height = 0.1, 0.1, 0.8, 0.8
    ax = fig.add_axes([left, bottom, width, height])
    for i in range(len(x)):
        # ax.scatter(x[i], y[i], c=basecolor, marker='o', s=200, edgecolor=edgecolor)
        if text[i] in center_id:
            ax.text(
                x[i],
                y[i] + font_location,
                str(text[i]),
                ha="center",
                fontsize=12,
                fontweight="bold",
            )
    ax.scatter(x, y, c=basecolor, marker="o", s=200)

    if np.max(np.array(x)) // 10 < 1:
        x_unit = 1
    else:
        x_unit = np.max(np.array(x)) // 10
    if np.max(np.array(y)) // 10 < 1:
        y_unit = 1
    else:
        y_unit = np.max(np.array(y)) // 10
    x_major_locator = MultipleLocator(x_unit)
    y_major_locator = MultipleLocator(y_unit)
    ax.xaxis.set_major_locator(x_major_locator)
    ax.yaxis.set_major_locator(y_major_locator)
    ax.set_xlim(xlim_start_end[0], max(x) + xlim_start_end[1])
    ax.set_ylim(ylim_start_end[0], max(y) + ylim_start_end[1])
    ax.set_xlabel(r"$k_i$", font)
    ax.set_ylabel(r"$l_i$", font)
    ax.tick_params(labelsize=16)

    font1 = {
        "family": "Times New Roman",
        "style": "italic",
        "weight": "normal",
        "size": 16,
    }
    basecolor = "#A73489"
    edgecolor = adjust_lightness(basecolor, amount=1)
    #     left, bottom, width, height = 0.25,0.595,0.35,0.3 # darkar
    #     left, bottom, width, height = 0.18,0.55,0.35,0.3 # Abidjan
    #     left, bottom, width, height = 0.25,0.55,0.35,0.3 # Beijing
    # 添加子图
    left, bottom, width, height = (
        subplot_location[0],
        subplot_location[1],
        subplot_location[2],
        subplot_location[3],
    )
    ax1 = fig.add_axes([left, bottom, width, height])
    # 对x1,y1进行log-log处理
    x1_new = np.log(np.array(x1) + 1)
    y1_new = []
    y1_min = min(filter(lambda x: x > 0, y1))
    for i in range(len(y1)):
        if y1[i] != 0:
            y1_new.append(np.log(y1[i]))
        else:
            y1_new.append(np.log(y1_min / np.e))
    # for i in range(len(x1_new)):
    #     #     if text1[i] in center_id:
    #     #         ax1.scatter(x1_new[i], y1_new[i], color=basecolor, marker='^', s=20, edgecolor=edgecolor)
    #     #     else:
    #     #         ax1.scatter(x1_new[i], y1_new[i], color=basecolor, marker='o', s=2, edgecolor=edgecolor)
    #     # #             ax1.text(x1_new[i], y1_new[i]-0.1, str(int(text1[i])), ha='center', fontsize=10,fontweight='bold')
    ax1.scatter(x1_new, y1_new, color=basecolor, marker="o", s=2)
    center_x = []
    center_y = []
    for i in range(len(x1_new)):
        if text1[i] in center_id:
            center_x.append(x1_new[i])
            center_y.append(y1_new[i])
    ax1.scatter(center_x, center_y, color=basecolor, marker="^", s=20)

    ax1.set_xlabel(r"$\ln \, rank$", font1)
    ax1.set_ylabel(r"$\ln \, ( \~{k_i} \times \~{l_i} ) $", font1)
    ax1.tick_params(labelsize=16)
    fig.tight_layout()
    if save:
        os.makedirs(filepath, exist_ok=True)
        filename = os.path.join(filepath, f"{dataname}.pdf")
        fig.savefig(filename, bbox_inches="tight", dpi=300)
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def max_degree_hierarchy_dag(G, selfloop_nodes=None):
    """
    Create a maximum degree hierarchy DAG from a graph G

    All edges present are from a source node to neighbours which have a larger degree
    and the degree of these neigthbours is is larger than or equal to than the degree
    of all the neighbours of the source vertex.

    The difference from the full_degree_hierarchy_dag method is that this
    does not inlcude links to neighbours which have a higher degree than the source node
    but still that neighbouir has a degree which is less than the largest degree
    of all the neighbours.

        This subroutine create the DAG in Fig.1b in the maintext of our paper

    Input
    -----
    G -- a simple graph of one component

    Return
    ------
    D -- A directed acyclic graph
    """
    D = eg.DiGraph()
    D.add_nodes_from(G)
    # Never change the degree dictionary cached by the input graph.
    degree = dict(G.degree())
    for node in set(selfloop_nodes or ()):
        if node in degree:
            degree[node] += 1
    for v in G:
        neighbors = [w for w in G.neighbors(v) if w != v]
        if neighbors:
            largest = max(map(degree.__getitem__, neighbors))
            if largest >= degree[v]:
                D.add_edges_from(
                    (v, w)
                    for w in neighbors
                    if degree[w] == largest and not D.has_edge(w, v)
                )
    if G.is_directed():
        # Equal-degree arcs can close a cycle with no root. Drop only DFS
        # back edges so acyclic ties remain available to the random tree.
        active = {}
        back_edges = []
        for start in D:
            if start in active:
                continue
            stack = [(start, D.neighbors(start))]
            while stack:
                node, neighbors = stack[-1]
                active[node] = True
                for child in neighbors:
                    if child not in active:
                        stack.append((child, D.neighbors(child)))
                        break
                    if active[child]:
                        back_edges.append((node, child))
                else:
                    active[node] = False
                    stack.pop()
        D.remove_edges_from(back_edges)
    return D


def degree_hierarchy_random_tree(
    G, maximum_tree=True, random_seed=None, selfloop_nodes=None
):
    """
    Create a degree hierarchy tree from a graph G.

    Unless seed=None, this uses a certain random number series to break ties
    where neighbours have same (maximum) degree and they are
    both at the same distance from a root node.

        This subroutine create the DAG comprising all short-dahsed-arrows in Fig.1c in the maintext of our paper

    Input
    -----
    G -- an simple graph of one component
    maximum_tree=True -- If true uses maximum dgree DAG as input, otherwise uses full degree DAG
    random_seed -- an specific integer to determine the random number series
    selfloop_nodes -- In the default setting (None), self-loops are not considered; if not None, self-loop will add influence (degree) to the node

    Return
    ------
    D, tree_edge_list

    D --- A directed acyclic graph (DAG)
    tree_edge_list --- list of edges in terms of node ID used in G of a shortest path tree in G
    """
    rng = random if random_seed is None else random.Random(random_seed)
    if not maximum_tree:
        raise ValueError("Only maximum_tree=True is supported")
    D = max_degree_hierarchy_dag(G, selfloop_nodes)

    node_queue = Queue(maxsize=0)
    outgoing = D.out_degree()
    for root_node in D:
        if outgoing[root_node] == 0:
            D.nodes[root_node].update(
                rootnode=root_node, parentnode=None, distancetoroot=0
            )
            node_queue.put(root_node)

    # All candidate parents at the same depth are processed before their
    # children. A tie can change the parent without enqueuing another path.
    while not node_queue.empty():
        parent_node = node_queue.get()
        parent = D.nodes[parent_node]
        distance = parent["distancetoroot"] + 1
        for node in D.predecessors(parent_node):
            child = D.nodes[node]
            if "distancetoroot" not in child:
                child["distancetoroot"] = distance
                node_queue.put(node)
            elif child["distancetoroot"] != distance or rng.random() < 0.5:
                continue
            child["parentnode"] = parent_node
            child["rootnode"] = parent["rootnode"]
    tree_edge_list = []

    for node in D:
        parent_node = D.nodes[node]["parentnode"]
        if parent_node != None:
            tree_edge_list.append((parent_node, node))

    return D, tree_edge_list


# now we break all ties in Fig.1b (e.g., d->c,d->e; l->b,l->m), and tree_edge_list are short-dahsed-arrows in Fig.1c, and add information (rootnode,parentnode,distoroot), which are useful for community label backpropagation, of nodes in the DAG


# prelimenary functions for computing normalized ki*li (see Supplementary Information)
def get_indicator_rank(x):
    set_x = set(x)
    sorted_x = sorted(set_x, reverse=False)
    set_x_dict = {}
    k = 1
    for i in sorted_x:
        if i not in set_x_dict.keys():
            set_x_dict[i] = k
            k += 1
    rank_x = []
    for i in x:
        rank_x.append(set_x_dict[i])
    return rank_x


def get_square(x):
    square_x = []
    square_x = [np.power(i, 2) for i in x]
    return square_x


# min-max normalization
def standard_data(x):
    x_max = np.max(x)
    x_min = np.min(x)
    if x_max - x_min == 0:
        trans_data = np.array([1 / len(x) for i in range(len(x))])
    else:
        trans_data = (x - x_min) / (x_max - x_min)
    return trans_data


# When there are multi-scale community structure in the network, we may want to get the first-level partion automatically sometimes. Here, we present a very simple algorithm to determine the number of first-level comunity centers: we calculate the differences between consecutive candicates in the decision graph (see Fig. 1f in our paper), and if the gap below a certain candicate is larger than the mean+std, then this gap might be a notable gap (this works relatively well for real networks we tested in our paper) #在存在多尺度社团(Multi-scale community structure)的情况下，根据y之间的差值自动选择第一层级的聚类中心的个数
# You can REPLACE this algorithm by a more rigorous and sophisticaed one, if you want to do automatic multi-scale community detection
# Otherwise, in our default setting, we will give the community partion at the finest resolution
def choose_center(multi_sort):
    y = multi_sort[:, 1]
    delta = []
    for i in range(len(y))[1:]:
        delta.append(abs(y[i] - y[i - 1]))
    # delta = np.array(delta) #
    delta_nozero = [i for i in delta if i != 0]
    if not delta_nozero:
        return 0
    delta_std = np.std(delta_nozero)
    center_num = 0
    for i in range(len(delta)):
        if delta[i] > delta_std + np.mean(delta_nozero):
            center_num = i + 1
            break
    return center_num


def BFS_from_s(G, s, roots):
    """Find the closest leader of higher degree, preferring larger degrees.

    Return (s, -1) if none is reachable. A missing source also issues a
    warning. The distance counts hops along outgoing edges.
    """
    from easygraph.functions._node_checks import warn_missing

    if s not in G:
        warn_missing(s, "Source node")
        return s, -1
    leaders = set(roots)
    for node in leaders:
        if node not in G:
            warn_missing(node, "Leader", "Skipping missing leaders.")
            break
    return _nearest_leader(G, s, leaders, G.degree())


def _nearest_leader(G, source, leaders, degrees):
    seen = {source}
    frontier = [source]
    depth = 0
    while frontier:
        depth += 1
        current, frontier = frontier, []
        for node in current:
            neighbors = (v for v in G.neighbors(node) if v not in seen)
            for v in sorted(neighbors, key=degrees.__getitem__, reverse=True):
                if v in leaders and degrees[v] > degrees[source]:
                    return v, depth
                seen.add(v)
                frontier.append(v)
    return source, -1


def hierarchical_degree_communities(
    G,
    center_num=None,
    auto_choose_centers=False,
    maximum_tree=True,
    isdraw=False,
    seed=None,
    self_loop=False,
    plot_filepath="./",
    plot_dataname="LS_default",
    plot_show=False,
):
    """
    Produces hierarchical degree forest (HDF) of trees and hence communities.
        The main part of our Local Search (LS) algorithm

    Input
    -----
    G -- simple graph for which communities are required
    center_num -- optional target for non-isolated centers. Each connected
        component keeps at least one center. Isolates form their own communities.
    maximum_tree=True -- If true uses maximum dgree DAG as input, otherwise uses full degree DAG
    isdraw=False -- set to True to save the decision graph with Matplotlib
    seed=None -- an integer to use as a seed to break ties at random.  Use None to remove random element
    self_loop -- If true means the self-loop makes sense
    plot_filepath -- directory to save the decision graph when isdraw is True
    plot_dataname -- filename (without extension) for the saved decision graph; saved as "<dataname>.pdf"
    plot_show -- whether to display the decision graph window when isdraw is True

    Output
    ------
    On screen statistics of communities

    """
    # Ensure we work on an EasyGraph Graph copy so downstream methods (e.g., remove_edges_from) exist
    if not hasattr(G, "remove_edges_from"):
        converted = eg.Graph()
        try:
            converted.add_nodes_from(G.nodes)
        except Exception:
            converted.add_nodes_from(G.nodes())
        try:
            converted.add_edges_from(G.edges)
        except Exception:
            converted.add_edges_from(G.edges())
        G = converted
    else:
        G = G.copy()

    # Empty graph
    if not G.nodes:
        print("Warning: Empty graph detected. Returning empty results.")
        D = None
        center_dcd = set()
        y_dcd = set()
        y_partition = []
        grouped_dict = {}
        plot_combination_data = None
        return D, center_dcd, y_dcd, y_partition, grouped_dict, plot_combination_data

    # Every isolate is its own center and community.
    if not G.edges:
        print("Warning: Disconnected graph detected.")
        D = None
        center_dcd = set(G.nodes)
        y_dcd = list(G.nodes)
        y_partition = {node: node for node in G.nodes}
        grouped_dict = {node: [node] for node in G.nodes}
        plot_combination_data = None
        return D, center_dcd, y_dcd, y_partition, grouped_dict, plot_combination_data

    selfloop_edges = []
    if eg.number_of_selfloops(G) > 0:
        selfloop_edges = list(eg.selfloop_edges(G))
        G.remove_edges_from(selfloop_edges)
    selfloop_nodes = []
    for item in selfloop_edges:
        selfloop_nodes.append(item[0])
    if self_loop == False:
        selfloop_nodes = []

    start_time = datetime.now()
    treename = "Hierarchical Maximum Degree Forest"
    # treeabv="HMDF"
    if not maximum_tree:
        treename = "Hierarchical Full Degree Forest"
        # treeabv="HFDF"

    # print ("\n===== "+treename+" seed "+str(seed)+" =====")
    print("\n====Local Search Algorithm (random seed " + str(seed) + ")==========")
    print("Network: " + str(len(G.nodes)) + " nodes," + str(len(G.edges)) + " edges")
    D, tree_edge_list = degree_hierarchy_random_tree(
        G, maximum_tree=maximum_tree, random_seed=seed, selfloop_nodes=selfloop_nodes
    )
    # D is the DAG comprising short-dahsed-arrows in Fig.1c in the main text of our paper
    # print("With "+str(G.number_of_nodes())+" nodes, now left with "+str(len(tree_edge_list))+" edges in tree" )

    from collections import Counter
    from collections import defaultdict

    # Only roots with followers participate in the leader search. Keep
    # singleton trees, and count isolates separately from the requested cut.
    tree_sizes = Counter(D.nodes[node]["rootnode"] for node in D)
    leaders = {root: size for root, size in tree_sizes.items() if size > 1}
    terminal_roots = tree_sizes.keys() - leaders.keys()
    isolates = list(eg.isolates(G)) if terminal_roots else []
    terminal_roots.difference_update(isolates)

    # (1). using Local-BFS to determine the hidden directionalilty of each local leader (i.e., finding its superior among local leaders along the hierarchy & calculate shortest path lengh between it and its superior l_i  #通过local-BFS计算local leader的指向和最短路径
    degrees = G.degree()
    root_decision = {}
    for node in leaders:
        parent, distance = _nearest_leader(G, node, leaders, degrees)
        root_decision[node] = [parent, distance, degrees[node]]

    longest = max((item[1] for item in root_decision.values()), default=-1)
    max_path = longest if longest > -1 else 2
    for node, item in root_decision.items():
        if item[1] == -1:
            terminal_roots.add(node)
            item[1] = max_path

    # Store numerical values separately so node labels keep their type.
    node_plot = root_decision.copy()
    for n in G:
        if n not in node_plot:
            node_plot[n] = [D.nodes[n]["parentnode"], 1, degrees[n]]
    distance, influence = np.asarray([item[1:] for item in node_plot.values()]).T
    distance[influence <= 1] = 1
    degree = get_indicator_rank(influence)
    shortest_path = get_square(distance)
    multi = standard_data(np.asarray(degree)) * standard_data(np.asarray(shortest_path))
    nodeid = list(node_plot)
    # Preserve the original tie-break for comparable labels. Insertion
    # order breaks ties for a mixture of incomparable labels.
    ranked = list(zip(nodeid, multi))
    try:
        ordered = sorted(ranked, key=lambda kv: (kv[1], kv[0]), reverse=True)
    except TypeError:
        ordered = sorted(ranked, key=lambda kv: kv[1], reverse=True)
    if auto_choose_centers:
        center_num = max(
            center_num or 0, choose_center(np.asarray(ordered, dtype=object))
        )
    # (2). Rank leaders before ordinary members. A tree with no superior needs
    # its root even when normalization gives the entire tree a zero score.
    candidates = [
        node
        for node, score in ordered
        if node in terminal_roots or (node in root_decision and score > 0)
    ]
    if center_num and center_num > len(candidates):
        candidates.extend(
            node for node, score in ordered if node not in tree_sizes and score > 0
        )
    centers = set(candidates[:center_num] if center_num else candidates)

    # (3). Link leaders to their superiors.
    for node, (parent, _, _) in root_decision.items():
        D.nodes[node].update(parentnode=parent, rootnode=parent)
    if not terminal_roots.issubset(centers):
        # A coarser cut can omit a whole component. Keep its highest-ranked
        # terminal root first, then fill the remaining places in score order.
        rank = {node: i for i, node in enumerate(candidates)}
        centers.clear()
        for component in eg.connected_components(G):
            roots = terminal_roots.intersection(component)
            if roots:
                center = min(roots, key=rank.__getitem__)
                centers.add(center)
                for root in roots:
                    D.nodes[root]["rootnode"] = center
        for node in candidates:
            if len(centers) >= center_num:
                break
            centers.add(node)

    center_dcd = (
        [node for node, _ in ordered if node in centers] if center_num else candidates
    )
    center_dcd.extend(isolates)
    centers.update(isolates)
    print("The number of local leaders: " + str(len(center_dcd)))
    plot_combination_data = [
        influence,
        distance,
        nodeid,
        list(range(len(ordered))),
        np.asarray([score for _, score in ordered]),
        [label for label, _ in ordered],
        center_dcd,
    ]

    # (4). Superior links strictly increase degree until a center is reached.
    y_partition = {}
    for node in D:
        root = node if node in centers else D.nodes[node]["rootnode"]
        while root not in centers:
            root = D.nodes[root]["rootnode"]
        D.nodes[node]["rootnode"] = root
        y_partition[node] = root
    y_dcd = list(y_partition.values())

    end_time = datetime.now()
    stamp = (end_time - start_time).total_seconds() * 1000
    print("Running Time: %d ms" % stamp)

    # print('The number of community  centers: '+str(center_dcd))
    print("The number of community  centers: " + str(len(plot_combination_data[6])))
    print("The id of the centers are: " + str(plot_combination_data[6]))
    # print('Modularity of the partition by LS: '+str(community.modularity(y_partition, G)))

    print(
        "The decision graph for determining the number of centers, "
        + "where centers are nodes with both a large influence k_i and path length l_i"
        " to other local leaders with a higher influence."
    )

    grouped_dict = defaultdict(list)
    for key, value in y_partition.items():
        grouped_dict[value].append(key)

    # Print partition summary
    if grouped_dict:
        print("Communities (center: members):")
        for center, members in grouped_dict.items():
            print(f"  {center}: {members}")

    # just for better visualization, can be safely modified
    if isdraw == True:
        subplot_location = [0.25, 0.55, 0.35, 0.3]
        xlim_start_end = [0.3, 0.7]
        ylim_start_end = [0.7, 0.3]
        font_location = -0.04
        plot_combination(
            plot_combination_data[0],
            plot_combination_data[1],
            plot_combination_data[2],
            plot_combination_data[3],
            plot_combination_data[4],
            plot_combination_data[5],
            plot_combination_data[6],
            subplot_location,
            xlim_start_end,
            ylim_start_end,
            font_location,
            filepath=plot_filepath,
            dataname=plot_dataname,
            save=True,
            show=plot_show,
        )

    print(
        "Note: If multi-scale community structure, which can be common in real"
        " networks, is of interest, the number of communities at different level can be"
        " explicitly set by some sophisticaed methods or simply by visual inspection"
        " for notable gaps in the decision graph. In the default setting, LS alorithm"
        " returns community partition at the finest level."
    )
    return D, center_dcd, y_dcd, y_partition, grouped_dict, plot_combination_data


def LS_degree_communities(
    G,
    center_num=None,
    auto_choose_centers=False,
    maximum_tree=True,
    isdraw=False,
    seed=None,
    self_loop=False,
    plot_filepath="./",
    plot_dataname="LS_default",
    plot_show=False,
):
    """Alias for hierarchical_degree_communities with the same parameters."""
    return hierarchical_degree_communities(
        G,
        center_num=center_num,
        auto_choose_centers=auto_choose_centers,
        maximum_tree=maximum_tree,
        isdraw=isdraw,
        seed=seed,
        self_loop=self_loop,
        plot_filepath=plot_filepath,
        plot_dataname=plot_dataname,
        plot_show=plot_show,
    )


# if __name__ == '__main__':
#     print("### Simple (extreme) example of network where this method does not produce a unique community ###")
#     G=eg.Graph()
#     #G.add_edges_from(EdgeList)
#     # # load the network data
#     seed = 163
#     G.add_edges_from([ (0,2), (0,3), (0,4), (0,5), (1,2), (1,3), (1,4), (1,5) ])  #here is a simple example
#     # G.add_edges_from([(0, 1), (2, 3), (4, 5)])
#     print(G.nodes)
#     print(type(G.nodes))
#     # If you want to use your own dataset, use to read and set label = "id" e.g. eg.read_gml("your dataset",label="id")
#     # G=eg.read_gml("net_SBM_compact_nb_groups_100_block_size_5_p_in_0.8_k_out_8_i_0.gml",label="id")


#     D, center_dcd, y_dcd, y_partition, grouped_dict, plot_combination_data = hierarchical_degree_communities(G, maximum_tree=True, seed=seed)
#     print("Key represents the community center, and Value represents the nodes within the community.")
#     print(grouped_dict)
#     # hierarchical_degree_communities(G, maximum_tree=False, seed=seed)
#     # print('If there is multi-scale community structure, you can type the number of communities:')
#     # nc = int(input())
#     # hierarchical_degree_communities(G, maximum_tree = True, isdraw = False, seed=seed, center_num=nc)
#     # print("Key represents the community center, and Value represents the nodes within the community.")
#     # print(grouped_dict)

#     # # Other examples
#     # print("\n\n  ### Karate Club Network ###")
#     # G=eg.karate_club_graph()
#     # hierarchical_degree_communities(G, maximum_tree=True, seed=seed)
