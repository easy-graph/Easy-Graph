"""Check each public result, track actual CUDA kernel devices, and time hot calls.

Run once per placement in a fresh process. The optional profiler is separate
from timing. Times include eager consumption of the result on the host.
"""
import argparse
import collections.abc
import json
import math
import os
from pathlib import Path
import statistics
import time

import easygraph as eg
import networkx as nx
import numpy as np


def fixture(n, seed, kind="random"):
    if kind == "circulant":
        undirected = nx.circulant_graph(n, [1, 2, 3, 33, 257])
        undirected.remove_edges_from(list(nx.selfloop_edges(undirected)))
    else:
        undirected = nx.gnm_random_graph(n, 3 * n, seed=seed)
        undirected.add_edges_from((i, (i + 1) % n) for i in range(n - 1))
    u, d = nx.Graph(), nx.DiGraph()
    eu, ed = eg.Graph(), eg.DiGraph()
    for g in (u, d, eu, ed):
        g.add_nodes_from(range(n))
    for a, b in sorted(undirected.edges()):
        weight = 1 + (13 * a + 7 * b) % 11
        for g in (u, d, eu, ed):
            g.add_edge(a, b, weight=weight)
        if a % 3 == 0:
            for g in (d, ed):
                g.add_edge(b, a, weight=weight)
    return u, d, eu, ed


def scores(values, graph):
    if isinstance(values, collections.abc.Mapping):
        return dict(values)
    return {graph.index2node[i]: float(value) for i, value in enumerate(values)}


def groups(components):
    return sorted(sorted(component) for component in components)


def forest(tree, graph):
    checked = nx.Graph()
    checked.add_nodes_from(tree.nodes)
    edges = tree.edges(data=True) if isinstance(tree, nx.Graph) else tree.edges
    for u, v, data in edges:
        weight = data.get('weight', 1)
        if not graph.has_edge(u,v) or graph[u][v].get('weight', 1) != weight:
            raise AssertionError("forest edge is absent from the input or has a different weight")
        checked.add_edge(u, v, weight=weight)
    return (sorted(checked), groups(nx.connected_components(checked)), checked.number_of_edges(),
            checked.size(weight='weight'), nx.is_forest(checked))


def hierarchy(graph):
    result = {}
    for node in graph:
        neighbors = list(graph[node])
        if len(neighbors) <= 1:
            result[node] = 0.
        else:
            c = np.array([nx.local_constraint(graph, node, t) for t in neighbors])
            p = c / c.sum()
            result[node] = sum(p * np.log(len(p) * p)) / np.log(len(p))
    return result


def cases(u,d,eu,ed):
    n = len(u)
    sources = list(range(min(n,4)))
    yield 'PageRank', lambda: dict(eg.pagerank(ed,alpha=.85,weight=None,tol=1e-10,max_iter=1000)), lambda: nx.pagerank(d,weight=None,tol=1e-13,max_iter=1000)
    yield 'Betweenness', lambda: scores(eg.betweenness_centrality(eu),eu), lambda: nx.betweenness_centrality(u)
    yield 'Closeness',lambda:scores(eg.closeness_centrality(eu),eu),lambda:nx.closeness_centrality(u)
    yield 'LCC',lambda:dict(eg.clustering(eu)),lambda:nx.clustering(u)
    yield 'WCC',lambda:groups(eg.connected_components(eu)),lambda:groups(nx.connected_components(u))
    yield 'SCC',lambda:groups(eg.strongly_connected_components(ed)),lambda:groups(nx.strongly_connected_components(d))
    yield 'K-Core',lambda:scores(eg.k_core(eu),eu),lambda:nx.core_number(u)
    yield 'BFS',lambda:dict(eg.bfs(eu,0)),lambda:dict(nx.single_source_shortest_path_length(u,0))
    yield 'Dijkstra',lambda:dict(eg.single_source_dijkstra(eu,0)),lambda:nx.single_source_dijkstra_path_length(u,0)
    yield 'Bellman-Ford',lambda:{s:dict(v) for s,v in eg.multi_source_bellman_ford(eu,sources).items()},lambda:{s:nx.single_source_bellman_ford_path_length(u,s) for s in sources}
    yield 'SSSP',lambda:{s:dict(v) for s,v in eg.multi_source_dijkstra(eu,sources).items()},lambda:{s:nx.single_source_dijkstra_path_length(u,s) for s in sources}
    yield 'MST',lambda:forest(eg.minimum_spanning_tree(eu),u),lambda:forest(nx.minimum_spanning_tree(u),u)
    yield 'Effective size',lambda:dict(eg.effective_size(eu)),lambda:nx.effective_size(u)
    yield 'Efficiency',lambda:dict(eg.efficiency(eu)),lambda:{v:val/u.degree(v) for v,val in nx.effective_size(u).items()}
    yield 'Constraint',lambda:dict(eg.constraint(eu)),lambda:nx.constraint(u)
    yield 'Hierarchy',lambda:dict(eg.hierarchy(eu)),lambda:hierarchy(u)


def public_cases(n,seed,kind="random"):
    u,d,eu,ed = fixture(n,seed,kind)
    overrides = {}
    if kind == "circulant":
        # All vertices are equivalent under rotation. The sum of unnormalized
        # betweennesses is the sum over unordered pairs of (distance - 1),
        # even when multiple shortest paths tie.
        distance_sum = sum(nx.single_source_shortest_path_length(u,0).values())
        bc = (distance_sum - (n-1)) / ((n-1)*(n-2))
        close = (n-1) / distance_sum
        overrides["Betweenness"] = lambda: dict.fromkeys(u,bc)
        overrides["Closeness"] = lambda: dict.fromkeys(u,close)
        size = nx.effective_size(u,nodes=[0])[0]
        constraint = nx.constraint(u,nodes=[0])[0]
        local = np.array([nx.local_constraint(u,0,v) for v in u[0]])
        fractions = local/local.sum()
        h = np.sum(fractions*np.log(len(local)*fractions))/np.log(len(local))
        overrides["Effective size"] = lambda: dict.fromkeys(u,size)
        overrides["Efficiency"] = lambda: dict.fromkeys(u,size/u.degree(0))
        overrides["Constraint"] = lambda: dict.fromkeys(u,constraint)
        overrides["Hierarchy"] = lambda: dict.fromkeys(u,h)
    # Materialize lazy components in the measured call. Validation-only work
    # for forests, score vectors and component labels runs outside the clock.
    direct = {
        "Betweenness": (lambda: eg.betweenness_centrality(eu), lambda x: scores(x,eu)),
        "Closeness": (lambda: eg.closeness_centrality(eu), lambda x: scores(x,eu)),
        "K-Core": (lambda: eg.k_core(eu), lambda x: scores(x,eu)),
        "MST": (lambda: eg.minimum_spanning_tree(eu), lambda x: forest(x,u)),
        "WCC": (lambda: list(eg.connected_components(eu)), groups),
        "SCC": (lambda: list(eg.strongly_connected_components(ed)), groups),
    }
    for name,fn,oracle in cases(u,d,eu,ed):
        fn, normalize = direct.get(name,(fn,lambda x:x))
        yield name,fn,overrides.get(name,oracle),normalize


def assert_equal(a,b):
    if isinstance(b,dict):
        assert a.keys()==b.keys()
        for k in b:
            assert_equal(a[k],b[k])
    elif isinstance(b,(tuple,list)):
        assert len(a)==len(b)
        for left,right in zip(a,b):
            assert_equal(left,right)
    elif isinstance(b,(int,bool,np.integer)):
        assert a==b
    else:
        assert math.isclose(a,b,rel_tol=1e-6,abs_tol=1e-8) or (math.isnan(a) and math.isnan(b)), (a,b)


def profile_devices(calls, count):
    """Measure real, completed kernels directly through NVIDIA CUPTI."""
    import ctypes
    import cupy as cp
    from cupti import cupti

    kind = cupti.ActivityKind.CONCURRENT_KERNEL
    records = []

    def completed(batch):
        records.extend((r.device_id, r.start, r.end) for r in batch if r.kind == kind)

    def synchronize():
        for device in range(count):
            with cp.cuda.Device(device):
                cp.cuda.runtime.deviceSynchronize()

    synchronize()
    cupti.activity_register_callbacks(lambda: (8 * 1024 * 1024, 0), completed)
    cupti.activity_enable(kind)
    try:
        # A completed device barrier and CUPTI flush delimit adjacent calls.
        # GPU and host clocks may differ at sub-millisecond boundaries.
        cupti.activity_flush_all(1)
        if records:
            raise RuntimeError("Unexpected kernel before the first profiled call")
        for fn, row in calls:
            records.clear()
            fn()
            synchronize()
            cupti.activity_flush_all(1)
            counts = {}
            for device, first, last in records:
                if not 0 < first <= last:
                    raise RuntimeError(f"Incomplete kernel record for {row['function']}")
                counts[device] = counts.get(device, 0) + 1
            dropped = ctypes.c_size_t()
            cupti.activity_get_num_dropped_records(0, 0, ctypes.addressof(dropped))
            if dropped.value:
                raise RuntimeError(f"CUPTI dropped {dropped.value} activity records")
            row['kernel_counts'] = counts
    finally:
        cupti.activity_disable(kind)
        cupti.finalize()



def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--count',type=int,default=1)
    p.add_argument('--nodes',type=int,default=128)
    p.add_argument("--graph",choices=("random","circulant"),default="random")
    p.add_argument('--seed',type=int,default=12082026)
    p.add_argument('--repeats',type=int,default=5)
    p.add_argument('--only',nargs='+')
    p.add_argument('--backend',choices=('cooperative','auto','legacy','cpu'),default='cooperative')
    p.add_argument('--profile',action='store_true',help='collect device kernel counts after timing (requires cupti-python matching CUDA)')
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.backend in ('cooperative','auto'):
        eg.gpu.enable(devices=tuple(range(a.count)) if a.backend=='cooperative' else None)
    elif a.backend=='cpu':
        os.environ['EASYGRAPH_ENABLE_GPU']='FALSE'
    else:
        os.environ['EASYGRAPH_ENABLE_GPU']='TRUE'
    data={'backend':a.backend,'count':a.count,'nodes':a.nodes,'seed':a.seed,'graph':a.graph,
          'CUDA_VISIBLE_DEVICES':os.environ.get('CUDA_VISIBLE_DEVICES'),'rows':[]}
    to_profile=[]
    for name,fn,oracle,normalize in public_cases(a.nodes,a.seed,a.graph):
        if a.only and name not in a.only:
            continue
        row={'function':name,'wall_ms':[]}
        try:
            expected=oracle()
            for _ in range(a.repeats+1):
                start=time.perf_counter_ns()
                result=fn()
                row['wall_ms'].append((time.perf_counter_ns()-start)/1e6)
                assert_equal(normalize(result),expected)
            row['median_ms']=statistics.median(row['wall_ms'][1:])
            row['p95_ms']=float(np.percentile(row['wall_ms'][1:],95))
            row['decision']=eg.gpu.last_execution() if a.backend in ('cooperative','auto') else None
            if a.profile:
                to_profile.append((fn,row))
            row['correct']=True
        except Exception as e:
            import traceback
            row.update(correct=False,error=repr(e),traceback=traceback.format_exc())
        data['rows'].append(row)
        a.output.write_text(json.dumps(data,indent=2))
        print(name,row.get('median_ms'),row.get('kernel_counts'),row.get('error'),flush=True)
    if to_profile:
        profile_devices(to_profile, a.count)
        a.output.write_text(json.dumps(data,indent=2))
        print('CUDA kernel counts', {r['function']: r['kernel_counts'] for _, r in to_profile}, flush=True)
    if not all(r['correct'] for r in data['rows']):
        raise SystemExit(1)


if __name__=='__main__':
    main()
