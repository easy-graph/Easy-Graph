# 在 EasyGraph 1.7 中使用 GPU

在 `Graph`、`DiGraph`、`GraphC` 或 `DiGraphC` 上调用 `G.run("w1", source=起点, cycles=1)`，可以连续计算 PageRank、弱连通分量、BFS 和加权最短路径。调用返回后就能取结果。没有可用 GPU 时，自动模式可以在 CPU 上完成计算。

## 安装与设备检查

EasyGraph 1.7 支持标准 Python 3.8–3.15。默认安装包带 CPU 扩展。要使用 CuPy，请先确认当前 Python、驱动和 CUDA 版本有[兼容的 CuPy 包](https://docs.cupy.dev/en/stable/install.html)。例如，在支持的 Python 3.10 及以上环境中，可直接安装 EasyGraph 和 CUDA 12 对应的依赖。CUDA 13 则改用 `cuda13`。

```sh
python -m pip install -U 'Python-EasyGraph[cuda12]'
```

`backend="native"` 和 `Session.native` 需要单独构建的 Linux CUDA 扩展。安装 CuPy 不会改变已有扩展的编译选项。源码构建需要 C++ 编译器、CMake 和 pybind11，详见[构建与升级说明](../../scripts/PYTHON_RELEASE.md)。从 1.6.3 迁移时，可查阅[返回值与异常变化](compatibility.md)。

```python
import easygraph as eg

info = eg.gpu.info()
print(info.count, info.supported_count, info.available)
for card in info.devices:
    print(card.id, card.name, card.free_bytes, card.reason, card.idle_reason)
print(info.links)
print(eg.gpu.operators())
```

`count` 是可见卡数，`supported_count` 是初步兼容的卡数，`available` 只列出兼容且确认空闲的逻辑卡号。即使利用率为零，也可能有进程占用显卡。用 `idle_reason` 查看占用或缺少读数的原因。没有可见卡时看 `info.message`。

在分配给自己的设备上，可用 `eg.gpu.info(check=True)` 让 CuPy 在空闲卡上试算。只有 `card.verified is True` 才算该卡通过。`None` 表示未检查，`False` 表示检查失败，具体原因见 `card.reason`。双卡验证要分别确认两张卡，详见[验证清单](verification.md)。

在启动 Python 前设置 `CUDA_VISIBLE_DEVICES`。例如 `CUDA_VISIBLE_DEVICES=3,1` 时，程序内的 0 和 1 分别对应原来的 3 和 1。设为空字符串或 `-1` 可隐藏设备。显式指定 GPU 时，设备不可用会报错。要更换编号顺序，请启动新进程。

## 重复查询同一张图

图在两次查询之间会改动时，把多次调用放在同一个 `with eg.gpu.use():` 作用域内。图固定且装有原生 CUDA 扩展时，可以先在主机上分区，再换起点查询。下例假定已分配 GPU 0。

```python
import easygraph as eg

G = eg.DiGraph()
G.add_weighted_edges_from([("a", "b", 2), ("b", "c", 1), ("a", "c", 8)])
snapshot = eg.gpu.prepare(G, weight="weight", devices=(0,))
for source in ("a", "b"):
    result = eg.gpu.run(snapshot, "w1", source=source, cycles=1, devices=(0,))
    print(result.last("sssp")[source]["c"])  # 依次输出 3 和 1
```

`prepare` 保存调用当时的图。要使用此后改动的边或权重，请重新准备快照。每次 `run` 仍会创建会话、重新计算距离。测第一次查询时应把准备时间计入。更多用法见[分区复用](state.md#reuse-a-host-snapshot-across-runs)。

可以用 `G[u][v]["weight"] = 2` 修改边权。调整邻居顺序时，请用 `remove_edge` 和 `add_edge`。直接对 `G[u]` 的键做 `pop` 再插回会绕过图版本更新，等距节点的返回顺序可能仍沿用旧值。

## 查询里的节点不存在时

```python
import easygraph as eg

G = eg.Graph()
G.add_edge(1, 2)
G.add_node(3)
print(eg.single_source_bfs(G, "1"))  # 提示类型和取值，返回 {}
print(eg.single_source_bfs(G, 1))    # {1: 0, 2: 1}
print(eg.single_source_bfs(G, 3))    # {3: 0}
```

从 CSV 读到的字符串 `"1"` 和整数 `1` 可以表示两个不同的节点。请根据数据的含义选择类型。单源 BFS、Dijkstra 和 Bellman–Ford 遇到缺失的起点时发出一条 `UserWarning` 并返回 `{}`。终点缺失时会提示并返回全部可达距离。终点存在但不可达时，只返回可达距离，无提示。

多源查询保留有效结果。字典结果中，缺失的起点对应空字典，列表和数组等不能作为字典键的输入会被跳过。原生 Dijkstra 的稠密矩阵用整行 `NaN` 占位。按请求顺序返回的中心性分数同样用 `NaN` 占位。按全图节点返回分数的介数中心性跳过缺失的起点。查询不存在的节点所在的连通分量得到空集合。

在 `GraphC` 和 `DiGraphC` 上，`eg.efficiency` 用 CPU 或 `eg.gpu.use(devices=[0])` 时按输入顺序返回数组，重复节点保留每个位置。只用旧环境变量 `EASYGRAPH_ENABLE_GPU=1` 调用原生 CUDA 扩展时，仍按节点返回字典。两种格式中，缺失节点的分数都为 `NaN`。

可以先用 `G.has_node("1")` 或 `G.has_edge("1", 2)` 检查标签，不会触发警告。节点不存在或不能用作字典的键时，这两种查询返回 `False`，两点之间的边数为 0，`G.get_edge_data("1", 2, default=None)` 返回指定的默认值。不传端点时，`G.number_of_edges()` 仍返回全图边数。查询不存在节点的邻居时会提示一次，并返回可直接遍历的空结果。

`G.nodes_subgraph([2, "1", 1])` 只提示一次，按顺序保留节点 2 和 1。旧版 Python 实现在这里会抛出 `KeyError`。需要检查全部标签时，可传入 `strict=True`，遇到缺失节点会抛出 `eg.NodeNotFound`。

批量删边时，`G.remove_edges_from(pairs)` 会跳过不存在的边。在简单图上，`G.remove_edges(pairs)` 遇到第一条不存在的边就抛出 `eg.EdgeNotFound`，已删除的边不会恢复。原有的 `except KeyError` 仍可捕获这个异常。

指定有效终点后，Dijkstra 只返回已经确定的距离。原生多源结果用正无穷表示尚未确定或不可达的点。整行 `NaN` 则表示起点不存在。即使指定了终点，Dijkstra 也要求整张图的边权有限且非负。边权为负时请用 Bellman–Ford。

`eg.eccentricity(G)` 和 `eg.diameter(G)` 默认使用 `weight` 属性，缺失的权重按 1 计算。只关心跳数时加 `weight=None`。Python 与 C++ 图都按这条规则计算。在边权依次为 8、6、2 的链上，加权直径为 16，按跳数为 3。若图里有一个名为 `(1, 2)` 的节点，传 `v=(1, 2)` 查询该节点，传 `v=[1, 2]` 查询两个节点。

`predecessor` 返回最短路径上的全部前驱。若起点缺失，查询全部前驱时会提示并返回 `{}`，同时请求层数时得到 `({}, {})`。若指定了终点，缺失节点会提示并返回 `[]`，同时请求距离时得到 `([], -1)`。起点和终点相同则距离为 0。`cutoff=0` 只包含起点。

显式执行分析序列时，`G.run(...)` 会先检查必需的节点参数，发现无效输入就抛出带说明的 `ValueError`，避免只执行前面几步。算法错误（例如负权环）仍会正常报出。

在 CPU 上用普通 `Graph` 或 `DiGraph` 查询跳数时，指定终点会在发现它时停止。只查起点且可达范围较大时，安装了 C++ 扩展的版本可以复用最短路和中心性使用的邻接表。BFS 忽略边权，每次都重新计算距离。增删节点和边请用 `G.add_edge`、`G.remove_edge` 等公开方法，让图能及时更新缓存。直接增删 `G.adj` 里的键会绕过这些更新。

## 在一张图上连续计算

下例先预览，再实际运行一次。把图和起点换成自己的数据，保留节点编号的类型。W1 默认执行两轮，`cycles=1` 只执行一轮。普通图默认保留原有返回格式，也可以用 `output="array"` 取数组。CSR 图默认返回数组。

`G.run(...)` 和 `eg.gpu.run(G, ...)` 走同一个执行入口。普通图也能用 `G.run([eg.bfs, "sssp"], source="A")` 指定函数顺序，这种列表默认只跑一轮。NetworkX 图和多张图的任务用 `eg.gpu.run(...)`。

```python
import easygraph as eg

G = eg.DiGraph()
G.add_weighted_edges_from([("A", "B", 2), ("B", "C", 1), ("A", "C", 8)])
G.add_node("D")

print(G.run("w1", source="A", cycles=1, dry_run=True))

run = G.run("w1", source="A", cycles=1)
for step in run.steps:
    print(step.operation, step.backend, step.devices, step.elapsed_ms, step.reason)

assert run.last("bfs")["C"] == 1
assert run.last("sssp")["A"]["C"] == 3
assert len(run.last("wcc")) == 2
print(run.last("pr"))
print(run.elapsed_ms, run.cache["bytes"])
```

从 A 到 C 可以直达，所以 BFS 距离为 1。按费用算，经过 B 只需 3，比直达的 8 更便宜。D 没有边，单独构成一个分量。`dry_run=True` 只预览，不执行图算法或占卡。正式运行后查看每一步的实际设备和后端。自动模式会在需要时使用常规实现，`cooperative` 表示 GPU 协作执行。可进一步查看 `step.solver`，例如 `compiled_csr` 和 `verified_device_csr` 都使用预编译的 CUDA 算子。

### 第一次运行要等多久

可以先用 `G.run("w1", source="A", dry_run=True)` 查看设备选择。比较等待时间时，单独记录 Python 启动、建图、第一次运行和重复运行。第一次可能要建立 CUDA 环境和传输图数据。只看重复运行的平均值会低估一次性脚本的耗时。用不同进程测首次调用时，也要说明磁盘上的编译缓存是否已经存在。

W1 默认按论文表 VII 执行两轮，只跑一轮时写明 `cycles=1`。已知分析顺序时，把函数列表一次交给 `G.run`。需要根据结果继续提问时，把同一张图的多次查询放在一个作用域中。下例从 A、B 各做一次 BFS。每次都会重新计算距离，兼容的图数据可以留在显卡上，直到退出作用域。

```python
import easygraph as eg

G = eg.DiGraph([("A", "B"), ("B", "C")])
with eg.gpu.use():
    for start in ("A", "B"):
        walk = G.run([eg.bfs], source=start)
        print(start, walk.last("bfs")["C"], walk.steps[0].backend)
```

保留 Python 图对象本身不能保证复用显存。查看 `backend` 确认每次的实际执行方式。普通函数调用后可立即用 `eg.gpu.last_execution()` 查看最近一次执行信息。

大图只查弱连通分量时，执行器有时会先检查一部分真实边。如果这些边已把所有顶点连在一起，答案就确定了。如果仍有分离的点，执行器会继续看完整图，避免漏掉两部分之间的连接。

### 这次计算留下了多少显存

在 `eg.gpu.use()` 内可以查看当前保留的图数据。退出后，用返回的 `Run` 回看计算结束时的状态。

```python
import easygraph as eg

G = eg.path_graph(4)
with eg.gpu.use(per_device_limit=512 << 20):
    walk = G.run("bfs", source=0)
    assert walk.last("bfs")[3] == 3
    print(eg.gpu.cache_info()["bytes"])
    print(eg.gpu.memory_report())
print(eg.gpu.memory_report(walk))
```

`eg.gpu.memory_report(walk)` 包括同一作用域内先前调用留下的数据。原生运行记录关闭会话前的状态。会话打开时也可直接读 `eg.gpu.memory_report(session)`。缺少读数时对应字段为 `None`，实测没有保留时为 0。

有分配明细时，每张卡的 `exclusive_bytes`（独占）、`shared_bytes`（共享）和 `catalog_only_bytes`（仅原生缓存目录持有）之和等于 `bytes`。同一块显存只算一次。驱动、其他进程和返回数组的占用另计。

### 在本机核对多个起点

```python
import easygraph as eg

graph = eg.gpu.from_csr([0, 2, 3, 4, 4], [1, 2, 3, 3])
result = graph.run([("sssp", {"sources": [3, 0, 1, 0]})])
print(result.steps[0].backend)
print(result.last("sssp"))
```

起点按第一次出现的次序去重，三行依次对应 3、0、1。点 3 没有出边，第一行只有自己距离为零，其他位置是正无穷。从 0 到 3 最少两跳。

使用 C++ 扩展在 CPU 上计算时，部分无权图可以用一个字节记录到每个点的跳数。走到 254 跳还没结束时，大图可以继续用 32 位整数记录，其他图直接在双精度结果中接着计算。已经访问的边不需要重走。无向图搜索到的顶点很多时，可以从尚未发现的点反查上一层。程序只在确认对称的图上这样做。不同边权和零费用边仍然按代价计算。进程中的线程数可以用 `EGGPU_HOST_PLAN_THREADS` 调整，`OMP_NUM_THREADS` 仍然限制上限。当顶点数至少为 524,288 时，工作线程可以先用一个比特标记每个点是否访问过。若起点所在的分量很小，就能省下初始化整张图的临时距离数组所需的时间。切换记录方式时会保留已完成的层。

### 单卡 BFS 会启动多少个线程块

单卡、单起点的无权 BFS 每前进一层都要等这一层结束。每层只访问少量顶点时，线程块太多也会增加等待时间。对顶点数在 2²⁰ 到 2²⁵ 之间（不含上限）、存储的平均度在 4 到 12 之间、每个 SM 至少分到 8,192 个顶点的图，整数前沿实现最多抽查 256 个起点和 4,096 条第二跳边。如果抽到的度数一致、第一跳都有反向边，且两跳能扩展到的新顶点较少，就按网格状图估计每层的工作量，并结合 GPU 的 SM 数和实际驻留上限调整线程块数。

这项估计可能漏掉少量远距离的边。它只影响启动规模，所有能到达的点仍会被访问，选用的 GPU 也保持不变。修改图的连接关系后会重新判断。

### 从 Python 边列表或表格开始

已有边列表时直接用 `eg.DiGraph([("A", "B"), ("B", "C")])`。已有 NumPy 两列边表时，在空图上调用 `G.add_edges_from(edges)`。第三列是边权时，调用 `G.add_weighted_edges_from(edges, weight="cost")`。直接把 NumPy 数组传给构造函数时，EasyGraph 按邻接矩阵读取。

点号是大整数、边权是小数时，用 pandas 分列保存，避免把整数点号转成浮点数。下面三个点的编号都大于 2 的 53 次方。

```python
import easygraph as eg
import pandas as pd

a = 2**55
edges = pd.DataFrame({
    "source": [a, a, a + 1], "target": [a + 1, a + 2, a + 2],
    "cost": [2.0, 8.0, 1.0],
})
network = eg.DiGraph(edges)
costs = eg.gpu.run(network, "w1", source=a, weight="cost", cycles=1)
assert costs.last("sssp")[a][a + 2] == 3.0
```

构造函数会把 `source` 和 `target` 作为端点，保留其余列作为边属性。方表的行标签与列标签匹配时，优先按邻接矩阵读取。列名不同或需要明确按边表读取时，可调用 `eg.from_pandas_edgelist(edges, source="u", target="v", edge_attr="cost", create_using=eg.DiGraph)`。

### 已经用 NetworkX 建好了图

把 NetworkX 的 `Graph` 或 `DiGraph` 直接传给 `eg.gpu.run` 即可。

```python
import easygraph as eg
import networkx as nx

g = nx.DiGraph()
g.add_weighted_edges_from([("A", "B", 2), ("B", "C", 1), ("A", "C", 8)])
r = eg.gpu.run(g, "w1", source="A", cycles=1)
assert r.last("bfs")["C"] == 1
assert r.last("sssp")["A"]["C"] == 3
print([(s.operation, s.backend, s.devices) for s in r.steps])
```

一次调用中，同一张 NetworkX 图只复制一次。W2 和 Q3 修改这份副本的边权，原图保持不变。下次调用会重新读取原图。要保留修改或跨多次调用复用图，先用 `G = eg.from_networkx(g)` 转一次，后续直接对 `G` 运行。对 EasyGraph 图做的权重更新会留在这张图上。

这一版转换会保留边权。只想按边数算距离时可指定 `weight=None`。双向转换还保留孤立点、邻居顺序、平行边的键以及节点和边的属性。属性字典各自独立，里面的列表等对象仍可能共享。GPU 序列只接受简单图。

### 比较一次计算中的数据复用

下面分别运行两次。第二次允许 BFS 和单位边权的最短路共享一次遍历。先核对结果，再看整次耗时和实际复用情况。

```python
import easygraph as eg

g = eg.gpu.from_csr([0, 2, 3, 3], [1, 2, 2])
for fuse in (False, True):
    paths = g.run(["bfs", "sssp"], source=0, fuse=fuse)
    assert paths.last("bfs").tolist() == [0, 1, 1]
    assert paths.last("sssp").tolist() == [[0, 1, 1]]
    print(fuse, paths.elapsed_ms, paths.steps[1].shared_with)
```

比较速度时先预热，再交替顺序测多轮。`paths.steps` 中每个 `StepResult` 都有自己的 `backend`、`devices` 和 `elapsed_ms`。有些步骤能重叠，整段用时以 `paths.elapsed_ms` 为准。

原生计算中，`new_input_bytes` 和 `reused_input_bytes` 分别统计新分配和复用的输入显存。复用显存时仍可能上传新权重。PageRank 的 `digest_h2d_bytes` 和 `digest_d2h_bytes` 分别记录校验输入时额外上传和传回的字节，`digest_reused_bytes` 表示直接在显存中读取的字节。

多卡通信中，`peer_payload_bytes` 统计卡间直接复制，`staged_payload_bytes` 统计经主机中转的两段复制，`collective_delivery_bytes` 单列 NCCL 逻辑交付量。例如把 4 字节标签经主机传到另一张卡会记为 8 字节。没有读数时保留 `None`。

### 选择计算顺序和原生后端

下面四种预设都可以用 `eg.gpu.run`。希望固定一组卡跑完整段时，加上 `backend="native"`。例如，对含节点 `"A"` 的有向图 `G`，可用 `eg.gpu.run(G, "w1", backend="native", source="A", count=1, cycles=1)`。省略 `count` 时，原生后端会为整段计算选卡。

- W1 在一张图上按顺序运行 PageRank、弱连通分量、BFS 和单源最短路径。原生后端可以让弱连通分量和 BFS 共享同一份出边索引，单卡、双卡都可以使用。
- W2 在第一张图上做 BFS、按给定批次修改边权并算最短路径，接着在第二张图上做 BFS，再回到第一张图算最短路径。改动会留在第一张图里。
- W3 每轮按顺序访问三张图两遍，每次都做 BFS 和单源最短路径。W1、W2 和 W3 默认各运行两轮。
- Q3 每轮先更新边权，再依次算 BFS、加权最短路径、弱连通分量和加权 PageRank。每批改动对应一轮。改动会留在 G 里，想保留原图时可以像下面这样传入副本。

```python
import easygraph as eg

G = eg.DiGraph()
G.add_weighted_edges_from([("A", "B", 2), ("B", "C", 1), ("A", "C", 8)])
changes = [[("A", "C", 4)], [("A", "C", 1)]]
trial = eg.gpu.run(G.copy(), "q3", source="A", updates=changes)
assert trial.last("sssp")["A"]["C"] == 1
assert G["A"]["C"]["weight"] == 8
print(trial.last("pr"))
```

W2 和 W3 用 `graph_sources` 按图的顺序指定起点。下面 W2 只跑一轮，所以传入一批更新。`graph_index=0` 指第一张图。

```python
import easygraph as eg

G = eg.DiGraph()
G.add_edge("A", "B", weight=5)
H, K = eg.path_graph(3), eg.path_graph(4)
w2 = eg.gpu.run((G, H), "w2", graph_sources=("A", 0),
                cycles=1, updates=[[("A", "B", 2)]])
assert w2.last("sssp", graph_index=0)["A"]["B"] == 2
w3 = eg.gpu.run((G, H, K), "w3", graph_sources=("A", 0, 1), cycles=1)
assert w3.last("bfs", graph_index=2)[3] == 2
```

Q3 要先看原图的结果，可以在第一批改动前加一个空列表。每轮默认从均匀分数开始算 PageRank。安装了 CUDA 扩展后，可以在 Q3 调用中同时加上 `backend="native"` 和 `rank_start="previous"`，从第二轮起用上一轮分数作为初值。每轮仍会根据新边权检查收敛。保留初值需要主机内存，每次上传初值的字节数为节点数的 8 倍。迭代次数少了仍有可能耗时更长，可以用 `trial.elapsed_ms` 比较总时间。

如果希望尽量省去初值上传，改用 `backend="native", rank_start="resident"`。只要每张卡上的上一轮分数仍然有效，下一轮就可以就地使用。任何一张卡的工作区被回收、被其他查询用过，或上一轮没有收敛，所有卡都会从均匀分数开始。每次仍然按新权重求解。换初值后，返回值在收敛容差内可能略有差别。

在原生 Q3 的 `trial.cache` 里，`initial_rank_resident_bytes` 表示就地使用的分数字节数，`initial_rank_h2d_bytes` 表示从主机传入的初值。改动同一行多条边时，系统还会检查出边权重的总和是否真的改变。对启用增量管理的大分区，`rank_sum_patch_h2d_bytes` 可以看到行号和新总和的上传量，边权本身另计。

原生路径支持以上四类算子和自定义顺序，每个路径步骤只接受一个起点。运行结束时，`run.cache` 记录最后一次保留的字节数、设备编号、累计传输和回收量。会话在返回时关闭。保留历史版本供后续调用时，见[原生会话和权重更新示例](state.md)。

只查看第一个分区开头的 8 个权重，可以调用 `prepared.partition_array(0, "weights", stop=8)`。查看会话中某个版本时，改用 `s.partition_array("v1", 0, "weights", stop=8)`。返回的是该段独立的 NumPy 数组，改动它不会修改原图，释放快照后仍可读取。

紧凑图可以直接接收每行三个整数的 NumPy 数组。比如把 0 到 1 的边权设成 4，再把 1 到 2 的边权设成 0，可以写 `G.update_weights(np.array([[0, 1, 4], [1, 2, 0]]))`。同样的数组也能作为 W2 或 Q3 的一批更新。重复写同一条边时，最后一次生效。节点编号要保留整数类型，带小数的权重可以用 `list(zip(u, v, cost))`。

原生序列只改少量边权时，可以复用已验证的底稿，校验所有仍生效的改动，避免每轮重读整列。手动会话可用 `eg.gpu.Session.native(..., commit_digest="overlay")` 开启。默认的 `"flat"` 保留完整列的 SHA-256，方便同文件核对。文件快照始终采用完整校验。回执中每个分区的 `digest_scheme` 标明实际使用的方法。

给原生会话设置显存上限后，默认按最近 32 个请求选择回收项。若希望逐一比较小规模的回收组合，可用 `eg.gpu.Session.native(..., policy="closure_search")`。某张卡上可回收项不超过 12 个时，程序会找出释放空间足够、损失的历史需求最小的组合。更多时先用默认候选集回收一次，再按剩余数决定搜索方式。统计里的 `search` 标明这次用了哪种方式。详细规则见[显存管理](state.md)。

这里的 12 个指的是一张卡上能移走的视图和工作区。精确搜索在 7 个以内逐项计算，8 到 12 个时批量核对每个组合能释放的字节数、依赖关系和保留下来的历史需求。同一份内存要等最后一个使用者离开才计入释放量，同一个请求也只计一次。这个策略优化的是历史需求估计值，实际耗时还取决于下一步访问哪张图。

在无向简单图 `U` 上，`eg.gpu.brokers(U, k=32, profile=True)` 会先按有效规模和限制度选出 32 个候选节点，再计算接近中心性，从第一名出发算距离和连通分量。结果里的 `source` 是胜出节点，`profile` 逐步列出实际设备、耗时和可用的输入复用字节数。字节数未知时用 `None` 表示。论文实验的命令和计时范围见[复现实验](verification.md)。

### 大图多次从磁盘读取

如果同一张图要分多次启动程序查询，且边权都是 0 到 255 的整数，可以只在写分区文件时指定 `weight_storage="uint8"`。下面的图有一条代价为 0 的边，从 0 经 1 到 2 的最短距离是 3。

```python
import easygraph as eg

C = eg.gpu.from_csr([0, 2, 3, 3], [1, 2, 2], [0, 8, 3])
path = C.write_partitions("network-v1", weight_storage="uint8")
with eg.gpu.Session.native_static({"net": path}) as session:
    result = session.query("net", "sssp", {"source": 0})
    print(result.values.tolist())  # [0.0, 0.0, 3.0]
```

首次保存需要新目录。下次打开时，把 `path` 换成 `"network-v1/manifest.json"` 即可。写文件不需要 GPU，查询示例需要原生 CUDA 扩展。默认的 `float64` 存储支持小数。改用字节存储后，每条邻接记录的权重少写 7 字节，索引大小不变。小图和已在系统缓存中的文件未必会加速。

读取时先恢复双精度值，再校验原始字节的 SHA-256。含小数、负零或超出范围的列会在保存前被拒绝。要改边权可使用 `Session.native`。文件更新只在新值无法精确写成字节时将相应分区的权重恢复成双精度文件。原分区、内存精度和历史查询都保留。

### 同一张图反复用，先分区一次

图建好后，`eg.gpu.run(G, "w1", source=起点)` 会依次算 PageRank、弱连通分量、广度优先距离和单源最短路。函数顺序和输入不变、只想换起点时，可以先把图固定下来。

```python
import easygraph as eg

network = eg.DiGraph()
network.add_weighted_edges_from([("a", "b", 2), ("b", "c", 3), ("a", "c", 8)])
ready = eg.gpu.prepare(network, weight="weight", devices=(0,))
plan = ready.run("w1", source="a", cycles=1, dry_run=True)
print([(step.operation, step.devices) for step in plan.steps])

first = ready.run("w1", source="a", cycles=1)
second = eg.gpu.run(ready, "sssp", source="b")
print(second.steps[0].value["b"]["c"])  # 3
```

`prepare` 需要带原生扩展的 EasyGraph，在主机上保存节点顺序、分区和边数据，不占用显卡。先看计划可以检查参数。真正执行需要支持所选算子的 GPU。用 `output="array"` 可以按 `ready.nodes` 的顺序拿数组。一次调用内要多轮运行就传 `cycles`。不同调用共用主机分区，每次重新打开计算会话。

准备普通图时指定需要的权重字段。若用 `eg.gpu.from_csr` 创建的图，默认保留它自带的权重。用 `ready.topology()` 可以只看拓扑。原图后续的修改不会进入快照。W2 和 Q3 对快照所做的更新只在当前调用中生效，下一次从快照原值开始。传入普通图时仍按原接口修改图。

多张图须分别准备，设备编号、排列顺序和分区方式保持一致。写成 `devices=(1, 0)` 会沿用这个顺序。要重新选卡或更换分区方式，需重新准备。想让系统每次按空闲情况选卡，可以直接传原图。

### 稀疏图上的 W1 为什么会用两张卡

对无向的大型 CSR 图，先用 `G.run("w1", source=u, cycles=2, dry_run=True)`
看每一步选哪张卡。只有这条 W1 优化使用下面的经验门槛。图至少有 16,777,216 个点，
平均度在 1.5 到 4 之间，度的变异系数大于 0 且不超过 1，抽样路径较长。
默认保留全部数组时，若
两张同型号的独立 PCIe 显卡都有余量，系统可以让一张卡做 PageRank，同时让另一张
按顺序运行连通分量、BFS 和最短路。返回值依旧按照原来的轮次和步骤排列。
`result.cache.get("independent_queues")` 会给出两张卡的逻辑编号，前一个负责 PageRank。

这种分配需要在两张卡上分别准备图，因此只用于至少两轮的只读 W1。
命中 `eg.gpu.tune` 的实测配置、手动指定卡号或张数、限制缓存、使用自定义计算流或分配器、进入外层会话时，
保留原有的逐步选卡方式。传入 `fuse=False` 可以关闭这项优化。
预览只读取当时的状态，实际运行要重新选卡。两路计算可能交叠，整段耗时请用 `result.elapsed_ms`。

### 首次加载 CUDA 算子

常用的 BFS、最短路、连通分量和 PageRank 可以随 Linux CUDA 安装包一起编译。
用户继续调用 `G.run(...)`。CuPy 在所选显卡上加载对应的函数，沿用当前计算流。
安装包缺少匹配的代码、显卡架构不匹配，或这次调用需要另一种参数组合时，
CuPy 会按需编译源码。驱动、上下文、建图和数据传输仍需要时间。

大列上传时，单次原生传输最多借用 6 MiB 的 CuPy 固定主机内存作为中转。
获取不到这块内存时可以直接复制。6 MiB 只统计这次传输的中转区，
整张图、结果、显卡显存和内存池保留的空间需要另算。

### 一次判断整条序列能否用紧凑权重

下面的有向图从 `"A"` 出发。需要 Linux CUDA 扩展和可用的 GPU。先核对最短路，再查看原生会话实际使用的权重格式。

```python
import easygraph as eg

G = eg.DiGraph()
G.add_weighted_edges_from([("A", "B", 2), ("B", "C", 1), ("A", "C", 8)])
native_run = eg.gpu.run(G, "w1", backend="native", source="A", cycles=1)
assert native_run.last("sssp")["A"]["C"] == 3
assert all(s.backend == "native" and s.devices for s in native_run.steps)
print(native_run.cache["sssp_encoding"])
print(native_run.cache["new_input_bytes"], native_run.cache["reused_input_bytes"])
```

- `u8_exact_u32_exact` 表示权重和距离分别用 1 字节和 4 字节精确表示。只有系统核对过整列权重、每个权重都是 0 到 255 的整数，并且「点数减一」乘以最大权重小于 4,294,967,295 时，才会为这条只读序列选择它。最后一个数值留给不可达的点。
- `f64` 表示保留双精度。序列会改权重、含加权 PageRank、指定了权重传输缓存或要求了特定的更新与校验方式时，系统保留原有路径。没有加权最短路请求时该项是 `None`。

主机存储、传输和计算可以采用不同格式。较大的整数权重列可在主机上只保留一份字节数组。版本会话也可以先将它传到显卡，在卡上展开为双精度，再应用修改。即使某次更新把权重改成 0.125，也会保留原值。后续请求使用哪份数据，由图的版本和完整性校验决定。旧版本的结果仍可读取。

如果要核对显存和流量，应分别看每张卡的实际驻留量和上传字节。新载入与复用输入的统计也包含图结构，不能直接用权重宽度推算总显存或加速比。

### 反复载入同一份权重

几张图轮流算、显存装不下全部输入时，可以试用 `retention="planned"`。给原生工作流指定显存预算后，系统会参考后面最多 32 次查询，优先保留很快会再用的数据。执行顺序保持不变，预判在下一次改边权前结束。更新后再按新版本继续。默认原生策略 `closure` 只参考历史。

```python
import easygraph as eg

G = eg.DiGraph()
G.add_edge("A", "B", weight=2)
H, K = eg.path_graph(12), eg.path_graph(24)
result = eg.gpu.run(
    (G, H, K), "w3", graph_sources=("A", 0, 2),
    backend="native", beta=0.25, retention="planned",
)
print(result.cache["new_input_bytes"], result.elapsed_ms)
```

`graph_sources` 中的三个起点分别对应 `G`、`H`、`K`。用同一批图和预算对比 `retention="closure"`，一起看新装入的字节数和总耗时。没有设置预算时，查询之间无需按预算淘汰数据。

如果几张图轮流运行，显存放不下全部输入，原生会话可以在主机上保留压缩后的边权。给 `eg.gpu.run(..., backend="native")` 或 `eg.gpu.Session.native(...)` 增加 `transfer_cache_bytes=192 << 20`，就允许每张卡在主机上最多保留 192 MiB 编码数据。默认值为 0。

显式启用传输缓存时，第一次上传仍用原始格式。再次载入时，程序逐项核对整数权重能否无损还原，按范围尝试每个值占 4 位或 8 位。还原后再应用所有修改，包括小数边权。基础列含小数、空间不够或无法精确还原时，继续用双精度传输。

查看 `result.cache["weight_full_h2d_bytes"]` 了解完整权重上传量，`transfer_saved_h2d_bytes` 表示相对双精度少传的字节数。显存能留住输入时，优先复用已有数据。是否启用压缩，建议在自己的任务序列上比较总时间。详见[计数口径与示例](state.md)。

### 限制构造 PageRank 入边索引的临时显存

无权图和带权图都可以在 GPU 上构造入边索引。原生会话会为至少有 524,288 个点、16,777,216 条弧且满足索引要求的图尝试这条路径。每张卡处理自己负责的连续源点。带权图会把每条边的双精度权重一起搬过去，包括权重为零的边。小图、分区布局不匹配或临时显存不足时，系统可以在 CPU 上准备索引，再用 GPU 迭代。

如果所有权重和历次修改都在 0 到 255 的整数范围内，少量修改后可以直接加减差值。遇到小数或更大的数时，这个版本及其后续版本会按原顺序重新计算受影响行的总权重。查看 `exact_sum_edits_first_prepare` 可以知道创建这份索引时有多少处修改用了整数更新。

原生 PageRank 用固定顺序在每张卡上合计悬挂节点的分数和每轮误差。复查相同输入时请保持设备顺序、分区和通信方式一致。换卡或换分区后，建议把结果代回 PageRank 方程比较误差。

例如，在启动 Python 前设置 `EGGPU_PAGERANK_AUTO_TRANSPOSE_LIMIT_BYTES=1342177280`，双卡就各分到 640 MiB 的转换上限。这个上限只管转换数组和工作区。迭代所需的空间、驱动开销和长期缓存另计。设为 0 可以关闭这条自动转换路径。原生会话单次查询返回的 `backend_metrics` 中，`host_transpose_reason` 说明选择原因，分段数和临时峰值见 `range_transpose_original_build`。

### 两张卡分到的边数差很多时

原生会话默认按顶点数平分连续区间。若大部分边集中在一侧，可以试用 `eg.gpu.run(G, "w1", source="A", backend="native", count=2, partition="work")`。这个选项按顶点数和邻接记录数之和划分，保留顶点顺序。它可能让更多顶点需要跨卡交换数据，建议用同一批任务比较两种切法。

`eg.gpu.prepare` 和 CSR 图的 `prepare`、`write_partitions` 也接受 `partition="work"`。换了分区后，用新输入的 `updates` 重新定位边，不能直接套用旧位置。只改权重且沿用原分区时，已有的拓扑可以继续复用。

## 选一张还是两张

对用 CSR 或 COO 数组建立的紧凑图，可以先比较 `eg.gpu.recommend(G, "pr", cycles=1)` 和 `eg.gpu.recommend(G, "pr", cycles=16)`。这两次只估算，不运行算法。轮数决定每轮分摊多少首次准备成本。未指定轮数时，按后续复用估算。多个算子一起运行还可能共享输入，实际分配见每一步的 `devices`。

```python
import easygraph as eg

G = eg.DiGraph()
G.add_weighted_edges_from([("A", "B", 2), ("B", "C", 1), ("A", "C", 8)])
print(eg.gpu.graph_profile(G))
print(eg.gpu.recommend(G, eg.pagerank))
sequence = [eg.bfs, (eg.pagerank, {"weight": None}), ("sssp", {"sources": ["A"]})]
answer = eg.gpu.run(G, sequence, source="A", cycles=3, keep="last")
print(answer.last(eg.multi_source_dijkstra)["A"]["C"])
```

用一个函数时可以直接写 `eg.gpu.run(G, eg.bfs, source="A")`。多个函数放进列表，还可以混用简称。函数和简称遵循同一套参数、输出和选卡规则。`eg.gpu.operators()` 列出可用的函数。自定义函数和其他库的同名函数不能作为算子传入。

- 省略选卡参数会按步骤选择。只限定卡数时加 `count=2`，程序仍会检查空闲状态和显存。指定逻辑编号时加 `devices=[1, 0]`，这会跳过自动负载筛选。两种写法只选一种。
- 选卡考虑图大小、度分布、最大度中心性、有限次遍历得到的距离下界、算子、源点数、显存、型号特征和卡间连接。连接能力以实际拓扑和访问权限为准。同一型号的机器也可能不同。
- `recommend` 返回相对评分。重复任务可以在有空闲设备时用 `eg.gpu.tune(G, "pagerank", counts=[1, 2], warmup=2, repeats=5)` 实际跑两种卡数。测量会占用所选设备。详见[选卡规则与测量范围](placement.md)。
- 预设 `w1`、`w2`、`w3` 默认各跑两轮。`w2` 需要两张图和每轮的更新列表，会原地改第一张图的边权。保留原图时传入副本。`w3` 在三张图间轮换。自定义列表默认一轮，`keep="last"` 只保留最后一步的输出。
- 大图已有 CSR 或 COO 数组时，可用 `eg.gpu.from_csr` 或 `eg.gpu.from_coo` 直接建立紧凑图。`output="array"` 返回 NumPy 数组，`output="cupy"` 要求 CUDA 执行。

### 复用一个算子的实测时间

已分配两张空闲卡时，可以对同一张图上的 PageRank 分别测量单卡和双卡。在新目录运行下例。下次启动 Python 时，按相同顺序建图，直接执行 `load_tuning` 和 `recommend` 两行即可。

```python
import easygraph as eg

G = eg.path_graph(100)
eg.gpu.tune(G, "pagerank", counts=[1, 2], search="all", save="rank.json")
n = eg.gpu.load_tuning(G, "rank.json", max_age=86400)
plan = eg.gpu.recommend(G, "pagerank")
print(n, plan.devices, plan.reason)
```

默认只在内存中记住测量。指定文件时，保存和读入各遍历一次图。每个文件只记一种调用的耗时、逻辑卡号和用于核对的摘要，不写入节点名称、运算结果或设备序列号。自定义 Python 对象作为节点时可用内存模式。上例限制记录在一天内有效，单位为秒。图或边的顺序、设备顺序、通信拓扑、驱动或软件版本改变，文件过期或损坏，读入会报 `ValueError`。换起点、参数或返回格式时，上次的测量不会生效。选卡时仍检查空闲情况和显存，手动指定的卡优先。

### 在同一张卡上复用图数据

已分配逻辑卡 0 时，下面的代码先准备图数据，再算最短路、BFS 和 PageRank。每次都会重新计算答案。

```python
import easygraph as eg

G = eg.DiGraph()
G.add_weighted_edges_from([("A", "B", 2), ("B", "C", 1), ("A", "C", 8)])
with eg.gpu.use(devices=[0]):
    ready = eg.gpu.preload(G, ["dijkstra", "bfs", "pr"], source="A")
    print(ready.elapsed_ms, ready.devices, ready.retained_bytes)
    distance = eg.single_source_dijkstra(G, "A")
    print(eg.gpu.last_execution())
    batch = eg.gpu.run(G, ["bfs", "pr"], source="A")
    assert distance["C"] == 3 and batch.last("bfs")["C"] == 1
    print(eg.gpu.cache_info())
```

在 CuPy 模式中，BFS、最短路、PageRank 和连通分量的大结果可以直接写入页锁定的 NumPy 数组。这个进程内同时存活的这类结果最多占用 512 MiB。只保留一个切片也可能留住整个底层数组。达到上限后，后续结果仍可用普通内存返回。在支持的 Linux 环境里，系统会为 32 MiB 到 1 GiB 的连续数值结果预先准备内存页。多步调用使用 `output="array", keep="all"` 保留全部结果时，起点降到 16 MiB。它不会额外锁定内存。这个数值不包括临时传输缓冲区、CuPy 自身的内存池和显存。

交互分析时，可以在读入数据后提前调用 `eg.gpu.preload(G, "w1", source=起点)`，也可以只准备其中一步。它会准备图、申请显存，不计算答案。随后在同一个 `eg.gpu.use()` 范围内使用同一张图，函数的写法不变。省略这一步，首次调用时会自动准备。

`ready.devices` 按步骤列出卡号。`retained_bytes` 只统计本次用到且返回时还保留的显存，重复引用只算一次。显存预算、图修改或换卡都可能导致重新准备。比较整段时间时，要把 `ready.elapsed_ms` 一起算入。

对满足采样条件的大型紧凑图，`eg.gpu.preload(G, "wcc")` 可以只预载每个顶点的前两个邻居。每次查询都会沿图中真实存在的边重新验证连通性。若样本无法证明整张图连通，系统在最后一次读取结束后释放样本，并用完整邻接表求解。请为完整计算留足显存。预载时不会计算或保存分量标签。

已有 CSR 数组并准备多次查询时，可以在 `with eg.gpu.use():` 中调用 `G = eg.gpu.from_csr(row, col, cost, directed=False, preload="sssp")`。它先检查数据并准备最短路需要的列。接着用 `G.run("sssp", source=0)` 查询，或者用 `G.update_weights(...)` 改权重。换成 `preload=True` 就会准备 W1 的四个步骤。省略这个选项时，建图不会启动 CUDA。

无向图的两个方向都要写入，自环只写一次。CPU 复制输入时，如果确认所有权重都等于 1，或者 `uint8` 权重的最大值与最小值相等，就不再逐条比较反向边的权重。仍会检查每一条反向边，并保留原来的权重列供查询和修改。

对至少有 8,388,608 条邻接记录的无向图，系统可在有缓存空间时用 GPU 逐条检查反向边和权重。条件不满足时由 CPU 检查，数据不对会在建图时抛出错误。

小图可以直接用 `result = eg.gpu.run(G, "w1", source=起点)`，无需转换成 CSR。用 `[s.solver for s in result.steps]` 查看执行方式。显示 `compiled_csr` 时，这组计算共用一块显存，每一步的结果相互独立。普通图仍按原节点名返回字典和连通分量，紧凑图的 `C.run(...)` 默认返回 NumPy 数组。

这条路径支持最多 262,144 个点、2,097,152 条邻接记录和 0 到 255 的整数代价。紧凑图的加权请求使用 `uint8` 列。它需要可用的单卡协作内核。已导入 CuPy、指定缓存预算或使用多卡时，系统沿用常规执行路径。处于同一个 `eg.gpu.use()` 会话时，可以复用已准备的图。紧凑图最多保留 19 MiB 的只读主机拓扑，重新上传时读取最新权重。普通图在每次新会话中读取当前的边和节点。

### 一次遍历同时得到跳数和费用

```python
import easygraph as eg

roads = eg.gpu.from_csr([0, 2, 3, 3, 3], [1, 2, 2])
walk = roads.run(["bfs", "sssp"], source=0)
print(walk.last("bfs").tolist())      # [0, 1, 1, -1]
print(walk.last("sssp")[0].tolist())  # [0.0, 1.0, 1.0, inf]
print(walk.steps[1].shared_with)      # bfs

roads.update_weights([(0, 2, 4)])
walk = roads.run(["bfs", "sssp"], source=0)
print(walk.last("bfs")[2], walk.last("sssp")[0, 2])  # 1 2.0
```

开始时每条边费用都是 1，走几步就花多少。节点 3 到不了，跳数记作 `-1`，费用记作正无穷。把直达节点 2 的费用改成 4 后，直达仍然只需一步，经节点 1 中转只花 2。程序会分别计算两个答案。

在紧凑图上，BFS 后紧接着同一起点的单源 `sssp`、`dijkstra` 或 `bellman_ford`，且所有边的费用都是 1 或明确指定 `weight=None` 时，就能复用。原生序列中，BFS 和 SSSP 都确定按跳数计算时也可以复用。两份结果各自独立，回调仍按原顺序接收每步结果。用 `walk.cache.get("shared_traversals", 0)` 看少遍历了几次。`fuse=False` 会让各步独立执行并关闭重叠。

### 一次计算两个中心性和核数

已有图可以直接传给 `eg.gpu.run`。如果手头有一批带权边，用 `G.add_weighted_edges_from(rows)` 批量加入。边陆续到达时，也可以逐条调用 `G.add_edge(u, v, weight=w)`。下面的例子保留了孤立点。

```python
import easygraph as eg

triangle = eg.Graph()
triangle.add_weighted_edges_from([("a", "b", 2), ("b", "c", 1), ("a", "c", 4)])
triangle.add_node("d")
result = eg.gpu.run(triangle, ["bc", "closeness", "kcore"], output="array")
print(dict(zip(triangle, result.last("kcore").tolist())))
print([step.solver or step.backend for step in result.steps])
print(result.cache.get("shared_traversals", 0))
```

三角形的三个节点核数都是 2，孤立点是 0。这里两种中心性默认按无权路径计算。如果介数和接近中心性使用相同的源点，后一步可以直接复用前一步的距离。最后一行显示实际共享的遍历次数。想量出复用带来的差别，给 `run` 加上 `fuse=False` 再测一次。

在前述单卡范围内，指定一部分起点计算无权接近中心性时，结果按查询顺序排列，重复起点保留。按位并行遍历一旦超出深度限制，系统会重新做完整遍历。无自环的简单无向图还可以在同一份邻接表上计算无权结构洞指标。为加速查询高度节点的邻居，内核最多临时使用 8 MiB 位图。空间不足时仍能计算。

点数不超过 32,768 时，预编译内核还支持全源无权中心性、有向图强连通分量和最小生成森林。局部聚类系数另要求无自环的简单无向图，最大度不超过 512。边权是 0 到 255 的整数时，单源 Bellman–Ford 可复用最短路径内核。含负权等其他输入沿用常规算法。

最小生成树仍返回可编辑的图。只看 `tree.edges` 可以省去构造整张邻接表的开销。第一次访问 `tree.adj` 或修改拓扑时按需展开。通过返回边修改权重只会更新这棵树。

### 在紧凑图上查邻居和度数

```python
import easygraph as eg

C = eg.gpu.from_csr([0, 2, 3, 3, 3], [1, 2, 2], [0, 8, 1])
print(list(C.predecessors(2)))     # [0, 1]
print(C.degree_values())           # [2 2 2 0]
print(C.out_degree()[0])           # 8，按边权求和
print(C.out_degree(None)[0])       # 2，零权边也算一条边
print(eg.average_clustering(C))
```

`C.degree_values()` 直接返回按节点编号排列的度数数组，自环对总度贡献两次。`degree()`、`in_degree()`、`out_degree()` 和相应的度中心性函数沿用 EasyGraph 默认的边权规则。`C.adj`、有向图的 `C.pred` 只读，修改权重后请重新读取对应行。遍历 `C.edges` 时逐条生成记录。需要增删节点或边时，`eg.DiGraph(C)` 或 `eg.to_networkx(C)` 会创建独立副本。

### 只计算一次 CSR 输入

已经拿到 CSR 数组，只想算一遍时，可以直接传入行偏移、终点和边权。前面示例中的 A、B、C、D 在这里用 0、1、2、3 表示。最后两个行偏移相同，表示最后一个点也没有出边。

```python
import easygraph as eg
import numpy as np

row = np.array([0, 2, 3, 3, 3], dtype=np.int32)
col = np.array([1, 2, 2], dtype=np.int32)
cost = np.array([2, 8, 1], dtype=np.uint8)
batch = eg.gpu.run_csr(row, col, "w1", weights=cost, source=0, cycles=1)
assert batch.last("sssp")[0, 2] == 3
for step in batch.steps:
    print(step.operation, step.devices, step.solver, step.elapsed_ms)
```

`verified_device_csr` 表示程序把输入复制到选中的卡，在卡上逐行检查，再让多个算法共用这一份图。这个入口接受连续的 `int32` 偏移和终点，可选的边权列为 `uint8`。每行的终点要按编号递增且不重复。默认使用有向图。无向图需加 `directed=False`，每条非自环边要有两条权重相同的记录。只读内存映射也可直接传入，调用期间请保持输入不变。调用结束时释放临时图，返回数组仍然可用。输入类型、卡数或预算不匹配时，系统会按常规路径建图和执行。

显式指定当前 CUDA 设备（例如 `devices=[0]`）时，满足条件的单卡请求直接检查该卡的计算能力和可用显存。自动选卡、设置显存预算或指定其他设备时，仍走常规检查。

### 核对紧凑图的输入复用

下面重新建一张紧凑图，运行一轮 W1。所有读数都来自这次返回的 `csr_run`。先看实际后端和求解器，再看输入字节数。

```python
import easygraph as eg
import numpy as np

csr = eg.gpu.from_csr([0, 2, 3, 3, 3], [1, 2, 2],
                      np.array([2, 8, 1], dtype=np.uint8))
csr_run = csr.run("w1", source=0, cycles=1)
assert csr_run.last("bfs")[2] == 1
assert csr_run.last("sssp")[0, 2] == 3
for step in csr_run.steps:
    print(step.operation, step.backend, step.solver, step.new_input_bytes, step.reused_input_bytes)
print(csr_run.cache.get("transient_csr_bytes"), csr_run.cache["bytes"])
```

每份临时图按行偏移、终点和实际包含的权重列计算输入大小，按副本数求和。首步的 `new_input_bytes` 记录新建输入的字节数，后续每步用 `reused_input_bytes` 记录再次用到的输入大小。重复使用可以累计到超过显存容量。这两个数不含派生索引和临时工作区，也不能直接推算传输量或节省的时间。临时图的分配量看 `transient_csr_bytes`，缓存保留量看 `bytes`。字段缺失或为 `None` 表示没有对应读数，0 表示实测为零。

已建好的紧凑图也可能使用 `verified_device_csr`。能否共用临时图取决于输入格式、图的大小、算子组合、显存和设备能力。在 `eg.gpu.use()` 中可以跨请求保留输入列。例如用带权图跑 BFS，只需行偏移和终点。原地修改权重后，可查看两次 `eg.gpu.cache_info()["patch_bytes"]` 的差值，了解更新传输了多少字节，其中包括定位边的位置编号。

### 从边表读图并保留原始点号

如果用的是名称，Python 返回按 Unicode 码点顺序排列的名称元组。将起点名称转成对应的位置，就可以直接跑 W1。

```python
import easygraph as eg

rows = [("001", "1", 2), ("1", "上海,站", 1.5), ("001", "上海,站", 7)]
stops, ids = eg.gpu.from_edgelist(rows, relabel="text")
assert ids == ("001", "1", "上海,站")
run = stops.run("w1", source=ids.index("001"))
assert run.last("sssp")[0, ids.index("上海,站")] == 3.5
```

如果边的两个端点固定，后面只改边权，可以把边表直接读成紧凑图。下例中，从 −7 到 1000 直达只需一步，费用为 7。经由 42 需要两步，费用降到 3。

```python
import easygraph as eg

rows = [(-7, 42, 2), (42, 1000, 1), (-7, 1000, 7)]
compact_graph, ids = eg.gpu.from_edgelist(rows, relabel=True)
assert ids.tolist() == [-7, 42, 1000]
paths = compact_graph.run(["bfs", "sssp"], source=0)
assert paths.last("bfs").tolist() == [0, 1, 1]
assert paths.last("sssp").tolist() == [[0, 2, 3]]
```

可以把 `rows` 换成 `"edges.csv.gz"`、打开的文件、逐行生成的边或每行两列或三列的 NumPy 数组。文本每行写两个整数点号，第三列可选，表示有限的非负边权。默认识别空白符和逗号，其他分隔符可以用 `delimiter="|"` 指定。首行可写 `source,target` 或 `source,target,weight`，`#` 后面是注释。

文件读取器可以直接处理带引号的数字、正负 64 位点号、行内注释和小数边权。遇到复杂的 CSV 字段时，整块交给通用解析器。0 到 255 之间的整数可以保存为精确的字节权重。后续更新写入小数或更大值时，存储会自动加宽。

点号有负数或跳号时可用 `relabel=True`。返回的 `ids` 按原始点号升序排列，只包含边中出现的点。起点和结果用数组下标，所以上例的 `source=0` 对应 `ids[0]`，即 −7。省略 `relabel` 时只返回图，从 0 开始，跳过的点视为孤立点。末尾还有孤立点或间隔特别大时，显式传入 `num_nodes`。

默认按有向图读，遇到重复边报错。无向图传 `directed=False`，每条边写一次即可。如果确实希望按最后一行取权重，包括无向边的反向记录，可加 `duplicates="last"`。需要增删边或保留字符串点名时，继续使用 `eg.Graph` 或 `eg.DiGraph`。

### 保存和读取紧凑图

如果要在另一个进程中重用图，`save_npz` 可以把方向、权重和点名一起保存。下面用临时目录演示。长期保存时请换成新文件的路径。

```python
from pathlib import Path
from tempfile import TemporaryDirectory
import easygraph as eg

rows = [("001", "1", 2), ("1", "上海,站", 1.5), ("001", "上海,站", 7)]
stops, ids = eg.gpu.from_edgelist(rows, relabel="text")
with TemporaryDirectory() as folder:
    path = Path(folder) / "stations.npz"
    stops.save_npz(path, ids=ids)
    saved, names = eg.gpu.from_npz(path, return_ids=True)
trip = saved.run("sssp", source=names.index("001"))
assert trip.last("sssp")[0, names.index("上海,站")] == 3.5
```

`eg.gpu.from_npz` 也可以直接打开 SciPy 的 CSR 方阵。每行列号需递增且无重复，显式存入的零表示有一条代价为零的边。普通 SciPy 文件的点号从 0 开始，默认有向。指定 `directed=False` 时会检查反向边及其权重。

### 没有可用 GPU 时

自动模式下，若没有合适的卡，紧凑图可以用 CPU 计算。查看 `step.reason` 了解原因。`step.backend == "default"` 且 `step.devices == ()` 表示这一步没有使用 GPU。若 `eg.gpu.recommend` 返回空的 `devices`，可以查看推荐结果的 `reason`。指定卡号或卡数时，仍按要求检查设备。

同一个紧凑图也能在 CPU 上运行。装有 C++ 扩展时，弱连通分量、BFS、最短路、PageRank 和中心性可以复用一份只读图结构。PageRank 会抽样查看边的终点，选择沿出边分发分数或按入边汇总。改边权后，下次查询会重新准备依赖这些权重的数据。已返回的结果保持不变。

当大量边指向同一个点时，逐项相加可能丢掉小数。CPU 计算 PageRank 时会在高精度模式下分组求和。重复计算可以沿用分组位置，每次调用的分数和中间结果各自独立。

在普通 Python 图上，`eg.pagerank(G, max_iter=20, tol=0)` 返回第 20 轮的结果。如果只接受收敛结果，可以使用下面的写法。停止条件是所有节点分数变化的绝对值之和小于 `len(G) * tol`。达到轮数上限仍未收敛时会抛出 `PageRankNotConverged`。每次调用都会读取最新的图，自定义概率分布继续使用 SciPy 计算。

```python
import easygraph as eg
from easygraph.analysis import sparse_pagerank

scores = sparse_pagerank(eg.path_graph(4), max_iter=100, tol=1e-10)
```

在前面核对输入复用的四点紧凑图上，可以用 `csr.run([("sssp", {"sources": [3, 0]})]).last("sssp")` 同时从 3、0 出发。结果第一行对应 3，第二行对应 0。使用紧凑图的 C++ CPU 扩展时，每个起点对应同一个结果矩阵中的一行，每个工作线程可复用自己的搜索队列。重复的起点只保留第一次，单个起点也返回二维数组。弱连通分量仍以分量内最小的顶点位置为编号。

在紧凑图的 CPU 路径上，只有一种正边权时，最短路把零权边留在当前层，正权边推进到下一层。每层按原始边权做一次加法。若正边权有多种，且所有权值都能用同一个 2 的幂精确放大成 0 到 255 的整数，可以用循环队列。例如，0.125 和 1.25 同时乘以 8 得到 1 和 10。这个倍数最多为 65,536。其他情况使用普通堆。只有队列编号使用放大值，结果仍按原始边权计算。

如果每行只有一个邻居，可以沿着这些邻居直接追踪距离。计算弱连通分量时，连续编号的链和环可以整段填入最小顶点编号。遇到跨段前跳会重新用并查集核对整张图。对于严格升序的稠密行，遍历只会在所有目标顶点都已访问时跳过整行。

查询多个源点时，`g.run` 按首次出现的顺序返回每个不同源点的结果。输入 `[3, 1, 3]` 会得到源点 3 和 1 对应的两行。每个距离占 8 字节，不可达点的距离为 `+inf`。

计算无权距离时，CPU 扩展可以让最多 32 个源点共用一次广度优先搜索。每个源点占一个二进制位。第一次到达顶点时记录距离，下一层的新到达信息单独保存。这个方法参考了 [Then 等人提出的多源遍历](https://www.vldb.org/pvldb/vol8/p449-then.pdf)。适用的无向图有 2,048 至 524,288 个顶点，每个顶点平均存储至少 3 条、少于 24 条邻接记录，且抽样结果显示邻接点在编号上较分散。每个计划使用的线程平均分到至少 12 个源点时才启用。带权查询按实际代价计算。

CPU 默认在估算读写量达到 4 MiB 时考虑并行。符合上述结构条件的无权距离查询若有至少 8 个源点，门槛降为 1 MiB。在 OpenMP 并行区内保持串行。默认最多用四个线程，含调用线程。设置 `EGGPU_HOST_PLAN_THREADS=1` 可改为单线程，最大可设为 8。硬件并发数、源点数和正值的 `OMP_NUM_THREADS` 都会限制线程数。辅助线程的队列空间合计按 64 MiB 控制，调用线程和结果矩阵的空间另计。调用线程会在行之间、批次之间及长时间的共享遍历中检查中断，所有辅助线程结束后再返回。

对于紧凑图，CPU 会抽样查看邻接表，判断是否值得把入边数量相同的节点排在一起。适合分组时，每 8 个节点一起算，凑不齐一组的节点单独计算。入边达到 48 条的节点也单独求和。这种存储方法参考了 [sliced ELLPACK](https://doi.org/10.1137/130930352)，保留原始节点编号和每行的累加顺序，不填充多余的边。修改权重后会重新准备相应的转移概率。

对于较大的 PageRank 查询，CPU 扩展可以按入边把计算分给多个线程，沿用同一线程上限。每个顶点的分数只由一个线程写入，所有线程完成本轮计算后再一起进入下一轮。若求和次序可能影响停止判断，就按原顺序复核。最多只迭代一至两轮时不启动辅助线程。第一次查询的耗时包括可能发生的转置和分组。

对于无权图，如果所有顶点的出度和入度都是同一个正整数，均匀初值会使各顶点在每一轮都得到相同的分数。扩展会核对所有行长和入边计数，条件满足时只更新一个代表值。仅出度相等的图仍要逐个顶点计算。

每张图为这份 CPU 结构保留的数组合计最多 64 MiB，其中可包含一份归一化的转移概率。临时数组、返回结果和显存单独计算。超出预算或没有扩展时可以用 SciPy。比较运行时间时，先查看每一步的 `backend`，分开记录第一次查询和重复查询。

### 用三列数据批量修改边权

已经有起点、终点、权重三列数组时，可以调 `G.weight_updates(起点, 终点, 权重)`。前两列填紧凑图中的整数位置，权重可以有小数。返回的 NumPy 数组拥有独立副本，原图此时保持不变。要立即改图就调用 `G.update_weights(批次)`，也可以把各批次交给 W2 或 Q3 连续运行。

```python
import easygraph as eg

roads = eg.gpu.from_csr([0, 2, 3, 3], [1, 2, 2], [2, 8, 1])
rush = roads.weight_updates([0, 0], [2, 2], [5.5, 1.25])
trip = roads.run("q3", source=0, updates=[[], rush], output="array")
distance = [s.value[0, 2] for s in trip.steps if s.operation == "sssp"]
assert distance == [3.0, 1.25]
```

第一轮传空批次，走 0 → 1 → 2 的总费用为 3。第二轮给直达边连改两次，最后一次的 1.25 生效。无向图两边同时改。运行结束后新权重会留在图里。

### 从本地文件直接读图

只算一次可以把文件交给 `eg.gpu.run_csr`。还要改图或重复查询时，用 `eg.gpu.from_csr` 拿到可编辑的图。下面这个例子中，从 0 到 2 的直达边费用为 8，绕经 1 只要 3。把直达费用改成 1 后再算，前一次返回的答案仍然是 3。

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import easygraph as eg
import numpy as np

with TemporaryDirectory() as folder:
    rows, targets, costs = [Path(folder) / name for name in ("r.npy", "t.npy", "w.npy")]
    np.save(rows, np.array([0, 2, 3, 3, 3], "i4"))
    np.save(targets, np.array([1, 2, 2], "i4"))
    np.save(costs, np.array([2, 8, 1], "u1"))
    graph = eg.gpu.from_csr(rows, targets, costs, file_format="npy")
    result = eg.gpu.run_csr(
        rows, targets, ["bfs", "sssp", "pr"],
        weights=costs, file_format="npy", source=0,
    )

assert result.last("bfs")[2] == 1
assert result.last("sssp")[0, 2] == 3
graph.update_weights([(0, 2, 1)])
assert graph.run("sssp", source=0).last("sssp")[0, 2] == 1
assert result.last("sssp")[0, 2] == 3
```

`file_format="npy"` 要求每个文件只存一个一维数值数组，不读取对象数组、pickle 或压缩包。无文件头的二进制列用 `file_format="raw"`，偏移和终点为小端有符号 32 位整数，边权可省略，提供时为无符号 8 位整数。读图期间请保持文件不变。编号从 0 开始，末尾重复的偏移可以保留孤立点。边权为 0 的边依然存在。

一次性调用 `run_csr` 时，默认按各步代价选卡。`count=2` 只限定卡数，程序还要检查两张卡是否空闲、每张卡能否存下完整副本。已分配具体设备时，可以用 `devices=[0, 1]` 指定顺序。预览 `dry_run=True` 会考虑完整副本的显存和预留空间，执行前再核实可用显存。

只连续做 PageRank 或只做弱连通分量时，自动规划会把额外启动时间分摊到整段任务。短任务常常选一张卡。这里的启动开销来自双 4090 的测量，支持直接互访的设备使用估计值。已有实测校准或显式指定卡数时，优先使用这些信息。

看到 `step.solver == "paired_device_csr"` 时，两张卡都校验了图的副本。PageRank 和弱连通分量会检查两张卡能否互访本次计算的私有显存池。互访条件不满足时，数据经主机中转。这个过程不会更改默认显存池。

查看 `step.peer_payload_bytes` 可以知道卡间复制了多少字节，`step.staged_payload_bytes` 统计经主机中转时下载与上传的合计。0 表示该项没有传输，`None` 表示没有该项读数。两项均不含输入图、归约量和最终答案。每张卡都要放得下图和工作区，跨卡边密集时建议一并测量自动选卡的耗时。

### 重复查询时复用图结构

需要多次改边权时，先用 `C = eg.gpu.from_csr(row, col, cost)` 建图，再在 `with eg.gpu.use():` 中执行 `C.run(...)` 和 `C.update_weights(...)`。对支持增量更新的字节边权，小批修改可只传位置和新值，大批修改可以重传整列。在会话中查看 `eg.gpu.cache_info()` 返回的 `patch_bytes` 和 `patched_elements`，可以核对本次会话累计传输了多少数据。单次直接输入的临时图在 `transient_csr_bytes` 中单列，转换时的临时空间和返回值另计。

如果已分配两张卡，可以把同一张图上的多次查询放在一个会话里。从文件建好图后可以直接调用。下面的例子在内存中建同一张图，也可以独立运行。

```python
import easygraph as eg
import numpy as np

with eg.gpu.use(devices=[0, 1]):
    cost = np.array([2, 8, 1], dtype=np.uint8)
    graph = eg.gpu.from_csr([0, 2, 3, 3, 3], [1, 2, 2], cost)
    first = graph.run("sssp", source=0)
    graph.update_weights([(0, 2, 1)])
    hops = graph.run("bfs", source=0)
    second = graph.run("sssp", source=0)
    print(first.last("sssp")[0, 2], hops.last("bfs")[2], second.last("sssp")[0, 2])
    print(second.steps[0].solver, second.cache["patch_bytes"])
```

第一行依次得到 3、1、1。原来绕经 1 花费 3，修改后直达只花费 1。BFS 只看跳数，两次图状态下都是一跳。第一份最短路结果仍然有效。

在新进程中，符合条件的双卡路径会显示 `paired_device_csr`。两张卡都保留图，各自计入显存预算。BFS 不读边权，直到加权查询到来才同步累计修改。每个位置只传最后一个值。这张图的边权整列只有 3 字节，比一个位置和一个新值共 5 字节更省，所以两张卡合计传 6 字节。看 `patch_bytes` 的前后差值即可核对。任一卡更新失败，两份缓存一起失效。退出会话会释放保留的图。其他执行路径的统计值可能不同。

只看几个节点的结构洞指标，可以把节点写进 `nodes`。同一个节点只保留第一次出现的位置。下面两行依次是有效规模和限制度，三列依次对应 C、A、B。

```python
import easygraph as eg

G = eg.DiGraph([("A", "B"), ("B", "C"), ("A", "C")])
options = {"nodes": ["C", "A", "C", "B"], "metrics": ["effective_size", "constraint"]}
scores = eg.gpu.run(G, [("ego_metrics", options)], output="array")
print(scores.last("ego_metrics").shape)  # (2, 3)
```

在紧凑图上计算结构洞指标时，若原始权重为正的 `uint8`，可以用 `uint16` 保存双向合计，精确表示 255 + 255。关系强度、归一化和输出都用双精度。写入小数权重后，系统同步调高存储和选卡所需的显存估计。

大图只查少量节点时，可以先在主机提取这些节点和邻居。归一化仍使用原图中完整的关系强度。首次查询仍要扫描原图。若选卡结果中 `requires_neighborhood` 为真，当前显存预算只够局部计算。程序在上传前检查实际大小，超限时走常规回退路径。详见[适用条件](placement.md)。

查看 `scores.steps[0].solver` 可以知道这次如何准备输入。`ego_neighborhood` 在主机提取，`ego_resident_slice` 直接读取显存中已有的图，`ego_staged_slice` 把缺少的列送到一张卡再提取，`ego_cached_slice` 按这次的节点顺序重新排列已提取的数据。重新排序仍会重新计算得分。

在紧凑图上做 W1 时，若无权 PageRank 之后要用同一张图的单字节边权算最短路径，系统可以一边迭代一边上传边权。查看 PageRank 步骤的 `rank_prefetched_bytes` 就能知道提前传了多少字节。没用到预取时为 `None`。指定缓存上限或复用外部会话时按需传输。双卡预取最多使用 4 个 8 MiB 的主机缓冲区，边权列超过 256 MiB 时每个缓冲区上限提高到 32 MiB。如果短期分配失败，后面的路径查询仍会按需上传。

要逐项核对论文里的 16 个函数、权重更新、显存回收和七组实验，可查看[实现与验证清单](verification.md)。清单标明了每组实验该用的接口、比较条件和结果校验方法。

## 离线预览服务器上的选卡方案

在目标服务器上用 `eg.gpu.info().to_dict()` 取得设备清单，按[验证清单](verification.md#check-the-guide-examples)保存为 `node.json`。把文件带到本机的工作目录即可离线预览，无需本机安装 CUDA。

下面沿用从 `"A"` 出发的有向图，重新列出建图步骤，方便单独运行。若换成 `eg.path_graph(4)`，起点也要换成整数 `0`。W1 会在预览和执行前检查起点，省略起点或传入图中不存在的标签会抛出 `ValueError`。

```python
import easygraph as eg

G = eg.DiGraph()
G.add_weighted_edges_from([("A", "B", 2), ("B", "C", 1), ("A", "C", 8)])
G.add_node("D")
node = eg.gpu.read_snapshot("node.json")
p = eg.gpu.recommend(G, "pagerank", snapshot=node)
print(p.devices, p.reason)
for c in p.candidates:
    print(c.devices, c.path, c.memory_per_device, c.score)

plan = eg.gpu.run(G, "w1", source="A", output="array", snapshot=node, dry_run=True)
for step in plan.steps:
    print(step.operation, step.devices, step.memory_per_device, step.reason)
print(plan.retained_array_bytes)
```

`plan.steps` 展示一轮的选卡、每卡显存估计和原因。`retained_array_bytes` 估算默认两轮保留的结果数组合计字节数。`node` 也可以用来比较多张图。读入的清单保留显存和互连信息，去掉进程详情、UUID 和 PCI 地址。

加上 `backend="native"` 可以预览整段共用同一组 GPU 的方案。没有合适的卡组时原生预览会报错。预分区图保留原有卡序。若 W2 或 Q3 可能修改紧凑图的边权，原生选卡和预览都按每个权重 8 字节估算。预览不会更改图。

Linux 上运行原生最短路时，默认会话先检查当前进程允许使用的 CPU 核。如果每张卡附近都有可用的核，就可以在本地分配锁页内存。若作业只能使用其他核，或容器未提供对应的 NUMA 信息，会话会在调用线程已有的 CPU 范围内分配。下一次请求会重新检查。原生会话返回的 `backend_metrics` 里，`sssp_pinned_placement` 会标明 `numa_local` 或 `caller`。

同一张图、同一个函数可以换一份快照再看。每张卡的计算能力、显存余量、互连和图的跨卡访问量都会影响选择。指定 `count=2` 可以单看双卡。分数越低，模型预计的代价越小。分数没有毫秒单位。两台服务器的实际速度要在各自机器上用同一任务测量。

规划器会检查每种卡数需要的显存，以及能否放下完整图或允许的局部邻域。即使可用显存只差 1 字节，也可能改变可选方案。

例如要选三张卡，A 到 B、C 都很快，但 B 到 C 很慢。只看 A 的连接就可能选错。规划器会同时考虑整组卡中最慢的连接和算法实际要传的数据。算连通分量时，主要看各卡到汇总卡的速度。历史实测也要匹配汇总卡的顺序。

当某个卡数下有 9 到 16 张卡能容纳任务时，选卡器会对部分算子补充候选。例如，PageRank 和弱连通分量会考虑首次上传与互连带宽，中心性计算会考虑每张卡的实际源点批次。支持相应接口的 C++ 扩展可以加快搜索。两种实现按相同顺序检查汇总卡和连接。可以独立拆分源点时，相邻且算力配置相同的卡优先选主机传输开销较低的卡。这样在同一份设备快照上，安装扩展前后也能复现同分时的选卡结果。对使用位并行算法的接近中心性计算，如果完整批次足够覆盖所选卡数，就尽量把同一批的 32 个源点分给一张卡。以上估计仍需在目标机器上验证。

最多 8 张可用卡时，每种参与评分的卡数都会比较全部组合。最多 32 张时仍会比较所有双卡组合。更大的搜索会保留算力较强、与各卡连接较快、以及已有匹配实测的组合。可用卡不超过 32 张，或有 33 到 64 张且只需选 2 到 4 张时，也会保留最慢连接尽可能快的一组。最终由具体算法和图的特征决定选哪组。

`p.offline` 为真表示离线估算。这里只考虑清单中明确空闲且兼容的卡，忽略本地调优结果。正式运行时，在目标服务器上去掉 `snapshot` 和 `dry_run=True`，按当时的设备状态重新选卡。

### 调整自动选卡偏好

在共享机器上，`max_slowdown` 可以调整自动选卡对卡数的偏好。默认值是
`0.05`。想优先选择得分最低的方案就填 `0`，愿意多等约一成来少占卡就填
`0.10`。它接受有限的非负小数。估算值和实测值分开比较，实际运行时间会有波动。

```python
import easygraph as eg

graph = eg.path_graph(12)
plan = eg.gpu.recommend(graph, "pagerank", max_slowdown=0.10)
print(plan.devices)
result = eg.gpu.run(graph, "pagerank", max_slowdown=0.10)
print(result.steps[0].backend, result.steps[0].devices)
```

有同一任务的有效校准记录时，只在有计时的可用组合中比较耗时中位数。
否则比较当前的模型得分。所有组合都与同一最低值比较。假设单卡和双卡分别是
108 和 100 毫秒，默认选择双卡，填 `0.10` 会选择单卡。此时用户多等
8 毫秒，总卡时从 200 降到 108 GPU-ms。显式指定 `devices` 或 `count` 仍然优先。原生后端为整段序列选一组卡。

### 只用图的统计信息估算

`graph_profile` 提供点数、边数、度分布和直径下界等信息，省去节点名、逐条边和具体权重。`read_profile` 可以读取字典或对应的 JSON 文件。

```python
import easygraph as eg

profile = eg.gpu.graph_profile(eg.path_graph(12))
stats = eg.gpu.read_profile(profile.to_dict())
choice = eg.gpu.recommend(stats, "pagerank", snapshot="node.json")
print(choice.devices, choice.reason)
```

拓扑或权重存储方式改变后要重新生成摘要。仅凭摘要无法匹配某张图的历史计时或核对节点名。要执行算法、预览连续任务或用实测记录选卡，请传入原图。

## 重复计算和修改边权

同一张卡上轮换几张图时，可用 `with eg.gpu.use(retention="closure_refault", per_device_limit=512 << 20):` 给每张卡的缓存设置 512 MiB 上限。它按最近 32 次已完成的请求决定先移出哪些数据，优先保留移出后很快又被用到的部分。共享显存只计一次。调用 `eg.gpu.cache_info()` 查看回收次数 `evictions` 和重新加载次数 `refaults`。该上限针对调用结束后保留的图数据，临时空间、返回数组和驱动占用另计。详见[回收策略与统计范围](state.md)。

同一批任务可以放进一个 `run`。如果要看完结果再改图，可以用 `with eg.gpu.use()` 把多次调用放在同一段代码中。下面的图只有三行。第 0 行有两条出边，终点分别是 1 和 2。先把两条边看得一样重要，再把指向 2 的边权改成 3。

```python
import numpy as np
import easygraph as eg

graph = eg.gpu.from_csr([0, 2, 3, 4], [1, 2, 0, 0],
                        weights=np.array([1, 1, 1, 1], dtype=np.uint8))
walk = [("pagerank", {"weight": "weight", "tol": 1e-12})]
with eg.gpu.use():
    before = graph.run(walk).last("pr")
    graph.update_weights([(0, 2, 3)])
    after = graph.run(walk).last("pr")
assert np.isclose(before[1], before[2])
assert after[2] > after[1]
```

加权 PageRank 要显式传入 `weight="weight"`。边权本来就在 0 到 255 之间且全是整数时，才适合用 `uint8`。有小数就直接保留小数。大图的紧凑整数边权可在显卡上构建转移数据。边权修改后会更新受影响的部分，或在需要时重建。详见[适用范围](placement.md)。

### 在原生会话里轮换两张图

下面在逻辑卡 0 上依次查询三次最短路。`beta=0.25` 表示每卡保留预算为最大输入大小，加上其余输入大小的四分之一。

```python
import easygraph as eg

G = eg.DiGraph()
G.add_weighted_edges_from([("A", "B", 2), ("B", "C", 1), ("A", "C", 8)])
H = eg.DiGraph()
H.add_edge("X", "Y", weight=4)
devices = (0,)
pool = {
    "first": eg.gpu.prepare(G, weight="weight", devices=devices),
    "second": eg.gpu.prepare(H, weight="weight", devices=devices),
}
queries = [
    ("first", "sssp", {"source": pool["first"].index("A")}),
    ("second", "sssp", {"source": pool["second"].index("X")}),
    ("first", "sssp", {"source": pool["first"].index("B")}),
]
with eg.gpu.Session.native(
    pool, devices=devices, beta=0.25, budget_inputs=pool
) as session:
    for result in session.sequence(queries):
        print(result.values.tolist())
    print(eg.gpu.memory_report(session))
```

`index` 把原图的节点名换成快照中的位置。设置了显存预算的原生会话可以提前读取最多 32 个查询，尽量保留很快会再用的数据。结果仍按原顺序逐个返回。若要根据上一步的结果改图，再用新版本计算，可用 `session.sequence(queries, lookahead=0)` 或逐次调用 `session.query`。详见[原生会话与版本管理](state.md)。

## 超图特征传播

已安装 PyTorch 时，可以用 `h.to(device)` 把超图放到指定设备，再用 `h.smoothing_with_HGNN(x)` 处理节点特征。普通平滑可以先把节点特征汇总到超边，再把结果传回节点。这样，一条含有五万个节点的超边也无需生成约二十五亿个节点对。使用 `h.smoothing_with_HGNN_of_group("main", x)` 可只计算其中一个组。结构查询在 CPU 执行，特征传播在超图所在设备上执行。具体见[超图示例和内存说明](hypergraphs.md)。

## 在指定设备训练 SDNE

如果装有 PyTorch，可用 `model = eg.SDNE(G, len(G), 128, 16)` 建立图嵌入模型。确认有空闲卡后用 `vectors = model.fit(device="cuda:0", epochs=5, bs=128, output=None)` 训练。CPU 可用 `device="cpu"`。`output=None` 表示不写文件，返回的 NumPy 数组位于 CPU。`model.node_order[i]` 是第 `i` 行向量对应的节点。原来的 `model.train(model, ...)` 调用仍然可用。

SDNE 使用无向的二值邻接关系，保留孤立节点，忽略边方向、重复次数和权重。训练与导出按批取行，显存紧张时可减少 `bs`。模型的输入和输出权重仍随节点数增长。单独调用 `eg.get_adj(G)` 会显式构造稠密方阵。训练时无需先做这一步。
