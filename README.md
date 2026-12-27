EasyGraph
=========

**A Python library for graph and hypergraph analysis.**

[![GitHub Stars][stars-image]][stars-url]
[![PyPI Version][pypi-image]][pypi-url]
[![Python][python-image]][python-url]
[![License][license-image]][license-url]
[![Downloads][downloads-image]][downloads-url]

Copyright © 2020–2026 by [DataNET Group, Fudan University](https://fudan-datanet.mysxl.cn/)

[Documentation](https://easy-graph.github.io/) · [Source](https://github.com/easy-graph/Easy-Graph) · [Issues](https://github.com/easy-graph/Easy-Graph/issues) · [PyPI][pypi-url] · [YouTube](https://www.youtube.com/@python-easygraph) · [中文快速上手](https://github.com/easy-graph/Easy-Graph/blob/HEAD/docs/gpu/zh-CN.md)

[stars-image]: https://img.shields.io/github/stars/easy-graph/Easy-Graph?style=flat-square&logo=github&label=Stars&color=f5c518
[stars-url]: https://github.com/easy-graph/Easy-Graph/stargazers
[pypi-image]: https://img.shields.io/pypi/v/Python-EasyGraph?style=flat-square&label=PyPI
[pypi-url]: https://pypi.org/project/Python-EasyGraph/
[python-image]: https://img.shields.io/pypi/pyversions/Python-EasyGraph?style=flat-square&label=Python
[python-url]: https://pypi.org/project/Python-EasyGraph/
[license-image]: https://img.shields.io/pypi/l/Python-EasyGraph?style=flat-square&label=License
[license-url]: https://github.com/easy-graph/Easy-Graph/blob/HEAD/LICENSE
[downloads-image]: https://img.shields.io/badge/dynamic/xml?url=https%3A%2F%2Fapi.pepy.tech%2Fpersonalized-badge%2Fpython-easygraph%3Fperiod%3Dtotal%26units%3Dnone&query=round%28number%28translate%28%28%2F%2F%2A%5Blocal-name%28%29%3D%27text%27%5D%29%5Blast%28%29%5D%2C%20%27%2C%20%27%2C%20%27%27%29%29%20div%2010000%29%20div%20100&suffix=M&label=Downloads&style=flat-square&color=yellowgreen
[downloads-url]: https://pepy.tech/projects/python-easygraph

# Install

Use standard CPython 3.8–3.15 on Linux, macOS or Windows. The standard
PyPI wheel includes the CPU extension. No CUDA setup is required.

```bash
python -m pip install --upgrade Python-EasyGraph
```

# Simple Example

The direct edge from `a` to `c` takes one hop and costs 8. Going through
`b` takes two hops and costs just 3. Breadth-first search (BFS) counts
hops. Dijkstra adds the weights.

```python
import easygraph as eg

G = eg.Graph()
G.add_weighted_edges_from([("a", "b", 2), ("b", "c", 1), ("a", "c", 8)])
costs = eg.single_source_dijkstra(G, "a")
assert eg.bfs(G, "a")["c"] == 1
assert costs == {"a": 0, "b": 2, "c": 3}
print(costs)
```

## GPU graph processing

### Run several algorithms with one call

Start with `eg.gpu.info()` to list visible devices. W1 runs two rounds of
PageRank, weakly connected components, BFS and weighted shortest paths.
It runs on CPU with the standard installation and can use compatible
GPUs with CuPy.

```python
import easygraph as eg

print(eg.gpu.info())
G = eg.Graph()
G.add_weighted_edges_from([("a", "b", 2), ("b", "c", 1), ("a", "c", 8)])
result = G.run("w1", source="a")
assert len(result.steps) == 8
assert result.last("bfs")["c"] == 1
assert result.last("sssp")["a"]["c"] == 3
for step in result.steps:
    print(step.cycle + 1, step.operation, step.backend, step.devices)
print("Reused input bytes", result.cache["reused_bytes"])
```

Read each step to see where it ran. Here `default` with `()` means CPU.
`cooperative` with `(0,)` means CUDA device 0. Steps can reuse graph inputs
and compute fresh results. The [examples][examples] check both rounds.

`eg.gpu.run(G, "w1", source="a")` makes the same request. Add `dry_run=True`
to preview placement. For files, start with `eg.gpu.from_edgelist` or
`eg.gpu.from_npz`.

**Missing source?** Check the label and its type. For example, `"1"` and
`1` are different nodes. On an `eg.Graph`, `eg.bfs(G, "missing")` and
`eg.single_source_dijkstra(G, "missing")` warn and return `{}` if the node
is absent. `G.run("w1", source="missing")` raises `ValueError` before any step runs.

### Use a specific GPU

With Python 3.10+ and a compatible NVIDIA driver, choose the CuPy extra
for your [CUDA installation](https://docs.cupy.dev/en/stable/install.html).
For CUDA 12, use the standard wheel with `cuda12` as shown below. For CUDA 13,
replace `cuda12` with `cuda13`.

```bash
python -m pip install --upgrade "Python-EasyGraph[cuda12]"
```

Use `with eg.gpu.use():` for automatic selection, including CPU fallback.
The example below requests visible CUDA device 0 and checks that it ran
both calls. Lowering the direct edge cost to 1 changes the cheapest route.

```python
import easygraph as eg

G = eg.Graph()
G.add_weighted_edges_from([("a", "b", 2), ("b", "c", 1), ("a", "c", 8)])
with eg.gpu.use(devices=[0]):
    for weight, expected in [(8, 3), (1, 1)]:
        G["a"]["c"]["weight"] = weight
        costs = eg.single_source_dijkstra(G, "a")
        run = eg.gpu.last_execution()
        assert run["backend"] == "cooperative" and run["devices"] == (0,)
        assert costs["c"] == expected
        print(costs, run["devices"])
    print("Reused input bytes", eg.gpu.cache_info()["reused_bytes"])
```

Read `eg.gpu.last_execution()` immediately after a successful computation.
A missing source can leave the previous call's details in place. For W1,
pass `devices=[0, 1]` to request two visible GPUs or `count=2` to let
EasyGraph choose the pair. Check each step's devices. The [GPU guide][gpu]
covers placement, memory planning and larger inputs.

For the [snapshot example][continuous], `eg.gpu.Session.native` requires
a **[separate Linux CUDA build][native]**. Installing a CuPy extra alone
does not build the native runtime. To build for specific GPU architectures
from a verified 1.7.0 source archive, follow the
[Linux CUDA wheel instructions](https://github.com/easy-graph/Easy-Graph/blob/HEAD/scripts/PYTHON_RELEASE.md#private-linux-cuda-wheel).
See [graph snapshots and per-device
budgets][state] for details.

## Build From Source

If there is no [wheel for your platform](https://pypi.org/simple/python-easygraph/),
use Git, CMake 3.23+ and a C++11 compiler. On all three platforms, replace
`RELEASE_TAG` with the exact [release tag](https://github.com/easy-graph/Easy-Graph/tags)
you want. The recursive clone includes the required pybind11 submodule.
The last command checks the extension by creating an empty graph and prints `0`.

```bash
git clone --branch RELEASE_TAG --recurse-submodules https://github.com/easy-graph/Easy-Graph.git
cd Easy-Graph
python -m pip install .
python -c "import cpp_easygraph as cpp; print(cpp.Graph().number_of_nodes())"
```

In an existing checkout at the desired version, run
`git submodule update --init --recursive` before installing.

For [native sessions][native] on Linux, use a CUDA toolkit with cuSPARSE
and a C++17-capable CUDA compiler. For CUDA 12, replace the install command
above with this one in a fresh Python 3.10+ environment.

```bash
EASYGRAPH_ENABLE_GPU=TRUE python -m pip install -v ".[cuda12]"
```

For developers checking the optional CMake GPU switch in a Windows source
build with CUDA, use a fresh `cmd.exe` in the checkout. The standard Windows
install above needs no build flag. Use the CPU build on macOS.

```bat
rem Enable the GPU build switch for this installation
set "EASYGRAPH_ENABLE_GPU=TRUE"
python -m pip install -v .
set "EASYGRAPH_ENABLE_GPU="
```

With the switch enabled, look for `easygraph gpu module is enabled` in the
CMake output. The [snapshot example][continuous] targets Linux.

## Other installation options

The conda package is no longer maintained. Remove an older conda installation
with `conda` before installing with pip.

EasyGraph installs PyTorch automatically when its [release policy](https://github.com/easy-graph/Easy-Graph/blob/HEAD/scripts/PYTHON_RELEASE.md)
lists a compatible stable wheel. Otherwise, core algorithms and the C++ backend
remain available. For graph learning, use the [PyTorch installer](https://pytorch.org/get-started/locally/)
and restart Python. Additional packages may require
`python -m pip install "Python-EasyGraph[torch]"`.

[gpu]: https://github.com/easy-graph/Easy-Graph/blob/HEAD/docs/gpu/README.md
[native]: https://github.com/easy-graph/Easy-Graph/blob/HEAD/docs/gpu/README.md#native-sessions
[state]: https://github.com/easy-graph/Easy-Graph/blob/HEAD/docs/gpu/state.md
[examples]: https://github.com/easy-graph/Easy-Graph/tree/HEAD/examples
[continuous]: https://github.com/easy-graph/Easy-Graph/blob/HEAD/examples/README.md#revisit-a-native-snapshot

# Introduction

EasyGraph is an open-source project for directed and undirected networks,
hypergraphs and graph learning. It includes **EasyGraph (Core)**,
**[EasyHypergraph](https://easy-graph.github.io/docs/hypergraph.html)**,
**[EGGPU][gpu]** and **EasyGNN**.

![Framework of EasyGraph](https://raw.githubusercontent.com/easy-graph/Easy-Graph/HEAD/EG_framework.png)

## PageRank and structural holes

PageRank ranks node 3 first in this graph. The [HIS](https://keg.cs.tsinghua.edu.cn/jietang/publications/WWW13-Lou&Tang-Structural-Hole-Information-Diffusion.pdf)
algorithm measures how nodes bridge the two communities. Nodes 4 and 5
tie for the highest [structural hole](https://en.wikipedia.org/wiki/Structural_holes) score.

```python
import easygraph as eg

G = eg.Graph()
G.add_edges([(1, 2), (2, 3), (1, 3), (3, 4), (4, 5), (3, 5), (5, 6)])
with eg.gpu.use():
    ranks = eg.pagerank(G)
    run = eg.gpu.last_execution()
    assert run["backend"] == ("cooperative" if run["devices"] else "default")
    assert max(ranks, key=ranks.get) == 3
    print(ranks, run["backend"], run["devices"])

communities = [frozenset([1, 2, 3]), frozenset([4, 5, 6])]
_, _, scores = eg.get_structural_holes_HIS(G, C=communities)
best = max(row[0] for row in scores.values())
assert {node for node, row in scores.items() if row[0] == best} == {4, 5}
print(scores)
```

# 📢 EasyGraph News

## 📣 Media & Press
- [08-09-2025] [EasyHypergraph: Fast, Efficient Higher-Order Network Analysis](https://scienmag.com/easyhypergraph-fast-efficient-higher-order-network-analysis/)
- [01-15-2025] [开放原子大赛OpenRank开源数字生态分析与应用创新大赛全国一等奖 (in Chinese)](https://mp.weixin.qq.com/s/e54JHaP2AAEUN3S8RZ-Y2g)
- [01-07-2025] [计算机科学技术学院教授陈阳入选“2024中国开源先锋33人” (in Chinese)](https://news.fudan.edu.cn/2025/0107/c2463a143932/page.htm)
- [12-04-2024] [国际开源基准委员会的"顶级开源证书" (in Chinese)](https://chenyang03.wordpress.com/wp-content/uploads/2025/07/image.png?w=1024)
- [10-16-2024] [2023年度上海开源创新卓越成果奖 (in Chinese)](https://mp.weixin.qq.com/s/kO6Dpyolf74dlDvKuoLlJA)
- [11-06-2023] [复旦大学陈阳Patterns：EasyGraph——面向多学科的高性能网络结构分析工具箱｜Cell Press论文速递 (in Chinese)](https://mp.weixin.qq.com/s/f2LCyQv1dYuquM_EfGX6Ow?poc_token=HBV092ijI2L534IrD0Jl_fnf3VjhX8UudcPFLH6b)
- [11-04-2023] [EasyGraph：多功能、跨平台、高效率的跨学科网络分析库 (in Chinese)](https://swarma.org/?p=46252)

## 🚀 Releases & Milestones
- [12-27-2026] EasyGraph **v1.7.0** integrates [EGGPU](https://github.com/easy-graph/Easy-Graph/blob/HEAD/docs/gpu/README.md) with 16 graph algorithms, reusable graph snapshots and multi-GPU workflows.
- [10-12-2026] EasyGraph **v1.6.3** adds Python 3.15 support and updates PyTorch installation.
- [06-07-2026] EasyGraph **v1.6.2** released (Community functions upgraded)
- [05-07-2026] EasyGraph **v1.6.1** released (Add OpenMP-powered path-based functions)
- [02-01-2026] EasyGraph **v1.6** released (OpenMP-powered functions for large network analysis)
- **[01-16-2026] 🎉 1M Downloads! Thanks to our amazing community!**
- [01-01-2026] EasyGraph **v1.5.3** released ([The Hypergraph Interchange Format (HIF) standard](https://github.com/HIF-org/HIF-standard))
- [11-23-2025] EasyGraph **v1.5.2** released (LS algorithm for effective community detection)
- [10-11-2025] EasyGraph **v1.5.1** released (Python 3.14 supported)
- [07-27-2025] EasyGraph **v1.5** released (This version integrates the HWNN model and supports 11 representative network datasets)
- **[06-29-2025] 🎉 800K+ Downloads!**
- [11-22-2024] EasyGraph **v1.4.1** released (Python 3.13 supported)
- [09-20-2024] EasyGraph **v1.4** released (GPU-powered functions for large network analysis)  
- [05-27-2024] EasyGraph **v1.3** released (issues related to hypergraph analysis and visualization resolved)  
- [04-09-2024] EasyGraph **v1.2** released (Python 3.12 supported)  
- [02-05-2024] EasyGraph **v1.1** released (hypergraph analysis and learning for higher-order networks)  
- [08-17-2023] EasyGraph **v1.0** released  
- [07-22-2020] EasyGraph **first public release**

## 📈 Publications
- [05-30-2025] 🎉 Our paper "EasyHypergraph: an open-source software for fast and memory-saving analysis and learning of higher-order networks" was accepted by Humanities and Social Sciences Communications (Nature Portfolio)! [[PDF](https://www.nature.com/articles/s41599-025-05180-5)]
- [08-08-2023] 🎉 Our paper "EasyGraph: A Multifunctional, Cross-Platform, and Effective Library for Interdisciplinary Network Analysis" was accepted by Patterns (Cell Press)! [[PDF](https://www.sciencedirect.com/science/article/pii/S2666389923002180)]

# Stargazers

⭐ **If you find EasyGraph useful, please consider giving us a star!**

[![Stars][star-image]][star-url]

[star-image]:https://reporoster.com/stars/easy-graph/Easy-Graph
[star-url]: https://github.com/easy-graph/Easy-Graph/stargazers

# Citation

If you use EasyGraph in a scientific publication, please cite our paper.

```
  @article{gao2023easygraph,
      title={{EasyGraph: A Multifunctional, Cross-Platform, and Effective Library for Interdisciplinary Network Analysis}},
      author={Min Gao and Zheng Li and Ruichen Li and Chenhao Cui and Xinyuan Chen and Bodian Ye and Yupeng Li and Weiwei Gu and Qingyuan Gong and Xin Wang and Yang Chen},
      year={2023},
      journal={Patterns},
      volume={4},
      number={10},
      pages={100839},
  }
```

To report a problem or suggest a feature, see the [contributing guide](https://github.com/easy-graph/Easy-Graph/blob/HEAD/CONTRIBUTING.md).
