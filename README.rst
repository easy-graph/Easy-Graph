EasyGraph
=========

Copyright © 2020–2026 by DataNET Group, Fudan University

.. image:: https://img.shields.io/pypi/v/Python-EasyGraph.svg?label=PyPI
   :target: https://pypi.org/project/Python-EasyGraph/

.. image:: https://img.shields.io/pypi/pyversions/Python-EasyGraph.svg?label=Python
   :target: https://pypi.org/project/Python-EasyGraph/

.. image:: https://img.shields.io/pypi/l/Python-EasyGraph?label=License
   :target: https://github.com/easy-graph/Easy-Graph/blob/HEAD/LICENSE

.. image:: https://static.pepy.tech/personalized-badge/python-easygraph?period=total&units=international_system&left_color=brightgreen&right_color=yellowgreen&left_text=Downloads
   :target: https://pypi.org/project/Python-EasyGraph/

- **Documentation:** https://easy-graph.github.io/
- **Source Code:** https://github.com/easy-graph/Easy-Graph
- **Issue Tracker:** https://github.com/easy-graph/Easy-Graph/issues
- **PyPI Homepage:** https://pypi.org/project/Python-EasyGraph/
- **YouTube channel:** https://www.youtube.com/@python-easygraph

Introduction
------------

EasyGraph is an open-source Python library for directed and undirected
networks, hypergraphs and graph learning. The project includes EasyGraph
(Core), EasyHypergraph, EGGPU and EasyGNN.

Install
-------

Use standard CPython 3.8–3.15 on Linux, macOS or Windows. The standard
PyPI wheel includes the CPU extension and runs without CUDA.

.. code:: bash

    python -m pip install --upgrade Python-EasyGraph

Simple Example
--------------

The direct edge from ``a`` to ``c`` takes one hop and costs 8.
Going through ``b`` takes two hops and costs just 3.

.. code:: python

    import easygraph as eg

    G = eg.Graph()
    G.add_weighted_edges_from([("a", "b", 2), ("b", "c", 1), ("a", "c", 8)])
    costs = eg.single_source_dijkstra(G, "a")
    assert eg.bfs(G, "a")["c"] == 1
    assert costs == {"a": 0, "b": 2, "c": 3}
    print(costs)

See the `PageRank and structural holes example <https://github.com/easy-graph/Easy-Graph/blob/HEAD/README.md#pagerank-and-structural-holes>`_
for a comparison with the HIS algorithm.

Run several algorithms with one call
------------------------------------

Use ``eg.gpu.info()`` to list visible devices. W1 runs two rounds of
PageRank, weakly connected components, breadth-first search and weighted
shortest paths. It works on CPU and can use compatible GPUs with CuPy.

.. code:: python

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

Here ``default`` with ``()`` means CPU. Steps can reuse prepared inputs and
compute fresh results.

Check the source label and its type. If the source is absent from an
``eg.Graph``, ``eg.single_source_dijkstra`` and ``eg.bfs`` warn and return
an empty dictionary. W1 raises ``ValueError`` before any step runs.

GPU options
-----------

For CuPy with Python 3.10+ and a compatible NVIDIA driver, install the
extra matching your CUDA toolkit. Replace ``cuda12`` with ``cuda13`` for CUDA 13.

.. code:: bash

    python -m pip install --upgrade "Python-EasyGraph[cuda12]"

Use ``with eg.gpu.use():`` for automatic placement with CPU fallback.
This example requests CUDA device 0 and checks the actual execution.

.. code:: python

    import easygraph as eg

    G = eg.Graph()
    G.add_weighted_edges_from([("a", "b", 2), ("b", "c", 1), ("a", "c", 8)])
    with eg.gpu.use(devices=[0]):
        costs = eg.single_source_dijkstra(G, "a")
        run = eg.gpu.last_execution()
        assert run["backend"] == "cooperative" and run["devices"] == (0,)
        assert costs["c"] == 3
        print(costs, run["devices"])

The `GPU examples <https://github.com/easy-graph/Easy-Graph/tree/HEAD/examples>`_
show how to select devices and check each result. For snapshots and per-device
retention budgets, ``eg.gpu.Session.native`` requires a separate
`Linux CUDA build <https://github.com/easy-graph/Easy-Graph/blob/HEAD/docs/gpu/README.md#native-sessions>`_.
The CuPy extras alone do not build the native runtime.

Build from source
-----------------

If no `wheel <https://pypi.org/simple/python-easygraph/>`_ fits your platform,
use Git, CMake 3.23+ and a C++11 compiler. Replace ``RELEASE_TAG`` with the
exact `release tag <https://github.com/easy-graph/Easy-Graph/tags>`_ you want.
Clone recursively to include the required pybind11 submodule. The last
command checks the extension by creating an empty graph and prints ``0``.

.. code:: bash

    git clone --branch RELEASE_TAG --recurse-submodules https://github.com/easy-graph/Easy-Graph.git
    cd Easy-Graph
    python -m pip install .
    python -c "import cpp_easygraph as cpp; print(cpp.Graph().number_of_nodes())"

In an existing checkout at the desired version, run
``git submodule update --init --recursive`` before installing.

The conda package is no longer maintained. Remove an older conda installation
with ``conda`` before installing with pip.

EasyGraph installs PyTorch automatically when its
`release policy <https://github.com/easy-graph/Easy-Graph/blob/HEAD/scripts/PYTHON_RELEASE.md>`_
lists a compatible stable wheel. Otherwise, core algorithms and the C++ backend
remain available. For graph learning, use the
`PyTorch installer <https://pytorch.org/get-started/locally/>`_ and restart
Python. Additional packages may require ``Python-EasyGraph[torch]``.

Stargazers
----------

.. image:: https://reporoster.com/stars/easy-graph/Easy-Graph
   :target: https://github.com/easy-graph/Easy-Graph/stargazers
   :alt: Stargazers repo roster for @easy-graph/Easy-Graph

Citation
--------

If you use EasyGraph in a scientific publication, please cite our paper.

.. code:: bibtex

  @article{gao2023easygraph,
      title={{EasyGraph: A Multifunctional, Cross-Platform, and Effective Library for Interdisciplinary Network Analysis}},
      author={Min Gao and Zheng Li and Ruichen Li and Chenhao Cui and Xinyuan Chen and Bodian Ye and Yupeng Li and Weiwei Gu and Qingyuan Gong and Xin Wang and Yang Chen},
      year={2023},
      journal={Patterns},
      volume={4},
      number={10},
      pages={100839}
  }
